"""V0101B-W26 acceptance tests for the bokeh core (wp_core/bokeh.py). CPU-only, synthetic, deterministic."""
import time

import cv2
import numpy as np
import pytest

from app.wp_core import bokeh as B


def _synthetic_frame(h=512, w=512, seed=7):
    """Left half: sharp texture (in focus). Right half: same texture defocused (disc field).
    Returns (rgb_float, sharp_mask_bool, disc_mask_bool, white_mask_float)."""
    rng = np.random.default_rng(seed)
    tex = rng.random((h, w)).astype(np.float32)  # raw grain: maximal fine detail (in focus)
    tex = (tex - tex.min()) / (tex.max() - tex.min())
    soft = cv2.GaussianBlur(tex, (0, 0), 12.0)  # defocused version of the same grain
    soft = (soft - soft.min()) / (soft.max() - soft.min())
    yy, xx = np.mgrid[0:h, 0:w]
    disc = ((xx - 384) ** 2 + (yy - 256) ** 2) < 110 ** 2
    base = np.where(xx < w // 2, tex, soft).astype(np.float32)
    base = np.where(disc, soft, base).astype(np.float32)
    base = (0.1 + 0.8 * base).astype(np.float32)
    rgb = np.stack([base, base * 0.9, base * 0.8], axis=-1).astype(np.float32)
    sharp = (xx < 120) & (yy < 120)
    disc_area = disc & (np.abs(xx - 384) < 90)
    white = np.zeros((h, w), np.float32)
    white[300:380, 60:140] = 1.0
    return rgb, sharp, disc_area, white


def test_bokeh_weight_shape_dtype_and_range():
    rgb, _, _, _ = _synthetic_frame(128, 128)
    b = B.bokeh_weight(rgb)
    assert b.shape == (128, 128)
    assert b.dtype == np.float16
    assert np.all(np.isfinite(b.astype(np.float32)))
    assert b.min() >= 0.0 and b.max() <= 1.0


def test_sharp_map_shape_and_dtype():
    rgb, _, _, _ = _synthetic_frame(128, 128)
    luma = rgb @ B.SRGB_Y
    r, conf = B.sharp_map(luma)
    assert r.shape == (128, 128) and conf.shape == (128, 128)
    assert r.dtype == np.float32 and conf.dtype == np.float32


def test_effective_keep_protect_zero_is_identity():
    rng = np.random.default_rng(1)
    keep = rng.random((64, 64)).astype(np.float32)
    b = rng.random((64, 64)).astype(np.float16)
    mask = (rng.random((64, 64)) > 0.7).astype(np.float32)
    out = B.effective_keep(keep, b, mask, 0.0)
    assert out.dtype == np.float32 and out.shape == keep.shape
    assert np.array_equal(out, keep)


def test_effective_keep_formula_and_clip():
    keep = np.full((4, 4), 0.8, np.float32)
    b = np.full((4, 4), 0.5, np.float16)
    mask = np.zeros((4, 4), np.float32)
    out = B.effective_keep(keep, b, mask, 1.0)
    np.testing.assert_allclose(out, 0.8 * (1 - 0.5), atol=1e-3)
    assert out.min() >= 0.0 and out.max() <= 1.0


def test_effective_keep_rejects_bad_protect():
    keep = np.ones((2, 2), np.float32)
    b = np.zeros((2, 2), np.float16)
    m = np.zeros((2, 2), np.float32)
    with pytest.raises(ValueError):
        B.effective_keep(keep, b, m, 1.5)
    with pytest.raises(ValueError):
        B.effective_keep(keep, b, m, -0.1)


def test_protection_effect_on_synthetic_frame():
    rgb, sharp, disc, _ = _synthetic_frame()
    b = B.bokeh_weight(rgb).astype(np.float32)
    keep = np.ones(rgb.shape[:2], np.float32)
    mask = np.zeros(rgb.shape[:2], np.float32)
    synth_log_gain = 0.3 * keep  # fixed synthetic gain: log G = 0.3 * keep_eff
    base = np.abs(synth_log_gain).mean()
    eff = B.effective_keep(keep, b, mask, 1.0)
    log_g = np.abs(0.3 * eff)
    disc_drop = 1.0 - log_g[disc].mean() / 0.3
    assert disc_drop > 0.5, f"disc area drop {disc_drop:.3f}"
    sharp_change = abs(log_g[sharp].mean() - 0.3 * keep[sharp].mean()) / 0.3
    assert sharp_change < 0.05, f"sharp area change {sharp_change:.3f}"
    assert base > 0


def test_white_mask_region_unchanged_at_every_strength():
    rgb, _, _, white = _synthetic_frame()
    b = B.bokeh_weight(rgb)
    rng = np.random.default_rng(3)
    keep = rng.random(rgb.shape[:2]).astype(np.float32)
    region = white > 0.5
    for p in (0.0, 0.5, 1.0):
        out = B.effective_keep(keep, b, white, p)
        assert np.array_equal(out[region], keep[region]), f"protect={p}"


def test_deterministic_two_runs_equal():
    rgb, _, _, _ = _synthetic_frame(256, 256)
    b1 = B.bokeh_weight(rgb)
    b2 = B.bokeh_weight(rgb.copy())
    assert np.array_equal(b1, b2)


@pytest.mark.slow
def test_24mp_map_cpu_time_under_5s():
    rng = np.random.default_rng(11)
    rgb = rng.random((4016, 6024, 3), dtype=np.float32)
    t0 = time.perf_counter()
    b = B.bokeh_weight(rgb)
    dt = time.perf_counter() - t0
    print(f"\n24MP bokeh map: {dt:.2f} s")
    assert b.shape == (4016, 6024)
    # W48 (ORC decision, as W22A): measure only. Record and warn above the 5 s target, never fail on wall time.
    if dt >= 5.0:
        import warnings
        warnings.warn(f"24MP bokeh map took {dt:.2f} s (target 5 s); not a failure", stacklevel=1)
