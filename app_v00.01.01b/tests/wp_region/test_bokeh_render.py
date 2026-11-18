"""V0101B-W30: bokeh protection in preview (Renderer) and export (IntegratedGainLibrary). CPU only, real CoreGainLibrary."""
import threading

import numpy as np
import pytest

from app.contracts.datatypes import FrameArrays
from app.contracts.errors import ContractViolation
from app.contracts.params import GainParams, Rect
from app.wp_core.gain import CoreGainLibrary
from app.wp_integration import services as svc
from app.wp_integration.services import IntegratedGainLibrary, ensure_frame_bokeh
from app.wp_region import Renderer

H, W = 400, 600
PARAMS = GainParams()
SMALL_SIGMA = GainParams(detail_sigma_px=8.0)  # keeps most tests fast; the parity cases use the default params


def _synthetic(with_bokeh=True):
    """Left half: sharp texture (b = 0). Right half: smooth defocused discs (b = 1). White mask patch inside the right half."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    base = 0.45 + 0.1 * np.sin(xx / 7.0) * np.cos(yy / 9.0)
    discs = 0.45 + 0.05 * np.sin(xx / 90.0) * np.cos(yy / 80.0)
    view = np.where(xx < W / 2, base, discs).astype(np.float32)
    view3 = np.repeat(view[..., None], 3, axis=2)
    gain_pattern = 1.0 + 0.25 * np.sin(xx / 11.0 + yy / 13.0)   # the "model" changes both halves
    mlwnet = np.clip(view3 * gain_pattern[..., None], 0, 1).astype(np.float16)
    misc = np.clip(view3 * (1.0 + 0.5 * (gain_pattern - 1.0))[..., None], 0, 1).astype(np.float16)
    keep = np.ones((H, W), np.float16)
    bokeh = (xx >= W / 2).astype(np.float16)
    mask = np.zeros((H, W), np.float32)
    mask[300:360, 400:520] = 1.0                      # white (face) patch inside the bokeh half
    mask[100:140, 50:90] = 0.5
    frame = FrameArrays(view=view3.astype(np.float16), mlwnet=mlwnet, misc=misc, keep=keep, auto_mask=mask.copy(),
                        decode_info={}, bokeh=bokeh if with_bokeh else None)
    return frame, mask


def _full(frame, mask, protect, params=SMALL_SIGMA):
    return IntegratedGainLibrary(CoreGainLibrary()).gain_map(frame, mask, params, bokeh_protect=protect)


def _abs_logg(g, sel):
    return float(np.abs(np.log(g))[sel].mean())


def test_protect_zero_is_byte_identical_to_the_old_path():
    frame, mask = _synthetic()
    core = CoreGainLibrary()
    old = core.gain_map(np.asarray(frame.view), core.blend(frame.mlwnet, frame.misc, mask), frame.keep, mask, SMALL_SIGMA)
    assert np.array_equal(_full(frame, mask, 0.0), old)
    assert np.array_equal(IntegratedGainLibrary(core).gain_map(frame, mask, SMALL_SIGMA), old)  # no kwarg at all
    no_map, _ = _synthetic(with_bokeh=False)
    assert np.array_equal(_full(no_map, mask, 0.0), old)  # protect 0 never needs the map


def test_renderer_protect_zero_equals_call_without_kwarg():
    frame, mask = _synthetic()
    r = Renderer(CoreGainLibrary())
    rect = Rect(100, 50, 400, 300)
    a = r.render_region(frame, mask, SMALL_SIGMA, rect)
    b = r.render_region(frame, mask, SMALL_SIGMA, rect, bokeh_protect=0.0)
    assert np.array_equal(a.gain, b.gain) and np.array_equal(a.after, b.after)
    a = r.render_full(frame, mask, SMALL_SIGMA)
    b = r.render_full(frame, mask, SMALL_SIGMA, bokeh_protect=0.0)
    assert np.array_equal(a.gain, b.gain) and np.array_equal(a.after, b.after)


def test_protection_cuts_bokeh_gain_keeps_sharp_and_white_mask():
    frame, mask = _synthetic()
    g0 = _full(frame, mask, 0.0)
    g1 = _full(frame, mask, 1.0)
    bokeh_area = (np.asarray(frame.bokeh) > 0.5) & (mask < 0.01)
    sharp_area = np.asarray(frame.bokeh) < 0.5
    assert _abs_logg(g1, bokeh_area) < 0.5 * _abs_logg(g0, bokeh_area)          # > 50 % fall
    sharp_change = abs(_abs_logg(g1, sharp_area) - _abs_logg(g0, sharp_area)) / _abs_logg(g0, sharp_area)
    assert sharp_change < 0.05
    # White mask is never protected: keep_eff == keep there (pointwise, exact). The gain itself can still move near the patch
    # edge because step 6 (detail-only Gaussian) mixes in protected neighbours; so compare the patch interior, deeper than
    # the 4-sigma kernel reach, with a small sigma.
    tiny = GainParams(detail_sigma_px=2.0)
    from app.wp_core.bokeh import effective_keep
    white = mask >= 0.999
    for protect in (0.0, 0.5, 1.0):
        assert np.array_equal(effective_keep(frame.keep, frame.bokeh, mask, protect)[white], np.asarray(frame.keep, np.float32)[white])
    interior = np.zeros_like(white)
    interior[300 + 10:360 - 10, 400 + 10:520 - 10] = True
    g_ref = _full(frame, mask, 0.0, tiny)
    for protect in (0.5, 1.0):
        assert np.array_equal(_full(frame, mask, protect, tiny)[interior], g_ref[interior])


def test_region_equals_cut_of_full_render_at_075():
    frame, mask = _synthetic()
    r = Renderer(CoreGainLibrary())
    full = r.render_full(frame, mask, PARAMS, bokeh_protect=0.75)
    for rect in (Rect(0, 0, 600, 400), Rect(250, 100, 300, 250), Rect(480, 280, 120, 120), Rect(0, 0, 1024, 1024)):
        res = r.render_region(frame, mask, PARAMS, rect, bokeh_protect=0.75)
        x0, y0, w, h = res.rect.x, res.rect.y, res.rect.w, res.rect.h
        assert float(np.max(np.abs(res.gain - full.gain[y0:y0 + h, x0:x0 + w]))) <= 1e-4, rect
    plain = r.render_full(frame, mask, PARAMS)
    assert float(np.max(np.abs(plain.gain - full.gain))) > 1e-3   # protection really changed the picture


def test_export_gain_equals_preview_gain_at_075():
    frame, mask = _synthetic()
    r = Renderer(CoreGainLibrary())
    preview = r.render_region(frame, mask, PARAMS, Rect(0, 0, W, H), bokeh_protect=0.75).gain
    export = _full(frame, mask, 0.75, PARAMS)
    assert np.array_equal(preview, export)


def test_protect_without_map_is_an_error_never_silently_zero():
    frame, mask = _synthetic(with_bokeh=False)
    with pytest.raises(ContractViolation):
        Renderer(CoreGainLibrary()).render_region(frame, mask, SMALL_SIGMA, Rect(0, 0, 100, 100), bokeh_protect=0.5)
    with pytest.raises(ContractViolation):
        _full(frame, mask, 0.5)


class _Frames:
    def __init__(self, loaded=None, save_error=None):
        self.loaded, self.save_error, self.saved = loaded, save_error, []

    def load_bokeh(self, frame_dir):
        return self.loaded

    def save_bokeh(self, frame_dir, bokeh):
        if self.save_error:
            raise self.save_error
        self.saved.append((frame_dir, bokeh))


def test_ensure_frame_bokeh_creates_saves_once_and_is_idempotent(monkeypatch, tmp_path):
    frame, _ = _synthetic(with_bokeh=False)
    calls = []
    real = svc.bokeh_weight
    monkeypatch.setattr(svc, "bokeh_weight", lambda v: (calls.append(1), real(v))[1])
    frames = _Frames()
    b = ensure_frame_bokeh(frames, frame, str(tmp_path / "f1"))
    assert b.dtype == np.float16 and b.shape == (H, W) and frame.bokeh is b
    assert len(frames.saved) == 1 and len(calls) == 1
    assert ensure_frame_bokeh(frames, frame, str(tmp_path / "f1")) is b and len(calls) == 1


def test_ensure_frame_bokeh_concurrent_callers_compute_once(monkeypatch, tmp_path):
    frame, _ = _synthetic(with_bokeh=False)
    calls, gate = [], threading.Event()
    real = svc.bokeh_weight

    def slow(v):
        calls.append(1)
        gate.wait(2)
        return real(v)
    monkeypatch.setattr(svc, "bokeh_weight", slow)
    frames = _Frames()
    out = []
    threads = [threading.Thread(target=lambda: out.append(ensure_frame_bokeh(frames, frame, str(tmp_path / "f2"))))
               for _ in range(3)]
    for t in threads:
        t.start()
    gate.set()
    for t in threads:
        t.join(20)
    assert len(calls) == 1 and len(out) == 3 and all(o is frame.bokeh for o in out)


def test_ensure_frame_bokeh_uses_saved_map_and_survives_save_failure(tmp_path):
    frame, _ = _synthetic(with_bokeh=False)
    saved_map = np.zeros((H, W), np.float16)
    assert ensure_frame_bokeh(_Frames(loaded=saved_map), frame, str(tmp_path / "f3")) is saved_map
    frame2, _ = _synthetic(with_bokeh=False)
    b = ensure_frame_bokeh(_Frames(save_error=OSError("disk full")), frame2, str(tmp_path / "f4"))
    assert b is frame2.bokeh and b.shape == (H, W)


def test_dng_name_suffix_is_wired():
    from app.wp_export.export import ExporterImpl
    ex = ExporterImpl()
    assert ex.default_filename("_S5_1", GainParams()) == "_S5_1_hybrid_v4_a1_f1.dng"
    assert ex.default_filename("_S5_1", GainParams(), bokeh_protect=0.0) == "_S5_1_hybrid_v4_a1_f1.dng"
    assert ex.default_filename("_S5_1", GainParams(), bokeh_protect=0.75) == "_S5_1_hybrid_v4_a1_f1_b0.75.dng"
