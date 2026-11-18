"""WP-02 acceptance tests on synthetic frames (CPU only)."""
import time

import numpy as np
import pytest

from app.contracts.datatypes import FrameArrays
from app.contracts.errors import ContractViolation, OperationCancelled
from app.contracts.params import GainParams, Rect
from app.contracts.region import RegionRenderer
from app.fixtures import synthetic as S
from app.tests.wp_region.oracle_gain import OracleGain, SlowGain, TimedCancel
from app.wp_region import Renderer

PARAMS = GainParams()


def _frame(h, w, seed):
    fa = S.frame_arrays(h=h, w=w, seed=seed)
    frame = FrameArrays(view=fa["view"], mlwnet=fa["mlwnet"], misc=fa["misc"], keep=fa["keep"],
                        auto_mask=fa["auto_mask"], decode_info=fa["decode_info"])
    return frame, fa["auto_mask"]


def _full_gain(gain, frame, mask):
    vs = np.asarray(frame.view, np.float32)
    mk = np.asarray(mask, np.float32)
    vo = gain.blend(frame.mlwnet, frame.misc, mk)
    return gain.gain_map(vs, vo, np.asarray(frame.keep, np.float32), mk, PARAMS)


def test_renderer_satisfies_protocol():
    assert isinstance(Renderer(OracleGain()), RegionRenderer)


@pytest.mark.parametrize("h,w,seed", [(600, 400, 1), (400, 600, 2)])
def test_region_matches_full_frame_within_1e4(h, w, seed):
    gain = OracleGain()
    frame, mask = _frame(h, w, seed)
    full = _full_gain(gain, frame, mask)
    r = Renderer(gain)
    rng = np.random.default_rng(100 + seed)
    rects = [Rect(0, 0, 1, 1), Rect(w - 1, h - 1, 1, 1), Rect(0, 0, 1024, 1024),
             Rect(0, h - 1, 1, 1), Rect(w - 1, 0, 1, 1), Rect(0, 0, w, h)]
    for _ in range(50):
        rects.append(Rect(int(rng.integers(0, w)), int(rng.integers(0, h)),
                          int(rng.integers(1, 1025)), int(rng.integers(1, 1025))))
    for rect in rects:
        res = r.render_region(frame, mask, PARAMS, rect)
        x0, y0 = res.rect.x, res.rect.y
        x1, y1 = x0 + res.rect.w, y0 + res.rect.h
        err = float(np.max(np.abs(res.gain - full[y0:y1, x0:x1])))
        assert err <= 1e-4, (rect, err)
        assert res.before.dtype == np.float32 and res.after.shape == (y1 - y0, x1 - x0, 3)


@pytest.mark.parametrize("band_rows", [512, 64])
def test_render_full_matches_single_pass_and_progress(band_rows):
    gain = OracleGain()
    frame, mask = _frame(600, 400, 3)
    full = _full_gain(gain, frame, mask)
    r = Renderer(gain)
    r.band_rows = band_rows
    fractions = []
    res = r.render_full(frame, mask, PARAMS, progress=lambda p: fractions.append(p.fraction))
    assert float(np.max(np.abs(res.gain - full))) <= 1e-4
    assert all(b >= a for a, b in zip(fractions, fractions[1:]))
    assert fractions[-1] == 1.0


def test_cancel_mid_render_full_raises_within_1s():
    frame, mask = _frame(1600, 400, 4)
    r = Renderer(SlowGain(0.15))
    t0 = time.perf_counter()
    request_at = t0 + 0.2
    cancel = TimedCancel(request_at)
    with pytest.raises(OperationCancelled):
        r.render_full(frame, mask, PARAMS, cancel=cancel)
    latency = time.perf_counter() - request_at
    assert latency <= 1.0, latency


@pytest.mark.parametrize("h,w", [(600, 400), (400, 600), (1001, 333), (333, 1001), (1024, 1024), (2000, 1500)])
@pytest.mark.parametrize("max_side", [100, 256, 1024])
def test_thumbnail_bounds_and_orientation(h, w, max_side):
    view = S.view(h, w, seed=5)
    t = Renderer(OracleGain()).thumbnail(view, max_side)
    th, tw = t.shape[:2]
    assert max(th, tw) <= max_side
    if max(h, w) > max_side:
        assert max(th, tw) == max_side
    if h >= w:
        assert th >= tw and abs(tw - w * th / h) <= 1
    else:
        assert tw >= th and abs(th - h * tw / w) <= 1


def test_thumbnail_rejects_bad_max():
    with pytest.raises(ContractViolation):
        Renderer(OracleGain()).thumbnail(S.view(60, 40), 2048)


def test_empty_or_outside_rect_is_contract_violation():
    frame, mask = _frame(600, 400, 6)
    r = Renderer(OracleGain())
    with pytest.raises(ContractViolation):
        r.render_region(frame, mask, PARAMS, Rect(10, 10, 0, 5))
    with pytest.raises(ContractViolation):
        r.render_region(frame, mask, PARAMS, Rect(10, 10, -3, 5))
    with pytest.raises(ContractViolation):
        r.render_region(frame, mask, PARAMS, Rect(500, 10, 50, 50))  # x beyond 400
    with pytest.raises(ContractViolation):
        r.render_region(frame, mask, PARAMS, Rect(-100, -100, 50, 50))  # fully outside top-left


def test_partially_outside_rect_is_clipped():
    gain = OracleGain()
    frame, mask = _frame(600, 400, 7)
    full = _full_gain(gain, frame, mask)
    res = Renderer(gain).render_region(frame, mask, PARAMS, Rect(-50, -50, 100, 100))
    assert res.rect == Rect(0, 0, 50, 50)
    assert res.gain.shape == (50, 50)
    assert float(np.max(np.abs(res.gain - full[:50, :50]))) <= 1e-4
    res2 = Renderer(gain).render_region(frame, mask, PARAMS, Rect(390, 590, 100, 100))
    assert res2.rect == Rect(390, 590, 10, 10)
