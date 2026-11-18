"""WP-03 acceptance tests (CPU-only, synthetic). Numbers as stated in docs/wp/WP-03_PROMPT.md."""
import time

import numpy as np
import pytest

from app.contracts.params import BrushMode, BrushSettings, BrushStroke, Rect
from app.wp_mask.engine import NumpyMaskEngine


def _rand_stroke(rng, H, W, mode=None, settings=None):
    n = int(rng.integers(1, 5))
    pts = tuple((float(rng.uniform(0, W)), float(rng.uniform(0, H))) for _ in range(n))
    mode = mode or list(BrushMode)[int(rng.integers(0, 4))]
    if settings is None:
        settings = BrushSettings(
            size_px=float(rng.uniform(1, 120)),
            feather_px=float(rng.uniform(0, 80)),
            opacity=float(rng.uniform(0, 1)),
            gray_value=float(rng.uniform(0, 1)),
        )
    return BrushStroke(points=pts, mode=mode, settings=settings)


def _engine(H=200, W=260, seed=0):
    rng = np.random.default_rng(seed)
    auto = rng.uniform(0, 1, size=(H, W)).astype(np.float32)
    default = NumpyMaskEngine.build_default(auto, (H, W))
    eng = NumpyMaskEngine()
    eng.reset(default)
    return eng, default


def _dist_to_polyline(points, X, Y):
    best = np.full(X.shape, np.inf)
    segs = list(zip(points[:-1], points[1:])) if len(points) > 1 else [(points[0], points[0])]
    for (ax, ay), (bx, by) in segs:
        dx, dy = bx - ax, by - ay
        l2 = dx * dx + dy * dy
        t = np.zeros_like(X) if l2 == 0 else np.clip(((X - ax) * dx + (Y - ay) * dy) / l2, 0, 1)
        best = np.minimum(best, np.hypot(X - (ax + t * dx), Y - (ay + t * dy)))
    return best


def test_values_stay_in_unit_interval_after_500_random_strokes():
    eng, _ = _engine(seed=1)
    rng = np.random.default_rng(11)
    for _ in range(500):
        eng.apply_stroke(_rand_stroke(rng, *eng.mask.shape))
        m = eng.mask
        assert m.dtype == np.float32
        assert float(m.min()) >= 0.0 and float(m.max()) <= 1.0


def test_hard_brush_core_equals_target_and_outside_unchanged():
    H, W = 120, 150
    eng, _ = _engine(H, W, seed=2)
    before = eng.mask.copy()
    pts = ((30.0, 40.0), (110.0, 70.0), (60.0, 100.0))
    s = BrushSettings(size_px=40.0, feather_px=0.0, opacity=1.0)
    stroke = BrushStroke(points=pts, mode=BrushMode.WHITE, settings=s)
    eng.apply_stroke(stroke)
    Y, X = np.mgrid[0:H, 0:W].astype(np.float64)
    X += 0.5
    Y += 0.5
    d = _dist_to_polyline(pts, X, Y)
    r, r_in = 20.0, 20.0
    after = eng.mask
    assert np.all(after[d <= r_in] == np.float32(1.0))
    assert np.array_equal(after[d > r], before[d > r])


def test_restore_full_opacity_hard_core_restores_default_exactly():
    H, W = 100, 100
    eng, default = _engine(H, W, seed=3)
    paint = BrushStroke(points=((20.0, 50.0), (80.0, 50.0)), mode=BrushMode.BLACK,
                        settings=BrushSettings(size_px=30.0, feather_px=0.0, opacity=1.0))
    eng.apply_stroke(paint)
    restore = BrushStroke(points=((20.0, 50.0), (80.0, 50.0)), mode=BrushMode.RESTORE,
                          settings=BrushSettings(size_px=30.0, feather_px=0.0, opacity=1.0))
    eng.apply_stroke(restore)
    Y, X = np.mgrid[0:H, 0:W].astype(np.float64)
    d = _dist_to_polyline(restore.points, X + 0.5, Y + 0.5)
    core = d <= 15.0
    assert core.any()
    assert np.array_equal(eng.mask[core], default[core])


def test_half_opacity_blends_within_1e6():
    H, W = 80, 80
    eng, _ = _engine(H, W, seed=4)
    old = eng.mask.copy()
    s = BrushSettings(size_px=60.0, feather_px=0.0, opacity=0.5)
    st = BrushStroke(points=((40.0, 40.0),), mode=BrushMode.GRAY, settings=s)
    patch = eng.apply_stroke(st)
    assert patch is not None
    target = np.float32(s.gray_value)
    Y, X = np.mgrid[0:H, 0:W].astype(np.float64)
    d = np.hypot(X + 0.5 - 40.0, Y + 0.5 - 40.0)
    core = d <= 30.0
    expected = old[core].astype(np.float64) + 0.5 * (float(target) - old[core].astype(np.float64))
    assert np.max(np.abs(eng.mask[core].astype(np.float64) - expected)) <= 1e-6


def test_changed_pixels_inside_rect_and_rect_tight():
    H, W = 150, 170
    eng, _ = _engine(H, W, seed=5)
    eng.reset(np.zeros((H, W), np.float32))  # all-black start so WHITE changes everything it touches
    s = BrushSettings(size_px=50.0, feather_px=20.0, opacity=1.0)
    st = BrushStroke(points=((60.0, 70.0), (100.0, 90.0)), mode=BrushMode.WHITE, settings=s)
    patch = eng.apply_stroke(st)
    assert patch is not None
    changed = np.argwhere(eng.mask > 0)
    ys, xs = changed[:, 0], changed[:, 1]
    r = patch.rect
    assert xs.min() >= r.x and xs.max() < r.x + r.w
    assert ys.min() >= r.y and ys.max() < r.y + r.h
    # tight: at most 1 px larger than the changed area on each side
    assert r.x >= xs.min() - 1 and r.x + r.w <= xs.max() + 2
    assert r.y >= ys.min() - 1 and r.y + r.h <= ys.max() + 2
    assert eng.stroke_rect(st) == r


def test_undo_redo_bit_exact_200_strokes():
    H, W = 128, 160
    eng, _ = _engine(H, W, seed=6)
    rng = np.random.default_rng(66)
    for _ in range(200):
        pre = eng.mask.copy()
        patch = eng.apply_stroke(_rand_stroke(rng, H, W))
        if patch is None:
            assert np.array_equal(eng.mask, pre)
            continue
        post = eng.mask.copy()
        eng.apply_patch(patch, "undo")
        assert np.array_equal(eng.mask, pre)
        eng.apply_patch(patch, "redo")
        assert np.array_equal(eng.mask, post)


def test_patch_nbytes_is_8_times_rect_area():
    eng, _ = _engine(90, 110, seed=7)
    rng = np.random.default_rng(77)
    checked = 0
    for _ in range(50):
        patch = eng.apply_stroke(_rand_stroke(rng, 90, 110))
        if patch is None:
            continue
        assert patch.nbytes == 8 * patch.rect.w * patch.rect.h
        assert patch.before.dtype == np.float32 and patch.after.dtype == np.float32
        checked += 1
    assert checked > 0


def test_no_change_returns_none():
    eng = NumpyMaskEngine()
    eng.reset(np.zeros((50, 50), np.float32))
    st = BrushStroke(points=((25.0, 25.0),), mode=BrushMode.BLACK,
                     settings=BrushSettings(size_px=10.0, feather_px=0.0, opacity=1.0))
    assert eng.apply_stroke(st) is None


def test_stroke_fully_outside_gives_empty_rect():
    eng, _ = _engine(40, 40)
    st = BrushStroke(points=((500.0, 500.0),), mode=BrushMode.WHITE,
                     settings=BrushSettings(size_px=10.0, feather_px=0.0, opacity=1.0))
    assert eng.stroke_rect(st) == Rect(0, 0, 0, 0)
    assert eng.apply_stroke(st) is None


def test_build_default_copies_and_zeros():
    auto = np.full((4, 5), 1.5, np.float32)
    d = NumpyMaskEngine.build_default(auto, (4, 5))
    assert d.dtype == np.float32 and float(d.max()) == 1.0
    auto[...] = 0.3
    assert float(d[0, 0]) == 1.0  # independent copy
    z = NumpyMaskEngine.build_default(None, (3, 3))
    assert z.dtype == np.float32 and not z.any()


def test_perf_2000px_stroke_on_6024x4016(capsys):
    H, W = 4016, 6024
    eng = NumpyMaskEngine()
    eng.reset(np.zeros((H, W), np.float32))
    st = BrushStroke(points=((1000.0, 2000.0), (3000.0, 2000.0)), mode=BrushMode.WHITE,
                     settings=BrushSettings(size_px=200.0, feather_px=48.0, opacity=1.0))
    # 2000 px long: sample the polyline as 2000 points along the line
    xs = np.linspace(1000.0, 3000.0, 2001)
    st = BrushStroke(points=tuple((float(x), 2000.0) for x in xs), mode=BrushMode.WHITE,
                     settings=st.settings)
    t0 = time.perf_counter()
    patch = eng.apply_stroke(st)
    dt = time.perf_counter() - t0
    assert patch is not None
    print(f"\nPERF mask 2000px stroke size200 feather48 on {W}x{H} float32: "
          f"apply {dt:.3f} s, rect {patch.rect.w}x{patch.rect.h}, patch {patch.nbytes/1e6:.2f} MB")
    assert patch.nbytes == 8 * patch.rect.w * patch.rect.h
