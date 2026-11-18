"""WP-01 acceptance tests for CoreGainLibrary. Default tests are CPU-only and synthetic.
Realdata tests read the read-only fixtures listed in app/fixtures/real_fixtures_manifest.json."""
import json
import os
import time
import tracemalloc

import cv2
import numpy as np
import pytest

from app.contracts.core import GainLibrary
from app.contracts.errors import ContractViolation
from app.contracts.params import GainParams, SLIDER_RANGES
from app.fixtures import oracle_v04_gain as O
from app.fixtures import synthetic as S
from app.wp_core import CoreGainLibrary

LIB = CoreGainLibrary()
MANIFEST = os.path.join(os.path.dirname(S.__file__), "real_fixtures_manifest.json")


def _random_params(rng):
    def pair(lo, hi):
        a, b = sorted(rng.uniform(lo, hi, 2))
        return float(a), float(b)
    hs, he = pair(0.5, 1.0)
    ss, se = pair(0.0, 0.5)
    return GainParams(
        overall_amount=float(rng.uniform(*SLIDER_RANGES["overall_amount"][:2])),
        face_amount=float(rng.uniform(*SLIDER_RANGES["face_amount"][:2])),
        detail_sigma_px=float(rng.uniform(*SLIDER_RANGES["detail_sigma_px"][:2])),
        gain_cap=float(rng.uniform(*SLIDER_RANGES["gain_cap"][:2])),
        highlight_fade_start=hs, highlight_fade_end=he,
        shadow_fade_start=ss, shadow_fade_end=se)


def test_implements_protocol():
    assert isinstance(LIB, GainLibrary)


# Acceptance 1: gain_map vs oracle, 20 random parameter sets within SLIDER_RANGES, max abs <= 1e-5.
def test_gain_matches_oracle_random_params():
    fa = S.frame_arrays(h=600, w=400, seed=3)
    vs, vo = fa["view"], fa["mlwnet"]
    keep, mask = fa["keep"], fa["auto_mask"]
    rng = np.random.default_rng(11)
    for i in range(20):
        p = _random_params(rng)
        got = LIB.gain_map(vs, vo, keep, mask, p)
        ref = O.v04_gain(vs, vo, keep=keep, strength=p.overall_amount, face_strength=p.face_amount,
                         face_mask=mask, sigma=p.detail_sigma_px, cap=p.gain_cap,
                         hl=(p.highlight_fade_start, p.highlight_fade_end),
                         sh=(p.shadow_fade_start, p.shadow_fade_end), v04_skip_amount_at_one=False)
        assert got.dtype == np.float32 and got.shape == (600, 400)
        err = float(np.max(np.abs(got - ref)))
        assert err <= 1e-5, f"set {i}: max abs {err}"


# Acceptance 2: overall = face = 0 -> G == 1.0 exactly.
def test_zero_amounts_give_unity_gain():
    fa = S.frame_arrays(h=300, w=200, seed=4)
    p = GainParams(overall_amount=0.0, face_amount=0.0)
    g = LIB.gain_map(fa["view"], fa["mlwnet"], fa["keep"], fa["auto_mask"], p)
    assert np.all(g == np.float32(1.0))


def test_exact_default_amounts_preserve_pre_amount_gain():
    fa = S.frame_arrays(h=300, w=200, seed=41)
    args = (fa["view"], fa["mlwnet"], fa["keep"], fa["auto_mask"])
    got = LIB.gain_map(*args, GainParams(overall_amount=1.0, face_amount=1.0))
    ref = O.v04_gain(args[0], args[1], keep=args[2], strength=1.0, face_strength=None, face_mask=None,
                     v04_skip_amount_at_one=True)
    assert np.array_equal(got, ref)


def test_nondefault_amounts_keep_v04_log_gain_scaling():
    fa = S.frame_arrays(h=300, w=200, seed=42)
    p = GainParams(overall_amount=0.65, face_amount=1.35)
    got = LIB.gain_map(fa["view"], fa["mlwnet"], fa["keep"], fa["auto_mask"], p)
    ref = O.v04_gain(fa["view"], fa["mlwnet"], keep=fa["keep"], strength=p.overall_amount,
                     face_strength=p.face_amount, face_mask=fa["auto_mask"], v04_skip_amount_at_one=False)
    assert np.array_equal(got, ref)


# Acceptance 3: blend vs oracle v04_blend, max abs <= 1e-6.
def test_blend_matches_oracle():
    fa = S.frame_arrays(h=300, w=200, seed=5)
    got = LIB.blend(fa["mlwnet"], fa["misc"], fa["auto_mask"])
    ref = O.v04_blend(fa["mlwnet"], fa["misc"], fa["auto_mask"])
    assert got.dtype == np.float32 and got.shape == (300, 200, 3)
    assert float(np.max(np.abs(got - ref))) <= 1e-6


# Acceptance 4: crop padded by context_margin_px gives G equal to full-frame G within 1e-4 inside the crop.
@pytest.mark.parametrize("sigma", [48.0, 20.0])
def test_crop_with_margin_equals_full_frame(sigma):
    H, W = 600, 400
    fa = S.frame_arrays(h=H, w=W, seed=6)
    vs, vo, keep, mask = fa["view"], fa["mlwnet"], fa["keep"], fa["auto_mask"]
    p = GainParams(detail_sigma_px=sigma)
    full = LIB.gain_map(vs, vo, keep, mask, p)
    m = LIB.context_margin_px(p)
    rng = np.random.default_rng(12)
    crops = []
    # frame corners and edges first, then random crops
    crops += [(0, 0, 50, 40), (W - 60, 0, 60, 30), (0, H - 70, 40, 70), (W - 80, H - 90, 80, 90), (0, 200, 30, 120)]
    while len(crops) < 30:
        x = int(rng.integers(0, W - 1)); y = int(rng.integers(0, H - 1))
        w = int(rng.integers(1, W - x + 1)); h = int(rng.integers(1, H - y + 1))
        crops.append((x, y, w, h))
    for (x, y, w, h) in crops:
        x0, y0 = max(0, x - m), max(0, y - m)
        x1, y1 = min(W, x + w + m), min(H, y + h + m)
        sub = LIB.gain_map(vs[y0:y1, x0:x1], vo[y0:y1, x0:x1], keep[y0:y1, x0:x1], mask[y0:y1, x0:x1], p)
        inner = sub[y - y0:y - y0 + h, x - x0:x - x0 + w]
        err = float(np.max(np.abs(inner - full[y:y + h, x:x + w])))
        assert err <= 1e-4, f"crop {(x, y, w, h)} margin {m}: max abs {err}"


def test_context_margin_formula():
    assert LIB.context_margin_px(GainParams(detail_sigma_px=0.0)) == 0
    assert LIB.context_margin_px(GainParams(detail_sigma_px=48.0)) == 192  # ksize 385 -> radius 192


# Acceptance 5: apply_gain_to_view with G == 1 returns the clipped view within 1e-6; range 0..1.
def test_apply_gain_unity_returns_view():
    fa = S.frame_arrays(h=300, w=200, seed=7)
    v = fa["mlwnet"]
    out = LIB.apply_gain_to_view(v, np.ones((300, 200), np.float32))
    assert out.dtype == np.float32 and out.shape == (300, 200, 3)
    assert float(np.max(np.abs(out - np.clip(v.astype(np.float32), 0, 1)))) <= 1e-6
    assert float(out.min()) >= 0.0 and float(out.max()) <= 1.0


def test_apply_gain_range_with_large_gain():
    fa = S.frame_arrays(h=120, w=90, seed=8)
    out = LIB.apply_gain_to_view(fa["view"], np.full((120, 90), 8.0, np.float32))
    assert float(out.min()) >= 0.0 and float(out.max()) <= 1.0


def test_inputs_not_mutated_and_float16_accepted():
    fa = S.frame_arrays(h=200, w=150, seed=9)
    vs, vo, keep, mask = fa["view"], fa["mlwnet"], fa["keep"], fa["auto_mask"]
    before = [a.copy() for a in (vs, vo, keep, mask)]
    LIB.gain_map(vs, vo, keep, mask.astype(np.float16), GainParams())
    LIB.blend(vo, fa["misc"], mask)
    for a, b in zip((vs, vo, keep, mask), before):
        assert np.array_equal(a, b)


def test_read_only_memmap_input(tmp_path):
    fa = S.frame_arrays(h=200, w=150, seed=10)
    p = str(tmp_path / "view.npy")
    np.save(p, fa["view"])
    mm = np.load(p, mmap_mode="r")
    g = LIB.gain_map(mm, fa["mlwnet"], fa["keep"], fa["auto_mask"], GainParams())
    assert g.shape == (200, 150) and g.dtype == np.float32


@pytest.mark.parametrize("bad", [
    dict(highlight_fade_start=0.98, highlight_fade_end=0.93),
    dict(shadow_fade_start=0.1, shadow_fade_end=0.1),
    dict(gain_cap=1.0),
    dict(gain_cap=0.5),
    dict(overall_amount=-0.1),
    dict(face_amount=-1.0),
    dict(detail_sigma_px=-3.0),
])
def test_invalid_params_raise_contract_violation(bad):
    fa = S.frame_arrays(h=100, w=80, seed=13)
    with pytest.raises(ContractViolation):
        LIB.gain_map(fa["view"], fa["mlwnet"], fa["keep"], fa["auto_mask"], GainParams(**bad))


def test_shape_and_dtype_mismatch_raise():
    fa = S.frame_arrays(h=100, w=80, seed=14)
    with pytest.raises(ContractViolation):
        LIB.gain_map(fa["view"], fa["mlwnet"][:50], fa["keep"], fa["auto_mask"], GainParams())
    with pytest.raises(ContractViolation):
        LIB.gain_map(fa["view"], fa["mlwnet"], fa["keep"][:, :40], fa["auto_mask"], GainParams())
    with pytest.raises(ContractViolation):
        LIB.gain_map(fa["view"].astype(np.float64), fa["mlwnet"], fa["keep"], fa["auto_mask"], GainParams())
    with pytest.raises(ContractViolation):
        LIB.blend(fa["mlwnet"], fa["misc"], fa["auto_mask"].astype(np.float64))


# ---- realdata (opt-in: pytest -m realdata) -----------------------------------------------------
def _real(frame, suffix_parts):
    """Return the manifest path whose basename ends with suffix, or skip with the reason."""
    with open(MANIFEST, encoding="utf-8") as f:
        man = json.load(f)
    for ent in man["frames"][frame]["files"]:
        if ent["path"].replace("\\", "/").endswith(suffix_parts):
            if not ent.get("exists") or not os.path.exists(ent["path"]):
                pytest.skip(f"missing real fixture: {ent['path']}")
            if "bytes" in ent and os.path.getsize(ent["path"]) != ent["bytes"]:
                pytest.skip(f"size differs from manifest: {ent['path']}")
            return ent["path"]
    pytest.skip(f"manifest has no entry ending {suffix_parts}")


def _real_arrays(frame):
    view = np.load(_real(frame, f"/inputs/{frame}_view.npy"), mmap_mode="r")
    keep = np.load(_real(frame, f"/inputs/{frame}_keep.npy"), mmap_mode="r")
    ml = np.load(_real(frame, f"/models/mlwnet/{frame}.npy"), mmap_mode="r")
    mi = np.load(_real(frame, f"/models/miscfilter_RealBlur_J_win1280/{frame}.npy"), mmap_mode="r")
    hyb = np.load(_real(frame, f"/hybrid/{frame}_hybrid.npy"), mmap_mode="r")
    face = cv2.imread(_real(frame, f"/hybrid/{frame}_face_mask.png"), cv2.IMREAD_GRAYSCALE)
    if face is None:
        pytest.skip("face mask PNG unreadable")
    return view, keep, ml, mi, hyb, face.astype(np.float32) / np.float32(255.0)


@pytest.mark.realdata
def test_realdata_8882_defaults_gain_vs_oracle():  # acceptance 6
    view, keep, ml, mi, hyb, face = _real_arrays("_S5_8882")
    got = LIB.gain_map(view, hyb, keep, face, GainParams())
    ref = O.v04_gain(view, hyb, keep=keep, strength=1.0, face_strength=None, face_mask=None, sigma=48.0,
                     cap=3.5, v04_skip_amount_at_one=True)
    err = float(np.max(np.abs(got - ref)))
    print(f"\n[realdata 8882 defaults] gain max abs vs oracle = {err:.3e}")
    assert err <= 1e-4


@pytest.mark.realdata
def test_realdata_8882_blend_vs_v04_hybrid():  # acceptance 7
    _, _, ml, mi, hyb, face = _real_arrays("_S5_8882")
    got = LIB.blend(ml, mi, face)
    d = np.abs(got - np.asarray(hyb, np.float32))
    print(f"\n[realdata 8882 blend] max abs {d.max():.3e} mean abs {d.mean():.3e}")
    assert float(d.max()) <= 3e-3 and float(d.mean()) <= 1e-4


@pytest.mark.realdata
def test_realdata_8882_a06_f08_vs_oracle():  # acceptance 8
    view, keep, ml, mi, hyb, face = _real_arrays("_S5_8882")
    p = GainParams(overall_amount=0.6, face_amount=0.8)
    got = LIB.gain_map(view, hyb, keep, face, p)
    ref = O.v04_gain(view, hyb, keep=keep, strength=0.6, face_strength=0.8, face_mask=face, sigma=48.0,
                     cap=3.5, v04_skip_amount_at_one=False)
    err = float(np.max(np.abs(got - ref)))
    print(f"\n[realdata 8882 a0.6 f0.8] gain max abs vs oracle = {err:.3e}")
    assert err <= 1e-4


def _peak_working_set_bytes():
    try:
        import ctypes
        from ctypes import wintypes

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
        pmc = PMC()
        pmc.cb = ctypes.sizeof(PMC)
        h = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.psapi.GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb):
            return int(pmc.PeakWorkingSetSize)
    except Exception:
        pass
    return None


@pytest.mark.realdata
def test_realdata_8882_full_frame_time_and_memory():  # acceptance 9 (measured and reported, not asserted)
    view, keep, ml, mi, hyb, face = _real_arrays("_S5_8882")
    p = GainParams()
    LIB.gain_map(view, hyb, keep, face, p)  # warm-up (page-in of memmaps)
    t0 = time.perf_counter()
    LIB.gain_map(view, hyb, keep, face, p)
    dt = time.perf_counter() - t0
    tracemalloc.start()
    LIB.gain_map(view, hyb, keep, face, p)
    _, traced_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rss = _peak_working_set_bytes()
    print(f"\n[realdata 8882 full frame] gain_map wall {dt:.2f} s (2nd run, warm); "
          f"numpy/traced peak alloc {traced_peak / 2**20:.0f} MiB; "
          f"process peak working set {'%.0f MiB' % (rss / 2**20) if rss else 'unavailable'} (cumulative for test process)")
    assert np.isfinite(dt)
