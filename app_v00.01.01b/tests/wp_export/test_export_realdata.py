"""WP-09 realdata tests (opt-in: -m realdata). RAWs and v04 outputs are read-only; outputs go to tmp_path only."""
import ctypes
import hashlib
import json
import os
import time

import numpy as np
import pytest
import tifffile
import cv2

from app.contracts import errors
from app.contracts.params import GainParams
from app.fixtures.oracle_v04_gain import v04_gain
from app.wp_export import ExporterImpl, RawInspectorImpl

pytestmark = pytest.mark.realdata

MANIFEST = os.path.join(os.path.dirname(__file__), "..", "..", "fixtures", "real_fixtures_manifest.json")
DCP_TAGS_ALL = None


def _manifest():
    with open(os.path.abspath(MANIFEST), encoding="utf-8") as f:
        return json.load(f)


def _file(path_suffix_or_path: str, expected_bytes=None):
    """Return the manifest path, or skip with the reason (missing file or size differs)."""
    m = _manifest()
    entries = [f for fr in m["frames"].values() for f in fr["files"]] + m["other"]
    want = path_suffix_or_path.lower().replace("\\", "/")
    for e in entries:
        if e["path"].lower().replace("\\", "/").endswith(want):
            if not os.path.exists(e["path"]):
                pytest.skip(f"missing real fixture: {e['path']}")
            if os.path.getsize(e["path"]) != e["bytes"]:
                pytest.skip(f"size differs from manifest: {e['path']}")
            return e["path"]
    pytest.skip(f"not in manifest: {path_suffix_or_path}")


def _raw_path(name):
    return _file(name)


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def _peak_rss_mb():
    class PMC(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
    psapi = ctypes.WinDLL("psapi")
    kernel32 = ctypes.WinDLL("kernel32")
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(PMC), ctypes.c_ulong]
    psapi.GetProcessMemoryInfo.restype = ctypes.c_int
    pmc = PMC()
    pmc.cb = ctypes.sizeof(PMC)
    ok = psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
    assert ok, "GetProcessMemoryInfo failed"
    return pmc.PeakWorkingSetSize / (1 << 20)


def _gain_upright(frame, strength=1.0, face_strength=None, face_png=None):
    base = f"v04/out/inputs/{frame}_view.npy"
    view = np.load(_file(base))
    hybrid = np.load(_file(f"v04/out/hybrid/{frame}_hybrid.npy"))
    keep = np.load(_file(f"v04/out/inputs/{frame}_keep.npy"))
    fm = None
    if face_png:
        fm = cv2.imread(_file(face_png), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
    return v04_gain(view, hybrid, keep=keep, strength=strength, face_strength=face_strength, face_mask=fm)


def _compare_cfa(ours_path, ref_path):
    a = tifffile.imread(ours_path)
    b = tifffile.imread(ref_path)
    assert a.shape == b.shape, (a.shape, b.shape)
    diff = np.abs(a.astype(np.int32) - b.astype(np.int32))
    same = float(np.mean(diff == 0))
    return same, int(diff.max())


def _tags(path):
    with tifffile.TiffFile(path) as t:
        return {code: tag.value for code, tag in t.pages[0].tags.items()}


def _export(raw, gain, tmp_path, name):
    out = tmp_path / name
    t0 = time.perf_counter()
    res = ExporterImpl().export_dng(raw, gain, str(out))
    dt = time.perf_counter() - t0
    return out, res, dt


def test_8882_defaults_cfa_matches_v04(tmp_path):
    raw = _raw_path("_S5_8882.RW2")
    ref = _file("out/dng/_S5_8882_hybrid_v4.dng")
    before = _sha256(raw)
    out, res, dt = _export(raw, _gain_upright("_S5_8882"), tmp_path, "_S5_8882_hybrid_v4.dng")
    same, mx = _compare_cfa(out, ref)
    assert same >= 0.99999 and mx <= 1, (same, mx)
    assert res.rot90_k == 3 and res.extended_iso is False
    tags, rtags = _tags(out), _tags(ref)
    for code in (50717, 50714, 33422, 50719, 50720, 50728, 274, 271, 272):
        assert tags[code] == rtags[code] or np.array_equal(tags[code], rtags[code]), code
    assert 700 not in tags
    assert _sha256(raw) == before
    print(f"\n8882 defaults: export {dt:.2f}s, peak RSS {_peak_rss_mb():.0f} MB, bytes {res.bytes}, "
          f"changed {res.changed_fraction * 100:.2f}% , CFA same {same * 100:.5f}% max {mx}")


def test_8882_overall_0_6_face_0_8_cfa_matches_v04(tmp_path):
    raw = _raw_path("_S5_8882.RW2")
    ref = _file("out/dng/_S5_8882_hybrid_v4_a0.6_f0.8.dng")
    gain = _gain_upright("_S5_8882", strength=0.6, face_strength=0.8, face_png="v04/out/hybrid/_S5_8882_face_mask.png")
    out, res, _ = _export(raw, gain, tmp_path, "_S5_8882_hybrid_v4_a0.6_f0.8.dng")
    same, mx = _compare_cfa(out, ref)
    assert same >= 0.99999 and mx <= 1, (same, mx)


def test_8401_extended_iso_and_cfa_match_v04(tmp_path):
    raw = _raw_path("_S5_8401.RW2")
    ref = _file("out/dng/_S5_8401_hybrid_v4.dng")
    info = RawInspectorImpl().white_level_info(raw)
    assert info.extended_iso is True
    assert abs(info.baseline_exposure - (-0.9557)) <= 1e-4
    out, res, _ = _export(raw, _gain_upright("_S5_8401"), tmp_path, "_S5_8401_hybrid_v4.dng")
    tags = _tags(out)
    assert tags[50717] == 8447
    assert abs(res.baseline_exposure - (-0.9557)) <= 1e-4
    same, mx = _compare_cfa(out, ref)
    assert same >= 0.99999 and mx <= 1, (same, mx)
    assert res.rot90_k == 0


def test_gain_one_gives_raw_mosaic_unchanged(tmp_path):
    raw = _raw_path("_S5_8882.RW2")
    import rawpy
    with rawpy.imread(raw) as r:
        visible = r.raw_image_visible.copy()
    shape = (visible.shape[1], visible.shape[0])  # upright (H, W) for flip 5
    gain = np.ones(shape, np.float32)
    out, _, _ = _export(raw, gain, tmp_path, "unity.dng")
    assert np.array_equal(tifffile.imread(out), visible)
