"""WP-02 opt-in realdata test (acceptance 6): _S5_8882 memmap, 1024 x 1024 inset at defaults.
Run only with:  -m realdata. Read-only inputs from app/fixtures/real_fixtures_manifest.json. Skips on any missing or size-mismatched file.
Run alone in its own process: peak working set is process-lifetime, so RSS growth is only clean in isolation."""
import ctypes
import json
import os
import statistics
import time
from ctypes import wintypes

import cv2
import numpy as np
import pytest

from app.contracts.datatypes import FrameArrays
from app.contracts.params import GainParams, Rect
from app.tests.wp_region.oracle_gain import OracleGain
from app.wp_region import Renderer

pytestmark = pytest.mark.realdata

MANIFEST = os.path.join(os.path.dirname(__file__), "..", "..", "fixtures", "real_fixtures_manifest.json")
PARAMS = GainParams()


class _PMC(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]


def _mem():
    k32 = ctypes.WinDLL("kernel32")
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    psapi = ctypes.WinDLL("psapi")
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PMC), wintypes.DWORD]
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
    pmc = _PMC()
    pmc.cb = ctypes.sizeof(_PMC)
    ok = psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
    assert ok, "GetProcessMemoryInfo failed"
    return pmc.WorkingSetSize, pmc.PeakWorkingSetSize


def _resolve():
    with open(MANIFEST, encoding="utf-8") as f:
        man = json.load(f)
    files = man["frames"]["_S5_8882"]["files"]
    want = {"view": "_S5_8882_view.npy", "keep": "_S5_8882_keep.npy", "mlwnet": "mlwnet\\_S5_8882.npy",
            "misc": "miscfilter_RealBlur_J_win1280\\_S5_8882.npy", "mask": "_S5_8882_face_mask.png"}
    out = {}
    for key, suffix in want.items():
        match = [x for x in files if x["path"].endswith(suffix)]
        if not match:
            pytest.skip(f"manifest has no entry for {key}")
        e = match[0]
        if not os.path.exists(e["path"]):
            pytest.skip(f"missing file: {e['path']}")
        if os.path.getsize(e["path"]) != e["bytes"]:
            pytest.skip(f"size differs from manifest: {e['path']}")
        out[key] = e["path"]
    return out


def test_realdata_s5_8882_inset_timing_and_memory():
    p = _resolve()
    view = np.load(p["view"], mmap_mode="r")
    frame = FrameArrays(view=view, mlwnet=np.load(p["mlwnet"], mmap_mode="r"),
                        misc=np.load(p["misc"], mmap_mode="r"), keep=np.load(p["keep"], mmap_mode="r"),
                        auto_mask=None, decode_info={})
    m = cv2.imread(p["mask"], cv2.IMREAD_GRAYSCALE)
    if m is None:
        pytest.skip("face mask PNG unreadable")
    mask = (m.astype(np.float32) / 255.0)
    H, W = view.shape[:2]
    assert mask.shape == (H, W)

    r = Renderer(OracleGain())
    rect = Rect((W - 1024) // 2, (H - 1024) // 2, 1024, 1024)  # centred inset (defaults)

    ws_before, _ = _mem()
    times = []
    for _ in range(10):
        res = r.render_region(frame, mask, PARAMS, rect)
        times.append(res.seconds)
    _, peak_after = _mem()
    print(f"\nrender_region 1024x1024 times_s={['%.3f' % t for t in times]} median_s={statistics.median(times):.3f}")
    print(f"peak working set growth MB={(peak_after - ws_before) / 2**20:.1f}")
    assert res.gain.shape == (1024, 1024)

    t0 = time.perf_counter()
    full_res = r.render_full(frame, mask, PARAMS)
    full_s = time.perf_counter() - t0
    _, peak_full = _mem()
    print(f"render_full wall_s={full_s:.2f} peak working set MB={peak_full / 2**20:.1f}")

    y0, x0 = rect.y, rect.x
    err = float(np.max(np.abs(res.gain - full_res.gain[y0:y0 + 1024, x0:x0 + 1024])))
    print(f"region vs render_full max abs G diff={err:.2e}")
    assert err <= 1e-4
