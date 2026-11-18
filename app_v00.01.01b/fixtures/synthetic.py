"""Deterministic synthetic test data (planner-owned, read-only). Generated at test time into pytest tmp dirs;
nothing binary is committed (*.npy / *.png are git-ignored). numpy + json only; no cv2, no GPU.

Use:
    from app.fixtures import synthetic as S
    fa = S.frame_arrays(h=600, w=400, seed=1)                 # portrait FrameArrays-like dict
    d  = S.write_frame_folder(tmp_path, "_SYN_0001", fa, state="complete")
    d  = S.write_frame_folder(tmp_path, "_SYN_0002", fa, state="crashed_midwrite")
"""
import hashlib
import json
import os

import numpy as np

from app.contracts import CONTRACT_VERSION

SCHEMA_VERSION = 1


def _rng(seed):
    return np.random.default_rng(seed)


def view(h=600, w=400, seed=0):
    """Encoded-sRGB-like float32 (h, w, 3): smooth gradients + texture + a clipped highlight block + a deep shadow block."""
    r = _rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    base = 0.15 + 0.6 * (xx / max(w - 1, 1))[..., None] * np.array([1.0, 0.9, 0.8], np.float32)
    tex = 0.05 * np.sin(xx / 3.0)[..., None] * np.cos(yy / 5.0)[..., None]
    v = base + tex + 0.01 * r.standard_normal((h, w, 3)).astype(np.float32)
    v[: h // 8, : w // 8] = 0.995            # highlight region (exercises highlight fade)
    v[-h // 8:, -w // 8:] = 0.01             # shadow region (exercises shadow fade)
    return np.clip(v, 0, 1).astype(np.float32)


def model_out(v, seed=1, gain=1.15):
    """Fake 'deblurred' output: local contrast boost of v, clipped 0..1, float32."""
    r = _rng(seed)
    k = np.ones((5, 5), np.float32) / 25
    pad = np.pad(v, ((2, 2), (2, 2), (0, 0)), mode="reflect")
    blur = sum(pad[i:i + v.shape[0], j:j + v.shape[1]] * k[i, j] for i in range(5) for j in range(5))
    out = blur + gain * (v - blur) + 0.002 * r.standard_normal(v.shape).astype(np.float32)
    return np.clip(out, 0, 1).astype(np.float32)


def face_mask(h, w, cx=None, cy=None, r=None, feather=12.0):
    """Soft disc mask float32 0..1 (a stand-in for the auto face mask)."""
    cx = w / 2 if cx is None else cx; cy = h / 3 if cy is None else cy; r = min(h, w) / 6 if r is None else r
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d = np.sqrt((xx + 0.5 - cx) ** 2 + (yy + 0.5 - cy) ** 2)
    return np.clip((r - d) / max(feather, 1e-6) + 0.5, 0, 1).astype(np.float32)


def keep_mask(h, w):
    """Keep mask with a zero patch (out-of-gamut stand-in) in the left middle."""
    k = np.ones((h, w), np.float32); k[h // 2 - 20:h // 2 + 20, 5:45] = 0.0
    return k


def frame_arrays(h=600, w=400, seed=0):
    """Dict with keys view, mlwnet, misc (float16), keep (float16), auto_mask (float32), decode_info.
    h > w gives a portrait frame, w > h landscape."""
    v = view(h, w, seed)
    return dict(view=v.astype(np.float16), mlwnet=model_out(v, seed + 1, 1.25).astype(np.float16),
                misc=model_out(v, seed + 2, 1.10).astype(np.float16), keep=keep_mask(h, w).astype(np.float16),
                auto_mask=face_mask(h, w), decode_info=decode_info(h, w))


def decode_info(h, w, raw_path="C:/synthetic/_SYN.RW2", make="Panasonic", model="DC-S5"):
    return {"schema": "deblur.decode_info", "schema_version": SCHEMA_VERSION, "raw_path": raw_path, "shape": [h, w],
            "libraw": "synthetic", "demosaic": "DHT", "highlight": "Clip", "user_sat": 16319.0, "sat_rule": "white_level",
            "white": 16319.0, "raw_max": 16338.0, "flip": 5 if h > w else 0, "ex": 0.83, "neg_frac": 0.0, "keep_mean": 1.0,
            "make": make, "model": model, "face_mask_status": "ok", "stage_seconds": {}, "peak_vram_bytes": None}


def stroke_points(n=20, x0=50.0, y0=50.0, dx=10.0, dy=5.0):
    """Polyline for brush tests."""
    return tuple((x0 + i * dx, y0 + i * dy) for i in range(n))


def fake_weight_file(path, nbytes=4096, seed=0):
    """Write a deterministic binary file; return (bytes, sha256). For dependency tests (never real weights)."""
    data = _rng(seed).integers(0, 256, nbytes, dtype=np.uint8).tobytes()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    open(path, "wb").write(data)
    return len(data), hashlib.sha256(data).hexdigest()


STATES = ("complete", "crashed_midwrite", "no_manifest", "truncated_array", "stale_schema", "corrupt_mask", "corrupt_settings", "cache_cleared")


def write_frame_folder(root, stem, fa, state="complete"):
    """Write a frame folder <root>/<stem>_deblur in one of STATES, following the contracts layout.
    Independent of WP-05's implementation: it encodes the contract, so WP-05 tests can probe it."""
    d = os.path.join(str(root), stem + "_deblur"); os.makedirs(d, exist_ok=True)
    files = {"view.npy": fa["view"], "mlwnet.npy": fa["mlwnet"], "misc.npy": fa["misc"], "keep.npy": fa["keep"],
             "auto_mask.npy": fa["auto_mask"], "mask.npy": fa["auto_mask"].copy()}
    if state == "cache_cleared":
        for k in ("view.npy", "mlwnet.npy", "misc.npy", "keep.npy"):
            files.pop(k)
    for name, arr in files.items():
        np.save(os.path.join(d, name), arr)
    json.dump(fa["decode_info"], open(os.path.join(d, "decode_info.json"), "w"))
    settings = {"schema": "deblur.settings", "schema_version": SCHEMA_VERSION, "app_version": "synthetic", "contract_version": CONTRACT_VERSION,
                "updated_utc": "2026-11-11T00:00:00Z",
                "params": {"overall_amount": 1.0, "face_amount": 1.0, "detail_sigma_px": 48.0, "gain_cap": 3.5, "highlight_fade_start": 0.93,
                           "highlight_fade_end": 0.985, "shadow_fade_start": 0.03, "shadow_fade_end": 0.10},
                "viewports": {}, "brush": {"size_px": 100.0, "feather_px": 48.0, "opacity": 1.0, "gray_value": 0.5}, "brush_mode": "restore"}
    json.dump(settings, open(os.path.join(d, "settings.json"), "w"))
    manifest = {"schema": "deblur.frame", "schema_version": SCHEMA_VERSION, "app_version": "synthetic", "contract_version": CONTRACT_VERSION,
                "raw_path": fa["decode_info"]["raw_path"], "raw_bytes": 0, "raw_mtime_utc": "2026-11-11T00:00:00Z",
                "created_utc": "2026-11-11T00:00:00Z", "cleared_utc": "2026-11-11T00:00:00Z" if state == "cache_cleared" else None,
                "state": "cache_cleared" if state == "cache_cleared" else "complete",
                "files": {n: {"bytes": os.path.getsize(os.path.join(d, n))} for n in sorted(os.listdir(d))}}
    if state == "stale_schema":
        manifest["schema_version"] = SCHEMA_VERSION - 1 if SCHEMA_VERSION > 0 else 99
    if state not in ("crashed_midwrite", "no_manifest"):
        json.dump(manifest, open(os.path.join(d, "frame_manifest.json"), "w"))
    if state == "crashed_midwrite":
        open(os.path.join(d, ".writing"), "w").close()
        os.replace(os.path.join(d, "misc.npy"), os.path.join(d, "misc.npy.part"))
    if state == "truncated_array":
        p = os.path.join(d, "mlwnet.npy"); sz = os.path.getsize(p)
        with open(p, "r+b") as f:
            f.truncate(sz // 2)
    if state == "corrupt_mask":
        open(os.path.join(d, "mask.npy"), "wb").write(b"not an npy file")
    if state == "corrupt_settings":
        open(os.path.join(d, "settings.json"), "w").write("{ broken json")
    return d
