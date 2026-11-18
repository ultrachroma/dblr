"""V0101B-W29 child-side face and bokeh work (S4/S5/S6). Models are injected, so tests need no weights.

Prep: `prep_faces` (multi-face stage, v1-identical on one detection) and `prep_bokeh`.
Jobs on the cached `misc.npy`: `run_faces_job` (re-detect, Keep or Replace) and `run_add_face_job` (click-to-add).
`ensure_bokeh` is the lazy helper for frames processed before bokeh existed.

Files are written through FileFrameStore (validated, `.part` then os.replace); `auto_mask.npy` the same way here.
Write order inside a job: crops, faces.json, auto_mask.npy last, all after the slow model work, so a cancel (process
kill) lands in the compute phase and leaves at most `.part` files, which the parent removes.
"""
from __future__ import annotations

import os
import re
from collections import namedtuple
from pathlib import Path

import cv2
import numpy as np

from app.contracts import conventions
from app.contracts.datatypes import FaceInfo
from app.wp_core import faces as FC
from app.wp_core.bokeh import bokeh_weight
from app.wp_frames.store import FileFrameStore, _real_subdir

_CROP_RE = re.compile(r"^face_\d+\.npy$")
Models = namedtuple("Models", "detector parser binary weight")

STATUS_OK, STATUS_NO_FACE, STATUS_MODELS_MISSING = FC.STATUS_OK, FC.STATUS_NO_FACE, FC.STATUS_MODELS_MISSING


class CacheMissing(Exception):
    """misc.npy (or another cached model output) is gone: the job cannot run. Error code 'cache_missing'."""


def _store():
    return FileFrameStore()


def _atomic_npy(path: Path, array: np.ndarray) -> None:
    part = Path(str(path) + conventions.PART_SUFFIX)
    try:
        with part.open("wb") as stream:
            np.save(stream, array, allow_pickle=False)
        os.replace(part, path)
    finally:
        part.unlink(missing_ok=True)


def to_local_params(params) -> FC.FaceDetectParams:
    """Contract FaceDetectParams (or None) -> the wp_core.faces dataclass (same fields), clamped."""
    if params is None:
        return FC.FaceDetectParams()
    return FC.FaceDetectParams(float(params.min_score), float(params.min_rel_size), int(params.max_faces)).clamped()


def bgr_from_misc(frame_dir) -> np.ndarray:
    """The detection image: misc.npy as 8-bit BGR, the same conversion the v1 face stage applies to the MISC output."""
    path = Path(frame_dir) / "misc.npy"
    if not path.is_file():
        raise CacheMissing("misc.npy is missing")
    try:
        mi = np.asarray(np.load(path, mmap_mode="r", allow_pickle=False)).astype(np.float32)
    except (OSError, ValueError, EOFError) as exc:
        raise CacheMissing(f"misc.npy is unreadable: {exc}") from exc
    return cv2.cvtColor((mi * 255 + .5).astype(np.uint8), cv2.COLOR_RGB2BGR)


def _recording(models: Models, errors: list) -> Models:
    """Wrap detector and parser so the first exception text survives compute_faces' catch-all (v1 logged it)."""
    def wrap(fn):
        def inner(*args):
            try:
                return fn(*args)
            except Exception as exc:  # noqa: BLE001 - re-raised after recording
                errors.append(f"{type(exc).__name__}: {exc}")
                raise
        return inner
    return Models(wrap(models.detector), wrap(models.parser), models.binary, models.weight)


def _info(index, face: dict, parsed: bool) -> FaceInfo:
    return FaceInfo(index=index, box=tuple(float(v) for v in face["box"]), score=float(face["score"]),
                    rel_size=float(face["rel_size"]), enabled=bool(face["enabled"]) and parsed, source=face["source"],
                    window=tuple(int(v) for v in face["window"]), parsed=parsed)


def _crop16(crop: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(crop, np.float32), 0.0, 1.0).astype(np.float16)


def write_faces(frame_dir, infos: list, crops: dict) -> None:
    """Crops first, then faces.json, then remove crops of faces that no longer exist. Unparsed faces have no crop."""
    store, root = _store(), Path(frame_dir)
    for index, crop in crops.items():
        store.save_face_crop(str(root), index, _crop16(crop))
    store.save_faces(str(root), infos)
    keep = {f"face_{i.index}.npy" for i in infos if i.parsed}
    faces_dir = _real_subdir(root, conventions.FACES_DIR)  # V0101B-W29-V: never follow a faces/ link out of the frame folder
    for path in faces_dir.iterdir() if faces_dir is not None else []:
        if _CROP_RE.match(path.name) and path.name not in keep and not path.is_symlink() and path.is_file():
            path.unlink(missing_ok=True)


def union_enabled(frame_dir, shape, infos: list) -> np.ndarray:
    """auto_mask = pixel-max union of the enabled faces' stored crops (float32, v1 file format)."""
    store, items = _store(), []
    for info in infos:
        if info.enabled and info.parsed:
            crop = store.load_face_crop(str(frame_dir), info.index)
            if crop is not None:
                items.append((tuple(info.window), np.asarray(crop, np.float32)))
    return FC.union_max(shape, items)


def save_auto_mask(frame_dir, mask: np.ndarray) -> None:
    _atomic_npy(Path(frame_dir) / "auto_mask.npy", np.asarray(mask, np.float32))


def prep_faces(bgr: np.ndarray, models: Models, frame_dir, params=None, detect_thresh: float = FC.DETECT_THRESH) -> dict:
    """Prep face stage. Returns dict(status, mask float32 (H, W) = v1 mask when one face, faces, error).
    Writes crops and faces.json (not auto_mask.npy: the caller writes it with the v1 code path). No sidecars when the
    models failed (status models_missing, zero mask)."""
    errors: list = []
    r = FC.compute_faces(bgr, *_recording(models, errors), to_local_params(params), detect_thresh)
    r["error"] = errors[0] if errors else None
    if r["status"] == STATUS_MODELS_MISSING:
        return r
    infos, crops = [], {}
    for i, (face, crop) in enumerate(zip(r["faces"], r["crops"])):
        parsed = bool(np.any(crop > 0))
        infos.append(_info(i, face, parsed))
        if parsed:
            crops[i] = crop
    r["infos"] = infos
    write_faces(frame_dir, infos, crops)
    return r


def prep_bokeh(frame_dir, view) -> bool:
    """bokeh.npy from the encoded view. Never raises into processing: a failure just leaves the lazy path to retry."""
    try:
        _store().save_bokeh(str(frame_dir), bokeh_weight(np.asarray(view, np.float32)))
        return True
    except Exception:  # noqa: BLE001
        return False


def ensure_bokeh(frame_dir) -> bool:
    """Old-frame helper: create bokeh.npy from view.npy if absent or invalid. True if it computed, False if it was a no-op."""
    store, root = _store(), Path(frame_dir)
    if store.load_bokeh(str(root)) is not None:
        return False
    view = root / "view.npy"
    if not view.is_file():
        raise CacheMissing("view.npy is missing")
    store.save_bokeh(str(root), bokeh_weight(np.asarray(np.load(view, mmap_mode="r", allow_pickle=False), np.float32)))
    return True


def _noop(*args, **kwargs):
    return None


def run_faces_job(frame_dir, params, replace: bool, models: Models, emit=_noop) -> dict:
    """Job FACES on the cached misc.npy. Replace: new faces.json/crops and auto_mask.npy. Keep: existing faces and their
    enabled flags stay, only faces away from them are added; auto_mask.npy becomes the union of all enabled faces.
    Returns the done payload. Raises CacheMissing, or RuntimeError('Face models unavailable: ...')."""
    store = _store()
    emit("progress", "face_mask", 0.0, "Detecting faces")
    bgr = bgr_from_misc(frame_dir)
    p = to_local_params(params)
    existing = (store.load_faces(str(frame_dir)) or []) if not replace else []
    errors: list = []
    m = _recording(models, errors)
    try:
        if not existing:
            r = FC.compute_faces(bgr, *m, p)
            if r["status"] == STATUS_MODELS_MISSING:
                raise RuntimeError("Face models unavailable: " + (errors[0] if errors else "unknown"))
            infos, crops = [], {}
            for i, (face, crop) in enumerate(zip(r["faces"], r["crops"])):
                parsed = bool(np.any(crop > 0))
                infos.append(_info(i, face, parsed))
                if parsed:
                    crops[i] = crop
            status = r["status"]
        else:
            infos, crops, status = _keep_new(bgr, m, p, existing, emit)
    except RuntimeError:
        raise
    emit("progress", "face_mask", 0.9, "Saving faces")
    write_faces(frame_dir, infos, crops)
    save_auto_mask(frame_dir, union_enabled(frame_dir, bgr.shape[:2], infos))
    emit("progress", "face_mask", 1.0, "Finished faces")
    return {"faces": len(infos), "face_mask_status": status}


def _keep_new(bgr, models: Models, p, existing: list, emit):
    cands = FC.select_faces(FC.detect_candidates(bgr, models.detector), p)
    largest = max([c.area for c in cands] + [FC._area(f.box) for f in existing])
    fresh = [c for c in cands
             if not any(FC._inside(c.centre(), f.box) or FC._inside(((f.box[0] + f.box[2]) / 2, (f.box[1] + f.box[3]) / 2), c.box)
                        for f in existing)]
    infos, crops = list(existing), {}
    index = max(f.index for f in existing) + 1
    for n, c in enumerate(fresh):
        emit("progress", "face_mask", (n + 1) / (len(fresh) + 1), f"Parsing face {n + 1}")
        window, wm = FC.extra_mask(bgr, c.box, models.parser, models.weight)
        rel = c.area / largest if largest > 0 else 1.0
        face = dict(box=[round(v) for v in c.box], score=round(c.score, 4), rel_size=round(rel, 4),
                    enabled=rel >= p.min_rel_size, source="auto", window=list(window))
        parsed = bool(np.any(wm > 0))
        infos.append(_info(index, face, parsed))
        if parsed:
            crops[index] = wm
        index += 1
    return infos, crops, STATUS_OK


def run_add_face_job(frame_dir, x: float, y: float, models: Models, emit=_noop) -> dict:
    """Job ADD_FACE at (x, y) upright image pixels: window centred on the click, centre-component rule."""
    store = _store()
    emit("progress", "face_mask", 0.0, "Adding face")
    bgr = bgr_from_misc(frame_dir)
    existing = store.load_faces(str(frame_dir)) or []
    errors: list = []
    try:
        r = FC.add_click_face(bgr, float(x), float(y), _recording(models, errors).parser, models.weight)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError("Face models unavailable: " + (errors[0] if errors else str(exc))) from exc
    emit("progress", "face_mask", 0.8, "Saving face")
    face, crop = r["face"], r["crop"]
    largest = max([FC._area(f.box) for f in existing] + [FC._area(face["box"])])
    face["rel_size"] = round(FC._area(face["box"]) / largest, 4)
    parsed = bool(np.any(crop > 0))
    index = max([f.index for f in existing], default=-1) + 1
    infos = existing + [_info(index, face, parsed)]
    write_faces(frame_dir, infos, {index: crop} if parsed else {})
    save_auto_mask(frame_dir, union_enabled(frame_dir, bgr.shape[:2], infos))
    emit("progress", "face_mask", 1.0, "Finished face")
    return {"faces": len(infos), "face_mask_status": STATUS_OK, "added_index": index, "parsed": parsed}
