"""Crash-safe on-disk implementation of the frozen FrameStore contract."""

from __future__ import annotations

import json
import logging
import math
import os
import re
import stat
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from app.contracts import CONTRACT_VERSION, conventions
from app.contracts.datatypes import FaceInfo, FrameArrays
from app.contracts.errors import ContractViolation, FrameCorruptError, FrameFolderError
from app.contracts.frames import FrameProbe, FrameStatus
from app.contracts.params import (
    BrushMode,
    BrushSettings,
    ExtParams,
    FaceDetectParams,
    FrameSettings,
    GainParams,
    V1_EXT_PARAMS,
    ViewportState,
)


_log = logging.getLogger(__name__)


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _atomic_bytes(path: Path, data: bytes) -> None:
    part = Path(str(path) + conventions.PART_SUFFIX)
    try:
        with part.open("wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(part, path)
    finally:
        try:
            part.unlink()
        except FileNotFoundError:
            pass


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    _atomic_bytes(path, (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8"))


def _mtime_utc(st: os.stat_result) -> str:
    return datetime.fromtimestamp(st.st_mtime, timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _canon(path: str) -> str:
    return os.path.normcase(os.path.realpath(path))


def _recorded_raw_path(root: Path) -> str | None:
    """Provenance: manifest raw_path, else decode_info raw_path, else the processing marker's raw_path."""
    for name in ("frame_manifest.json", "decode_info.json", conventions.WRITING_MARKER):
        try:
            value = _read_json(root / name).get("raw_path")
        except (OSError, ValueError):
            continue
        if isinstance(value, str) and value.strip():
            return value
    return None


_RETRY_STEP_S = 0.05


def _unlink_bounded(path: Path, budget_s: float = 1.0) -> bool:
    """Unlink with missing_ok and a short bounded retry on PermissionError. True when the file is gone."""
    deadline = time.monotonic() + budget_s
    while True:
        try:
            path.unlink(missing_ok=True)
            return True
        except PermissionError:
            if time.monotonic() >= deadline:
                _log.warning("could not remove %s (in use)", path.name)
                return False
            time.sleep(_RETRY_STEP_S)


def _write_check(target: Path) -> None:
    """Prove the folder is writable: bounded O_EXCL create (no mkstemp), fail fast on denial."""
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_NOINHERIT", 0) | getattr(os, "O_BINARY", 0)
    for _ in range(100):
        sentinel = target / (".deblur-write-check-" + os.urandom(8).hex())
        try:
            fd = os.open(str(sentinel), flags, 0o600)
        except FileExistsError:
            continue
        os.close(fd)
        try:
            os.unlink(sentinel)
        except FileNotFoundError:
            pass
        return
    raise OSError("could not create a unique write-check file")


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError("expected a JSON object")
    return value


def _validate_settings_json(value: Any) -> None:
    """Small schema checker for settings.schema.json; deliberately needs no jsonschema package."""
    def require_object(obj: Any, required: set[str], allowed: set[str], label: str) -> None:
        if not isinstance(obj, dict) or not required <= obj.keys() or not obj.keys() <= allowed:
            raise ValueError(f"{label} has missing or unexpected fields")

    def number(obj: dict, key: str, minimum=None, maximum=None, exclusive_minimum=None) -> None:
        n = obj.get(key)
        if isinstance(n, bool) or not isinstance(n, (int, float)):
            raise ValueError(f"{key} must be a number")
        try:
            finite = math.isfinite(float(n))
        except OverflowError:
            finite = False
        if not finite:
            raise ValueError(f"{key} must be finite")
        if minimum is not None and n < minimum or maximum is not None and n > maximum:
            raise ValueError(f"{key} is outside its allowed range")
        if exclusive_minimum is not None and n <= exclusive_minimum:
            raise ValueError(f"{key} must be greater than {exclusive_minimum}")

    top = {"schema", "schema_version", "app_version", "contract_version", "updated_utc", "params", "viewports", "brush", "brush_mode"}
    require_object(value, top, top, "settings")
    if value["schema"] != "deblur.settings" or type(value["schema_version"]) is not int or value["schema_version"] != 1:
        raise ValueError("settings schema version is unsupported")
    for key in ("app_version", "contract_version", "updated_utc"):
        if not isinstance(value[key], str):
            raise ValueError(f"{key} must be a string")
    if datetime.fromisoformat(value["updated_utc"].replace("Z", "+00:00")).tzinfo is None:
        raise ValueError("updated_utc must include a timezone")

    params_fields = {"overall_amount", "face_amount", "detail_sigma_px", "gain_cap", "highlight_fade_start", "highlight_fade_end", "shadow_fade_start", "shadow_fade_end"}
    require_object(value["params"], params_fields, params_fields, "params")
    p = value["params"]
    for key in ("overall_amount", "face_amount", "detail_sigma_px"):
        number(p, key, minimum=0)
    number(p, "gain_cap", exclusive_minimum=1)
    for key in ("highlight_fade_start", "highlight_fade_end", "shadow_fade_start", "shadow_fade_end"):
        number(p, key, minimum=0, maximum=1)
    if p["highlight_fade_start"] >= p["highlight_fade_end"] or p["shadow_fade_start"] >= p["shadow_fade_end"]:
        raise ValueError("fade start must be less than fade end")

    viewport_fields = {"show_navigator", "show_inset", "show_full", "link_pan_zoom", "navigator_size_px", "inset_center", "full_zoom", "full_center", "before_after_inset", "before_after_full"}
    v = value["viewports"]
    if not isinstance(v, dict) or not v.keys() <= viewport_fields:
        raise ValueError("viewports has unexpected fields")
    for key in ("show_navigator", "show_inset", "show_full", "link_pan_zoom"):
        if key in v and not isinstance(v[key], bool):
            raise ValueError(f"{key} must be boolean")
    if "navigator_size_px" in v:
        n = v["navigator_size_px"]
        if isinstance(n, bool) or not isinstance(n, int) or not 64 <= n <= 1024:
            raise ValueError("navigator_size_px must be an integer from 64 to 1024")
    for key in ("inset_center", "full_center"):
        if key in v and v[key] is not None and (not isinstance(v[key], list) or len(v[key]) != 2 or any(isinstance(x, bool) or not isinstance(x, (int, float)) for x in v[key])):
            raise ValueError(f"{key} must be null or a pair of numbers")
    if "full_zoom" in v and v["full_zoom"] is not None:
        number(v, "full_zoom", exclusive_minimum=0)
    for key in ("before_after_inset", "before_after_full"):
        if key in v:
            number(v, key, minimum=0, maximum=1)

    brush_fields = {"size_px", "feather_px", "opacity", "gray_value"}
    require_object(value["brush"], brush_fields, brush_fields, "brush")
    number(value["brush"], "size_px", exclusive_minimum=0)
    number(value["brush"], "feather_px", minimum=0)
    number(value["brush"], "opacity", minimum=0, maximum=1)
    number(value["brush"], "gray_value", minimum=0, maximum=1)
    if value["brush_mode"] not in {"white", "black", "gray", "restore"}:
        raise ValueError("brush_mode is invalid")


def _settings_to_json(settings: FrameSettings) -> dict[str, Any]:
    p = settings.params
    v = settings.viewports
    b = settings.brush
    value = {
        "schema": "deblur.settings",
        "schema_version": 1,
        "app_version": conventions.APP_VERSION,
        "contract_version": CONTRACT_VERSION,
        "updated_utc": _utc_now(),
        "params": {k: getattr(p, k) for k in GainParams.__dataclass_fields__},
        "viewports": {
            "show_navigator": v.show_navigator,
            "show_inset": v.show_inset,
            "show_full": v.show_full,
            "link_pan_zoom": v.link_pan_zoom,
            "navigator_size_px": v.navigator_size_px,
            "inset_center": list(v.inset_center) if v.inset_center is not None else None,
            "full_zoom": v.full_zoom,
            "full_center": list(v.full_center) if v.full_center is not None else None,
            "before_after_inset": v.before_after_inset,
            "before_after_full": v.before_after_full,
        },
        "brush": {k: getattr(b, k) for k in BrushSettings.__dataclass_fields__},
        "brush_mode": settings.brush_mode.value,
    }
    _validate_settings_json(value)
    return value


def _settings_from_json(value: dict[str, Any]) -> FrameSettings:
    _validate_settings_json(value)
    v = value["viewports"]
    return FrameSettings(
        params=GainParams(**value["params"]),
        viewports=ViewportState(**{**v,
            "inset_center": tuple(v["inset_center"]) if v.get("inset_center") is not None else None,
            "full_center": tuple(v["full_center"]) if v.get("full_center") is not None else None,
        }),
        brush=BrushSettings(**value["brush"]),
        brush_mode=BrushMode(value["brush_mode"]),
    )


def _array_header(path: Path) -> tuple[tuple[int, ...], np.dtype]:
    arr = np.load(path, mmap_mode="r", allow_pickle=False)
    try:
        if not isinstance(arr, np.ndarray):
            raise ValueError("expected a single NPY array")
        return tuple(arr.shape), np.dtype(arr.dtype)
    finally:
        if isinstance(arr, np.lib.npyio.NpzFile):
            arr.close()


def _valid_mask(path: Path, shape: tuple[int, int] | None = None, scan_values: bool = False) -> bool:
    try:
        arr = np.load(path, mmap_mode="r", allow_pickle=False)
        if not isinstance(arr, np.ndarray):
            if isinstance(arr, np.lib.npyio.NpzFile):
                arr.close()
            return False
        valid = arr.dtype == np.dtype("float32") and arr.ndim == 2
        if shape is not None:
            valid = valid and arr.shape == shape
        if scan_values and valid and arr.size:
            # Chunked scan avoids allocating a second full-size frame.
            flat = arr.reshape(-1)
            step = max(1, 1_000_000)
            for start in range(0, flat.size, step):
                part = flat[start:start + step]
                if not np.isfinite(part).all() or np.any(part < 0) or np.any(part > 1):
                    valid = False
                    break
        del arr
        return bool(valid)
    except (OSError, ValueError, EOFError, zipfile.BadZipFile):
        return False


# --- v00.01.01b sidecars (W25) ----------------------------------------------------------------------
_SIDECAR_SCHEMAS = {
    conventions.SETTINGS_EXT_FILE: "deblur.settings_ext",
    conventions.FACES_FILE: "deblur.faces",
    conventions.PARAM_HISTORY_FILE: "deblur.param_history",
}


def _is_num(x: Any) -> bool:
    return not isinstance(x, bool) and isinstance(x, (int, float)) and math.isfinite(float(x))


def _ext_fields(ext: ExtParams) -> dict[str, Any]:
    f = ext.face_detect
    return {"bokeh_protect": ext.bokeh_protect, "show_bokeh": ext.show_bokeh,
            "face_detect": {"min_score": f.min_score, "min_rel_size": f.min_rel_size, "max_faces": f.max_faces},
            "inset_side_px": ext.inset_side_px}


def _validate_ext_fields(v: Any) -> ExtParams:
    """Strict check of the ExtParams fields (shared by settings_ext.json); returns the dataclass."""
    if not isinstance(v, dict):
        raise ValueError("expected an object")
    if not _is_num(v.get("bokeh_protect")) or not 0 <= v["bokeh_protect"] <= 1:
        raise ValueError("bokeh_protect must be a number from 0 to 1")
    if not isinstance(v.get("show_bokeh"), bool):
        raise ValueError("show_bokeh must be boolean")
    fd = v.get("face_detect")
    if not isinstance(fd, dict) or set(fd) != {"min_score", "min_rel_size", "max_faces"}:
        raise ValueError("face_detect has missing or unexpected fields")
    for key in ("min_score", "min_rel_size"):
        if not _is_num(fd[key]) or not 0 <= fd[key] <= 1:
            raise ValueError(f"{key} must be a number from 0 to 1")
    if isinstance(fd["max_faces"], bool) or not isinstance(fd["max_faces"], int) or not 1 <= fd["max_faces"] <= conventions.MAX_FACES_CAP:
        raise ValueError("max_faces must be an integer from 1 to 8")
    side = v.get("inset_side_px", 1024)  # W21: optional; absent (older ext files) -> 1024
    if isinstance(side, bool) or not isinstance(side, int) or not 256 <= side <= 2048:
        raise ValueError("inset_side_px must be an integer from 256 to 2048")
    return ExtParams(float(v["bokeh_protect"]), v["show_bokeh"],
                     FaceDetectParams(float(fd["min_score"]), float(fd["min_rel_size"]), fd["max_faces"]), side)


def _quad(v: Any, label: str) -> tuple:
    if not isinstance(v, (list, tuple)) or len(v) != 4 or not all(_is_num(x) for x in v):
        raise ValueError(f"{label} must be four numbers")
    return tuple(v)


def _face_to_json(f: FaceInfo) -> dict[str, Any]:
    if not isinstance(f, FaceInfo):
        raise ValueError("faces must be FaceInfo instances")
    if isinstance(f.index, bool) or not isinstance(f.index, int) or f.index < 0:
        raise ValueError("face index must be a non-negative integer")
    if f.source not in ("auto", "click"):
        raise ValueError("face source must be 'auto' or 'click'")
    if not _is_num(f.score) or not 0 <= f.score <= 1 or not _is_num(f.rel_size) or f.rel_size < 0:
        raise ValueError("face score / rel_size out of range")
    if not isinstance(f.enabled, bool) or not isinstance(f.parsed, bool):
        raise ValueError("face enabled / parsed must be boolean")
    return {"index": f.index, "box": [float(x) for x in _quad(f.box, "box")], "score": float(f.score),
            "rel_size": float(f.rel_size), "enabled": f.enabled, "source": f.source,
            "window": [int(x) for x in _quad(f.window, "window")], "parsed": f.parsed}


def _face_from_json(d: Any) -> FaceInfo:
    if not isinstance(d, dict) or set(d) != {"index", "box", "score", "rel_size", "enabled", "source", "window", "parsed"}:
        raise ValueError("face has missing or unexpected fields")
    f = FaceInfo(index=d["index"], box=tuple(float(x) for x in _quad(d["box"], "box")), score=d["score"],
                 rel_size=d["rel_size"], enabled=d["enabled"], source=d["source"],
                 window=tuple(int(x) for x in _quad(d["window"], "window")), parsed=d["parsed"])
    _face_to_json(f)  # same validation as the write path
    return f


_CROP_NAME = re.compile(r"^face_\d+\.npy$")


def _real_subdir(root: Path, name: str) -> Path | None:
    """root/name when it is a plain directory inside root (no symlink / junction / reparse point), else None."""
    path = root / name
    try:
        st = os.lstat(path)
    except OSError:
        return None
    if not stat.S_ISDIR(st.st_mode) or path.is_symlink() or getattr(st, "st_file_attributes", 0) & 0x400:
        return None
    try:
        if os.path.commonpath([os.path.normcase(os.path.realpath(path)), os.path.normcase(os.path.realpath(root))]) != os.path.normcase(os.path.realpath(root)):
            return None
    except ValueError:
        return None
    return path


def _remove_face_crops(root: Path) -> None:
    """Delete faces/face_<int>.npy only (never follows a link; other names are left alone), then rmdir if empty."""
    faces_dir = _real_subdir(root, conventions.FACES_DIR)
    if faces_dir is None:
        return
    for crop in faces_dir.iterdir():
        if _CROP_NAME.match(crop.name) and not crop.is_symlink() and crop.is_file() and not _unlink_bounded(crop):
            raise FrameFolderError("files are in use; close the frame and retry", str(root))
    _rmdir_quiet(faces_dir)


def _rmdir_quiet(path: Path) -> None:
    try:
        path.rmdir()
    except OSError:
        pass


class FileFrameStore:
    """Filesystem FrameStore. Probe reads headers and metadata, never array payloads."""

    def frame_dir_for(self, raw_path: str) -> str:
        raw = Path(raw_path).expanduser()
        root = os.environ.get(conventions.FRAME_ROOT_ENV)
        parent = Path(root).expanduser() if root else raw.parent
        return str((parent / (raw.stem + conventions.FRAME_DIR_SUFFIX)).absolute())

    def __init__(self) -> None:
        # frame dir -> the RAW the caller last probed/began for it (the folder name is stem-only).
        self._raw_by_dir: dict[str, str] = {}

    def _remember(self, frame_dir: str, raw_path: str) -> None:
        self._raw_by_dir[os.path.normcase(os.path.abspath(frame_dir))] = raw_path

    def _expected_raw(self, root: Path) -> str | None:
        return self._raw_by_dir.get(os.path.normcase(os.path.abspath(str(root))))

    def _ownership(self, root: Path, expected_raw: str | None) -> tuple[str, str]:
        """('owned'|'foreign'|'unverifiable', recorded file name). Without a known expected RAW,
        any recorded provenance counts as owned (the UI always probes before acting)."""
        recorded = _recorded_raw_path(root)
        if recorded is None:
            return "unverifiable", ""
        name = Path(recorded.replace("\\", "/")).name
        if expected_raw is not None and _canon(recorded) != _canon(expected_raw):
            # The frame may have been moved/copied together with its RAW: the stored absolute path is
            # stale. Compare identity against the RAW beside the frame (name + recorded size).
            if not self._same_raw_identity(root, recorded, expected_raw):
                return "foreign", name
        return "owned", name

    @staticmethod
    def _same_raw_identity(root: Path, recorded: str, expected_raw: str) -> bool:
        """True when expected_raw is the RAW this frame folder was made from, ignoring its location.
        Requires the same file name (case-insensitive) and the manifest's recorded byte size; a different
        file with the same name has a different size, or fails the manifest's mtime check in probe()."""
        if Path(recorded.replace("\\", "/")).name.casefold() != Path(expected_raw.replace("\\", "/")).name.casefold():
            return False
        try:
            recorded_bytes = _read_json(root / "frame_manifest.json").get("raw_bytes")
        except (OSError, ValueError):
            return False
        if type(recorded_bytes) is not int or recorded_bytes <= 0:
            return False
        try:
            return Path(expected_raw).stat().st_size == recorded_bytes
        except OSError:
            return False

    def _guard(self, root: Path, expected_raw: str | None, adopt_trivial: bool) -> None:
        """Refuse (FrameFolderError, nothing deleted) unless the folder is positively this RAW's."""
        state, name = self._ownership(root, expected_raw)
        if state == "owned":
            return
        if state == "foreign":
            raise FrameFolderError(f"Frame folder belongs to {name}", str(root))
        if adopt_trivial:
            try:
                trivial = all(p.name == conventions.WRITING_MARKER or p.name.endswith(conventions.PART_SUFFIX)
                              for p in root.iterdir() if p.is_file())
            except OSError:
                trivial = False
            if trivial:
                return
        label = Path(expected_raw.replace("\\", "/")).name if expected_raw else root.name
        raise FrameFolderError(f"cannot confirm this cache belongs to {label}", str(root))

    def probe(self, raw_path: str) -> FrameProbe:
        frame_dir = self.frame_dir_for(raw_path)
        root = Path(frame_dir)
        self._remember(frame_dir, raw_path)
        result = FrameProbe(FrameStatus.NEW, raw_path, frame_dir)
        if not root.exists():
            return result
        if not root.is_dir():
            result.status = FrameStatus.UNWRITABLE
            result.details.append("Frame folder path exists but is not a directory.")
            return result
        try:
            result.sizes = {p.name: p.stat().st_size for p in root.iterdir() if p.is_file() and not p.name.endswith(conventions.PART_SUFFIX)}
        except OSError as exc:
            result.status = FrameStatus.UNWRITABLE
            result.details.append(f"Cannot list frame folder: {exc}")
            return result
        if not result.sizes:
            return result
        state, other = self._ownership(root, raw_path)
        if state == "foreign":
            result.status = FrameStatus.UNWRITABLE
            result.details.append(f"Frame folder belongs to {other}")
            return result
        if state == "unverifiable":
            result.status = FrameStatus.INCOMPLETE
            result.details.append("Cache ownership cannot be verified; redo is required.")
            return result
        if conventions.WRITING_MARKER in result.sizes:
            result.status = FrameStatus.INCOMPLETE
            result.details.append("A processing marker remains; the prior run did not finish.")
            return result
        manifest_path = root / "frame_manifest.json"
        if not manifest_path.is_file():
            result.status = FrameStatus.INCOMPLETE
            result.details.append("Frame manifest is missing; processing did not commit.")
            return result
        try:
            manifest = _read_json(manifest_path)
            result.manifest = manifest
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            result.status = FrameStatus.INCOMPLETE
            result.details.append(f"Frame manifest cannot be read: {exc}")
            return result
        if manifest.get("schema") != conventions.FRAME_SCHEMA or manifest.get("schema_version") != conventions.FRAME_SCHEMA_VERSION:
            result.status = FrameStatus.STALE_SCHEMA
            result.details.append("Frame schema version differs from this app; redo is required.")
            return result
        recorded_bytes = manifest.get("raw_bytes")
        recorded_mtime = manifest.get("raw_mtime_utc")
        if isinstance(recorded_bytes, int) and recorded_bytes > 0 and isinstance(recorded_mtime, str) and recorded_mtime:
            try:
                raw_stat = Path(raw_path).stat()
            except OSError:
                raw_stat = None  # source not reachable now: nothing to compare against
            if raw_stat is not None and (raw_stat.st_size != recorded_bytes or _mtime_utc(raw_stat) != recorded_mtime):
                result.status = FrameStatus.INCOMPLETE
                result.details.append("The RAW file changed since this cache was made; redo is required.")
                return result

        try:
            decode = _read_json(root / "decode_info.json")
            dims = decode["shape"]
            if (not isinstance(dims, list) or len(dims) != 2 or
                    any(type(dim) is not int or dim <= 0 for dim in dims)):
                raise ValueError("decode dimensions must be positive integers")
            shape = tuple(dims)
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
            result.status = FrameStatus.INCOMPLETE
            result.details.append("Decode information is missing or has invalid dimensions.")
            return result
        if not _valid_mask(root / "mask.npy", shape):
            result.status = FrameStatus.CORRUPT_MASK
            result.details.append("Blend mask is unreadable or has invalid dtype, shape, or values.")
            return result
        try:
            settings = _read_json(root / "settings.json")
            _validate_settings_json(settings)
        except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
            result.status = FrameStatus.CORRUPT_SETTINGS
            result.details.append(f"Settings are unreadable or invalid: {exc}")
            return result

        state = manifest.get("state")
        if state not in ("complete", "cache_cleared") or not isinstance(manifest.get("files"), dict):
            result.status = FrameStatus.INCOMPLETE
            result.details.append("Frame manifest has an invalid state or file list.")
            return result
        expected_files = manifest["files"]
        required_files = {"mask.npy", "settings.json", "decode_info.json", "auto_mask.npy"}
        if state == "complete":
            required_files.update(("view.npy", "mlwnet.npy", "misc.npy", "keep.npy"))
        if not required_files <= expected_files.keys():
            result.status = FrameStatus.INCOMPLETE
            result.details.append("Frame manifest omits required files.")
            return result
        for name, record in expected_files.items():
            if not isinstance(record, dict) or not isinstance(record.get("bytes"), int):
                result.status = FrameStatus.INCOMPLETE
                result.details.append(f"Frame manifest record for {name} is invalid.")
                return result
            path = root / name
            if not path.is_file() or (name != "settings.json" and path.stat().st_size != record["bytes"]):
                result.status = FrameStatus.INCOMPLETE
                result.details.append(f"Frame file {name} is missing or has a different size.")
                return result

        expected_shapes = {
            "view.npy": ((shape[0], shape[1], 3), "float16") if shape else (None, None),
            "mlwnet.npy": ((shape[0], shape[1], 3), "float16") if shape else (None, None),
            "misc.npy": ((shape[0], shape[1], 3), "float16") if shape else (None, None),
            "keep.npy": ((shape[0], shape[1]), "float16") if shape else (None, None),
            "auto_mask.npy": ((shape[0], shape[1]), "float32") if shape else (None, None),
        }
        if state == "complete":
            for name, (expected_shape, dtype) in expected_shapes.items():
                try:
                    arr_shape, arr_dtype = _array_header(root / name)
                except (OSError, ValueError, EOFError, zipfile.BadZipFile):
                    result.status = FrameStatus.INCOMPLETE
                    result.details.append(f"Frame array {name} has an invalid or truncated NPY header.")
                    return result
                if arr_shape != expected_shape or str(arr_dtype) != dtype:
                    result.status = FrameStatus.INCOMPLETE
                    result.details.append(f"Frame array {name} has unexpected shape or dtype.")
                    return result
            if not isinstance(decode, dict) or shape is None:
                result.status = FrameStatus.INCOMPLETE
                result.details.append("Decode information is missing or invalid.")
                return result
        result.status = FrameStatus.CACHE_CLEARED if state == "cache_cleared" else FrameStatus.COMPLETE
        result.details.append("Model outputs were cleared; mask and settings are available." if state == "cache_cleared" else "Frame is complete and ready to reopen.")
        return result

    def begin_processing(self, raw_path: str) -> str:
        frame = Path(self.frame_dir_for(raw_path))
        parent = frame.parent
        target = frame if frame.exists() else parent
        self._remember(str(frame), raw_path)
        if frame.is_dir():
            self._guard(frame, raw_path, adopt_trivial=True)
            leftovers = [p for p in frame.glob("*" + conventions.PART_SUFFIX) if not _unlink_bounded(p)]
            if leftovers:
                raise FrameFolderError("previous files are still in use; retry shortly", str(frame))
        try:
            if not target.is_dir():
                raise OSError("parent directory does not exist")
            _write_check(target)
        except OSError as exc:
            raise FrameFolderError(f"Frame folder cannot be written: {exc}", str(frame)) from exc

        created = False
        marker_created = False
        try:
            if not frame.exists():
                frame.mkdir()
                created = True
            if not frame.is_dir():
                raise OSError("frame path is not a directory")
            marker = frame / conventions.WRITING_MARKER
            if not marker.exists():
                # The marker records provenance so an interrupted run stays attributable (D2).
                _atomic_bytes(marker, (json.dumps({"state": "processing", "raw_path": str(Path(raw_path).absolute())}) + "\n").encode("utf-8"))
                marker_created = True
            try:
                (frame / "frame_manifest.json").unlink()
            except FileNotFoundError:
                pass
            return str(frame)
        except OSError as exc:
            if created:
                try:
                    frame.rmdir()
                except OSError:
                    pass
            elif marker_created:
                try:
                    (frame / conventions.WRITING_MARKER).unlink()
                except OSError:
                    pass
            raise FrameFolderError(f"Frame folder cannot be prepared: {exc}", str(frame)) from exc

    def commit_processing(self, frame_dir: str) -> FrameProbe:
        root = Path(frame_dir)
        try:
            decode = _read_json(root / "decode_info.json")
            dims = decode["shape"]
            if (not isinstance(dims, list) or len(dims) != 2 or
                    any(type(dim) is not int or dim <= 0 for dim in dims)):
                raise ValueError("decode dimensions must be positive integers")
            h, w = dims
            files: dict[str, dict[str, Any]] = {}
            specs = {
                "view.npy": ((h, w, 3), "float16"),
                "mlwnet.npy": ((h, w, 3), "float16"),
                "misc.npy": ((h, w, 3), "float16"),
                "keep.npy": ((h, w), "float16"),
                "auto_mask.npy": ((h, w), "float32"),
            }
            for name, (expected_shape, expected_dtype) in specs.items():
                path = root / name
                if not path.is_file():
                    raise ValueError(f"Required worker output {name} is missing")
                shape, dtype = _array_header(path)
                if shape != expected_shape or str(dtype) != expected_dtype:
                    raise ValueError(f"Worker output {name} has unexpected shape or dtype")
                files[name] = {"bytes": path.stat().st_size, "dtype": expected_dtype, "shape": list(shape)}
            if not (root / "mask.npy").exists():
                _atomic_npy(root / "mask.npy", np.load(root / "auto_mask.npy", mmap_mode="r", allow_pickle=False))
            if not _valid_mask(root / "mask.npy", (h, w), scan_values=True):
                raise ValueError("Blend mask is invalid")
            if not (root / "settings.json").exists():
                _atomic_json(root / "settings.json", _settings_to_json(FrameSettings()))
            settings = _read_json(root / "settings.json")
            _validate_settings_json(settings)
            files["mask.npy"] = {"bytes": (root / "mask.npy").stat().st_size, "dtype": "float32", "shape": [h, w]}
            files["settings.json"] = {"bytes": (root / "settings.json").stat().st_size}
            files["decode_info.json"] = {"bytes": (root / "decode_info.json").stat().st_size}
            if (root / "auto_mask.npy").exists():
                files["auto_mask.npy"] = {"bytes": (root / "auto_mask.npy").stat().st_size, "dtype": "float32", "shape": [h, w]}
            raw_path = str(decode.get("raw_path", ""))
            raw_bytes, raw_mtime = 0, ""
            try:
                raw_stat = Path(raw_path).stat()
                raw_bytes = raw_stat.st_size
                raw_mtime = datetime.fromtimestamp(raw_stat.st_mtime, timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
            except (OSError, ValueError):
                pass
            manifest = {
                "schema": conventions.FRAME_SCHEMA,
                "schema_version": conventions.FRAME_SCHEMA_VERSION,
                "app_version": conventions.APP_VERSION,
                "contract_version": CONTRACT_VERSION,
                "raw_path": raw_path,
                "raw_bytes": raw_bytes,
                "raw_mtime_utc": raw_mtime,
                "created_utc": _utc_now(),
                "cleared_utc": None,
                "state": "complete",
                "files": files,
            }
            _atomic_json(root / "frame_manifest.json", manifest)
            try:
                (root / conventions.WRITING_MARKER).unlink()
            except FileNotFoundError:
                pass
            return self.probe(raw_path or str(root / "frame.RW2"))
        except (OSError, ValueError, KeyError, TypeError, OverflowError, zipfile.BadZipFile, json.JSONDecodeError) as exc:
            raise FrameCorruptError(f"Cannot commit frame folder: {exc}", str(root), FrameStatus.INCOMPLETE.value) from exc

    def discard_for_redo(self, frame_dir: str, keep_user_data: bool) -> None:
        root = Path(frame_dir)
        if root.is_dir():
            self._guard(root, self._expected_raw(root), adopt_trivial=True)
        shape = None
        try:
            decode = _read_json(root / "decode_info.json")
            shape = tuple(decode["shape"])
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
            pass
        def remove(name: str) -> None:
            # Bounded retry, then a clean FrameFolderError (never a raw PermissionError).
            if not _unlink_bounded(root / name):
                raise FrameFolderError("files are in use; close the frame and retry", str(root))

        # Manifest first: from this point the folder can never probe as COMPLETE with missing files.
        # If the manifest itself is locked nothing was touched and the frame stays COMPLETE.
        # Model outputs follow, then the marker; user data (mask/settings) only after that, exports never.
        for name in ("frame_manifest.json",) + conventions.MODEL_OUTPUT_FILES + (conventions.WRITING_MARKER,):
            remove(name)
        for part in root.glob("*" + conventions.PART_SUFFIX):
            _unlink_bounded(part)  # residue is reported by begin_processing, never raised here
        # W25: stale face data goes with the models it was derived from; settings_ext.json, param_history.json and
        # states\ are user data and stay (also for keep_user_data=False: they are not v1 user files).
        remove(conventions.FACES_FILE)
        _remove_face_crops(root)
        if not keep_user_data:
            for name in ("mask.npy", "settings.json"):
                remove(name)
        else:
            if not _valid_mask(root / "mask.npy", shape, scan_values=True):
                remove("mask.npy")
            try:
                _validate_settings_json(_read_json(root / "settings.json"))
            except (OSError, ValueError, TypeError, json.JSONDecodeError):
                remove("settings.json")

    def load_arrays(self, frame_dir: str) -> FrameArrays:
        root = Path(frame_dir)
        try:
            raw_path = _read_json(root / "frame_manifest.json").get("raw_path")
        except (OSError, ValueError, json.JSONDecodeError):
            raw_path = None
        if not raw_path:
            stem = root.name[:-len(conventions.FRAME_DIR_SUFFIX)] if root.name.endswith(conventions.FRAME_DIR_SUFFIX) else root.name
            raw_path = str(root.parent / (stem + ".RW2"))
        # The stored absolute path goes stale when the frame is moved/copied with its RAW: prefer the RAW
        # the caller probed for this folder, then a same-named RAW beside the frame, then the stored path.
        expected = self._expected_raw(root)
        if expected:
            raw_path = expected
        else:
            beside = root.parent / Path(str(raw_path).replace("\\", "/")).name
            if beside.is_file() and not Path(str(raw_path)).is_file():
                raw_path = str(beside)
        probe = self.probe(str(raw_path))
        if probe.status != FrameStatus.COMPLETE:
            raise FrameCorruptError("Frame is not complete and cannot be reopened", frame_dir, probe.status.value)
        decode = _read_json(root / "decode_info.json")
        return FrameArrays(
            view=np.load(root / "view.npy", mmap_mode="r", allow_pickle=False),
            mlwnet=np.load(root / "mlwnet.npy", mmap_mode="r", allow_pickle=False),
            misc=np.load(root / "misc.npy", mmap_mode="r", allow_pickle=False),
            keep=np.load(root / "keep.npy", mmap_mode="r", allow_pickle=False),
            # W45: copied, not memory-mapped: a mapped auto_mask.npy cannot be replaced by a face job or mask write on Windows (WinError 5).
            auto_mask=np.array(np.load(root / "auto_mask.npy", allow_pickle=False)) if (root / "auto_mask.npy").is_file() else None,
            decode_info=decode,
            bokeh=self.load_bokeh(frame_dir),
        )

    def load_mask(self, frame_dir: str) -> np.ndarray:
        path = Path(frame_dir) / "mask.npy"
        try:
            arr = np.load(path, allow_pickle=False)
            if not isinstance(arr, np.ndarray):
                if isinstance(arr, np.lib.npyio.NpzFile):
                    arr.close()
                raise ValueError("expected a single NPY array")
            if arr.dtype != np.float32 or arr.ndim != 2 or not np.isfinite(arr).all() or np.any(arr < 0) or np.any(arr > 1):
                raise ValueError("mask dtype, shape, or range is invalid")
            info_path = Path(frame_dir) / "decode_info.json"
            if info_path.is_file() and tuple(_read_json(info_path)["shape"]) != arr.shape:
                raise ValueError("mask shape does not match frame dimensions")
            return arr
        except (OSError, ValueError, EOFError, KeyError, TypeError, AttributeError, json.JSONDecodeError, zipfile.BadZipFile) as exc:
            raise FrameCorruptError(f"Blend mask is invalid: {exc}", str(path), FrameStatus.CORRUPT_MASK.value) from exc

    def save_mask(self, frame_dir: str, mask: np.ndarray) -> None:
        if not isinstance(mask, np.ndarray) or mask.dtype != np.float32 or mask.ndim != 2 or not np.isfinite(mask).all() or np.any(mask < 0) or np.any(mask > 1):
            raise ContractViolation("Mask must be a finite float32 array with values from 0 to 1.")
        root = Path(frame_dir)
        if (root / "decode_info.json").is_file():
            try:
                dims = _read_json(root / "decode_info.json")["shape"]
                if (not isinstance(dims, list) or len(dims) != 2 or
                        any(type(dim) is not int or dim <= 0 for dim in dims)):
                    raise ValueError("frame dimensions are invalid")
                if tuple(dims) != mask.shape:
                    raise ValueError("mask shape does not match frame dimensions")
            except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
                raise ContractViolation(f"Mask shape cannot be validated: {exc}") from exc
        _atomic_npy(root / "mask.npy", mask)

    def load_settings(self, frame_dir: str) -> FrameSettings:
        path = Path(frame_dir) / "settings.json"
        try:
            return _settings_from_json(_read_json(path))
        except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
            raise FrameCorruptError(f"Settings are invalid: {exc}", str(path), FrameStatus.CORRUPT_SETTINGS.value) from exc

    def save_settings(self, frame_dir: str, settings: FrameSettings) -> None:
        if not isinstance(settings, FrameSettings):
            raise ContractViolation("settings must be a FrameSettings instance")
        try:
            value = _settings_to_json(settings)
        except (TypeError, ValueError) as exc:
            raise ContractViolation(f"settings do not satisfy the settings schema: {exc}") from exc
        _atomic_json(Path(frame_dir) / "settings.json", value)

    def clear_model_outputs(self, frame_dir: str) -> int:
        root = Path(frame_dir)
        manifest_path = root / "frame_manifest.json"
        self._guard(root, self._expected_raw(root), adopt_trivial=False)
        try:
            manifest: dict[str, Any] | None = _read_json(manifest_path)
        except (OSError, ValueError):
            manifest = None  # N3: ownership already confirmed via decode_info raw_path
        freed = 0
        for name in conventions.MODEL_OUTPUT_FILES:
            path = root / name
            try:
                size = path.stat().st_size
                path.unlink()
                freed += size
            except FileNotFoundError:
                pass
            except PermissionError as exc:
                raise FrameFolderError("files are in use; close the frame and retry", str(root)) from exc
        if manifest is None:
            return freed
        manifest["state"] = "cache_cleared"
        manifest["cleared_utc"] = _utc_now()
        manifest["files"] = {name: record for name, record in manifest.get("files", {}).items() if name not in conventions.MODEL_OUTPUT_FILES}
        _atomic_json(manifest_path, manifest)
        return freed

    # --- v00.01.01b sidecars (contracts.frames.FrameSidecarStore) ----------------------------------------
    def _decode_shape(self, root: Path) -> tuple[int, int] | None:
        try:
            dims = _read_json(root / "decode_info.json")["shape"]
            if isinstance(dims, list) and len(dims) == 2 and all(type(d) is int and d > 0 for d in dims):
                return (dims[0], dims[1])
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
            pass
        return None

    def _load_sidecar_json(self, root: Path, name: str) -> dict[str, Any] | None:
        try:
            value = _read_json(root / name)
        except (OSError, ValueError, json.JSONDecodeError):
            return None
        if value.get("schema") != _SIDECAR_SCHEMAS[name] or type(value.get("schema_version")) is not int or value["schema_version"] != 1:
            return None
        return value

    def has_ext_params(self, frame_dir: str) -> bool:
        value = self._load_sidecar_json(Path(frame_dir), conventions.SETTINGS_EXT_FILE)
        if value is None:
            return False
        try:
            _validate_ext_fields(value)
        except (ValueError, KeyError, TypeError):
            return False
        return True

    def load_ext_params(self, frame_dir: str) -> ExtParams:
        value = self._load_sidecar_json(Path(frame_dir), conventions.SETTINGS_EXT_FILE)
        if value is None:
            return V1_EXT_PARAMS
        try:
            return _validate_ext_fields(value)
        except (ValueError, KeyError, TypeError):
            return V1_EXT_PARAMS

    def save_ext_params(self, frame_dir: str, ext: ExtParams) -> None:
        if not isinstance(ext, ExtParams):
            raise ContractViolation("ext must be an ExtParams instance")
        fields = _ext_fields(ext)
        try:
            _validate_ext_fields(fields)
        except (ValueError, TypeError) as exc:
            raise ContractViolation(f"ext params do not satisfy the settings_ext schema: {exc}") from exc
        value = {"schema": _SIDECAR_SCHEMAS[conventions.SETTINGS_EXT_FILE], "schema_version": 1,
                 "app_version": conventions.APP_VERSION, "contract_version": CONTRACT_VERSION,
                 "updated_utc": _utc_now(), **fields}
        _atomic_json(Path(frame_dir) / conventions.SETTINGS_EXT_FILE, value)

    def load_sidecar(self, frame_dir: str, name: str) -> dict[str, Any] | None:
        if name not in _SIDECAR_SCHEMAS:
            return None
        value = self._load_sidecar_json(Path(frame_dir), name)
        if value is not None and name == conventions.PARAM_HISTORY_FILE and not isinstance(value.get("entries"), list):
            return None
        return value

    def save_sidecar(self, frame_dir: str, name: str, value: dict[str, Any]) -> None:
        if name not in _SIDECAR_SCHEMAS or not isinstance(value, dict):
            raise ContractViolation(f"{name!r} is not a sidecar JSON file")
        if name == conventions.PARAM_HISTORY_FILE and not isinstance(value.get("entries"), list):
            raise ContractViolation("param_history needs an 'entries' list")
        body = {**value, "schema": _SIDECAR_SCHEMAS[name], "schema_version": 1, "updated_utc": _utc_now()}
        try:
            _atomic_json(Path(frame_dir) / name, body)
        except (TypeError, ValueError) as exc:  # json.dumps(allow_nan=False) failure
            raise ContractViolation(f"{name} value is not valid JSON: {exc}") from exc

    def load_bokeh(self, frame_dir: str) -> np.ndarray | None:
        root = Path(frame_dir)
        path = root / conventions.BOKEH_FILE
        shape = self._decode_shape(root)
        try:
            arr = np.load(path, mmap_mode="r", allow_pickle=False)
        except (OSError, ValueError, EOFError, zipfile.BadZipFile):
            return None
        if not isinstance(arr, np.ndarray):
            if isinstance(arr, np.lib.npyio.NpzFile):
                arr.close()
            return None
        if arr.dtype != np.dtype("float16") or arr.ndim != 2 or (shape is not None and arr.shape != shape):
            return None
        return arr

    def save_bokeh(self, frame_dir: str, bokeh: np.ndarray) -> None:
        root = Path(frame_dir)
        if (not isinstance(bokeh, np.ndarray) or bokeh.dtype != np.dtype("float16") or bokeh.ndim != 2
                or not np.isfinite(bokeh).all() or np.any(bokeh < 0) or np.any(bokeh > 1)):
            raise ContractViolation("bokeh must be a finite float16 (H, W) array with values from 0 to 1.")
        shape = self._decode_shape(root)
        if shape is not None and bokeh.shape != shape:
            raise ContractViolation("bokeh shape does not match frame dimensions")
        _atomic_npy(root / conventions.BOKEH_FILE, bokeh)

    def load_faces(self, frame_dir: str) -> list[FaceInfo] | None:
        value = self._load_sidecar_json(Path(frame_dir), conventions.FACES_FILE)
        if value is None:
            return None
        try:
            items = value["faces"]
            if not isinstance(items, list):
                return None
            faces = [_face_from_json(d) for d in items]
        except (ValueError, KeyError, TypeError):
            return None
        if len({f.index for f in faces}) != len(faces):
            return None
        return sorted(faces, key=lambda f: f.index)

    def save_faces(self, frame_dir: str, faces: list[FaceInfo]) -> None:
        try:
            items = [_face_to_json(f) for f in faces]
        except (ValueError, TypeError) as exc:
            raise ContractViolation(f"faces are invalid: {exc}") from exc
        if len({i["index"] for i in items}) != len(items):
            raise ContractViolation("face indexes must be unique")
        self.save_sidecar(frame_dir, conventions.FACES_FILE, {"faces": sorted(items, key=lambda i: i["index"])})

    def _crop_path(self, frame_dir: str, index: int) -> Path:
        if isinstance(index, bool) or not isinstance(index, int) or index < 0:
            raise ContractViolation("face index must be a non-negative integer")
        return Path(frame_dir) / conventions.FACES_DIR / f"face_{index}.npy"

    def load_face_crop(self, frame_dir: str, index: int) -> np.ndarray | None:
        try:
            path = self._crop_path(frame_dir, index)
            if _real_subdir(Path(frame_dir), conventions.FACES_DIR) is None:
                return None
            arr = np.load(path, allow_pickle=False)
        except (ContractViolation, OSError, ValueError, EOFError, zipfile.BadZipFile):
            return None
        if not isinstance(arr, np.ndarray):
            if isinstance(arr, np.lib.npyio.NpzFile):
                arr.close()
            return None
        if arr.dtype != np.dtype("float16") or arr.ndim != 2 or not np.isfinite(arr).all() or np.any(arr < 0) or np.any(arr > 1):
            return None
        return arr

    def save_face_crop(self, frame_dir: str, index: int, crop: np.ndarray) -> None:
        path = self._crop_path(frame_dir, index)
        if (not isinstance(crop, np.ndarray) or crop.dtype != np.dtype("float16") or crop.ndim != 2 or crop.size == 0
                or not np.isfinite(crop).all() or np.any(crop < 0) or np.any(crop > 1)):
            raise ContractViolation("face crop must be a finite non-empty float16 2-D array with values from 0 to 1.")
        root = Path(frame_dir)
        if not (root / conventions.FACES_DIR).exists():
            (root / conventions.FACES_DIR).mkdir()
        if _real_subdir(root, conventions.FACES_DIR) is None:
            raise FrameFolderError("faces folder is not a plain directory inside the frame folder", str(root))
        _atomic_npy(path, crop)

    def clear_faces(self, frame_dir: str) -> None:
        root = Path(frame_dir)
        if not _unlink_bounded(root / conventions.FACES_FILE):
            raise FrameFolderError("files are in use; close the frame and retry", str(root))
        _remove_face_crops(root)

    def model_output_bytes(self, frame_dir: str) -> int:
        total = 0
        root = Path(frame_dir)
        for name in conventions.MODEL_OUTPUT_FILES:
            try:
                total += (root / name).stat().st_size
            except FileNotFoundError:
                pass
        return total


def _atomic_npy(path: Path, array: np.ndarray) -> None:
    part = Path(str(path) + conventions.PART_SUFFIX)
    try:
        with part.open("wb") as stream:
            np.save(stream, array, allow_pickle=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(part, path)
    finally:
        try:
            part.unlink()
        except FileNotFoundError:
            pass
