"""State files (W36, DECISIONS.md S2): explicit, portable versions of a frame's editing state.

A state is a zip with two members: state.json (schema deblur.state v1) and mask.npz (float32, lossless).
Writes never overwrite: a new timestamped name is chosen, written as .part, then os.replace'd.
Validation happens before anything is applied. No Qt here; the window does the UI and the apply.
"""
from __future__ import annotations

import datetime as _dt
import io
import json
import os
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

STATE_SCHEMA = "deblur.state"
STATE_SCHEMA_VERSION = 1
STATE_EXT = ".deblurstate"
STATES_DIRNAME = "states"
BACKUP_PREFIX = "_before_load_"
MEMBERS = ("state.json", "mask.npz")
MAX_DECOMPRESSED_FACTOR = 4  # decompressed mask payload cap: 4x the raw float32 mask size
MAX_STATE_JSON_BYTES = 1024 * 1024  # state.json is metadata only
ABSOLUTE_PAYLOAD_LIMIT = 512 * 1024 * 1024  # used when no frame shape is known


def _payload_limit(expected_shape: tuple[int, int] | None) -> int:
    if expected_shape is None:
        return ABSOLUTE_PAYLOAD_LIMIT
    return MAX_DECOMPRESSED_FACTOR * 4 * int(expected_shape[0]) * int(expected_shape[1]) + 4096


def _read_bounded(zf: zipfile.ZipFile, name: str, limit: int) -> bytes:
    """Read at most limit+1 bytes of a member; raise StateError if it is larger than limit."""
    with zf.open(name) as fh:
        data = fh.read(limit + 1)
    if len(data) > limit:
        raise StateError("State payload is larger than the frame allows.")
    return data


class StateError(Exception):
    """Raised for any state file that must not be applied (corrupt, foreign, or mismatched)."""


@dataclass(frozen=True)
class StateData:
    raw_name: str
    raw_size: int
    raw_mtime: float
    raw_path: str
    settings: dict
    mask: np.ndarray
    app_version: str
    saved_utc: str


def states_dir(frame_dir: str | os.PathLike) -> Path:
    return Path(frame_dir) / STATES_DIRNAME


def new_state_name(stem: str, now: _dt.datetime | None = None) -> str:
    stamp = (now or _dt.datetime.now()).strftime("%Y%m%d-%H%M%S")
    return f"{stem}_{stamp}{STATE_EXT}"


def backup_name(now: _dt.datetime | None = None, counter: int = 0) -> str:
    stamp = (now or _dt.datetime.now()).strftime("%Y%m%d-%H%M%S-%f")
    return f"{BACKUP_PREFIX}{stamp}_{counter}{STATE_EXT}"


def _mask_bytes(mask: np.ndarray) -> bytes:
    buf = io.BytesIO()
    np.savez_compressed(buf, mask=np.ascontiguousarray(mask, dtype=np.float32))
    return buf.getvalue()


def write_state(path: str | os.PathLike, *, raw_name: str, raw_size: int, raw_mtime: float, raw_path: str,
                settings: dict, mask: np.ndarray, app_version: str, now: _dt.datetime | None = None,
                allow_overwrite: bool = False) -> Path:
    """Write a state zip atomically. Refuses to replace an existing file unless allow_overwrite is True."""
    target = Path(path)
    if target.exists() and not allow_overwrite:
        raise StateError(f"State file already exists: {target.name}")
    target.parent.mkdir(parents=True, exist_ok=True)
    body = {
        "schema": STATE_SCHEMA, "schema_version": STATE_SCHEMA_VERSION, "app_version": app_version,
        "saved_utc": (now or _dt.datetime.now(_dt.timezone.utc)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "raw": {"name": raw_name, "size": int(raw_size), "mtime": float(raw_mtime), "path": raw_path},
        "settings": settings,
    }
    part = target.with_name(target.name + ".part")
    with zipfile.ZipFile(part, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("state.json", json.dumps(body, indent=2))
        zf.writestr("mask.npz", _mask_bytes(mask))
    os.replace(part, target)
    return target


def read_state(path: str | os.PathLike, expected_shape: tuple[int, int] | None = None) -> StateData:
    """Read and validate a state file. Raises StateError (never a partial result)."""
    try:
        with zipfile.ZipFile(path) as zf:
            names = tuple(sorted(zf.namelist()))
            if names != tuple(sorted(MEMBERS)):
                raise StateError("Not a DeBlur state file (unexpected members).")
            if zf.getinfo("state.json").file_size > MAX_STATE_JSON_BYTES:
                raise StateError("State file metadata is too large.")
            body = json.loads(_read_bounded(zf, "state.json", MAX_STATE_JSON_BYTES).decode("utf-8"))
            if not isinstance(body, dict) or body.get("schema") != STATE_SCHEMA:
                raise StateError("Not a DeBlur state file (schema).")
            if body.get("schema_version") != STATE_SCHEMA_VERSION:
                raise StateError("Unsupported state version.")
            raw = body.get("raw")
            if not isinstance(raw, dict) or not isinstance(raw.get("name"), str) or not isinstance(raw.get("size"), int) \
                    or not isinstance(raw.get("mtime"), (int, float)) or not isinstance(raw.get("path"), str):
                raise StateError("State file has no valid RAW identity.")
            settings = body.get("settings")
            if not isinstance(settings, dict):
                raise StateError("State file has no settings.")
            limit = _payload_limit(expected_shape)
            # Declared sizes are checked first; reads are then bounded to limit+1 bytes because headers can lie.
            if zf.getinfo("mask.npz").file_size > limit or sum(i.file_size for i in zf.infolist()) > limit:
                raise StateError("State payload is larger than the frame allows.")
            raw_mask = _read_bounded(zf, "mask.npz", limit)
    except StateError:
        raise
    except (zipfile.BadZipFile, OSError, ValueError, UnicodeDecodeError, KeyError) as exc:
        raise StateError(f"State file is unreadable: {exc}") from exc

    try:
        with zipfile.ZipFile(io.BytesIO(raw_mask)) as inner:
            if inner.namelist() != ["mask.npy"]:
                raise StateError("Mask archive has unexpected members.")
            # The inner .npy is also bounded by the same limit before numpy parses it (nested zip-bomb guard).
            if inner.getinfo("mask.npy").file_size > limit:
                raise StateError("Mask payload is larger than the frame allows.")
            npy_bytes = _read_bounded(inner, "mask.npy", limit)
        # Parse the .npy header first and check dtype, order, shape and byte size before any array allocation.
        buf = io.BytesIO(npy_bytes)
        major, _minor = np.lib.format.read_magic(buf)
        if major == 1:
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(buf, max_header_size=4096)
        elif major == 2:
            shape, fortran, dtype = np.lib.format.read_array_header_2_0(buf, max_header_size=4096)
        else:
            raise StateError("Unsupported mask array version.")
        if dtype != np.dtype(np.float32) or fortran or len(shape) != 2:
            raise StateError("Mask must be a 2-D float32 array.")
        if expected_shape is not None and tuple(shape) != tuple(expected_shape):
            raise StateError(f"Mask shape {tuple(shape)} does not match this frame {tuple(expected_shape)}.")
        count = int(shape[0]) * int(shape[1])
        data_start = buf.tell()
        if count * 4 > limit or len(npy_bytes) - data_start != count * 4:
            raise StateError("Mask data size is invalid.")
        mask = np.frombuffer(npy_bytes, dtype=np.float32, count=count, offset=data_start).reshape(shape).copy()
    except StateError:
        raise
    except Exception as exc:  # any numpy or zip failure means the file is not a valid mask
        raise StateError(f"Mask data is invalid: {exc}") from exc
    if mask.dtype != np.float32 or mask.ndim != 2:
        raise StateError("Mask must be a 2-D float32 array.")
    if not np.isfinite(mask).all() or mask.min() < 0.0 or mask.max() > 1.0:
        raise StateError("Mask values must be finite and within 0..1.")
    if expected_shape is not None and tuple(mask.shape) != tuple(expected_shape):
        raise StateError(f"Mask shape {mask.shape} does not match this frame {tuple(expected_shape)}.")
    return StateData(raw_name=raw["name"], raw_size=raw["size"], raw_mtime=float(raw["mtime"]),
                     raw_path=raw["path"], settings=settings, mask=np.array(mask, dtype=np.float32, copy=True),
                     app_version=str(body.get("app_version", "")), saved_utc=str(body.get("saved_utc", "")))


def write_backup(frame_dir: str | os.PathLike, **kwargs) -> Path:
    """Write the _before_load backup with a unique exclusive name. Raises StateError on any failure."""
    root = states_dir(frame_dir)
    for counter in range(1000):
        name = backup_name(counter=counter)
        target = root / name
        if target.exists():
            continue
        try:
            write_state(target, **kwargs)
            check = read_state(target)  # read-back verify before Load may continue
            if check.mask.shape != np.asarray(kwargs["mask"]).shape:
                raise StateError("Backup read-back shape differs.")
            return target
        except (OSError, StateError) as exc:
            raise StateError(f"Backup failed, Load aborted: {exc}") from exc
    raise StateError("Backup failed: no free backup name.")
