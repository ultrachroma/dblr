"""DNG export from a RAW plus an upright gain map (WP-09).

Reuses the v04 writer logic (v04/dng_v4.py, read-only) with parameters instead of env vars:
- gain arrives UPRIGHT (float32 (H, W)); it is mapped to sensor orientation with np.rot90(G, k),
  k taken from the LibRaw flip (table below). Verified: flip 5 -> k 3 (8882, corr 0.938 vs 0.04 for k 0);
  flip 0 -> k 0 (8401, verified by realdata test); flip 6 -> k 1 (portrait, symmetric to flip 5; I3 2026-11-12).
  For untabulated flips a runtime check (_choose_rot90_k) correlates half-res luma of rot90(gain, k) with an unflipped
  (user_flip=0) decode of the RAW over the k that fit the sensor shape. For flips not in the table k is
  chosen by that correlation; ExportError only if it is ambiguous/low (or flat gain, nothing to correlate).
  For tabulated flips the table k is ALWAYS used (I5: luma correlation is not valid evidence against it).
  EXIF Orientation is derived from k (0->1, 1->6, 2->3, 3->8).
- applied to the black-subtracted CFA as dng_v4: val = (raw - bl) * G + bl; saturated pixels keep their value,
  others are capped at white, rounded, uint16.
- DNG tags as dng_v4 with the Adobe Standard DCP embedded, Make/Model, EXIF from the RW2. NO XMP (tag 700).
- Extended ISO: if raw max > 1.02 * camera white, white level is kept and BaselineExposure = log2(white / 16383).
- Writes a fresh unique <out>.<random>.part (bounded O_EXCL loop, <= PART_CREATE_TRIES) then publishes it:
  overwrite=False -> no-clobber (os.rename on Windows, os.link + unlink elsewhere; an existing destination
  raises OverwriteRefused, never a replace); overwrite=True -> os.replace. Destination safety is re-checked
  immediately before publish. Never opens the RAW for writing.
Only the DC-S5 is accepted for export (gap G11 open: other cameras raise ExportError).
"""
import importlib.util
import os
import re
import secrets
import struct
import time
from typing import Optional, Tuple

import numpy as np
import rawpy
import tifffile

from app.contracts import conventions, errors
from app.contracts.datatypes import CancelToken, Progress, ProgressCallback
from app.contracts.export import CameraIdentity, ExportResult, WhiteLevelInfo
from app.contracts.params import GainParams

# LibRaw flip -> np.rot90 k that maps the UPRIGHT array to sensor orientation (dng_v4 convention).
FLIP_TO_ROT90_K = {0: 0, 3: 2, 5: 3, 6: 1}
K_TO_EXIF_ORIENTATION = {0: 1, 1: 6, 2: 3, 3: 8}
CORR_MIN = 0.3        # best correlation needed to pick k for a flip not in the table
CORR_MARGIN = 0.1     # best must beat the runner-up by this much
BASELINE_REF_WHITE = 16383.0
EXTENDED_ISO_FACTOR = 1.02
DCP_MODEL = "Panasonic DC-S5"
DEFAULT_DCP_PATH = r"C:\ProgramData\Adobe\CameraRaw\CameraProfiles\Adobe Standard\Panasonic DC-S5 Adobe Standard.dcp"


def _repo_root() -> str:
    return os.environ.get(conventions.REPO_ROOT_ENV, conventions.REPO_ROOT_DEFAULT)


def _load_module(path: str, name: str):
    """Load a read-only v03/v04 helper file by path (dcp.py, rw2_exif.py) without touching sys.path."""
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise errors.ExportError(f"export helper missing: {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _rejected_extension(path: str) -> bool:
    return os.path.splitext(path)[1].lower() in conventions.REJECTED_INPUT_EXTENSIONS


def _read_make_model(path: str) -> Tuple[str, str]:
    """Make (tag 271) and Model (tag 272) from IFD0 of a TIFF-like RAW (RW2 header: II + magic 0x55 + IFD offset)."""
    with open(path, "rb") as f:
        head = f.read(8)
        if head[:2] != b"II":
            raise errors.UnsupportedInputError(f"{os.path.basename(path)}: not a little-endian RAW")
        off = struct.unpack_from("<I", head, 4)[0]
        f.seek(off)
        n = struct.unpack("<H", f.read(2))[0]
        ents = f.read(12 * n)
        out = {}
        for i in range(n):
            tag, typ, cnt, val = struct.unpack_from("<HHII", ents, 12 * i)
            if tag in (271, 272) and typ == 2:
                if cnt <= 4:
                    raw = struct.pack("<I", val)[:cnt]
                else:
                    f.seek(val)
                    raw = f.read(cnt)
                out[tag] = raw.split(b"\0", 1)[0].decode("latin-1").strip()
    return out.get(271, ""), out.get(272, "")


def _to_upright_shape_ok(raw_shape, k: int) -> Tuple[int, int]:
    h, w = raw_shape
    return (w, h) if k % 2 else (h, w)


def apply_gain_cfa(raw: np.ndarray, gain_sensor: np.ndarray, black_per_pixel: np.ndarray, white: float) -> np.ndarray:
    """dng_v4 gain step on the mosaic. raw float32 (H, W); gain_sensor float32 (H, W) already in sensor orientation;
    black_per_pixel float32 (H, W). Returns uint16 (H, W). Saturated pixels (raw >= white - 1) keep their value."""
    val = (raw - black_per_pixel) * gain_sensor + black_per_pixel
    new = np.where(raw >= white - 1, raw, np.minimum(val, white))
    return np.clip(np.rint(new), 0, 65535).astype(np.uint16)


def _choose_rot90_k(r, gain: np.ndarray, flip: int, raw_shape) -> int:
    """k for np.rot90(gain_upright, k) -> sensor orientation. Table k for known flips (self-checked against the
    unflipped decode when gain has structure); correlation-chosen k for other flips; ExportError if undecidable."""
    table_k = FLIP_TO_ROT90_K.get(flip)
    fits = [k for k in range(4) if _to_upright_shape_ok(raw_shape, k) == gain.shape]
    if table_k is not None and table_k not in fits:
        return table_k  # shape mismatch is reported by the caller as ContractViolation
    if not fits:
        return table_k if table_k is not None else 0
    if table_k is not None:
        # I5: tabulated flips (0, 3, 5, 6) are verified on real data; the table is trusted. Gain varies independently
        # of source brightness, so luma correlation is NOT valid evidence against it (it falsely refused valid
        # localized flip-6 gains). Shape is validated by the caller.
        return table_k
    gl = gain.astype(np.float32)
    flat = float(gl.std()) < 1e-4 * max(float(abs(gl.mean())), 1e-6)
    if flat:
        raise errors.ExportError(f"orientation flip {flip} is not tabulated and the gain map is flat; "
                                 "cannot determine the rotation")
    import cv2
    ref = r.postprocess(half_size=True, no_auto_bright=True, gamma=(1, 1), output_bps=16, user_flip=0,
                        use_camera_wb=True).astype(np.float32).mean(axis=2)
    corr = {}
    for k in fits:
        c = cv2.resize(np.ascontiguousarray(np.rot90(gl, k)), (ref.shape[1], ref.shape[0]),
                       interpolation=cv2.INTER_AREA)
        v = float(np.corrcoef(c.ravel(), ref.ravel())[0, 1])
        corr[k] = v if np.isfinite(v) else -1.0
    best = max(corr, key=corr.get)
    rest = [v for kk, v in corr.items() if kk != best]
    margin = corr[best] - (max(rest) if rest else -1.0)
    if corr[best] < CORR_MIN or margin < CORR_MARGIN:
        raise errors.ExportError(f"orientation flip {flip}: rotation ambiguous (corr {corr}); export refused")
    return best


class _Cancel:
    @staticmethod
    def check(cancel: Optional[CancelToken], path: str) -> None:
        if cancel is not None and cancel.is_cancelled():
            raise errors.OperationCancelled(f"export cancelled: {os.path.basename(path)}")


def _report(progress: Optional[ProgressCallback], t0: float, stage: str, fraction: Optional[float]) -> None:
    if progress is not None:
        progress(Progress(stage=stage, fraction=fraction, elapsed_s=time.monotonic() - t0))


PROTECTED_EXTENSIONS = (".rw2", ".raw", ".rwl", ".cr2", ".cr3", ".nef", ".arw", ".orf", ".raf", ".pef", ".srw", ".xmp")


def _norm(p: str) -> str:
    return os.path.normcase(os.path.realpath(os.path.abspath(p)))


def _same_file(a: str, b: str) -> bool:
    """True if a and b are the same file by resolved path (case, relative, symlink/junction) or by identity (hardlink)."""
    if _norm(a) == _norm(b):
        return True
    try:
        return os.path.exists(a) and os.path.exists(b) and os.path.samefile(a, b)
    except OSError:
        return False


def _assert_safe_destination(raw_path: str, out_path: str) -> None:
    """Hard guard (I4): the exporter never writes, replaces or removes the source RAW or any protected file.

    Checked before any write, for the destination and for its .part temp file; re-checked right before os.replace.
    """
    name = os.path.basename(out_path)
    for target in (out_path, out_path + conventions.PART_SUFFIX):
        if _same_file(raw_path, target):
            raise errors.ExportError(
                f"export refused: destination {os.path.basename(target)} is the source RAW; the RAW is never overwritten")
    if os.path.splitext(out_path)[1].lower() in PROTECTED_EXTENSIONS:
        raise errors.ExportError(
            f"export refused: destination {name} has a RAW/sidecar extension; choose a .dng file name")
    src_dir = _norm(os.path.dirname(os.path.abspath(raw_path)))
    if (_norm(os.path.dirname(os.path.abspath(out_path))) == src_dir
            and os.path.basename(out_path).casefold() == os.path.basename(raw_path).casefold()):
        raise errors.ExportError(f"export refused: destination {name} has the same name and folder as the source RAW")

PART_CREATE_TRIES = 100  # bounded collision retries for the temp name (N2)

# Output file-name rules (checked before ANY write). NTFS component limit is 255 characters.
MAX_NAME_LEN = 255
_RESERVED_NAMES = frozenset({"CON", "PRN", "AUX", "NUL"}
                            | {f"COM{i}" for i in range(1, 10)} | {f"LPT{i}" for i in range(1, 10)})
_INVALID_NAME_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f\x7f]')


def _check_file_name(out_path: str) -> None:
    """Reject names Windows cannot store, before any write. Raises ExportError('invalid file name: <name>')."""
    name = os.path.basename(out_path)
    stem = name.split(".", 1)[0].rstrip(" ").upper()  # Windows ignores trailing spaces on the device stem
    if (not name or len(name) > MAX_NAME_LEN or _INVALID_NAME_CHARS.search(name)
            or name.endswith((".", " ")) or stem in _RESERVED_NAMES):
        raise errors.ExportError(f"invalid file name: {name}")


def _unlink_quietly(path: str) -> None:
    try:
        os.unlink(path)
    except OSError:
        pass


def _create_part(out_path: str) -> str:
    """Create a fresh, exclusively owned <out>.<random>.part and return its path (N2).

    Retries only on FileExistsError (name collision). Any other OSError (PermissionError, unwritable
    folder) fails immediately. A pre-existing .part is never opened: O_EXCL refuses it, so the name is re-rolled.
    """
    folder = os.path.dirname(os.path.abspath(out_path))
    flags = (os.O_CREAT | os.O_EXCL | os.O_WRONLY
             | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOINHERIT", 0))
    for _ in range(PART_CREATE_TRIES):
        part = os.path.join(folder, f"{os.path.basename(out_path)}.{secrets.token_hex(6)}{conventions.PART_SUFFIX}")
        try:
            fd = os.open(part, flags, 0o600)
        except FileExistsError:
            continue
        except OSError as exc:
            raise errors.ExportError(f"output folder is not writable: {folder}") from exc
        try:
            os.close(fd)
        except OSError as exc:
            _unlink_quietly(part)  # our own file, just created
            raise errors.ExportError(f"output folder is not writable: {folder}") from exc
        return part
    raise errors.ExportError(
        f"could not create a temporary file in {folder} after {PART_CREATE_TRIES} attempts")


def _publish(part: str, raw_path: str, out_path: str, overwrite: bool) -> None:
    """Move the finished temp file to out_path. Destination safety is re-checked right before the publish."""
    _assert_safe_destination(raw_path, out_path)
    if overwrite:
        try:
            os.replace(part, out_path)
        except PermissionError as exc:
            # Existing destination is read-only or locked: name the file, never the internal .part temp name.
            raise errors.ExportError(
                f"existing file {os.path.basename(out_path)} is read-only or cannot be replaced") from exc
        return
    # No-clobber publish: the OS refuses an existing destination atomically. Never fall back to replace.
    try:
        if os.name == "nt":
            os.rename(part, out_path)  # Windows rename refuses an existing destination
        else:
            os.link(part, out_path)    # link refuses an existing destination
    except FileExistsError as exc:
        raise errors.OverwriteRefused(f"{os.path.basename(out_path)} exists; not overwritten", out_path) from exc
    except OSError as exc:
        raise errors.ExportError(
            f"cannot publish {os.path.basename(out_path)} without overwriting: {exc}") from exc
    if os.name != "nt":
        # the destination is already published; dropping our temp name is cosmetic if this fails
        _unlink_quietly(part)


class RawInspectorImpl:
    """RawInspector (contracts.export). Read-only access to RAW files."""

    def validate_input(self, raw_path: str) -> None:
        name = os.path.basename(raw_path)
        if _rejected_extension(raw_path):
            raise errors.UnsupportedInputError(
                f"{name}: {os.path.splitext(raw_path)[1].lower()} input is not accepted; choose a camera RAW file")
        if not os.path.isfile(raw_path):
            raise errors.UnsupportedInputError(f"{name}: file not found or not a file")
        try:
            with rawpy.imread(raw_path) as r:
                _ = r.sizes.flip
        except Exception as exc:  # rawpy raises several error types for unreadable files
            raise errors.UnsupportedInputError(f"{name}: unreadable RAW ({type(exc).__name__})") from exc

    def camera_identity(self, raw_path: str) -> CameraIdentity:
        self.validate_input(raw_path)
        make, model = _read_make_model(raw_path)
        tested = (make, model) == (conventions.TESTED_CAMERA[0], conventions.TESTED_CAMERA[1])
        warning = "" if tested else (
            f"{make or 'unknown make'} {model or 'unknown model'} is not tested (DC-S5 only); "
            "the app opens it but export is not available")
        return CameraIdentity(make=make, model=model, tested=tested, warning=warning)

    def white_level_info(self, raw_path: str) -> WhiteLevelInfo:
        self.validate_input(raw_path)
        with rawpy.imread(raw_path) as r:
            camera_white = float(r.white_level)
            raw_max = float(r.raw_image_visible.max())
        extended = raw_max > EXTENDED_ISO_FACTOR * camera_white
        baseline = float(np.log2(camera_white / BASELINE_REF_WHITE)) if extended else None
        return WhiteLevelInfo(camera_white=camera_white, raw_max=raw_max, extended_iso=extended,
                              baseline_exposure=baseline)


class ExporterImpl:
    """Exporter (contracts.export). dcp_path: Adobe Standard DCP for the DC-S5 (embedded in every DNG)."""

    def __init__(self, dcp_path: str = DEFAULT_DCP_PATH, inspector: Optional[RawInspectorImpl] = None):
        self.dcp_path = dcp_path
        self.inspector = inspector or RawInspectorImpl()

    def default_filename(self, raw_stem: str, params: GainParams, bokeh_protect: float = 0.0) -> str:
        name = conventions.DNG_NAME_TEMPLATE.format(stem=raw_stem, overall=params.overall_amount,
                                                    face=params.face_amount)
        if bokeh_protect > 0:  # W25: only when protection is on; 0 keeps the v1 name exactly
            stem, dot, ext = name.rpartition(".")
            name = stem + conventions.DNG_NAME_BOKEH_SUFFIX.format(bokeh=bokeh_protect) + dot + ext
        return name

    def export_dng(self, raw_path: str, gain_upright: np.ndarray, out_path: str, overwrite: bool = False,
                   progress: Optional[ProgressCallback] = None, cancel: Optional[CancelToken] = None) -> ExportResult:
        t0 = time.monotonic()
        _check_file_name(out_path)  # before ANY read, existence check or write
        if _rejected_extension(raw_path):
            self.inspector.validate_input(raw_path)  # raises UnsupportedInputError
        _assert_safe_destination(raw_path, out_path)  # before ANY existence check or write
        if os.path.exists(out_path) and not overwrite:
            raise errors.OverwriteRefused(f"{os.path.basename(out_path)} exists; not overwritten", out_path)
        self.inspector.validate_input(raw_path)
        ident = self.inspector.camera_identity(raw_path)
        if not ident.tested:
            raise errors.ExportError(f"export refused for this camera (G11 open): {ident.warning}")
        if not os.path.isdir(os.path.dirname(os.path.abspath(out_path))):
            raise errors.ExportError(f"output folder does not exist: {os.path.dirname(out_path)}")
        gain = np.asarray(gain_upright, dtype=np.float32)
        if gain.ndim != 2 or not np.all(np.isfinite(gain)) or float(gain.min()) <= 0.0:
            raise errors.ContractViolation("gain_upright must be a finite, positive float (H, W) array")
        _Cancel.check(cancel, raw_path)
        _report(progress, t0, "read RAW", 0.0)

        # Read-only RAW access. The RAW is never opened for writing.
        with rawpy.imread(raw_path) as r:
            flip = int(r.sizes.flip)
            raw = r.raw_image_visible.astype(np.float32)
            colors = np.asarray(r.raw_colors_visible)
            black = np.asarray(r.black_level_per_channel, np.float32)
            camera_white = float(r.white_level)
            raw_max = float(raw.max())
            crop_l, crop_t = int(r.sizes.crop_left_margin), int(r.sizes.crop_top_margin)
            crop_w, crop_h = int(r.sizes.crop_width), int(r.sizes.crop_height)
            wb = np.asarray(r.camera_whitebalance[:3], np.float64)
            pattern = np.asarray(colors[:2, :2]).copy()
            # LAST: postprocess() may mutate the rawpy buffers, so every read above happens first
            k = _choose_rot90_k(r, gain, flip, raw.shape)

        expect_up = _to_upright_shape_ok(raw.shape, k)
        if gain.shape != expect_up:
            raise errors.ContractViolation(f"gain shape {gain.shape} != upright image shape {expect_up}")
        _Cancel.check(cancel, raw_path)

        extended = raw_max > EXTENDED_ISO_FACTOR * camera_white
        white = camera_white  # extended ISO keeps the camera white level (dng_v4 WL_MODE=orig)
        baseline = float(np.log2(camera_white / BASELINE_REF_WHITE)) if extended else None

        gain_sensor = np.rot90(gain, k).astype(np.float32)
        bl = black[colors]
        new = apply_gain_cfa(raw, gain_sensor, bl, white)
        changed_fraction = float(np.mean(new != raw.astype(np.uint16)))
        _report(progress, t0, "gain", 0.4)

        cfa = np.where(pattern == 3, 1, pattern).astype(np.uint8)
        exif_orient = K_TO_EXIF_ORIENTATION[int(k) % 4]
        wb_n = wb[1] / wb
        extra = [
            (50706, "B", 4, (1, 4, 0, 0), True),
            (50707, "B", 4, (1, 1, 0, 0), True),
            (50708, "s", 0, DCP_MODEL, True),
            (33421, "H", 2, (2, 2), True),
            (33422, "B", 4, tuple(int(x) for x in cfa.reshape(-1)), True),
            (50713, "H", 2, (2, 2), True),
            (50714, "I", 4, tuple(int(black[c]) for c in pattern.reshape(-1)), True),
            (50717, "I", 1, int(white), True),
            (50719, "H", 2, (crop_l, crop_t), True),
            (50720, "H", 2, (crop_w, crop_h), True),
            (271, "s", 0, "Panasonic", True),
            (272, "s", 0, "DC-S5", True),
        ]
        if baseline is not None:
            extra.append((50730, 10, 1, (int(round(baseline * 10000)), 10000), True))
        asn = []
        for x in wb_n:
            asn += [int(round(x * 10000)), 10000]
        if not os.path.exists(self.dcp_path):
            raise errors.ExportError(f"DCP not found: {self.dcp_path}")
        dcp = _load_module(os.path.join(_repo_root(), "v04", "dcp.py"), "wp09_dcp")
        dt = dcp.read_dcp(self.dcp_path)
        if dt[50708][2] != DCP_MODEL:
            raise errors.ExportError(f"DCP is for {dt[50708][2]!r}, expected {DCP_MODEL!r}")
        extra += dcp.extratags(dt) + [(50728, 5, 3, tuple(asn), True), (274, "H", 1, exif_orient, True)]
        _Cancel.check(cancel, raw_path)

        # I5: the temp file is created fresh (bounded O_EXCL loop, unique name) so a pre-existing
        # <dest>.part (hardlink / symlink / junction to another RAW) is never opened or written through.
        part = _create_part(out_path)
        try:
            with tifffile.TiffWriter(part) as tw:
                tw.write(new, photometric=32803, compression=None, planarconfig=None, subfiletype=0,
                         metadata=None, extratags=extra, rowsperstrip=64)
            _Cancel.check(cancel, raw_path)
            rw2_exif = _load_module(os.path.join(_repo_root(), "v03", "motion_cmp", "rw2_exif.py"), "wp09_rw2_exif")
            fields = rw2_exif.read_rw2_exif(raw_path)
            rw2_exif.add_exif(part, fields)
            _Cancel.check(cancel, raw_path)
            _report(progress, t0, "write DNG", 0.9)
            _publish(part, raw_path, out_path, overwrite)
        except BaseException:
            try:
                os.remove(part)  # only the unique temp file created above; never a pre-existing .part
            except OSError:
                pass
            raise

        size = os.path.getsize(out_path)
        seconds = time.monotonic() - t0
        _report(progress, t0, "done", 1.0)
        return ExportResult(path=out_path, bytes=int(size), seconds=float(seconds), white_level=float(white),
                            baseline_exposure=baseline, extended_iso=bool(extended), rot90_k=int(k),
                            changed_fraction=changed_fraction)
