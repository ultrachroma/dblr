"""WP-09 RAW metadata + DNG export contract (spec 8, 10 non-DC-S5 warning, 1 input formats).

Exporter wraps v04/dng_v4.py logic (read-only reuse) with parameters exposed instead of env vars:
 - gain arrives precomputed and UPRIGHT (from core.GainLibrary.gain_map); the exporter maps it to sensor orientation
   (rot90 k chosen so the result matches v04 for both orientations), applies it to the black-subtracted CFA
   exactly as dng_v4 (saturated pixels keep their value, never exceed white, round to uint16).
 - DNG 1.4, embedded Adobe Standard DCP data (DCP path from config; v04 default
   C:\\ProgramData\\Adobe\\CameraRaw\\CameraProfiles\\Adobe Standard\\Panasonic DC-S5 Adobe Standard.dcp), Make/Model, EXIF.
 - NO XMP / develop defaults embedded (spec 13.6: plain DNG accepted for v1) == dng_v4 with NO_XMP=1.
 - Extended ISO: if raw max > 1.02 * camera white level, keep camera white level and write BaselineExposure =
   log2(camera_white / 16383) computed per frame (8401: -0.9557). Normal frames untouched (== WL_MODE=orig).
 - Writes <out>.part then os.replace; never overwrites without overwrite=True; never opens the RAW for writing.
"""
from dataclasses import dataclass
from typing import Optional, Protocol, runtime_checkable

import numpy as np

from .datatypes import CancelToken, ProgressCallback
from .params import GainParams


@dataclass(frozen=True)
class CameraIdentity:
    """make/model from EXIF. tested: (make, model) == conventions.TESTED_CAMERA. warning: USER text when not tested."""
    make: str
    model: str
    tested: bool
    warning: str


@dataclass(frozen=True)
class WhiteLevelInfo:
    camera_white: float
    raw_max: float
    extended_iso: bool
    baseline_exposure: Optional[float]


@dataclass(frozen=True)
class ExportResult:
    path: str
    bytes: int
    seconds: float
    white_level: float
    baseline_exposure: Optional[float]
    extended_iso: bool
    rot90_k: int
    changed_fraction: float


@runtime_checkable
class RawInspector(Protocol):

    def validate_input(self, raw_path: str) -> None:
        """Raise errors.UnsupportedInputError for DNG/JPEG/TIFF/PNG or unreadable files. RAW-only (spec 1)."""
        ...

    def camera_identity(self, raw_path: str) -> CameraIdentity: ...

    def white_level_info(self, raw_path: str) -> WhiteLevelInfo: ...


@runtime_checkable
class Exporter(Protocol):

    def default_filename(self, raw_stem: str, params: GainParams, bokeh_protect: float = 0.0) -> str:
        """conventions.DNG_NAME_TEMPLATE with overall_amount and face_amount formatted with :g,
        e.g. _S5_8882_hybrid_v4_a0.6_f0.8.dng. Other values are not in the name (spec 8).
        W25: optional keyword bokeh_protect (default 0.0); > 0 appends conventions.DNG_NAME_BOKEH_SUFFIX before
        ".dng" (..._f0.8_b0.75.dng); 0 gives the v1 name. Implementations accept it; v1 fakes may ignore it."""
        ...

    def export_dng(self, raw_path: str, gain_upright: np.ndarray, out_path: str, overwrite: bool = False,
                   progress: Optional[ProgressCallback] = None, cancel: Optional[CancelToken] = None) -> ExportResult:
        """gain_upright: float32 (H, W) matching the decoded upright view shape. Raises errors.OverwriteRefused,
        errors.ExportError, errors.OperationCancelled (no partial file left)."""
        ...
