"""Shared value types and callback signatures. Data only, no logic."""
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Protocol, Tuple, runtime_checkable

import numpy as np


@dataclass
class FrameArrays:
    """The saved per-frame arrays (see conventions.FRAME_FILES). Arrays may be np.memmap (read-only).
    view, mlwnet, misc: float16 (H, W, 3) encoded sRGB. keep: float16 (H, W). auto_mask: float32 (H, W) or None
    (None only for synthetic tests; real frames always have one). decode_info: parsed decode_info.json."""
    view: np.ndarray
    mlwnet: np.ndarray
    misc: np.ndarray
    keep: np.ndarray
    auto_mask: Optional[np.ndarray]
    decode_info: Dict[str, Any]
    bokeh: Optional[np.ndarray] = None   # W25: float16 (H, W) bokeh weight 0..1 (1 = bokeh); None on frames without bokeh.npy


@dataclass(frozen=True)
class Progress:
    """Progress report. stage: short label shown to USER (e.g. "decode", "MLWNet", "render").
    fraction: 0..1, or None when indeterminate. elapsed_s: seconds since the operation started."""
    stage: str
    fraction: Optional[float]
    elapsed_s: float
    message: str = ""


ProgressCallback = Callable[[Progress], None]


@runtime_checkable
class CancelToken(Protocol):
    """Cooperative cancel flag. Long operations poll it at least every 0.5 s and raise errors.OperationCancelled."""

    def is_cancelled(self) -> bool:
        """True once cancel was requested."""
        ...


@dataclass(frozen=True)
class FaceInfo:
    """One detected face (<frame>/faces.json, W25). Coordinates are UPRIGHT image pixels, floats.
    box / window: (x0, y0, x1, y1) half-open; window = the square parse window used for this face (clipped to the frame).
    rel_size: box area / largest passed box area (1.0 for the largest). enabled: part of the current auto mask.
    source: 'auto' (detector) or 'click' (click-to-add). index: stable id, also the crop file number
    (faces/face_<index>.npy). parsed: False if no skin component was found (crop absent)."""
    index: int
    box: Tuple[float, float, float, float]
    score: float
    rel_size: float
    enabled: bool
    source: str
    window: Tuple[int, int, int, int]
    parsed: bool = True
