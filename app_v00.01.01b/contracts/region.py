"""WP-02 region renderer contract: crop-only live preview and the cancelable "Preview full" render.

Implementations receive a core.GainLibrary instance in their constructor: `Renderer(gain: GainLibrary)`.
They never import WP-01; tests use their own GainLibrary (e.g. an adapter over app/fixtures/oracle_v04_gain.py).
"""
from dataclasses import dataclass
from typing import Optional, Protocol, runtime_checkable

import numpy as np

from .datatypes import CancelToken, FrameArrays, ProgressCallback
from .params import GainParams, Rect


@dataclass
class RegionResult:
    """rect: the rendered area (clipped to the frame). before, after: float32 (h, w, 3) encoded sRGB.
    gain: float32 (h, w). seconds: wall time of the render."""
    rect: Rect
    before: np.ndarray
    after: np.ndarray
    gain: np.ndarray
    seconds: float


@runtime_checkable
class RegionRenderer(Protocol):

    def render_region(self, frame: FrameArrays, mask: np.ndarray, params: GainParams, rect: Rect,
                      cancel: Optional[CancelToken] = None) -> RegionResult:
        """Render only `rect` (+ context margin from GainLibrary.context_margin_px, clipped at frame edges).
        Result G must equal the full-frame G inside rect within 1e-4 absolute. rect is clipped to the frame;
        an empty rect is a ContractViolation. Target: 1024 x 1024 inset at defaults in <= 0.5 s on the workstation CPU
        (target, to be MEASURED and reported)."""
        ...

    def render_full(self, frame: FrameArrays, mask: np.ndarray, params: GainParams,
                    progress: Optional[ProgressCallback] = None, cancel: Optional[CancelToken] = None) -> RegionResult:
        """Whole frame at native resolution ("Preview full", spec 4.4). Reports progress, polls cancel at least
        every 0.5 s, raises errors.OperationCancelled when cancelled. Writes nothing to disk.
        Time is an estimate (10-20 s) until MEASURED; report the measured time and peak RAM."""
        ...

    def thumbnail(self, view: np.ndarray, max_long_side: int) -> np.ndarray:
        """Navigator thumbnail: area-downscaled encoded sRGB float32, long side <= max_long_side (<= 1024), aspect kept."""
        ...
