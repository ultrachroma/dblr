"""WP-03 mask engine contract: brush stamping, restore-to-default, default mask construction.

Convention: params.BrushSettings docstring (dab falloff and stroke rule). Mask float32 (H, W) 0..1, upright.
The overlay (colour, opacity, hide) is display-only and belongs to the UI (WP-10); it never changes the mask.
"""
from dataclasses import dataclass
from typing import Optional, Protocol, Tuple, runtime_checkable

import numpy as np

from .params import BrushStroke, Rect


@dataclass(frozen=True)
class MaskPatch:
    """Before/after pixels of the rectangle touched by ONE stroke (incl. feather). before/after: float32 (rect.h, rect.w),
    stored exactly (bit-exact undo/redo). nbytes = before.nbytes + after.nbytes (counted against the history cap)."""
    rect: Rect
    before: np.ndarray
    after: np.ndarray
    nbytes: int


@runtime_checkable
class MaskEngine(Protocol):

    def reset(self, default_mask: np.ndarray, current: Optional[np.ndarray] = None) -> None:
        """Load a frame. default_mask: the auto mask (float32 (H, W)). current: saved mask.npy, or None to start
        from a copy of default_mask. Both are copied; the engine owns its arrays."""
        ...

    @property
    def mask(self) -> np.ndarray:
        """Current mask, float32 (H, W). Callers must treat it as read-only."""
        ...

    @property
    def default_mask(self) -> np.ndarray:
        """The auto (default) mask used by BrushMode.RESTORE."""
        ...

    def stroke_rect(self, stroke: BrushStroke) -> Rect:
        """Bounding rect of all pixels the stroke can change (dab radius incl. feather), clipped to the mask.
        Empty Rect(…, 0, 0) if fully outside."""
        ...

    def apply_stroke(self, stroke: BrushStroke) -> Optional[MaskPatch]:
        """Apply one stroke in place and return its patch, or None if it changed no pixel.
        RESTORE: target = default_mask; opacity applies. Values stay in 0..1."""
        ...

    def apply_patch(self, patch: MaskPatch, direction: str) -> Rect:
        """direction 'undo' writes patch.before, 'redo' writes patch.after into patch.rect. Bit-exact. Returns rect."""
        ...

    @staticmethod
    def build_default(auto_mask: Optional[np.ndarray], shape: Tuple[int, int]) -> np.ndarray:
        """Default mask: auto_mask (copied, float32, clipped 0..1) if present, else all-zero (all MISC; spec 10:
        'start from the all-black default') of `shape`."""
        ...
