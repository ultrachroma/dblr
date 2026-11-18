"""WP-03 mask engine: brush stamping, restore-to-default, default mask construction.

Pixel convention: pixel (column j, row i) has its centre at (j + 0.5, i + 0.5) in image coordinates.

Stroke rule (params.BrushSettings): r = size_px / 2, r_in = max(r - feather_px, 0).
coverage(d) = 1 for d <= r_in, 1 - smoothstep((d - r_in) / (r - r_in)) for r_in < d < r, 0 for d >= r.
Per-pixel coverage C of one stroke = MAX over its dabs. Dabs are spaced <= max(1, size_px / 8) along the
polyline; in the limit of dense spacing the max over dabs equals coverage(distance to the polyline), which is
what this engine computes exactly (see docs/wp/CONTRACT_CHANGES.md CCR-WP-03-1).
m_new = m_old + (target - m_old) * opacity * C, evaluated as (1 - a) * m_old + a * target with a = opacity * C
(algebraically identical; exact at a = 1, so a hard full-opacity core equals the target bit-exactly).

All work is confined to the stroke rectangle; no full-frame temporaries are created per stroke.
"""
import math
from typing import Optional, Tuple

import numpy as np

from app.contracts.mask import MaskPatch
from app.contracts.params import BrushMode, BrushSettings, BrushStroke, Rect


def _clip01(a: np.ndarray) -> np.ndarray:
    return np.clip(a, 0.0, 1.0)


def _validate_settings(s: BrushSettings) -> None:
    if not (s.size_px > 0):
        raise ValueError("size_px must be > 0")
    if not (s.feather_px >= 0):
        raise ValueError("feather_px must be >= 0")
    if not (0.0 <= s.opacity <= 1.0):
        raise ValueError("opacity must be in [0, 1]")
    if not (0.0 <= s.gray_value <= 1.0):
        raise ValueError("gray_value must be in [0, 1]")


class NumpyMaskEngine:
    """Implements app.contracts.mask.MaskEngine on float32 (H, W) arrays."""

    def __init__(self) -> None:
        self._default: Optional[np.ndarray] = None
        self._mask: Optional[np.ndarray] = None

    # ----- frame loading -------------------------------------------------
    def reset(self, default_mask: np.ndarray, current: Optional[np.ndarray] = None) -> None:
        default = np.array(default_mask, dtype=np.float32, copy=True)
        if default.ndim != 2:
            raise ValueError("default_mask must be 2-D (H, W)")
        if current is None:
            mask = default.copy()
        else:
            mask = np.array(current, dtype=np.float32, copy=True)
            if mask.shape != default.shape:
                raise ValueError("current mask shape must match default_mask")
        self._default = _clip01(default).astype(np.float32, copy=False)
        self._mask = _clip01(mask).astype(np.float32, copy=False)

    @property
    def mask(self) -> np.ndarray:
        self._require_loaded()
        view = self._mask.view()
        view.flags.writeable = False
        return view

    @property
    def default_mask(self) -> np.ndarray:
        self._require_loaded()
        view = self._default.view()
        view.flags.writeable = False
        return view

    def _require_loaded(self) -> None:
        if self._mask is None or self._default is None:
            raise RuntimeError("reset() must be called before use")

    # ----- geometry ------------------------------------------------------
    def _bounds(self, stroke: BrushStroke) -> Tuple[float, float, float, float, float]:
        xs = [float(p[0]) for p in stroke.points]
        ys = [float(p[1]) for p in stroke.points]
        r = stroke.settings.size_px / 2.0
        return min(xs) - r, min(ys) - r, max(xs) + r, max(ys) + r, r

    def _rect_from_bounds(self, x0: float, y0: float, x1: float, y1: float) -> Rect:
        H, W = self._mask.shape
        ix0 = max(int(math.floor(x0)), 0)
        iy0 = max(int(math.floor(y0)), 0)
        ix1 = min(int(math.ceil(x1)), W)
        iy1 = min(int(math.ceil(y1)), H)
        if ix1 <= ix0 or iy1 <= iy0:
            return Rect(0, 0, 0, 0)
        return Rect(ix0, iy0, ix1 - ix0, iy1 - iy0)

    def stroke_rect(self, stroke: BrushStroke) -> Rect:
        self._require_loaded()
        if not stroke.points:
            raise ValueError("stroke has no points")
        _validate_settings(stroke.settings)
        x0, y0, x1, y1, _ = self._bounds(stroke)
        return self._rect_from_bounds(x0, y0, x1, y1)

    @staticmethod
    def _segments(stroke: BrushStroke):
        pts = [(float(x), float(y)) for x, y in stroke.points]
        if len(pts) == 1:
            return [(pts[0], pts[0])]
        return list(zip(pts[:-1], pts[1:]))

    def _coverage(self, stroke: BrushStroke, rect: Rect) -> np.ndarray:
        """Coverage C over rect (float64, rect-sized). Max over dabs == coverage of min distance to polyline."""
        s = stroke.settings
        r = s.size_px / 2.0
        r_in = max(r - s.feather_px, 0.0)
        # Distance to polyline, rect-sized; each segment only touches its own expanded bbox.
        dist = np.full((rect.h, rect.w), np.inf, dtype=np.float64)
        cols = np.arange(rect.w, dtype=np.float64) + rect.x + 0.5
        rows = np.arange(rect.h, dtype=np.float64) + rect.y + 0.5
        for (ax, ay), (bx, by) in self._segments(stroke):
            sx0 = max(int(math.floor(min(ax, bx) - r)) - rect.x, 0)
            sx1 = min(int(math.ceil(max(ax, bx) + r)) - rect.x, rect.w)
            sy0 = max(int(math.floor(min(ay, by) - r)) - rect.y, 0)
            sy1 = min(int(math.ceil(max(ay, by) + r)) - rect.y, rect.h)
            if sx1 <= sx0 or sy1 <= sy0:
                continue
            px = cols[sx0:sx1][None, :]
            py = rows[sy0:sy1][:, None]
            dx, dy = bx - ax, by - ay
            l2 = dx * dx + dy * dy
            if l2 > 0.0:
                t = np.clip(((px - ax) * dx + (py - ay) * dy) / l2, 0.0, 1.0)
                cx = ax + t * dx
                cy = ay + t * dy
            else:
                cx = np.full_like(px, ax)
                cy = np.full_like(py, ay)
            d = np.hypot(px - cx, py - cy)
            np.minimum(dist[sy0:sy1, sx0:sx1], d, out=dist[sy0:sy1, sx0:sx1])

        cov = np.zeros_like(dist)
        inside = dist <= r_in
        cov[inside] = 1.0
        if r > r_in:
            ring = (~inside) & (dist < r)
            t = (dist[ring] - r_in) / (r - r_in)
            cov[ring] = 1.0 - t * t * (3.0 - 2.0 * t)
        return cov

    def _target(self, mode: BrushMode, s: BrushSettings, rect: Rect) -> np.ndarray | float:
        if mode is BrushMode.WHITE:
            return 1.0
        if mode is BrushMode.BLACK:
            return 0.0
        if mode is BrushMode.GRAY:
            return float(s.gray_value)
        if mode is BrushMode.RESTORE:
            return self._default[rect.y:rect.y + rect.h, rect.x:rect.x + rect.w].astype(np.float64)
        raise ValueError(f"unknown brush mode: {mode!r}")

    # ----- editing -------------------------------------------------------
    def apply_stroke(self, stroke: BrushStroke) -> Optional[MaskPatch]:
        self._require_loaded()
        if not stroke.points:
            raise ValueError("stroke has no points")
        s = stroke.settings
        _validate_settings(s)
        rect = self.stroke_rect(stroke)
        if rect.w == 0 or rect.h == 0:
            return None
        cov = self._coverage(stroke, rect)
        a = cov * float(s.opacity)
        if not np.any(a > 0.0):
            return None
        region = self._mask[rect.y:rect.y + rect.h, rect.x:rect.x + rect.w]
        before = region.copy()
        target = self._target(stroke.mode, s, rect)
        old = before.astype(np.float64)
        new = (1.0 - a) * old + a * target
        after = _clip01(new).astype(np.float32)
        if np.array_equal(before, after):
            return None
        region[...] = after
        return MaskPatch(rect=rect, before=before, after=after, nbytes=before.nbytes + after.nbytes)

    def apply_patch(self, patch: MaskPatch, direction: str) -> Rect:
        self._require_loaded()
        if direction == "undo":
            data = patch.before
        elif direction == "redo":
            data = patch.after
        else:
            raise ValueError("direction must be 'undo' or 'redo'")
        r = patch.rect
        H, W = self._mask.shape
        if r.x < 0 or r.y < 0 or r.x + r.w > W or r.y + r.h > H:
            raise ValueError("patch rect outside mask")
        if data.shape != (r.h, r.w):
            raise ValueError("patch data shape does not match rect")
        self._mask[r.y:r.y + r.h, r.x:r.x + r.w] = data
        return r

    @staticmethod
    def build_default(auto_mask: Optional[np.ndarray], shape: Tuple[int, int]) -> np.ndarray:
        if auto_mask is None:
            return np.zeros(shape, dtype=np.float32)
        arr = np.array(auto_mask, dtype=np.float32, copy=True)
        if arr.shape != tuple(shape):
            raise ValueError("auto_mask shape does not match shape")
        return _clip01(arr).astype(np.float32)
