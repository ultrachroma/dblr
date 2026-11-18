"""WP-02 region renderer: crop-only live preview, cancelable "Preview full", navigator thumbnail.

Implements app.contracts.region.RegionRenderer. Depends on other WPs only through app.contracts.
The GainLibrary is injected: Renderer(gain). Writes nothing to disk.
"""
import time
from typing import Optional

import cv2
import numpy as np

from app.contracts.datatypes import CancelToken, FrameArrays, Progress, ProgressCallback
from app.contracts.errors import ContractViolation, OperationCancelled
from app.contracts.params import GainParams, Rect
from app.contracts.region import RegionResult
from app.wp_core.bokeh import effective_keep

# Rows per band in render_full. Each band is computed with context_margin_px rows of overlap on interior sides.
DEFAULT_BAND_ROWS = 512
THUMBNAIL_MAX_SIDE = 1024


def _poll(cancel: Optional[CancelToken]) -> None:
    if cancel is not None and cancel.is_cancelled():
        raise OperationCancelled("render cancelled")


def resolve_keep(keep, bokeh, mask, protect):
    """The ONE keep helper shared by preview, Preview full and export (W30).

    protect <= 0 returns `keep` untouched (same object): the old code path, bit-identical gain. protect > 0 needs the bokeh
    map (never silently treated as 0): returns effective_keep(keep, bokeh, mask, protect). All arrays share one crop."""
    if not protect or float(protect) <= 0.0:
        return keep
    if bokeh is None:
        raise ContractViolation("bokeh protection is on but the bokeh map is not available")
    return effective_keep(keep, bokeh, mask, float(protect))


class Renderer:
    """RegionRenderer implementation. `gain` is any object satisfying app.contracts.core.GainLibrary."""

    def __init__(self, gain):
        self._gain = gain
        self.band_rows = DEFAULT_BAND_ROWS  # instance attribute; tests may lower it to stress band overlap

    # ---- validation -------------------------------------------------------------------------
    @staticmethod
    def _frame_shape(frame: FrameArrays, mask: np.ndarray):
        view = frame.view
        if view.ndim != 3 or view.shape[2] != 3:
            raise ContractViolation("view must be (H, W, 3)")
        H, W = view.shape[:2]
        if mask.shape != (H, W):
            raise ContractViolation(f"mask shape {mask.shape} does not match frame {(H, W)}")
        return H, W

    # ---- core: render one span of the frame --------------------------------------------------
    def _render_span(self, frame: FrameArrays, mask: np.ndarray, params: GainParams,
                     x0: int, y0: int, x1: int, y1: int, bokeh_protect: float = 0.0):
        """Render [x0, x1) x [y0, y1) (already clipped, non-empty) with context margin on every interior side.
        Returns (before, after, gain) cropped back to the span; before/after float32 (h, w, 3), gain float32 (h, w)."""
        H, W = frame.view.shape[:2]
        m = int(self._gain.context_margin_px(params))
        ax0, ay0 = max(0, x0 - m), max(0, y0 - m)
        ax1, ay1 = min(W, x1 + m), min(H, y1 + m)

        vs = np.asarray(frame.view[ay0:ay1, ax0:ax1], dtype=np.float32)
        mk = np.asarray(mask[ay0:ay1, ax0:ax1], dtype=np.float32)
        keep = np.asarray(frame.keep[ay0:ay1, ax0:ax1], dtype=np.float32)
        if bokeh_protect and bokeh_protect > 0:  # W30: same crop slices as keep; pointwise, so crop == full-frame cut
            b = None if frame.bokeh is None else frame.bokeh[ay0:ay1, ax0:ax1]
            keep = resolve_keep(keep, b, mk, bokeh_protect)
        vo = self._gain.blend(frame.mlwnet[ay0:ay1, ax0:ax1], frame.misc[ay0:ay1, ax0:ax1], mk)
        g_ctx = self._gain.gain_map(vs, vo, keep, mk, params)

        sy, sx = y0 - ay0, x0 - ax0
        h, w = y1 - y0, x1 - x0
        before = np.ascontiguousarray(vs[sy:sy + h, sx:sx + w], dtype=np.float32)
        gain = np.ascontiguousarray(np.asarray(g_ctx, dtype=np.float32)[sy:sy + h, sx:sx + w])
        after = np.asarray(self._gain.apply_gain_to_view(before, gain), dtype=np.float32)
        return before, after, gain

    # ---- RegionRenderer protocol -------------------------------------------------------------
    def render_region(self, frame: FrameArrays, mask: np.ndarray, params: GainParams, rect: Rect,
                      cancel: Optional[CancelToken] = None, bokeh_protect: float = 0.0) -> RegionResult:
        t0 = time.perf_counter()
        H, W = self._frame_shape(frame, mask)
        if rect.w <= 0 or rect.h <= 0:
            raise ContractViolation("empty rectangle")
        x0, y0 = max(0, rect.x), max(0, rect.y)
        x1, y1 = min(W, rect.x + rect.w), min(H, rect.y + rect.h)
        if x1 <= x0 or y1 <= y0:
            raise ContractViolation("rectangle lies outside the frame")
        _poll(cancel)
        before, after, gain = self._render_span(frame, mask, params, x0, y0, x1, y1, bokeh_protect)
        return RegionResult(rect=Rect(x0, y0, x1 - x0, y1 - y0), before=before, after=after, gain=gain,
                            seconds=time.perf_counter() - t0)

    def render_full(self, frame: FrameArrays, mask: np.ndarray, params: GainParams,
                    progress: Optional[ProgressCallback] = None, cancel: Optional[CancelToken] = None,
                    bokeh_protect: float = 0.0) -> RegionResult:
        t0 = time.perf_counter()
        H, W = self._frame_shape(frame, mask)
        band = max(1, int(self.band_rows))
        starts = list(range(0, H, band))
        n = len(starts)

        before_out = np.empty((H, W, 3), np.float32)
        after_out = np.empty((H, W, 3), np.float32)
        gain_out = np.empty((H, W), np.float32)

        if progress is not None:
            progress(Progress(stage="render", fraction=0.0, elapsed_s=0.0, message=f"band 0/{n}"))
        for i, r0 in enumerate(starts):
            _poll(cancel)
            r1 = min(H, r0 + band)
            b, a, g = self._render_span(frame, mask, params, 0, r0, W, r1, bokeh_protect)
            before_out[r0:r1] = b
            after_out[r0:r1] = a
            gain_out[r0:r1] = g
            if progress is not None:
                progress(Progress(stage="render", fraction=(i + 1) / n, elapsed_s=time.perf_counter() - t0,
                                  message=f"band {i + 1}/{n}"))
        return RegionResult(rect=Rect(0, 0, W, H), before=before_out, after=after_out, gain=gain_out,
                            seconds=time.perf_counter() - t0)

    def thumbnail(self, view: np.ndarray, max_long_side: int) -> np.ndarray:
        if not (1 <= int(max_long_side) <= THUMBNAIL_MAX_SIDE):
            raise ContractViolation(f"max_long_side must be in 1..{THUMBNAIL_MAX_SIDE}")
        v = np.asarray(view, dtype=np.float32)
        if v.ndim != 3 or v.shape[2] != 3:
            raise ContractViolation("view must be (H, W, 3)")
        h, w = v.shape[:2]
        long_side = max(h, w)
        if long_side <= max_long_side:
            return np.array(v, dtype=np.float32, copy=True)
        s = max_long_side / long_side
        if h >= w:
            nh, nw = int(max_long_side), max(1, int(round(w * s)))
        else:
            nw, nh = int(max_long_side), max(1, int(round(h * s)))
        out = cv2.resize(v, (nw, nh), interpolation=cv2.INTER_AREA)
        return np.asarray(out, dtype=np.float32)
