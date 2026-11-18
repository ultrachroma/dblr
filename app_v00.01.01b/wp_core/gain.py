"""WP-01 core gain library: CoreGainLibrary implements app.contracts.core.GainLibrary.

Pure functions on arrays: no I/O, no globals, no GPU, deterministic. Steps follow the EXACT ORDER in
app/contracts/core.py (= v04 dng_v4.py). Inputs may be float16 or float32 (incl. read-only memmaps);
all arithmetic is float32; outputs are float32. Per-pixel passes run in row strips so no full-size
float64 or large temporaries are created; the only full-frame float32 buffers are the outputs and the
log-gain used by the detail (Gaussian) step.
"""
import math

import cv2
import numpy as np

from app.contracts.errors import ContractViolation
from app.contracts.params import GainParams

_F32 = np.float32
_STRIP_BYTES = 32 * 1024 * 1024  # budget for one row strip of a float32 (H, W, 3) temporary


def _check_array(name, arr, ndim):
    if not isinstance(arr, np.ndarray):
        raise ContractViolation(f"{name} must be a numpy array, got {type(arr).__name__}")
    if arr.dtype not in (np.float16, np.float32):
        raise ContractViolation(f"{name} dtype must be float16 or float32, got {arr.dtype}")
    if arr.ndim != ndim:
        raise ContractViolation(f"{name} must have {ndim} dimensions, got shape {arr.shape}")
    if ndim == 3 and arr.shape[2] != 3:
        raise ContractViolation(f"{name} must have 3 colour channels, got shape {arr.shape}")


def _check_same_hw(name, arr, hw):
    if arr.shape[:2] != hw:
        raise ContractViolation(f"{name} shape {arr.shape[:2]} does not match frame {hw}")


def _validate_params(p):
    if not isinstance(p, GainParams):
        raise ContractViolation(f"params must be GainParams, got {type(p).__name__}")
    for name in ("overall_amount", "face_amount"):
        v = getattr(p, name)
        if not (math.isfinite(v) and v >= 0):
            raise ContractViolation(f"{name} must be a finite number >= 0, got {v}")
    if not (math.isfinite(p.detail_sigma_px) and p.detail_sigma_px >= 0):
        raise ContractViolation(f"detail_sigma_px must be a finite number >= 0, got {p.detail_sigma_px}")
    if not (math.isfinite(p.gain_cap) and p.gain_cap > 1):
        raise ContractViolation(f"gain_cap must be a finite number > 1, got {p.gain_cap}")
    if not p.highlight_fade_start < p.highlight_fade_end:
        raise ContractViolation(
            f"highlight fade start must be < end, got {p.highlight_fade_start} >= {p.highlight_fade_end}")
    if not p.shadow_fade_start < p.shadow_fade_end:
        raise ContractViolation(
            f"shadow fade start must be < end, got {p.shadow_fade_start} >= {p.shadow_fade_end}")


def _strip_rows(width):
    """Rows per strip so one float32 (rows, W, 3) temporary stays within _STRIP_BYTES."""
    return max(1, _STRIP_BYTES // (width * 3 * 4))


def _eotf(x):
    """v01 eotf on an already clipped float32 array (same expression, float32 constants)."""
    lin = x / _F32(12.92)
    pw = np.power((x + _F32(0.055)) / _F32(1.055), _F32(2.4))
    return np.where(x <= _F32(0.04045), lin, pw).astype(_F32, copy=False)


def _oetf(x):
    """v01 oetf on an already clipped float32 array."""
    lin = _F32(12.92) * x
    pw = _F32(1.055) * np.power(x, _F32(1.0 / 2.4)) - _F32(0.055)
    return np.where(x <= _F32(0.0031308), lin, pw).astype(_F32, copy=False)


def _pointwise_gain(vs16, vo16, keep16, p):
    """Steps 1-5 of core.py for one row strip. Pointwise, so strips give identical values to the full frame."""
    vs = np.asarray(vs16, dtype=_F32)
    vo = np.asarray(vo16, dtype=_F32)
    ls = _eotf(np.clip(vs, _F32(0), _F32(1)))
    lo = _eotf(np.clip(vo, _F32(0), _F32(1)))
    ss = ls.sum(axis=2, dtype=_F32)
    so = lo.sum(axis=2, dtype=_F32)
    # step 2
    G = np.where(ss > _F32(1e-6), so / np.maximum(ss, _F32(1e-6)), _F32(1.0)).astype(_F32, copy=False)
    # step 3
    hl0, hl1 = p.highlight_fade_start, p.highlight_fade_end
    sh0, sh1 = p.shadow_fade_start, p.shadow_fade_end
    hi = np.maximum(vs.max(axis=2), vo.max(axis=2))
    wh = np.clip((hi - _F32(hl0)) / _F32(hl1 - hl0), _F32(0), _F32(1))
    lum = vs.mean(axis=2, dtype=_F32)
    wl = np.clip((lum - _F32(sh0)) / _F32(sh1 - sh0), _F32(0), _F32(1))
    G = _F32(1.0) + (G - _F32(1.0)) * (_F32(1.0) - wh) * wl
    # step 4
    kw = np.asarray(keep16, dtype=_F32)
    G = _F32(1.0) + (G - _F32(1.0)) * kw
    # step 5
    cap = p.gain_cap
    return np.clip(G, _F32(1.0 / cap), _F32(cap)).astype(_F32, copy=False)


class CoreGainLibrary:
    """Implements app.contracts.core.GainLibrary (see that module for the formulas)."""

    def blend(self, mlwnet, misc, mask):
        _check_array("mlwnet", mlwnet, 3)
        _check_array("misc", misc, 3)
        _check_array("mask", mask, 2)
        if mlwnet.shape != misc.shape:
            raise ContractViolation(f"mlwnet shape {mlwnet.shape} != misc shape {misc.shape}")
        hw = mlwnet.shape[:2]
        _check_same_hw("mask", mask, hw)
        H, W = hw
        out = np.empty((H, W, 3), dtype=_F32)
        step = _strip_rows(W)
        for r0 in range(0, H, step):
            r1 = min(H, r0 + step)
            w = np.asarray(mask[r0:r1], dtype=_F32)[..., None]
            ml = np.asarray(mlwnet[r0:r1], dtype=_F32)
            mi = np.asarray(misc[r0:r1], dtype=_F32)
            out[r0:r1] = w * ml + (_F32(1.0) - w) * mi
        return out

    def gain_map(self, view_src, view_out, keep, mask, params):
        _validate_params(params)
        _check_array("view_src", view_src, 3)
        _check_array("view_out", view_out, 3)
        _check_array("keep", keep, 2)
        _check_array("mask", mask, 2)
        if view_src.shape != view_out.shape:
            raise ContractViolation(f"view_src shape {view_src.shape} != view_out shape {view_out.shape}")
        hw = view_src.shape[:2]
        _check_same_hw("keep", keep, hw)
        _check_same_hw("mask", mask, hw)
        H, W = hw
        cap = params.gain_cap
        step = _strip_rows(W)

        # steps 1-5, row strips
        G = np.empty((H, W), dtype=_F32)
        for r0 in range(0, H, step):
            r1 = min(H, r0 + step)
            G[r0:r1] = _pointwise_gain(view_src[r0:r1], view_out[r0:r1], keep[r0:r1], params)

        # step 6: detail-only gain (OpenCV GaussianBlur, auto kernel, BORDER_REFLECT_101)
        sigma = params.detail_sigma_px
        if sigma > 0:
            lg = np.log(G)
            blur = cv2.GaussianBlur(lg, (0, 0), sigma)
            G = np.exp(lg - blur).astype(_F32, copy=False)
            del lg, blur
            G = np.clip(G, _F32(1.0 / cap), _F32(cap)).astype(_F32, copy=False)

        # step 7: scale non-default amounts by mask; skip when both amounts are exactly 1.0
        ov = _F32(params.overall_amount)
        fa = _F32(params.face_amount)
        # At the exact default, step 7 is the identity; skip its log/exp round-trip.
        if params.overall_amount == 1.0 and params.face_amount == 1.0:
            return G
        lo_c, hi_c = _F32(1.0 / cap), _F32(cap)
        for r0 in range(0, H, step):
            r1 = min(H, r0 + step)
            m = np.asarray(mask[r0:r1], dtype=_F32)
            s = fa * m + ov * (_F32(1.0) - m)
            G[r0:r1] = np.exp(np.log(np.clip(G[r0:r1], lo_c, hi_c)) * s).astype(_F32, copy=False)
        return G

    def context_margin_px(self, params):
        """Margin (px) a crop needs on each interior side for crop G == full-frame G within 1e-4.

        Steps 1-5 and 7 are pointwise; only step 6 spreads information. OpenCV GaussianBlur with ksize (0, 0)
        and float32 input uses ksize = round(8 * sigma + 1) forced odd (4 sigma either side), so the kernel
        radius is ksize // 2. A crop padded by that radius on every interior side reproduces the full-frame
        blur exactly inside the crop. margin = ksize // 2, 0 when sigma == 0.
        """
        _validate_params(params)
        sigma = params.detail_sigma_px
        if sigma <= 0:
            return 0
        ksize = int(round(sigma * 4 * 2 + 1)) | 1
        return ksize // 2

    def apply_gain_to_view(self, view_src, gain):
        _check_array("view_src", view_src, 3)
        _check_array("gain", gain, 2)
        _check_same_hw("gain", gain, view_src.shape[:2])
        H, W = view_src.shape[:2]
        out = np.empty((H, W, 3), dtype=_F32)
        step = _strip_rows(W)
        for r0 in range(0, H, step):
            r1 = min(H, r0 + step)
            lin = _eotf(np.clip(np.asarray(view_src[r0:r1], dtype=_F32), _F32(0), _F32(1)))
            g = np.asarray(gain[r0:r1], dtype=_F32)[..., None]
            out[r0:r1] = _oetf(np.clip(lin * g, _F32(0), _F32(1)))
        return out
