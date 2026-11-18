"""V0101B-W26 bokeh core: out-of-focus weight map and the protected keep helper.

Ported (copied, not imported) from v01/deblur.py: smoothstep (l.137-139), sharp_map and
auto_mask_rel (l.219-241). Pure numpy/cv2, no I/O. Inputs are plain arrays and floats.
"""
import cv2
import numpy as np

# Same luma weights as v01/deblur.py:38 (SRGB_Y).
SRGB_Y = np.array([0.2126729, 0.7151522, 0.0721750], np.float32)


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def sharp_map(luma_enc):
    """Per-pixel local edge-sharpness ratio r (fine/coarse gradient, smoothed) and edge confidence, full-res."""
    h, w = luma_enc.shape
    s = 2
    small = cv2.resize(luma_enc, (w // s, h // s), interpolation=cv2.INTER_AREA)

    def gmag(sig):
        g = cv2.GaussianBlur(small, (0, 0), sig)
        return np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)) * sig
    fine, coarse = gmag(1.5), gmag(6.0)
    win = 40
    S_f = cv2.GaussianBlur(fine, (0, 0), win)
    S_c = cv2.GaussianBlur(coarse, (0, 0), win)
    ratio = S_f / (S_c + 1e-6)
    floor = np.percentile(S_c, 20)
    conf = np.clip((S_c - 1.5 * floor) / (3.0 * floor + 1e-6), 0, 1)
    num = cv2.GaussianBlur(ratio * conf, (0, 0), 90)
    den = cv2.GaussianBlur(conf, (0, 0), 90)
    r = np.where(conf > 0.2, ratio, num / (den + 1e-6))
    r = cv2.GaussianBlur(r.astype(np.float32), (0, 0), 12)
    return (cv2.resize(r, (w, h), interpolation=cv2.INTER_CUBIC).astype(np.float32),
            cv2.resize(conf, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32))


def auto_mask_rel(luma_enc, lo=0.55, hi=0.80):
    """Self-calibrating bokeh mask: 1 = in focus relative to this image's own in-focus level."""
    r, conf = sharp_map(luma_enc)
    sel = conf > 0.5
    ref = np.percentile(r[sel], 90) if sel.sum() > 1000 else np.percentile(r, 90)
    m = smoothstep(lo, hi, r / max(ref, 1e-6)).astype(np.float32)
    return cv2.GaussianBlur(m, (0, 0), 8).astype(np.float32)


def bokeh_weight(view_rgb_float):
    """Bokeh weight b = 1 - auto_mask_rel, shape (H, W), float16.

    view_rgb_float: encoded (display) RGB, float, shape (H, W, 3), values nominally in 0..1.
    """
    rgb = np.asarray(view_rgb_float, dtype=np.float32)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("view_rgb_float must have shape (H, W, 3)")
    luma = (rgb @ SRGB_Y).astype(np.float32)
    b = 1.0 - auto_mask_rel(luma)
    return np.clip(b, 0.0, 1.0).astype(np.float16)


def effective_keep(keep, bokeh, mask, protect):
    """keep_eff = keep * (1 - protect * b * (1 - mask)), float32, clipped to 0..1.

    protect = 0 returns keep unchanged (exact). mask = 1 (white face mask) is never protected.
    """
    if not (0.0 <= float(protect) <= 1.0):
        raise ValueError("protect must be in 0..1")
    k = np.asarray(keep, dtype=np.float32)
    b = np.asarray(bokeh, dtype=np.float32)
    m = np.asarray(mask, dtype=np.float32)
    if not (k.shape == b.shape == m.shape):
        raise ValueError("keep, bokeh and mask must share a shape")
    out = k * (1.0 - np.float32(protect) * b * (1.0 - m))
    return np.clip(out, 0.0, 1.0).astype(np.float32)
