"""TEST ORACLE ONLY (planner-owned, read-only). Not app code; never import it from app\\wp_* implementation modules.

Verbatim extraction of the gain-map math in v04/dng_v4.py main() (2026-11-11), with the hard-coded constants turned
into keyword arguments whose defaults are the v04 values. Used by WP-01 / WP-02 / WP-09 tests as the reference.
eotf comes from v01/deblur.py (read-only import, numpy + cv2 only), exactly as dng_v4 does via v02/v2lib.

v04 line mapping (dng_v4.py main):
  ss,so = eotf(clip(view)).sum(2) ; G = so/ss where ss>1e-6 else 1
  hi = max(vs.max(2), vo.max(2)); wh = clip((hi-0.93)/(0.985-0.93)); lum = vs.mean(2); wl = clip((lum-0.03)/(0.10-0.03))
  G = 1+(G-1)*(1-wh)*wl ; keep ; clip(1/3.5,3.5) ; detail-only (sigma 48) ; clip ; amount scaling (only if strength!=1 or face given)
"""
import os
import sys

import cv2
import numpy as np

_REPO = os.environ.get("DEBLUR_REPO_ROOT", r"N:\projects-cx-2026\ULTRACHROMA_2026_DeBlur")
if _REPO + r"\v01" not in sys.path:
    sys.path.insert(0, _REPO + r"\v01")
import deblur as _D  # noqa: E402  (v01, read-only)

eotf = _D.eotf
oetf = _D.oetf


def v04_gain(view_src, view_out, keep=None, strength=1.0, face_strength=None, face_mask=None,
             sigma=48.0, cap=3.5, hl=(0.93, 0.985), sh=(0.03, 0.10), v04_skip_amount_at_one=True):
    """Return G float32 (H, W). face_mask: float32 0..1 (v04 used png/255). Arguments mirror dng_v4 CLI/env.
    v04_skip_amount_at_one=True reproduces v04 exactly (amount step skipped when strength==1 and no face_strength)."""
    vs = np.asarray(view_src, np.float32); vo = np.asarray(view_out, np.float32)
    ls = eotf(np.clip(vs, 0, 1)).astype(np.float32); lo = eotf(np.clip(vo, 0, 1)).astype(np.float32)
    ss, so = ls.sum(2), lo.sum(2)
    G = np.where(ss > 1e-6, so / np.maximum(ss, 1e-6), 1.0).astype(np.float32)
    hi = np.maximum(vs.max(2), vo.max(2)); wh = np.clip((hi - hl[0]) / (hl[1] - hl[0]), 0, 1)
    lum = vs.mean(2); wl = np.clip((lum - sh[0]) / (sh[1] - sh[0]), 0, 1)
    G = 1 + (G - 1) * (1 - wh) * wl
    if keep is not None:
        kw = np.asarray(keep, np.float32); G = 1 + (G - 1) * kw
    G = np.clip(G, 1 / cap, cap)
    if sigma > 0:
        lg = np.log(G); G = np.exp(lg - cv2.GaussianBlur(lg, (0, 0), sigma)).astype(np.float32); G = np.clip(G, 1 / cap, cap)
    if (not v04_skip_amount_at_one) or strength != 1.0 or face_strength is not None:
        sm = np.full(G.shape, strength, np.float32)
        if face_strength is not None and face_mask is not None:
            fw = np.asarray(face_mask, np.float32); sm = face_strength * fw + strength * (1 - fw)
        G = np.exp(np.log(np.clip(G, 1 / cap, cap)) * sm).astype(np.float32)
    return G.astype(np.float32)


def v04_blend(mlwnet, misc, w):
    """chain_v4: hy = w[...,None]*ml + (1-w[...,None])*mi (float32), then saved as float16."""
    w = np.asarray(w, np.float32)[..., None]
    return w * np.asarray(mlwnet, np.float32) + (1 - w) * np.asarray(misc, np.float32)
