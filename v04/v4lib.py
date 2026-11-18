"""v04 shared helpers (2026-11-11, new file). Decode with a correct saturation level so highlight clipping is neutral,
float views (no 8-bit quantisation), out-of-gamut keep mask. Imports v01/deblur read-only."""
import os, sys, numpy as np, cv2
REPO = r"N:\projects-cx-2026\ULTRACHROMA_2026_DeBlur"; sys.path[:0] = [REPO + r"\v01"]
import deblur as D

def sat_level(r):
    """LibRaw white level, unless the visible data exceeds it (ISO 50 extended: 8447 vs data 12632):
    then the lowest per-colour plateau maximum, so all channels clip together (neutral, no magenta/yellow)."""
    white = float(r.white_level); raw = r.raw_image_visible; col = r.raw_colors_visible
    mx = float(raw.max())
    if mx <= white * 1.02: return white, 'white_level'
    per = [float(raw[col == c].max()) for c in np.unique(col)]
    return min(per), 'min_channel_max'

def decode_v4(path, demosaic="DHT"):
    import rawpy
    with rawpy.imread(path) as r:
        sat, why = sat_level(r)
        rgb = r.postprocess(output_bps=16, gamma=(1, 1), no_auto_bright=True, use_camera_wb=True, user_sat=int(round(sat)),
                            highlight_mode=rawpy.HighlightMode.Clip, output_color=rawpy.ColorSpace.ProPhoto,
                            demosaic_algorithm=getattr(rawpy.DemosaicAlgorithm, demosaic), median_filter_passes=0,
                            fbdd_noise_reduction=rawpy.FBDDNoiseReductionMode.Off)
        info = dict(libraw=".".join(map(str, rawpy.libraw_version)), demosaic=demosaic, highlight="Clip", user_sat=sat, sat_rule=why,
                    white=float(r.white_level), raw_max=float(r.raw_image_visible.max()), flip=int(r.sizes.flip))
    return rgb.astype(np.float32) / np.float32(65535.0), info

def exposure(M):
    return 0.5 / max(float(np.percentile(M @ D.PP_Y, 90)), 0.05)

def views(M, ex):
    """linear sRGB (unclipped) and encoded sRGB view (clipped 0..1, float32, RGB order)."""
    V = (M * ex) @ D.PP2SRGB.T
    return V.astype(np.float32), D.oetf(np.clip(V, 0, 1)).astype(np.float32)

def oog_keep(V, thr=-0.01, reach=24, feather=8):
    """1 = keep model gain, 0 = force G=1. Zero where any linear-sRGB channel < thr (hard clip changed model input),
    grown by the network reach so contour halos are excluded; smooth edge."""
    neg = (V.min(axis=2) < thr).astype(np.uint8)
    if not neg.any(): return np.ones(V.shape[:2], np.float32), 0.0
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach + 1, 2 * reach + 1))
    m = cv2.dilate(neg, k).astype(np.float32); m = cv2.GaussianBlur(m, (0, 0), feather)
    return np.clip(1 - m, 0, 1).astype(np.float32), float(neg.mean())
