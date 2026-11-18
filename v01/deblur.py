#!/usr/bin/env python
"""Motion-deblur tool for photographic masters (RW2 / TIFF / PNG).

Principle: the model sees a derived copy; the linear wide-gamut master only
receives a bounded multiplicative gain where the model changed luminance.
Outside the weight map the output equals the source master exactly.

Outputs (never overwrites the source):
  <name>_deblur.tif        16-bit TIFF, ProPhoto primaries, gamma 1.8, ICC embedded
  <name>_deblur.exr        32-bit float EXR, linear ProPhoto, headroom/negatives kept
  <name>_detail.exr        32-bit float EXR, signed change (output - source), linear
  <name>_mask.png / _weight.png   16-bit debug maps (bokeh mask, final weight)
  <name>_report.json       settings + measurements

Working unit: linear ProPhoto (D50), 1.0 ~= camera white level (see decode()).
"""
import argparse, json, os, struct, subprocess, sys, time
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
EXIFTOOL = os.path.join(HERE, "tools", "exiftool", "exiftool.exe")
DEFAULT_WEIGHTS = os.path.join(HERE, "weights", "NAFNet-GoPro-width64.pth")

# ProPhoto (ROMM) -> XYZ D50 colorants as stored in ICC profiles
PP_XYZ = np.array([[0.7977, 0.1352, 0.0313],
                   [0.2880, 0.7119, 0.0001],
                   [0.0000, 0.0000, 0.8249]], np.float64)
PP_Y = PP_XYZ[1].astype(np.float32)
# Bradford D50 -> D65 then XYZ -> linear sRGB
_BRAD = np.array([[0.9555766, -0.0230393, 0.0631636],
                  [-0.0282895, 1.0099416, 0.0210077],
                  [0.0122982, -0.0204830, 1.3299098]], np.float64)
_XYZ2SRGB = np.array([[3.2404542, -1.5371385, -0.4985314],
                      [-0.9692660, 1.8760108, 0.0415560],
                      [0.0556434, -0.2040259, 1.0572252]], np.float64)
PP2SRGB = (_XYZ2SRGB @ _BRAD @ PP_XYZ).astype(np.float32)
SRGB_Y = np.array([0.2126729, 0.7151522, 0.0721750], np.float32)
KNEE = 0.8
TIFF_GAMMA = 1.8


# ------------------------------------------------------------------ ICC
def _s15(x):
    return struct.pack(">i", int(round(x * 65536)))


def _xyz_tag(x, y, z):
    return b"XYZ \0\0\0\0" + _s15(x) + _s15(y) + _s15(z)


def build_icc(gamma, desc):
    """Minimal ICC v2 matrix/TRC RGB profile with ProPhoto primaries (D50)."""
    d = np.asarray(PP_XYZ)
    tags = {
        b"desc": b"desc\0\0\0\0" + struct.pack(">I", len(desc) + 1) + desc.encode() + b"\0" + b"\0" * (4 + 4 + 2 + 1 + 67),
        b"cprt": b"text\0\0\0\0" + b"Public Domain\0",
        b"wtpt": _xyz_tag(0.9642, 1.0, 0.8249),
        b"rXYZ": _xyz_tag(*d[:, 0]), b"gXYZ": _xyz_tag(*d[:, 1]), b"bXYZ": _xyz_tag(*d[:, 2]),
    }
    trc = b"curv\0\0\0\0" + struct.pack(">I", 1) + struct.pack(">H", int(round(gamma * 256))) + b"\0\0"
    for k in (b"rTRC", b"gTRC", b"bTRC"):
        tags[k] = trc
    n = len(tags)
    off = 128 + 4 + 12 * n
    table, body = b"", b""
    for sig, data in tags.items():
        pad = (-len(data)) % 4
        table += sig + struct.pack(">II", off + len(body), len(data))
        body += data + b"\0" * pad
    size = off + len(body)
    hdr = struct.pack(">I4sI4s4s4s", size, b"\0\0\0\0", 0x02400000, b"mntr", b"RGB ", b"XYZ ")
    hdr += b"\0" * 12 + b"acsp" + b"\0" * 4 + b"\0" * 4 + b"\0" * 4 + b"\0" * 4 + b"\0" * 8
    hdr += struct.pack(">I", 0) + _s15(0.9642) + _s15(1.0) + _s15(0.8249) + b"\0" * 4 + b"\0" * 16 + b"\0" * 28
    hdr = hdr.ljust(128, b"\0")
    return hdr + struct.pack(">I", n) + table + body


# ------------------------------------------------------------------ decode
def decode(path, demosaic="DHT"):
    """Returns (master float32 HxWx3 linear ProPhoto, info dict)."""
    ext = os.path.splitext(path)[1].lower()
    if ext in (".rw2", ".dng", ".cr2", ".cr3", ".nef", ".arw", ".raf", ".orf"):
        import rawpy
        sat = 16383
        with rawpy.imread(path) as r:
            black = float(np.mean(r.black_level_per_channel))
            white = float(r.white_level)
            rgb = r.postprocess(
                output_bps=16, gamma=(1, 1), no_auto_bright=True, use_camera_wb=True,
                user_sat=sat, highlight_mode=rawpy.HighlightMode.Ignore,
                output_color=rawpy.ColorSpace.ProPhoto,
                demosaic_algorithm=getattr(rawpy.DemosaicAlgorithm, demosaic),
                median_filter_passes=0, fbdd_noise_reduction=rawpy.FBDDNoiseReductionMode.Off)
            info = dict(source="raw", libraw=".".join(map(str, rawpy.libraw_version)), demosaic=demosaic,
                        black=black, white=white, sat=sat, flip=int(r.sizes.flip))
        k = (white - black) / (sat - black)
        master = rgb.astype(np.float32) / np.float32(65535.0 * k)
        info["unit"] = "1.0 = camera white level (approx.), linear ProPhoto D50"
        info["raw_pixels_ge_1"] = int((master.max(axis=2) >= 1.0).sum())
        return master, info
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise SystemExit(f"cannot read {path}")
    if img.ndim == 2:
        img = np.stack([img] * 3, -1)
    img = img[:, :, :3][:, :, ::-1]
    scale = 65535.0 if img.dtype == np.uint16 else 255.0 if img.dtype == np.uint8 else 1.0
    enc = img.astype(np.float32) / scale
    lin = np.power(np.clip(enc, 0, None), TIFF_GAMMA)  # assumes ProPhoto gamma 1.8 (reference PNG case)
    return lin.astype(np.float32), dict(source="raster", assumed="ProPhoto gamma 1.8")


# ------------------------------------------------------------------ model helpers
def luminance(rgb):
    return rgb @ PP_Y


def compress_range(m):
    """Invertible knee on luminance only; keeps RGB ratios. Values < KNEE untouched."""
    y = luminance(m)
    yc = np.where(y <= KNEE, y, KNEE + (1 - KNEE) * np.tanh((y - KNEE) / (1 - KNEE)))
    g = np.where(y > 1e-8, yc / np.maximum(y, 1e-8), 1.0).astype(np.float32)
    return m * g[..., None]


def oetf(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055).astype(np.float32)


def eotf(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.04045, x / 12.92, np.power((x + 0.055) / 1.055, 2.4)).astype(np.float32)


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def load_model(weights, device):
    import torch
    from spandrel import ModelLoader
    desc = ModelLoader().load_from_file(weights)
    desc.to(device).eval()
    return desc


def run_tiled(desc, enc, tile, overlap, device):
    import torch
    H, W, _ = enc.shape
    out = np.zeros_like(enc)
    wsum = np.zeros((H, W, 1), np.float32)
    step = tile - overlap
    ys = list(range(0, max(H - overlap, 1), step))
    xs = list(range(0, max(W - overlap, 1), step))
    ramp = np.minimum(np.arange(1, tile + 1), np.arange(tile, 0, -1)).astype(np.float32)
    ramp = np.clip(ramp / overlap, 0, 1) + 1e-3
    win = ramp[:, None] * ramp[None, :]
    total = len(ys) * len(xs)
    n = 0
    for y0 in ys:
        for x0 in xs:
            y1, x1 = min(y0 + tile, H), min(x0 + tile, W)
            y0e, x0e = max(0, y1 - tile), max(0, x1 - tile)
            crop = enc[y0e:y1, x0e:x1]
            h, w = crop.shape[:2]
            ph, pw = (-h) % 16, (-w) % 16
            t = torch.from_numpy(np.ascontiguousarray(crop.transpose(2, 0, 1)))[None].to(device)
            if ph or pw:
                t = torch.nn.functional.pad(t, (0, pw, 0, ph), mode="reflect")
            with torch.no_grad():
                o = desc(t)
            o = o[0, :, :h, :w].float().cpu().numpy().transpose(1, 2, 0)
            wk = win[:h, :w, None]
            # edge tiles: do not feather at true image borders
            if y0e == 0: wk = wk.copy(); wk[: overlap // 2] = 1.0
            if x0e == 0: wk = wk.copy(); wk[:, : overlap // 2] = 1.0
            if y1 == H: wk = wk.copy(); wk[h - overlap // 2:] = 1.0
            if x1 == W: wk = wk.copy(); wk[:, w - overlap // 2:] = 1.0
            out[y0e:y1, x0e:x1] += o * wk
            wsum[y0e:y1, x0e:x1] += wk
            n += 1
            print(f"  tile {n}/{total}", end="\r", flush=True)
    print()
    return out / np.maximum(wsum, 1e-6)


def auto_mask(luma_enc, strength_scale=1.0):
    """1 = process (sharp-ish subject), 0 = protect (defocused). Based on local gradient energy."""
    h, w = luma_enc.shape
    s = 2
    small = cv2.resize(luma_enc, (w // s, h // s), interpolation=cv2.INTER_AREA)

    def gmag(sig):
        g = cv2.GaussianBlur(small, (0, 0), sig)
        return np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)) * sig
    fine, coarse = gmag(1.5), gmag(6.0)           # scale-normalised: equal for blurry edges, fine>coarse for sharp
    win = 40
    S_f = cv2.GaussianBlur(fine, (0, 0), win)
    S_c = cv2.GaussianBlur(coarse, (0, 0), win)
    ratio = S_f / (S_c + 1e-6)
    conf = np.clip((cv2.GaussianBlur(coarse, (0, 0), win) - 0.002) / 0.01, 0, 1)   # only where edges exist
    wide = 90
    num = cv2.GaussianBlur(ratio * conf, (0, 0), wide)
    den = cv2.GaussianBlur(conf, (0, 0), wide)
    r = num / (den + 1e-6)
    r = np.where(conf > 0.2, ratio, r)             # no edges: borrow from neighbourhood
    r = cv2.GaussianBlur(r.astype(np.float32), (0, 0), 12)
    q = np.clip((r - r.min()) / (r.max() - r.min() + 1e-9), 0, 1)
    thr, _ = cv2.threshold((q * 255).astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thr = thr / 255.0
    m = 1 / (1 + np.exp(-(q - thr) * 14.0 * strength_scale))
    m = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 8)
    return cv2.resize(m, (w, h), interpolation=cv2.INTER_CUBIC).clip(0, 1).astype(np.float32)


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
    S_f = cv2.GaussianBlur(fine, (0, 0), win); S_c = cv2.GaussianBlur(coarse, (0, 0), win)
    ratio = S_f / (S_c + 1e-6)
    floor = np.percentile(S_c, 20)
    conf = np.clip((S_c - 1.5 * floor) / (3.0 * floor + 1e-6), 0, 1)
    num = cv2.GaussianBlur(ratio * conf, (0, 0), 90); den = cv2.GaussianBlur(conf, (0, 0), 90)
    r = np.where(conf > 0.2, ratio, num / (den + 1e-6))
    r = cv2.GaussianBlur(r.astype(np.float32), (0, 0), 12)
    return cv2.resize(r, (w, h), interpolation=cv2.INTER_CUBIC), cv2.resize(conf, (w, h), interpolation=cv2.INTER_LINEAR)


def auto_mask_rel(luma_enc, lo=0.55, hi=0.80):
    """Self-calibrating bokeh mask: protect areas much softer than this image's own in-focus level."""
    r, conf = sharp_map(luma_enc)
    sel = conf > 0.5
    ref = np.percentile(r[sel], 90) if sel.sum() > 1000 else np.percentile(r, 90)
    m = smoothstep(lo, hi, r / max(ref, 1e-6)).astype(np.float32)
    return cv2.GaussianBlur(m, (0, 0), 8)


# ------------------------------------------------------------------ writers
def to_tiff_u16(m):
    enc = np.power(np.clip(m, 0, 1), 1.0 / TIFF_GAMMA)
    return np.clip(np.rint(enc * 65535.0), 0, 65535).astype(np.uint16)


def write_tiff(path, m, icc):
    import tifffile
    tifffile.imwrite(path, to_tiff_u16(m), photometric="rgb", compression="deflate", metadata=None, rowsperstrip=256,
                     extratags=[(34675, 7, len(icc), icc, True)])


def write_exr(path, rgb, comment):
    import OpenEXR
    hdr = {"compression": OpenEXR.ZIP_COMPRESSION, "type": OpenEXR.scanlineimage,
           "comments": comment}
    try:
        OpenEXR.File(hdr, {"RGB": np.ascontiguousarray(rgb.astype(np.float32))}).write(path)
    except Exception:
        OpenEXR.File({"compression": OpenEXR.ZIP_COMPRESSION, "type": OpenEXR.scanlineimage},
                     {"RGB": np.ascontiguousarray(rgb.astype(np.float32))}).write(path)


def write_png16(path, a):
    cv2.imwrite(path, np.clip(np.rint(a * 65535.0), 0, 65535).astype(np.uint16))


def copy_metadata(src, dst):
    if not os.path.exists(EXIFTOOL):
        return "exiftool missing: metadata not copied"
    cmd = [EXIFTOOL, "-overwrite_original", "-m", "-TagsFromFile", src, "-exif:all", "-gps:all", "-xmp:all",
           "-Orientation#=1", "-Software=deblur_v01", "-ExifIFD:Gamma=", "-ExifIFD:CFAPattern=", dst]
    p = subprocess.run(cmd, capture_output=True, text=True)
    return (p.stdout + p.stderr).strip()


def reinject(M, lin_srgb, luma_enc, lin_out, mask, a):
    """Apply only a bounded, high-frequency, edge-gated luminance gain to the master M."""
    yin = lin_srgb @ SRGB_Y
    ws = smoothstep(0.002, 0.02, yin)                # keep noisy deep shadows out
    wh = 1.0 - smoothstep(0.85, 1.0, yin)            # fade back to master where range was compressed
    w = (mask * ws * wh * float(np.clip(a.strength, 0, 1))).astype(np.float32)
    lo, hi = 1.0 / a.gain_limit, a.gain_limit
    eps = 1e-4
    lgm = float(np.log(a.gain_max))
    # frequency separation: only the high-frequency part of the model's log-gain is used, and only
    # near real edges, so large-scale shapes / flat skin always come from the source (no hallucinated creases)
    gx = cv2.Sobel(luma_enc, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(luma_enc, cv2.CV_32F, 0, 1, ksize=3)
    gate = smoothstep(a.edge_lo, a.edge_hi, cv2.GaussianBlur(np.hypot(gx, gy), (0, 0), max(a.hp_sigma, 2) * 0.5)) \
        if a.edge_hi > 0 else np.ones_like(luma_enc)
    w = (w * gate).astype(np.float32)
    w[w < 0.01] = 0.0                                 # protected areas stay exactly untouched

    def hp_gain(g):
        lg = np.log(g)
        if a.hp_sigma > 0:
            lg = lg - cv2.GaussianBlur(lg, (0, 0), a.hp_sigma)
        return np.exp(lg)

    if a.chroma:
        g = np.stack([hp_gain(np.clip((lin_out[..., c] + eps) / (lin_srgb[..., c] + eps), lo, hi)) for c in range(3)], -1)
        G = np.exp(np.clip(w[..., None] * a.boost * np.log(g), -lgm, lgm))
    else:
        yout = lin_out @ SRGB_Y
        g = hp_gain(np.clip((yout + eps) / (yin + eps), lo, hi))
        G = np.exp(np.clip(w * a.boost * np.log(g), -lgm, lgm))[..., None]
    if a.guard_px > 0:
        # overshoot guard: luminance after the change must stay inside the source's local min/max
        # (+ tolerance), which removes halos/ringing while keeping edges steeper
        Y = luminance(M)
        k = np.ones((a.guard_px, a.guard_px), np.uint8)
        ymin, ymax = cv2.erode(Y, k), cv2.dilate(Y, k)
        span = ymax - ymin
        Yo = np.clip(Y * G[..., 0] if G.shape[-1] == 1 else luminance(M * G),
                     ymin - a.guard_tol * span, ymax + a.guard_tol * span)
        fix = np.where(Y > 1e-6, Yo / np.maximum(luminance(M * G), 1e-6), 1.0)[..., None]
        G = G * np.where(w[..., None] > 0, fix, 1.0)
    return (M * G).astype(np.float32), w


def model_pass(desc, enc_in, a):
    """Run the model, optionally on an upscaled copy (blur looks larger to the network)."""
    s = a.model_scale
    x = enc_in
    if s != 1.0:
        x = cv2.resize(enc_in, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC).clip(0, 1)
    o = run_tiled(desc, x, a.tile, a.overlap, a.device)
    for _ in range(a.passes - 1):
        o = run_tiled(desc, o, a.tile, a.overlap, a.device)
    if s != 1.0:
        o = cv2.resize(o, (enc_in.shape[1], enc_in.shape[0]), interpolation=cv2.INTER_AREA)
        # compare against the same resample round-trip of the input so only the model's change survives
        ref = cv2.resize(x, (enc_in.shape[1], enc_in.shape[0]), interpolation=cv2.INTER_AREA)
        o = np.clip(enc_in + (o - ref), 0, 1)
    return o.astype(np.float32)


def write_png16_icc(path, m, icc):
    """16-bit RGB PNG (ProPhoto, gamma 1.8) with the ICC profile embedded (iCCP chunk)."""
    import zlib
    cv2.imwrite(path, to_tiff_u16(m)[:, :, ::-1])
    raw = open(path, "rb").read()
    name = b"ProPhoto g1.8\0\0" + zlib.compress(icc)
    chunk = struct.pack(">I", len(name)) + b"iCCP" + name + struct.pack(">I", zlib.crc32(b"iCCP" + name) & 0xFFFFFFFF)
    pos = 8 + 25                                       # signature + IHDR chunk (4+4+13+4)
    open(path, "wb").write(raw[:pos] + chunk + raw[pos:])


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input")
    ap.add_argument("-o", "--outdir", default=None, help="output folder (default: <input folder>/deblur_out); never the source file")
    ap.add_argument("--weights", default=DEFAULT_WEIGHTS)
    ap.add_argument("--strength", type=float, default=1.0, help="0..1 blend of the gain (default 1)")
    ap.add_argument("--chroma", action="store_true", help="also take deblurred chroma (default: luminance only)")
    ap.add_argument("--mask", default=None, help="grayscale image, white=process; overrides auto mask")
    ap.add_argument("--no-mask", action="store_true", help="process whole frame")
    ap.add_argument("--mask-lo", type=float, default=0.20, help="auto mask: raw score at/below which pixels are protected")
    ap.add_argument("--mask-hi", type=float, default=0.40, help="auto mask: raw score at/above which pixels are fully processed")
    ap.add_argument("--hp-sigma", type=float, default=4.0, help="px; keep only gain detail finer than this (0 = off)")
    ap.add_argument("--edge-lo", type=float, default=0.03, help="edge gate: gradient at/below which no change is applied")
    ap.add_argument("--edge-hi", type=float, default=0.09, help="edge gate: gradient at/above which full change (0 = gate off)")
    ap.add_argument("--boost", type=float, default=3.0, help="exponent on the gain (2 = double the change in log terms), still capped by --gain-max")
    ap.add_argument("--gain-max", type=float, default=2.2, help="hard cap on the final per-pixel gain factor")
    ap.add_argument("--passes", type=int, default=1, help="model passes (2 = run the model again on its own output)")
    ap.add_argument("--guard-px", type=int, default=7, help="overshoot guard window in px (0 = off)")
    ap.add_argument("--guard-tol", type=float, default=0.05, help="overshoot guard tolerance as fraction of local range")
    ap.add_argument("--model-scale", type=float, default=1.0, help="run model on an upscaled copy (e.g. 2.0): makes mild blur look larger to the network = stronger deblur")
    ap.add_argument("--tile", type=int, default=768)
    ap.add_argument("--overlap", type=int, default=96)
    ap.add_argument("--gain-limit", type=float, default=1.5, help="max per-pixel gain factor (and its inverse)")
    ap.add_argument("--demosaic", default="DHT")
    ap.add_argument("--identity", action="store_true", help="skip the model (pipeline identity test)")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    src = os.path.abspath(a.input)
    outdir = os.path.abspath(a.outdir or os.path.join(os.path.dirname(src), "deblur_out"))
    os.makedirs(outdir, exist_ok=True)
    if os.path.dirname(src) == outdir and os.path.splitext(src)[1].lower() in (".tif", ".exr"):
        pass
    base = os.path.join(outdir, os.path.splitext(os.path.basename(src))[0] + ("_identity" if a.identity else ""))
    t0 = time.time()
    rep = dict(input=src, args=vars(a))

    print("decode"); M, info = decode(src, a.demosaic); rep["decode"] = info
    H, W, _ = M.shape
    print(f"  {W}x{H}, max={M.max():.3f}, px>=1.0: {(M.max(axis=2) >= 1.0).sum()}")

    Mc = compress_range(M)
    lin_srgb = np.clip(Mc @ PP2SRGB.T, 0, 1)
    enc_in = oetf(lin_srgb)

    if a.identity:
        enc_out = enc_in.copy()
    else:
        print("deblur (NAFNet)")
        desc = load_model(a.weights, a.device)
        enc_out = model_pass(desc, enc_in, a)
        del desc
    lin_out = lin_srgb if a.identity else eotf(enc_out)

    luma_enc = enc_in @ SRGB_Y
    if a.no_mask:
        mask = np.ones((H, W), np.float32)
    elif a.mask:
        mk = cv2.imread(a.mask, cv2.IMREAD_UNCHANGED)
        mk = mk[..., 0] if mk.ndim == 3 else mk
        mask = cv2.resize(mk.astype(np.float32) / (65535.0 if mk.dtype == np.uint16 else 255.0), (W, H),
                          interpolation=cv2.INTER_LINEAR).clip(0, 1)
    else:
        mask = smoothstep(a.mask_lo, a.mask_hi, auto_mask(luma_enc)).astype(np.float32)

    out, w = reinject(M, lin_srgb, luma_enc, lin_out, mask, a)
    detail = out - M

    print("write")
    icc_g = build_icc(TIFF_GAMMA, "ProPhoto RGB g1.8 (deblur_v01)")
    write_tiff(base + "_deblur.tif", out, icc_g)
    write_png16_icc(base + "_deblur.png", out, icc_g)
    write_exr(base + "_deblur.exr", out, "linear ProPhoto D50 primaries, 1.0~camera white")
    write_exr(base + "_detail.exr", detail, "signed change (out - src), linear ProPhoto")
    write_png16(base + "_mask.png", mask)
    write_png16(base + "_weight.png", w)
    rep["metadata"] = copy_metadata(src, base + "_deblur.tif") if info.get("source") == "raw" or True else ""
    rep["stats"] = dict(w_mean=float(w.mean()), w_gt_half_pct=float((w > 0.5).mean() * 100),
                        changed_px_pct=float((np.abs(detail).max(axis=2) > 0).mean() * 100),
                        max_out=float(out.max()), seconds=round(time.time() - t0, 1))
    with open(base + "_report.json", "w") as f:
        json.dump(rep, f, indent=2, default=str)
    print(json.dumps(rep["stats"]))
    print("metadata:", rep["metadata"][:200])


if __name__ == "__main__":
    main()
