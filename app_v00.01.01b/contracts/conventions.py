"""Units, conventions, constants and on-disk names shared by all WPs. Data only, no logic.

ORIENTATION
- Every image-shaped array in the app (view, model outputs, keep, masks, gain map, previews) is UPRIGHT:
  the orientation LibRaw `postprocess()` produces with its default flip applied (EXIF orientation honoured).
  Shape (H, W) or (H, W, 3); row 0 = top as displayed. Portrait frames have H > W
  (e.g. _S5_8882: 6024 x 4016, LibRaw flip 5). Landscape frames have W > H (e.g. _S5_8401: flip 0).
- Image coordinates: x = column (right), y = row (down), origin top-left, pixel centres at integer + 0.5.
- Only WP-09 (export) maps the upright gain map back to sensor (CFA) orientation.

COLOUR SPACE AND VALUE RANGES
- view.npy, mlwnet.npy, misc.npy: ENCODED sRGB (IEC 61966-2-1 OETF), RGB channel order, nominal 0..1,
  stored float16, computed in float32. Same as v04 `out/inputs/<b>_view.npy` and `out/models/*/<b>.npy`.
- "linear" means sRGB-primaries linear light = EOTF(encoded) (v01 deblur.D.eotf).
- Display: viewports show encoded sRGB directly (sRGB display assumption, spec 5.7). Conversion to 8 bit
  happens ONLY at the final display step: uint8 = round(clip(x, 0, 1) * 255). No 8-bit quantisation anywhere
  in the processing or export pipeline (spec 11).

MASK
- One blend mask per frame, float32, shape (H, W), range 0..1 inclusive.
  1.0 (white) = MLWNet, 0.0 (black) = MISC, between = linear mix. It also weights face amount (spec 13.1):
  strength(px) = face_amount * m + overall_amount * (1 - m).
- auto mask (default mask) = automatic face mask from WP-07, same dtype/range; all-zero if no face / no face models.

GAIN
- G is a per-pixel scalar gain, float32, shape (H, W), range [1/gain_cap, gain_cap]. G == 1 means untouched.
- Amounts are dimensionless multipliers on log G: 0 = original RAW, 1 = full v04 result.
- Detail scale = Gaussian sigma in UPRIGHT image pixels at native resolution (default 48).
- Fades: highlight fade on max(view_src, view_out) per pixel (encoded values); shadow fade on mean of view_src
  (encoded values). Fade weight is a linear ramp clip((x - start) / (end - start), 0, 1).

UNITS
- Sizes in bytes (int). Durations in seconds (float). Brush size = diameter in image pixels; feather in image pixels.
- Timestamps in JSON: ISO 8601 UTC with "Z", e.g. "2026-11-11T09:30:00Z".
- Paths in JSON: absolute Windows paths as strings.
"""
import os

APP_NAME = "DeBlur"
APP_VERSION = "1.0.0-dev"

# --- frame folder (spec 9) -------------------------------------------------------------
FRAME_DIR_SUFFIX = "_deblur"                 # <RAW stem>_deblur, next to the RAW
FRAME_SCHEMA = "deblur.frame"
FRAME_SCHEMA_VERSION = 1                     # bump => older frame folders are STALE_SCHEMA and redone

FRAME_FILES = {
    # name: (description, dtype, shape, class)
    # class "model_output" = removed by Clear cache; "user" = kept by Clear cache; "meta" = metadata
    "view.npy":     ("encoded sRGB source view, upright",                 "float16", "(H,W,3)", "model_output"),
    "mlwnet.npy":   ("MLWNet w64 RealBlur-J output, encoded sRGB",        "float16", "(H,W,3)", "model_output"),
    "misc.npy":     ("MISC-nowin RealBlur_J output, encoded sRGB",        "float16", "(H,W,3)", "model_output"),
    "keep.npy":     ("out-of-gamut keep mask 0..1 (0 = force G=1)",       "float16", "(H,W)",   "model_output"),
    "bokeh.npy":    ("bokeh weight 0..1, 1 = bokeh (W25, optional)",      "float16", "(H,W)",   "model_output"),
    "auto_mask.npy": ("default (auto face) blend mask 0..1",              "float32", "(H,W)",   "user"),
    "mask.npy":     ("current blend mask incl. brush edits 0..1",         "float32", "(H,W)",   "user"),
    "decode_info.json":    ("decode + worker metadata, schemas/decode_info.schema.json",   "json", "-", "meta"),
    "settings.json":       ("sliders + viewport state, schemas/settings.schema.json",      "json", "-", "user"),
    "frame_manifest.json": ("written LAST on commit; presence = complete",                  "json", "-", "meta"),
}
MODEL_OUTPUT_FILES = ("view.npy", "mlwnet.npy", "misc.npy", "keep.npy", "bokeh.npy")
# W25: bokeh.npy is OPTIONAL (absent on v1 frames, created lazily): it is in MODEL_OUTPUT_FILES (Clear cache / redo remove it)
# but never in manifest["files"] and never required by probe / commit.
REQUIRED_MODEL_OUTPUT_FILES = ("view.npy", "mlwnet.npy", "misc.npy", "keep.npy")
BOKEH_FILE = "bokeh.npy"

# --- v00.01.01b sidecar files (W25). NEVER listed in manifest["files"]; missing or corrupt = absent, never an error.
# A v1 reader ignores them (unknown extra files in a frame folder are not inspected). Atomic writes (.part + os.replace).
SETTINGS_EXT_FILE = "settings_ext.json"       # ExtParams, schema deblur.settings_ext v1
FACES_FILE = "faces.json"                     # list of FaceInfo, schema deblur.faces v1
FACES_DIR = "faces"                           # face_<index>.npy float16 window crops (mask window of that face)
PARAM_HISTORY_FILE = "param_history.json"     # W31 parameter history, schema deblur.param_history v1
STATES_DIR = "states"                         # W36 .deblurstate files
SIDECAR_JSON_FILES = (SETTINGS_EXT_FILE, FACES_FILE, PARAM_HISTORY_FILE)
PREFERENCES_EXT_FILE = "preferences_ext.json" # app-level ExtParams defaults (schema deblur.preferences_ext v1)
MAX_FACES_CAP = 8
WRITING_MARKER = ".writing"                  # exists while the worker writes; never present in a complete folder
PART_SUFFIX = ".part"                        # every file is written as <name>.part then os.replace()d
EXPORT_GLOB = "*.dng"                        # exported DNGs live directly in the frame folder (spec 4.5, 9)

# --- app-level files (spec 9) ------------------------------------------------------------
APP_DIR_ENV = "DEBLUR_APP_DIR"               # test override; default %LOCALAPPDATA%\DeBlur
APP_DIR_DEFAULT = os.path.join(os.environ.get("LOCALAPPDATA", os.path.expanduser("~")), APP_NAME)
IMAGES_CACHE_FILE = "images_cache.json"
PREFERENCES_FILE = "preferences.json"
LOG_FILE = "deblur.log"

# --- test / environment overrides ----------------------------------------------------------
FRAME_ROOT_ENV = "DEBLUR_FRAME_ROOT"         # if set, frame folders go to <root>\<stem>_deblur (TESTS MUST SET THIS)
REPO_ROOT_ENV = "DEBLUR_REPO_ROOT"           # weights, repos and v04 code are read from the MAIN checkout
REPO_ROOT_DEFAULT = r"N:\projects-cx-2026\ULTRACHROMA_2026_DeBlur"

# --- undo/redo (spec 7) ----------------------------------------------------------------
HISTORY_CAP_BYTES = 1 << 30                  # ONE shared cap for undo + redo, hard-coded (spec 7)

# --- previews and viewports (spec 5) --------------------------------------------------------
INSET_SIZE_PX = 1024                         # inset preview is 1024 x 1024 native pixels (default; W21 makes it a setting)
INSET_SIDE_MIN_PX = 256                      # W21 "Inset area" range, clamped to the image short side when used
INSET_SIDE_MAX_PX = 2048
INSET_SIDE_PRESETS = (512, 1024, 1536, 2048)
NAVIGATOR_MAX_LONG_SIDE_PX = 1024

# --- model chain (spec 3, 11; v04 run_tiled_v4.py) ------------------------------------------
TILE_PX = 1280
TILE_OVERLAP_PX = 256
MAX_SECONDS_PER_IMAGE = 300                  # spec 11

# --- input formats (spec 1) -----------------------------------------------------------------
REJECTED_INPUT_EXTENSIONS = (".dng", ".jpg", ".jpeg", ".tif", ".tiff", ".png")
TESTED_CAMERA = ("Panasonic", "DC-S5")       # other Make/Model: open with colour warning (spec 10)

# --- export (spec 8) ------------------------------------------------------------------------
DNG_NAME_TEMPLATE = "{stem}_hybrid_v4_a{overall:g}_f{face:g}.dng"   # e.g. _S5_8882_hybrid_v4_a0.6_f0.8.dng
# W25: when bokeh_protect > 0 the name gets this suffix before ".dng": _S5_8882_hybrid_v4_a0.6_f0.8_b0.75.dng.
# bokeh_protect == 0 gives the v1 name exactly.
DNG_NAME_BOKEH_SUFFIX = "_b{bokeh:g}"
OOG_KEEP = dict(threshold=-0.01, reach_px=24, feather_px=8)          # v4lib.oog_keep defaults, always on
