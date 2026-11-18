"""Parameter dataclasses. Defaults are the v04 values (spec 6). Data only, no logic."""
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, Tuple


@dataclass(frozen=True)
class GainParams:
    """Every value changeable without rerunning the models (spec 6).

    overall_amount        scales log G everywhere; 0 = original RAW, 1 = full (v04 --strength).
    face_amount           scales log G where the mask is white, weighted by mask value (spec 13.1; v04 --face-strength).
                          Default 1.0 = the overall default.
    detail_sigma_px       Gaussian sigma separating detail from low-frequency gain (v04 GAIN_SIGMA); 0 disables detail-only.
    gain_cap              G is clamped to [1/gain_cap, gain_cap] (v04 3.5).
    highlight_fade_start/end  fade on max(view_src, view_out): G -> 1 as the value goes start -> end (v04 0.93 .. 0.985).
    shadow_fade_start/end     fade on mean(view_src): G -> 1 below start, full at end (v04 0.03 .. 0.10).
    Invariant: start < end for both fades; gain_cap > 1; amounts >= 0.
    """
    overall_amount: float = 1.0
    face_amount: float = 1.0
    detail_sigma_px: float = 48.0
    gain_cap: float = 3.5
    highlight_fade_start: float = 0.93
    highlight_fade_end: float = 0.985
    shadow_fade_start: float = 0.03
    shadow_fade_end: float = 0.10


DEFAULT_GAIN_PARAMS = GainParams()

# Slider ranges and steps: planner proposal (spec 6: "set at build time and recorded in app\\DECISIONS.md").
# name: (min, max, step)
SLIDER_RANGES = {
    "overall_amount":       (0.0, 2.0, 0.01),
    "face_amount":          (0.0, 2.0, 0.01),
    "detail_sigma_px":      (0.0, 200.0, 1.0),
    "gain_cap":             (1.05, 8.0, 0.05),
    "highlight_fade_start": (0.50, 1.00, 0.005),
    "highlight_fade_end":   (0.50, 1.00, 0.005),
    "shadow_fade_start":    (0.00, 0.50, 0.005),
    "shadow_fade_end":      (0.00, 0.50, 0.005),
}


@dataclass(frozen=True)
class Rect:
    """Axis-aligned rectangle in UPRIGHT image pixels, half-open: columns x..x+w-1, rows y..y+h-1. w, h >= 0."""
    x: int
    y: int
    w: int
    h: int


class BrushMode(str, Enum):
    """Brush target per pixel (spec 7). RESTORE blends back toward the auto (default) mask; it is the eraser's default."""
    WHITE = "white"     # target 1.0 (MLWNet)
    BLACK = "black"     # target 0.0 (MISC)
    GRAY = "gray"       # target BrushSettings.gray_value
    RESTORE = "restore" # target = default mask value at that pixel


@dataclass(frozen=True)
class BrushSettings:
    """size_px: diameter in image pixels (> 0). feather_px: width of the soft edge inside the radius (0 = hard).
    opacity: 0..1, applies to every mode incl. RESTORE. gray_value: 0..1, used by GRAY only.

    Dab falloff (planner convention, recorded in app/DECISIONS.md): r = size_px / 2, r_in = max(r - feather_px, 0);
    coverage(d) = 1 for d <= r_in, smoothstep falling to 0 at d = r, 0 beyond.
    Stroke rule: coverage C of one stroke = per-pixel MAX over its dabs (no build-up within a stroke);
    m_new = m_old + (target - m_old) * opacity * C. The dab sweep is evaluated as the exact distance d from the pixel
    centre to the stroke polyline (limit of dense dab spacing): C = coverage(d). Dab spacing is a non-normative detail.
    """
    size_px: float = 100.0
    feather_px: float = 48.0
    opacity: float = 1.0
    gray_value: float = 0.5


@dataclass(frozen=True)
class BrushStroke:
    """One stroke = one undo step. points: polyline in image coordinates (float x, y); >= 1 point."""
    points: Tuple[Tuple[float, float], ...]
    mode: BrushMode
    settings: BrushSettings


@dataclass(frozen=True)
class ViewportState:
    """Per-frame viewport choices saved in settings.json (spec 5, 9).
    inset_center: centre of the inset in image pixels. full_zoom: display px per image px.
    full_center: centre of the full-frame viewport in image pixels; None = fit."""
    show_navigator: bool = True
    show_inset: bool = True
    show_full: bool = True
    link_pan_zoom: bool = True
    navigator_size_px: int = 512
    inset_center: Optional[Tuple[float, float]] = None
    full_zoom: Optional[float] = None
    full_center: Optional[Tuple[float, float]] = None
    before_after_inset: float = 0.5
    before_after_full: float = 0.5


@dataclass(frozen=True)
class FrameSettings:
    """In-memory form of <frame>/settings.json (schemas/settings.schema.json)."""
    params: GainParams = field(default_factory=GainParams)
    viewports: ViewportState = field(default_factory=ViewportState)
    brush: BrushSettings = field(default_factory=BrushSettings)
    brush_mode: BrushMode = BrushMode.RESTORE


# --- v00.01.01b contract extension B (W25): sidecar parameters; GainParams / settings.json are NOT changed ---------
@dataclass(frozen=True)
class FaceDetectParams:
    """Face detection gates (DECISIONS S4/S5). min_score: detections below are dropped. min_rel_size: box area /
    largest passed box area; below -> detected but OFF. max_faces: 1..8. Field-compatible with wp_core.faces."""
    min_score: float = 0.30
    min_rel_size: float = 0.10
    max_faces: int = 8


@dataclass(frozen=True)
class ExtParams:
    """v00.01.01b-only per-frame values, stored in <frame>/settings_ext.json (app defaults: <app_dir>/preferences_ext.json).
    bokeh_protect: 0..1; 0 = bit-identical v1 gain. Factory default 0.75 applies to NEW frames only; a frame folder
    without settings_ext.json (saved by v1) loads as bokeh_protect = 0.0 (see FrameSidecarStore.load_ext_params).
    show_bokeh: red overlay of the bokeh map (view aid). face_detect: gates used by the Faces panel."""
    bokeh_protect: float = 0.75
    show_bokeh: bool = False
    face_detect: FaceDetectParams = field(default_factory=FaceDetectParams)
    inset_side_px: int = 1024  # W21 "Inset area" (note 6): side of the square inset source area; 256..2048; v1 = 1024


V1_EXT_PARAMS = ExtParams(bokeh_protect=0.0)   # what a frame without settings_ext.json means

# name: (min, max, step)
EXT_SLIDER_RANGES = {
    "bokeh_protect": (0.0, 1.0, 0.01),
    "min_score":     (0.0, 1.0, 0.01),
    "min_rel_size":  (0.0, 1.0, 0.01),
    "max_faces":     (1, 8, 1),
}
