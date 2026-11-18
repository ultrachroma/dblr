"""WP-01 core gain library contract. Pure functions on arrays: no I/O, no globals, no GPU, deterministic.

Reference: v04/dng_v4.py main() lines computing G (oracle copy: app/fixtures/oracle_v04_gain.py).
All inputs are UPRIGHT; float16 inputs are promoted to float32 before any arithmetic.

EXACT ORDER (must match v04 at defaults):
  1. lin_s = eotf(clip(view_src, 0, 1)); lin_o = eotf(clip(view_out, 0, 1))          (view_out = blended model output)
  2. G0 = sum_c(lin_o) / sum_c(lin_s) where sum_c(lin_s) > 1e-6, else 1
  3. wh = clip((max(max_c view_src, max_c view_out) - hl_start) / (hl_end - hl_start), 0, 1)
     wl = clip((mean_c view_src - sh_start) / (sh_end - sh_start), 0, 1)
     G = 1 + (G0 - 1) * (1 - wh) * wl
  4. G = 1 + (G - 1) * keep
  5. G = clip(G, 1/cap, cap)
  6. if sigma > 0: lg = log G; G = exp(lg - GaussianBlur(lg, sigma)); G = clip(G, 1/cap, cap)
     GaussianBlur = cv2.GaussianBlur(src, (0, 0), sigma) (OpenCV default border BORDER_REFLECT_101, auto kernel size)
  7. If overall_amount == 1.0 and face_amount == 1.0 exactly, return the clipped G from steps 1-6
     unchanged. Compare the original amount values before float32 conversion. This matches the v04
     default amount path and preserves input validation, clipping and the mask's role in model blending.
     Otherwise, s = face_amount * mask + overall_amount * (1 - mask)
     G = exp(log(clip(G, 1/cap, cap)) * s)
"""
from typing import Optional, Protocol, runtime_checkable

import numpy as np

from .params import GainParams


@runtime_checkable
class GainLibrary(Protocol):

    def blend(self, mlwnet: np.ndarray, misc: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Model blend: out = mask[..., None] * mlwnet + (1 - mask[..., None]) * misc.
        mlwnet, misc: (H, W, 3) float16/32 encoded sRGB. mask: (H, W) float32 0..1. Returns float32 (H, W, 3)."""
        ...

    def gain_map(self, view_src: np.ndarray, view_out: np.ndarray, keep: np.ndarray, mask: np.ndarray,
                 params: GainParams) -> np.ndarray:
        """Full G (steps 1-7 above) for the given arrays (whole frame or a crop WITH context margin).
        view_src, view_out: (H, W, 3); keep, mask: (H, W). Returns float32 (H, W) in [1/cap, cap].
        Edge handling of step 6 uses the array borders; callers needing crop == full-frame equality must pass
        context of at least context_margin_px(params) on every side that is not a frame edge."""
        ...

    def context_margin_px(self, params: GainParams) -> int:
        """Pixels of context a crop needs on each interior side so its G equals full-frame G within 1e-4
        (absolute) inside the crop. Depends on detail_sigma_px only (0 when sigma == 0)."""
        ...

    def apply_gain_to_view(self, view_src: np.ndarray, gain: np.ndarray) -> np.ndarray:
        """Preview 'after' image: oetf(clip(eotf(clip(view_src, 0, 1)) * gain[..., None], 0, 1)), float32 (H, W, 3).
        'before' is view_src itself. Display-only approximation of the DNG effect (spec 5 preview scope note)."""
        ...
