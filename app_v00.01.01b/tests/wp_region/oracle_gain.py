"""Test-only GainLibrary adapter over app/fixtures/oracle_v04_gain.py (planner oracle, read-only).
Never imports app.wp_core. Used only by WP-02 tests."""
import time

import numpy as np

from app.fixtures import oracle_v04_gain as O


class OracleGain:
    """GainLibrary (app.contracts.core) backed by the v04 oracle. Margin is the Gaussian kernel radius plus 1."""

    def blend(self, mlwnet, misc, mask):
        return O.v04_blend(mlwnet, misc, mask)

    def gain_map(self, view_src, view_out, keep, mask, params):
        return O.v04_gain(
            view_src, view_out, keep=keep,
            strength=params.overall_amount, face_strength=params.face_amount, face_mask=mask,
            sigma=params.detail_sigma_px, cap=params.gain_cap,
            hl=(params.highlight_fade_start, params.highlight_fade_end),
            sh=(params.shadow_fade_start, params.shadow_fade_end),
            v04_skip_amount_at_one=False,
        )

    def context_margin_px(self, params):
        if params.detail_sigma_px <= 0:
            return 0
        ksize = int(round(params.detail_sigma_px * 4 * 2 + 1)) | 1
        return ksize // 2 + 1

    def apply_gain_to_view(self, view_src, gain):
        lin = O.eotf(np.clip(np.asarray(view_src, np.float32), 0, 1)) * np.asarray(gain, np.float32)[..., None]
        return O.oetf(np.clip(lin, 0, 1)).astype(np.float32)


class SlowGain(OracleGain):
    """Same math, plus a fixed sleep per gain_map call (cancel-latency tests)."""

    def __init__(self, delay_s):
        self.delay_s = delay_s

    def gain_map(self, view_src, view_out, keep, mask, params):
        time.sleep(self.delay_s)
        return super().gain_map(view_src, view_out, keep, mask, params)


class TimedCancel:
    """CancelToken that reports cancelled from an absolute perf_counter time onward."""

    def __init__(self, request_at):
        self.request_at = request_at

    def is_cancelled(self):
        return time.perf_counter() >= self.request_at
