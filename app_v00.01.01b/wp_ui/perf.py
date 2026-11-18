"""V0101B-W38 responsiveness instrumentation: latency samples, logged to the 'deblur.perf' debug logger.

Nothing here changes what is painted. A LatencyLog keeps the samples of one measured interval (for example slider
release -> inset repaint) so a run can report p50/p95; each sample is also logged at DEBUG level.
"""
from __future__ import annotations

import logging
import math

PERF_LOGGER = 'deblur.perf'


class LatencyLog:
    def __init__(self, name):
        self.name = name
        self.samples = []

    def record(self, ms):
        value = float(ms)
        self.samples.append(value)
        logging.getLogger(PERF_LOGGER).debug('%s %.1f ms', self.name, value)
        return value

    def percentile(self, p):
        """Nearest-rank percentile (p in 0..100) of the recorded samples; None when there are none."""
        if not self.samples:
            return None
        ordered = sorted(self.samples)
        rank = max(1, math.ceil(float(p) / 100.0 * len(ordered)))
        return ordered[rank - 1]
