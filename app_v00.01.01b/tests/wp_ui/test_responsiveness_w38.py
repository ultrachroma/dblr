"""V0101B-W38 acceptance (offscreen): one inset render in flight with the newest request pending; superseded renders are
cancelled before they start; the full-frame bokeh resample is reused; latency samples are recorded; no reduced-quality path."""
from __future__ import annotations

import os

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import time
from concurrent.futures import Future

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from app.tests.wp_ui.fakes import FakeArrays, services
from app.wp_ui.perf import LatencyLog
from app.wp_ui.window import MainWindow


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


class CaptureExecutor:
    """Stands in for the render thread pool: records each submit and leaves the Future for the test to complete."""

    def __init__(self):
        self.calls = []

    def submit(self, fn, *args, **kwargs):
        future = Future()
        self.calls.append((args, kwargs, future))
        return future


def window_with_frame(app, shape=(1200, 1600)):
    w = MainWindow(services())
    w.resize(1100, 760)
    w.show()
    w.set_frame(FakeArrays(shape), 'x.rw2', 'x_dir')
    app.processEvents()
    return w


def test_latency_log_nearest_rank_percentiles():
    log = LatencyLog('t')
    assert log.percentile(95) is None
    for v in range(1, 21):
        log.record(v)
    assert log.percentile(50) == 10
    assert log.percentile(95) == 19
    assert log.percentile(100) == 20


def test_one_render_in_flight_and_latest_request_runs_when_it_finishes(app, monkeypatch):
    w = window_with_frame(app)
    try:
        ex = CaptureExecutor(); w._region_executor = ex
        w._render_inset()
        assert len(ex.calls) == 1 and w._inset_pending is False
        w._render_inset(); w._render_inset()  # newer requests while the first is in flight
        assert len(ex.calls) == 1 and w._inset_pending is True
        ex.calls[0][2].set_result(None)  # first render finishes (superseded result is ignored)
        w._poll_region_threads()
        assert len(ex.calls) == 2 and w._inset_pending is False  # exactly one follow-up, with the latest state
    finally:
        w.close()


def test_render_token_cancels_once_a_newer_request_or_close_happens(app):
    w = window_with_frame(app)
    try:
        ex = CaptureExecutor(); w._region_executor = ex
        w._render_inset()
        token = ex.calls[0][1]['cancel']
        assert token.is_cancelled() is False
        w._render_generation += 1  # a newer request supersedes this one
        assert token.is_cancelled() is True
        w._render_generation -= 1; w._quiescing = True  # close in progress cancels too
        assert token.is_cancelled() is True
    finally:
        w._quiescing = False
        w.close()


def test_superseded_none_result_is_ignored_without_completion(app):
    w = window_with_frame(app)
    try:
        ex = CaptureExecutor(); w._region_executor = ex
        w._render_inset()
        ex.calls[0][2].set_result(None)  # renderer skipped it before start
        w._poll_region_threads()
        assert w.inset_view.after is None
    finally:
        w.close()


def test_full_bokeh_resample_is_reused_across_inset_renders(app):
    w = window_with_frame(app)
    try:
        w.frame.bokeh = np.zeros((1200, 1600), np.float32)
        w.full_view.set_images(np.zeros((60, 80, 3), np.float32), None)
        w.show_bokeh_check.setChecked(True)
        first = w.full_view.bokeh
        assert first is not None and first.shape == (60, 80)
        w._update_bokeh_views(); w._update_bokeh_views()
        assert w.full_view.bokeh is first  # same resampled array, not rebuilt per render
    finally:
        w.close()


def test_slider_to_inset_paint_latency_is_recorded(app):
    w = window_with_frame(app)
    try:
        gen = w._render_generation
        w._slider_release = (time.perf_counter() - 0.2, gen)
        w._pending_paint_revision = 1; w._pending_paint_generation = gen
        w._inset_painted(1, gen)
        assert w._slider_release is None
        assert len(w.latency.samples) == 1 and w.latency.samples[0] >= 200
        assert w.last_slider_latency_ms == w.latency.samples[0]
    finally:
        w.close()


def gated_window(app):
    """Window whose region service blocks until released and raises OperationCancelled for a cancelled token (like the real renderer)."""
    import threading
    from app.contracts.errors import OperationCancelled
    svc = services(); gate = threading.Event(); calls = []
    orig = svc.region.render_region

    def render(frame, mask, params, rect, cancel=None, **kw):
        calls.append(params)
        if cancel is not None and cancel.is_cancelled():
            raise OperationCancelled('render cancelled')
        gate.wait(5)
        return orig(frame, mask, params, rect)

    svc.region.render_region = render
    w = MainWindow(svc); w.resize(1100, 760); w.show(); w.set_frame(FakeArrays((1200, 1600)), 'x.rw2', 'x_dir'); app.processEvents()
    calls.clear()
    return w, gate, calls


def pump(app, until, timeout=5.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end and not until():
        app.processEvents(); time.sleep(0.005)
    return until()


def test_thirty_rapid_slider_changes_start_at_most_two_renders_and_end_on_last_value(app):
    """W38-V: end-to-end with the real thread pool and timer (PLAN accept line)."""
    w, gate, calls = gated_window(app)
    try:
        key = 'overall_amount'
        w._slider_changed(key, 0.10)
        assert pump(app, lambda: len(calls) == 1)            # render 1 in flight (blocked)
        for i in range(1, 30):
            w._slider_changed(key, 0.10 + i * 0.01)
            app.processEvents(); time.sleep(0.03)             # timer ticks: _render_inset runs while 1 is in flight
        gate.set()
        assert pump(app, lambda: not w._region_futures and not w._inset_pending and len(calls) >= 2)
        assert len(calls) <= 2
        assert abs(getattr(calls[-1], key) - 0.39) < 1e-6      # final render used the last slider value
        assert w.inset_view.after is not None                  # the newest render painted
    finally:
        gate.set(); w.close()


def test_quiesce_does_not_resubmit_pending_render_or_show_cancel_error(app):
    """W38-V: a pending request must not start a new render while closing, and a cancelled render is not an error."""
    w, gate, calls = gated_window(app)
    try:
        w._request_render(); w._render_timer.stop(); w._render_inset()
        assert pump(app, lambda: len(calls) == 1)
        w._request_render(); w._render_timer.stop(); w._render_inset()
        assert w._inset_pending is True
        gate.set()
        assert w._quiesce(3.0) is True
        assert len(calls) == 1 and w._inset_pending is False
        assert w._inset_error_text is None
    finally:
        gate.set(); w.close()


def test_full_bokeh_cache_invalidates_on_new_map_new_size_and_frame_close(app):
    """W38-V: the resample depends only on the map object and the full-view size (params and mask do not enter it)."""
    w = window_with_frame(app)
    try:
        w.frame.bokeh = np.zeros((1200, 1600), np.float32)
        w.full_view.set_images(np.zeros((60, 80, 3), np.float32), None)
        w.show_bokeh_check.setChecked(True)
        first = w.full_view.bokeh
        w.frame.bokeh = np.ones((1200, 1600), np.float32)        # new map (frame/bokeh regenerated)
        w._update_bokeh_views()
        assert w.full_view.bokeh is not first and float(w.full_view.bokeh.max()) == 1.0
        second = w.full_view.bokeh
        w.full_view.set_images(np.zeros((30, 40, 3), np.float32), None)   # full view resized
        w._update_bokeh_views()
        assert w.full_view.bokeh.shape == (30, 40) and w.full_view.bokeh is not second
        w._reset_frame_state()
        assert w._full_bokeh is None and w._full_bokeh_src is None and w._inset_pending is False
    finally: w.close()
