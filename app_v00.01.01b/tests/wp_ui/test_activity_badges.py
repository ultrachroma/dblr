"""V0101B-W15 acceptance: busy 'Updating...' badge and 'Paint mode' badge (notes 11, 15)."""
import time

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from app.tests.wp_ui.fakes import FakeArrays, services
from app.wp_ui.window import MainWindow


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


def window(app, **kwargs):
    w = MainWindow(services(**kwargs)); w.resize(1100, 760); w.show(); app.processEvents(); return w


def settle(app, w, timeout=5.0):
    """Pump the poll loop until the inset busy badge clears (region futures finished) or timeout."""
    end = time.monotonic() + timeout
    while 'busy' in w.inset_view.badges and time.monotonic() < end:
        w._poll_region_threads(); app.processEvents(); time.sleep(0.01)


def test_slider_change_shows_busy_until_region_completes(app):
    w = window(app)
    try:
        w.set_frame(FakeArrays(), 'frame.rw2', 'frame_data')
        w._request_render()
        assert w.inset_view.badges.get('busy') == 'Updating...'
        w._render_inset()
        settle(app, w)
        assert 'busy' not in w.inset_view.badges
    finally: w.close()


def test_stale_completion_does_not_clear_newer_badge(app):
    w = window(app)
    try:
        w.set_frame(FakeArrays(), 'frame.rw2', 'frame_data')
        w._request_render(); old = w._render_generation
        w._request_render(); assert w._render_generation == old + 1
        w._region_completed(old, None)          # stale generation: returns before touching the result
        assert w.inset_view.badges.get('busy') == 'Updating...'
        w._render_inset(); settle(app, w)
        assert 'busy' not in w.inset_view.badges
    finally: w.close()


def test_paint_mode_badge_follows_edit_mask_even_with_overlay_hidden(app):
    w = window(app)
    try:
        w.brush_edit.setChecked(True)
        assert w.inset_view.badges.get('paint') == 'Paint mode'
        assert w.inset_view.cursor().shape() == Qt.CursorShape.CrossCursor
        w.overlay_hide.setChecked(True)
        assert w.inset_view.badges.get('paint') == 'Paint mode'
        w.brush_edit.setChecked(False)
        assert 'paint' not in w.inset_view.badges
        assert w.inset_view.cursor().shape() != Qt.CursorShape.CrossCursor
    finally: w.close()


def test_stress_twenty_fast_moves_leave_one_badge_then_clear(app):
    w = window(app)
    try:
        w.set_frame(FakeArrays(), 'frame.rw2', 'frame_data')
        for _ in range(20):
            w._request_render()
            assert list(w.inset_view.badges).count('busy') == 1
        w._render_inset(); settle(app, w)
        assert 'busy' not in w.inset_view.badges
    finally: w.close()


def test_preview_full_busy_badge_clears_on_completion(app):
    w = window(app)
    try:
        w.set_frame(FakeArrays(), 'frame.rw2', 'frame_data')
        w.preview_full()
        assert w.full_view.badges.get('busy') == 'Updating...'
        thread = w._render_thread
        end = time.monotonic() + 10
        while thread.isRunning() and time.monotonic() < end:
            app.processEvents(); time.sleep(0.01)
        thread.wait(5000); app.processEvents()
        assert 'busy' not in w.full_view.badges
    finally: w.close()
