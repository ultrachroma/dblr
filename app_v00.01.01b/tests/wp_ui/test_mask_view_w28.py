"""V0101B-W28 acceptance: brush ring (S12) and black-and-white mask view (S13).

Ring radii = dab formula (wp_mask.engine._coverage: r = size/2, r_in = max(r - feather, 0)) x screen px per image px.
Mask view is session-only: not saved, off on a new window, cleared when the frame closes."""
from __future__ import annotations

import numpy as np
import pytest
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication

from app.tests.wp_ui.fakes import FakeArrays, services
from app.wp_ui import messages as M
from app.wp_ui import window as window_module
from app.wp_ui.canvas import ImageCanvas


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


def window(app, s=None):
    w = window_module.MainWindow(s or services()); w.resize(1100, 760); w.show(); app.processEvents()
    return w


def _canvas(zoom=1.0, enabled=True):
    c = ImageCanvas(); c.setMinimumSize(1, 1); c.resize(200, 100)  # minimum 200x160 would centre the image vertically
    c.set_images(np.zeros((50, 100, 3), np.float32))  # fit = min(200/100, 100/50) = 2 screen px per image px
    c.center = (50.0, 25.0); c.zoom = zoom; c.brush_enabled = enabled  # centre the image in the widget
    return c


def _move(c, x, y):
    e = QMouseEvent(QMouseEvent.Type.MouseMove, QPointF(x, y), Qt.MouseButton.NoButton, Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier)
    c.mouseMoveEvent(e)


@pytest.mark.parametrize('zoom', [0.5, 1.0, 2.0])
@pytest.mark.parametrize('size,feather', [(20, 5), (100, 48), (300, 0)])
def test_ring_radii_follow_dab_formula_times_zoom(app, zoom, size, feather):
    c = _canvas(zoom=zoom); c.set_brush_ring(size, feather)
    r, rin = c.brush_ring_radii()
    scale = 2.0 * zoom  # screen px per image px
    assert r == pytest.approx(size / 2.0 * scale)
    assert rin == pytest.approx(max(size / 2.0 - feather, 0.0) * scale)


def test_ring_absent_when_edit_off_or_pointer_outside(app):
    c = _canvas(enabled=False); c.set_brush_ring(100, 48)
    _move(c, 50, 50)
    assert not c.brush_ring_visible()
    c.brush_enabled = True
    assert c.brush_ring_visible()
    _move(c, 500, 500)  # outside the 200x100 widget
    assert not c.brush_ring_visible()
    c.leaveEvent(None)
    assert not c.brush_ring_visible()


def test_ring_size_and_feather_change_redraws(app):
    c = _canvas(); c.set_brush_ring(40, 10); c.grab()
    before = c.brush_ring_radii()
    c.set_brush_ring(80, 10)
    assert c.brush_ring_radii()[0] == pytest.approx(before[0] * 2)
    c.set_brush_ring(80, 40)
    assert c.brush_ring_radii()[1] < before[1] * 2 + 1e-9  # inner radius shrinks with larger feather


def test_stroke_points_identical_with_ring_on_and_off(app):
    def run(ring):
        c = _canvas(); got = []
        c.stroke.connect(got.append)
        if ring: c.set_brush_ring(60, 20)
        c.mousePressEvent(QMouseEvent(QMouseEvent.Type.MouseButtonPress, QPointF(20, 20), Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier))
        for x in (30, 60, 90):
            _move(c, x, 40)
        c.mouseReleaseEvent(QMouseEvent(QMouseEvent.Type.MouseButtonRelease, QPointF(90, 40), Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier))
        return got
    assert run(False) == run(True)


def test_mask_view_pixels_match_mask_values(app):
    c = _canvas()
    rng = np.random.default_rng(3); mask = rng.random((50, 100)).astype(np.float32)
    c.set_mask_view(mask)
    img = c.grab().toImage()
    for x, y in [(10, 10), (100, 40), (150, 60), (199, 99), (60, 25)]:
        i, j = int(y // 2), int(x // 2)
        expected = int(np.rint(mask[i, j] * 255))
        assert abs(img.pixelColor(x, y).red() - expected) <= 1
        px = img.pixelColor(x, y)
        assert px.red() == px.green() == px.blue()


def test_mask_view_off_restores_overlay(app):
    c = _canvas()
    c.set_overlay(np.ones((50, 100), np.float32), '#ff3b30', 0.35, False)
    c.set_mask_view(np.zeros((50, 100), np.float32))
    c.set_mask_view(None)
    assert c.mask_view_data is None and c.overlay is not None


def test_mask_view_checkbox_badges_and_clears_on_frame_close(app):
    w = window(app)
    try:
        w.set_frame(FakeArrays(), 'frame.rw2', 'frame_data')
        assert not w.mask_view_check.isChecked() and w.inset_view.mask_view_data is None
        w.mask_view_check.setChecked(True)
        assert w.inset_view.mask_view_data is not None and w.full_view.mask_view_data is not None
        assert w.inset_view.badges.get('mask_view') == M.MASK_VIEW_BADGE
        assert w.full_view.badges.get('mask_view') == M.MASK_VIEW_BADGE
        w.mask_view_check.setChecked(False)
        assert w.inset_view.mask_view_data is None and 'mask_view' not in w.inset_view.badges
        w.mask_view_check.setChecked(True)
        w._reset_frame_state()
        assert not w.mask_view_check.isChecked() and w.inset_view.mask_view_data is None
        assert 'mask_view' not in w.full_view.badges
    finally:
        w.close()


def test_mask_view_is_session_only(app):
    s = services(); w = window(app, s)
    try:
        w.mask_view_check.setChecked(True)
        assert ('reset',) not in s.appfiles.actions
        before = s.appfiles.prefs
    finally:
        w.close()
    w2 = window(app, s)
    try:
        assert not w2.mask_view_check.isChecked()
        assert s.appfiles.prefs is before
    finally:
        w2.close()


def test_brush_ring_tracks_mask_panel_settings(app):
    w = window(app)
    try:
        w.brush_edit.setChecked(True)
        w.brush_size.setValue(222); w.brush_feather.setValue(33)
        assert w.inset_view.brush_size_px == pytest.approx(222) and w.inset_view.brush_feather_px == pytest.approx(33)
    finally:
        w.close()
