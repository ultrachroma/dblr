"""V0101B-W07 acceptance: full-frame behaviour (note 4 amended) and click-to-jump on the before/after footer (W07 extra)."""
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QSlider

from app.tests.wp_ui.fakes import services
from app.wp_ui import window as window_module
from app.wp_ui.canvas import ImageCanvas
from app.wp_ui.widgets import _footer

STALE_TEXT = 'Settings changed - preview out of date'


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


def window(app):
    w = window_module.MainWindow(services())
    w.resize(1100, 760); w.show(); app.processEvents()
    return w


def _mouse(kind, x, y=50):
    t = {'press': QEvent.Type.MouseButtonPress, 'move': QEvent.Type.MouseMove, 'release': QEvent.Type.MouseButtonRelease}[kind]
    btns = Qt.MouseButton.NoButton if kind == 'release' else Qt.MouseButton.LeftButton
    return QMouseEvent(t, QPointF(x, y), QPointF(x, y), Qt.MouseButton.LeftButton, btns, Qt.KeyboardModifier.NoModifier)


def test_footer_hidden_without_after_and_shown_with_after(app):
    w = window(app)
    try:
        w.full_view.set_images(np.zeros((40, 60, 3), np.float32), None); w._full_images_changed()
        assert w.full_footer.isHidden()
        w.full_view.set_images(np.zeros((40, 60, 3), np.float32), np.ones((40, 60, 3), np.float32)); w._full_images_changed()
        assert not w.full_footer.isHidden()
    finally:
        w.close()


def test_stale_marker_set_by_slider_and_cleared_by_preview(app, monkeypatch):
    w = window(app)
    try:
        w.full_view.set_images(np.zeros((40, 60, 3), np.float32), np.ones((40, 60, 3), np.float32)); w._full_images_changed()
        assert w.full_view.badges == {}
        w._slider_changed('overall_amount', 0.5)
        assert w.full_view.badges.get('stale') == STALE_TEXT
        # new Preview full clears the marker; a dummy render thread avoids real work
        class _Thread:
            def __init__(self, *a, **k): self.progress = self.completed = self.failed = _Signal()
            def start(self): pass
            def isRunning(self): return False
        class _Signal:
            def connect(self, *a): pass
        monkeypatch.setattr(window_module, 'FullRenderThread', _Thread)
        w.frame = SimpleNamespace(view=np.zeros((40, 60, 3), np.float32))
        w.mask = np.zeros((40, 60), np.float32)
        w.preview_full()
        assert 'stale' not in w.full_view.badges and w._full_stale is False
    finally:
        w.close()


def test_stale_marker_absent_without_after(app):
    w = window(app)
    try:
        w.full_view.set_images(np.zeros((40, 60, 3), np.float32), None)
        w._slider_changed('overall_amount', 0.4)
        assert 'stale' not in w.full_view.badges
    finally:
        w.close()


def test_hidden_full_frame_gets_no_link_sync(app):
    w = window(app)
    try:
        w.link_pan_check.setChecked(True)
        w.show_checks['full'].setChecked(False); app.processEvents()
        assert w.full_dock.isHidden()
        w.frame = SimpleNamespace(view=np.zeros((1000, 2000, 3), np.float32))
        w.image_shape = (1000, 2000)
        before = tuple(w.full_view.center)
        w._inset_panned((700.0, 400.0))
        assert tuple(w.full_view.center) == before  # no link sync while hidden
        assert tuple(w.inset_center) == (700.0, 400.0)  # inset keeps panning
        w.show_checks['full'].setChecked(True); app.processEvents()
        assert tuple(w.full_view.center) == (700.0, 400.0)  # caught up on show
    finally:
        w.close()


def test_full_frame_does_not_pan_when_image_fits(app):
    c = ImageCanvas(); c.resize(200, 100); c.pan_locked_when_fits = True
    c.set_images(np.zeros((50, 100, 3), np.float32), None); c.center = (50.0, 25.0); c.zoom = 1.0
    c.mousePressEvent(_mouse('press', 100)); c.mouseMoveEvent(_mouse('move', 140))
    c.mouseReleaseEvent(_mouse('release', 140))
    assert c.center == (50.0, 25.0)
    c.zoom = 2.0; c.mousePressEvent(_mouse('press', 100)); c.mouseMoveEvent(_mouse('move', 140))
    c.mouseReleaseEvent(_mouse('release', 140))
    assert c.center != (50.0, 25.0)  # overflowing image pans again


def test_footer_click_on_track_jumps(app):
    s = QSlider(Qt.Orientation.Horizontal); s.setRange(0, 100); s.setValue(50)
    footer = _footer(s)  # keep a reference: the slider belongs to the footer frame
    s.resize(200, 24); s.show(); app.processEvents()
    QTest.mouseClick(s, Qt.MouseButton.LeftButton, pos=QPoint(round(s.width() * 0.25), s.height() // 2))
    assert abs(s.value() - 25) <= 5
    QTest.mouseClick(s, Qt.MouseButton.LeftButton, pos=QPoint(round(s.width() * 0.75), s.height() // 2))
    assert abs(s.value() - 75) <= 5


def test_stale_marker_set_by_section_reset(app):
    """V0101B-W07-V: section reset changes params with signals blocked; the stale badge must still appear."""
    from app.wp_ui.controls import AMOUNT_KEYS
    w = window(app)
    try:
        w.full_view.set_images(np.zeros((40, 60, 3), np.float32), np.ones((40, 60, 3), np.float32)); w._full_images_changed()
        assert 'stale' not in w.full_view.badges
        w._reset_keys(AMOUNT_KEYS)
        assert w.full_view.badges.get('stale') == STALE_TEXT
    finally:
        w.close()
