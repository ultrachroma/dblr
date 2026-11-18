"""V0101B-W06 acceptance: BEFORE left / AFTER right (notes 14, 31), draggable divider (21), zoom-stable split (2)."""
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtCore import QEvent
from PySide6.QtWidgets import QApplication, QLabel, QSlider

from app.wp_ui.canvas import ImageCanvas
from app.wp_ui.widgets import _footer
from app.wp_ui import window as window_module

BEFORE_V = 0.2   # unprocessed (sRGB 0..1) -> 51
AFTER_V = 0.8    # processed -> 204


@pytest.fixture(scope='module')
def qapp():
    return QApplication.instance() or QApplication([])


def _canvas(qapp, split=0.5, zoom=1.0):
    c = ImageCanvas()
    c.resize(200, 100)  # 2:1 image fills the widget exactly at zoom 1
    c.set_images(np.full((50, 100, 3), BEFORE_V, np.float32), np.full((50, 100, 3), AFTER_V, np.float32))
    c.center = (50.0, 25.0)  # image centre, so the 100x50 image fills the 200x100 widget
    c.split = split
    c.zoom = zoom
    return c


def _pixel_red(c, x, y=50):
    return c.grab().toImage().pixelColor(x, y).red()


def _mouse(kind, x, y=50):
    t = {'press': QEvent.Type.MouseButtonPress, 'move': QEvent.Type.MouseMove, 'release': QEvent.Type.MouseButtonRelease}[kind]
    btn = Qt.MouseButton.LeftButton
    btns = btn if kind != 'release' else Qt.MouseButton.NoButton
    return QMouseEvent(t, QPointF(x, y), QPointF(x, y), btn, btns, Qt.KeyboardModifier.NoModifier)


def test_footer_labels_before_left_after_right(qapp):
    footer = _footer(QSlider(Qt.Orientation.Horizontal))
    texts = [w.text() for w in footer.findChildren(QLabel)]
    assert texts == ['BEFORE', 'AFTER']


def test_split_zero_is_all_after_and_one_is_all_before(qapp):  # W52: split = line position (slider value)
    c = _canvas(qapp, split=0.0)
    assert [_pixel_red(c, x) for x in (5, 100, 195)] == [204, 204, 204]
    c.split = 1.0
    assert [_pixel_red(c, x) for x in (5, 100, 195)] == [51, 51, 51]


def test_mid_split_shows_before_left_and_after_right(qapp):
    c = _canvas(qapp, split=0.5)
    assert _pixel_red(c, 20) == 51    # left of divider = BEFORE
    assert _pixel_red(c, 180) == 204  # right of divider = AFTER


def test_drag_divider_moves_split_and_emits(qapp):
    c = _canvas(qapp, split=0.5)
    _pixel_red(c, 0)  # paint once so _target is set
    events = []
    c.divider_changed.connect(lambda v, final: events.append((round(v, 3), final)))
    divider_x = c._divider_x()
    assert divider_x == pytest.approx(100.0)
    c.mousePressEvent(_mouse('press', divider_x))
    c.mouseMoveEvent(_mouse('move', 150))
    c.mouseReleaseEvent(_mouse('release', 150))
    assert c.split == pytest.approx(0.75)  # W52: line at 75 % of the image -> split 0.75
    assert events[-1] == (0.75, True)
    assert events[0][1] is False


def test_press_away_from_divider_pans_not_drags(qapp):
    c = _canvas(qapp, split=0.5)
    _pixel_red(c, 0)
    emitted = []
    c.divider_changed.connect(lambda v, final: emitted.append(final))
    c.mousePressEvent(_mouse('press', 20))
    c.mouseReleaseEvent(_mouse('release', 20))
    assert emitted == [] and c.split == pytest.approx(0.5)


def test_no_divider_drag_without_after_or_in_paint_mode(qapp):
    c = _canvas(qapp, split=0.5)
    c.after = None
    _pixel_red(c, 0)
    c.mousePressEvent(_mouse('press', 100))
    assert c._divider_drag is False
    c.after = np.full((50, 100, 3), AFTER_V, np.float32)
    c.brush_enabled = True
    _pixel_red(c, 0)
    c.mousePressEvent(_mouse('press', 100))
    assert c._divider_drag is False


def test_zoom_keeps_divider_at_same_image_fraction(qapp):
    c = _canvas(qapp, split=0.3, zoom=1.0)
    _pixel_red(c, 0)
    frac1 = (c._divider_x() - c._target.left()) / c._target.width()
    c.zoom = 2.0
    _pixel_red(c, 0)
    frac2 = (c._divider_x() - c._target.left()) / c._target.width()
    assert frac1 == pytest.approx(0.3) and frac2 == pytest.approx(0.3)


def test_set_split_syncs_slider_and_saves_only_on_final(qapp):
    c = _canvas(qapp)
    slider = QSlider(Qt.Orientation.Horizontal); slider.setRange(0, 100); slider.setValue(50)
    saves = []
    dummy = SimpleNamespace(_save_settings=lambda: saves.append(1))
    window_module.MainWindow._set_split(dummy, c, 30.0, False, slider)
    assert slider.value() == 30 and c.split == pytest.approx(0.3) and saves == []
    window_module.MainWindow._set_split(dummy, c, 30.0, True, slider)
    assert saves == [1]
