"""V0101B-W52: the inset must paint its whole image rect (no pane-coloured holes) on the 5120x2160 monitor after processing, after a
split-handle drag and while compare is held; a failing paint must never leave the widget with an active painter."""
from __future__ import annotations

import os

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import numpy as np
import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QColor
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from app.tests.wp_ui.test_compare_w37 import render_now
from app.tests.wp_ui.test_w50_compare_hold_pixels import _press_release, _real_window
from app.wp_ui.canvas import ImageCanvas
from app.wp_ui.theme import TOKENS as T


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


def _rgb(img):
    return np.frombuffer(img.constBits(), np.uint8).reshape(img.height(), img.bytesPerLine() // 4, 4)[:, :img.width(), :3].astype(int)


def _hole_fraction(view):
    """Share of the displayed image rect (clipped to the pane) that shows the pane colour."""
    c = QColor(T['canvas']); bg = np.array([c.red(), c.green(), c.blue()])
    a = _rgb(view.grab().toImage()); t = view._target
    x0, x1, y0, y1 = int(max(0, t.left())), int(min(view.width(), t.right())), int(max(0, t.top())), int(min(view.height(), t.bottom()))
    assert x1 > x0 and y1 > y0
    return float((np.abs(a[y0:y1, x0:x1] - bg).sum(2) <= 6).mean())


def _wide_window(app):
    w = _real_window(app, (3750, 5000)); w._set_inset_side(2048); w.resize(5120, 2160); app.processEvents(); app.processEvents()
    render_now(w); app.processEvents(); app.processEvents()
    return w


def test_inset_paints_whole_rect_after_processing_drag_and_compare_on_5120x2160(app):
    w = _wide_window(app)
    try:
        v = w.inset_view
        assert w.width() >= 5000 and v.width() > 1500 and v.before is not None and v.after is not None
        assert _hole_fraction(v) < .01                                   # after processing
        base = v.grab().toImage()
        v.split = .2; v.divider_changed.emit(.2, True); v.update(); app.processEvents()
        assert _hole_fraction(v) < .01                                   # after a split-handle drag
        assert v.grab().toImage() != base                                # ... and the pixels changed
        press, release = _press_release(w); w.activateWindow(); app.processEvents()
        held0 = v.grab().toImage(); press(); app.processEvents()
        assert w._compare_hold and _hole_fraction(v) < .01               # while compare is held
        assert v.grab().toImage() != held0                               # ... and it changed the pixels
        release(); app.processEvents()
        assert v.grab().toImage() == held0 and _hole_fraction(v) < .01
    finally:
        w.close()


def test_canvas_converts_each_image_once_not_on_every_paint(app):
    v = ImageCanvas(); v.resize(900, 700); v.center = (250., 250.)
    b = np.full((500, 500, 3), .6, np.float32); a = np.full((500, 500, 3), .3, np.float32); v.set_images(b, a)
    v.grab(); first = (v._qcache['before'][1], v._qcache['after'][1]); v.grab(); v.update(); v.grab()
    assert v._qcache['before'][1] is first[0] and v._qcache['after'][1] is first[1]
    v.set_images(b * 0 + .9, a)                                           # new image: converted again, no stale pixels
    assert v.grab().toImage().pixelColor(300, 350).red() > 200   # left of the divider = before = .9


def test_failing_paint_is_contained_and_the_widget_repaints_afterwards(app):
    v = ImageCanvas(); v.resize(800, 600); v.set_images(np.full((600, 600, 3), .9, np.float32))
    v.overlay = object()                                                  # makes the paint raise after the image was drawn
    v.grab()                                                              # must not raise out of paintEvent
    assert v._paint_failed is not None
    v.overlay = None; v.set_images(np.full((600, 600, 3), .2, np.float32))
    img = v.grab().toImage(); assert abs(img.pixelColor(400, 300).red() - 51) <= 2
    assert v._paint_failed is None


@pytest.mark.parametrize('pct', [10, 50, 90])
def test_slider_handle_position_equals_divider_line_position_before_left_after_right(app, pct):
    """W52: handle at x % puts the line at x % of the image; BEFORE pixels left of the line, AFTER pixels right of it (labels BEFORE ... AFTER)."""
    w = _real_window(app, (600, 400))
    try:
        render_now(w); app.processEvents(); v = w.inset_view
        w.inset_slider.setValue(pct); app.processEvents(); app.processEvents()
        v.set_overlay(None, '#ff3b30', .35, False); v.set_bokeh(None); v.set_face_boxes([])   # no pending render can replace the solid images below
        v.set_images(np.full((400, 400, 3), .2, np.float32), np.full((400, 400, 3), .8, np.float32)); v.center = (200., 200.)   # solid BEFORE 51 / AFTER 204
        assert v.split == pytest.approx(pct / 100) and w.inset_slider.value() == pct
        a = _rgb(v.grab().toImage())[..., ::-1]; t = v._target; line = v._divider_x(t)
        assert line == pytest.approx(t.left() + t.width() * pct / 100)                    # line x follows the handle
        row = int(t.center().y())
        assert abs(int(a[row, int(t.left()) + 2, 0]) - 51) <= 1 and abs(int(a[row, int(t.right()) - 2, 0]) - 204) <= 1
        for x in range(int(t.left()) + 2, int(t.right()) - 2):
            if abs(x - line) > 2: assert abs(int(a[row, x, 0]) - (51 if x < line else 204)) <= 1, (pct, x)   # BEFORE left, AFTER right
    finally:
        w.close()


def _render_dpr(view, dpr):
    """Paint the canvas the way a high-DPI screen does: logical size x dpr device pixels, device pixel ratio set on the target."""
    from PySide6.QtGui import QImage
    img = QImage(round(view.width() * dpr), round(view.height() * dpr), QImage.Format.Format_ARGB32_Premultiplied)
    img.setDevicePixelRatio(dpr); img.fill(0); view.render(img); return img


@pytest.mark.parametrize('dpr', [1.0, 1.25, 1.5])
def test_saved_state_of_frame_8401_paints_the_whole_image_rect_at_5120x2160(app, dpr):
    """W52b: saved state of the reported frame (6024x4016, inset area 2048, inset_center 3460.37/1622.03, split .9, window 5120x2160): the
    inset must show image pixels over its whole displayed image rect, at device pixel ratios 1, 1.25 and 1.5."""
    w = _real_window(app, (4016, 6024))
    try:
        w._set_inset_side(2048); w.resize(5120, 2160); app.processEvents(); w.inset_center = (3460.3652717230398, 1622.0302822129574)
        w.inset_view.set_center(w.inset_center); w.inset_slider.setValue(90); render_now(w); app.processEvents(); app.processEvents()
        v = w.inset_view; t = v._target; assert v.before.shape[:2] == (2048, 2048) and v.width() > 2000 and v.split == pytest.approx(.9)
        c = QColor(T['canvas']); bg = np.array([c.blue(), c.green(), c.red()]); img = _render_dpr(v, dpr)
        a = np.frombuffer(img.constBits(), np.uint8).reshape(img.height(), img.bytesPerLine() // 4, 4)[:, :img.width(), :3].astype(int)
        x0, x1, y0, y1 = [int(round(q * dpr)) for q in (max(0, t.left()), min(v.width(), t.right()), max(0, t.top()), min(v.height(), t.bottom()))]
        holes = (np.abs(a[y0 + 1:y1 - 1, x0 + 1:x1 - 1] - bg).sum(2) <= 6).mean()
        assert holes < .005, f'{holes:.3f} of the image rect shows the pane colour'
        # the two halves are different sources: left of the split line BEFORE, right of it AFTER (both present, not a flat fill)
        assert a[y0:y1, x0:x1].std() > 5
    finally:
        w.close()


@pytest.mark.parametrize('zoom', [1.0, 2.0, 8.0, 16.0])
def test_zoomed_inset_fills_the_whole_pane_without_huge_destination_rects(app, zoom):
    v = ImageCanvas(); v.resize(2389, 1971); rng = np.random.default_rng(3)
    v.set_images(rng.random((2048, 2048, 3), dtype=np.float32) * .5 + .25, rng.random((2048, 2048, 3), dtype=np.float32) * .5 + .25)
    v.zoom = zoom; v.center = (1024., 1024.)
    c = QColor(T['canvas']); bg = np.array([c.blue(), c.green(), c.red()]); a = _rgb(v.grab().toImage())
    t = v._target; x0, x1, y0, y1 = int(max(0, t.left())) + 1, int(min(v.width(), t.right())) - 1, int(max(0, t.top())) + 1, int(min(v.height(), t.bottom())) - 1
    assert (np.abs(a[y0:y1, x0:x1] - bg).sum(2) <= 6).mean() < .005
