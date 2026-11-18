"""V0101B-W08 acceptance: navigator box follows inset drag incl. edges (note 17); zoom presets, typed percent
and scale readouts (notes 3, 5). Percent = screen pixels per image pixel (zoom 1 = fit-to-pane)."""
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from app.tests.wp_ui.fakes import services
from app.wp_ui import window as window_module
from app.wp_ui.canvas import ImageCanvas, ZoomControl


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


def window(app):
    w = window_module.MainWindow(services())
    w.resize(1100, 760); w.show(); app.processEvents()
    return w


def _canvas(app, zoom=1.0):
    c = ImageCanvas(); c.resize(200, 100)
    c.set_images(np.zeros((50, 100, 3), np.float32))  # fit = min(200/100, 100/50) = 2 screen px per image px
    c.zoom = zoom
    return c


def test_presets_set_scale_percent(app):
    c = _canvas(app)
    for pct in (50, 100, 200):
        assert c.set_scale_percent(pct) == pct
        assert c.scale_percent() == pytest.approx(pct)
    assert c.zoom == pytest.approx(1.0)  # 200 % is zoom 1 for this 2x fit


def test_percent_is_clamped_to_10_1600(app):
    c = _canvas(app)
    assert c.set_scale_percent(5) == 10
    assert c.scale_percent() == pytest.approx(10)
    assert c.set_scale_percent(9999) == 1600
    assert c.scale_percent() == pytest.approx(1600)


def test_readout_emitted_on_paint_and_on_zoom(app):
    c = _canvas(app)
    seen = []
    c.scale_changed.connect(seen.append)
    c.grab()
    assert seen and seen[-1] == pytest.approx(200)
    c.zoom = 2.0; c.grab()
    assert seen[-1] == pytest.approx(400)


def test_typed_value_is_requested_and_invalid_is_rejected(app):
    zc = ZoomControl()
    asked = []
    zc.requested.connect(asked.append)
    zc.set_percent(100)
    assert zc.edit.text() == '100 %'
    zc.edit.setText('150'); zc._typed()
    assert asked == [150.0]
    asked.clear()
    zc.set_percent(100)
    zc.edit.setText('abc'); zc._typed()
    assert asked == [] and zc.edit.text() == '100 %'
    zc.edit.setText('-5'); zc._typed()
    assert asked == [] and zc.edit.text() == '100 %'


def test_focus_loss_without_change_does_not_resend(app):
    zc = ZoomControl()
    asked = []
    zc.requested.connect(asked.append)
    zc.set_percent(133)
    zc._typed()  # unchanged text
    assert asked == []


def test_preset_buttons_request_their_percent(app):
    zc = ZoomControl()
    asked = []
    zc.requested.connect(asked.append)
    buttons = [b for b in zc.findChildren(__import__('PySide6.QtWidgets', fromlist=['QPushButton']).QPushButton)]
    assert [b.text() for b in buttons] == ['50 %', '100 %', '200 %']
    for b in buttons: b.click()
    assert asked == [50.0, 100.0, 200.0]


def test_inset_drag_moves_navigator_box_including_edges(app):
    w = window(app)
    try:
        w.frame = SimpleNamespace(view=np.zeros((1000, 2000, 3), np.float32))
        w.image_shape = (1000, 2000)
        w._inset_panned((700.0, 400.0))
        r = w.navigator.viewport_rect
        assert (r.x, r.y, r.w, r.h) == (188, 0, 1024, 1000)
        w._inset_panned((1995.0, 990.0))  # past the bottom-right edge: box clamped inside the frame
        r = w.navigator.viewport_rect
        assert r.x == 976 and r.x + r.w <= 2000 and r.y + r.h <= 1000
    finally:
        w.close()


def test_zoom_request_applies_to_view_and_link_copies_factor(app):
    w = window(app)
    try:
        for v in (w.inset_view, w.full_view):
            v.set_images(np.zeros((50, 100, 3), np.float32))
        w.link_pan_check.setChecked(True)
        w._zoom_requested(w.inset_view, w.full_view, 200)
        assert w.inset_view.scale_percent() == pytest.approx(200)
        assert w.full_view.zoom == pytest.approx(w.inset_view.zoom)
        w.link_pan_check.setChecked(False)
        w._zoom_requested(w.inset_view, w.full_view, 50)
        assert w.inset_view.scale_percent() == pytest.approx(50)
        assert w.full_view.zoom != pytest.approx(w.inset_view.zoom)
    finally:
        w.close()
