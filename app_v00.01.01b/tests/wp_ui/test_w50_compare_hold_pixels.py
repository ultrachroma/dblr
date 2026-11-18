"""V0101B-W50: holding "Hold to compare" must change the pixels the inset shows (processed -> original/compare), and release restores them."""
from __future__ import annotations

import os

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from app.tests.wp_ui.test_compare_w37 import render_now, window_with_frame


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


def _grab(w):
    return w.inset_view.grab().toImage()


def _real_window(app, shape=(600, 400)):
    from app.contracts.datatypes import FrameArrays
    from app.fixtures import synthetic as S
    from app.tests.wp_ui.fakes import services
    from app.tests.wp_ui.test_compare_w37 import SyncExecutor
    from app.wp_core.gain import CoreGainLibrary
    from app.wp_integration.services import IntegratedGainLibrary
    from app.wp_mask.engine import NumpyMaskEngine
    from app.wp_region.renderer import Renderer
    from app.wp_ui.window import MainWindow
    svc = services(); gain = IntegratedGainLibrary(CoreGainLibrary())
    svc.gain, svc.region, svc.mask = gain, Renderer(gain), NumpyMaskEngine()
    w = MainWindow(svc); w.resize(1100, 760); w.show(); app.processEvents()
    w.set_frame(FrameArrays(**S.frame_arrays(*shape)), 'x.rw2', 'x_dir'); app.processEvents()
    w._region_executor = SyncExecutor()
    return w


def _press_release(w):
    b = w.compare_hold_button; center = b.mapTo(w, b.rect().center()); win = w.windowHandle()
    press = lambda: QTest.mousePress(win, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, center)
    release = lambda: QTest.mouseRelease(win, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, center)
    QTest.mouseMove(win, center)
    return press, release


def test_frame_has_different_original_and_processed(app):
    w = _real_window(app)
    try:
        render_now(w); before, after = w._inset_last[1], w._inset_last[2]
        assert not np.array_equal(before, after)
    finally:
        w.close()


def test_hold_button_changes_rendered_pixels_and_release_restores(app):
    w = _real_window(app)
    try:
        w.activateWindow(); app.processEvents(); render_now(w); app.processEvents()
        base = _grab(w)
        press, release = _press_release(w)
        press(); app.processEvents()
        assert w._compare_hold is True and w.inset_view.after is None
        held = _grab(w)
        assert held != base  # the pixels the user sees change while held
        release(); app.processEvents()
        assert w._compare_hold is False and _grab(w) == base
    finally:
        w.close()


def test_focus_change_while_button_is_down_does_not_cancel_hold(app):
    """W50: focus moving as a side effect of the press (button focus, window activation) used to end the hold at once."""
    w = _real_window(app)
    try:
        w.activateWindow(); app.processEvents(); render_now(w); app.processEvents()
        base = _grab(w)
        press, release = _press_release(w)
        press(); app.processEvents()
        QApplication.instance().focusChanged.emit(w.compare_hold_button, w.compare_combo)
        app.processEvents()
        assert w._compare_hold is True and _grab(w) != base
        release(); app.processEvents()
        assert w._compare_hold is False and _grab(w) == base
    finally:
        w.close()


def test_key_hold_still_ends_on_focus_change(app):
    w = _real_window(app)
    try:
        render_now(w); w._set_compare_hold(True)  # a key hold: the button is not down
        QApplication.instance().focusChanged.emit(None, w.compare_combo)
        assert w._compare_hold is False
    finally:
        w.close()
