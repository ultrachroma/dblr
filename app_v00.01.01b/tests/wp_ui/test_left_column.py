"""V0101B-W13 left column: Frame (top), navigator, controls. No right column (notes 8, 20, 23). Offscreen, fake services."""
from __future__ import annotations

import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import pytest
from PySide6.QtWidgets import QApplication, QFrame, QVBoxLayout

from app.tests.wp_ui.fakes import services
from app.wp_ui import messages as M
from app.wp_ui.window import MainWindow


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


def _window(app, **kw):
    w = MainWindow(services(**kw)); w.resize(1100, 700); w.show(); app.processEvents(); return w


def test_left_column_order_is_frame_navigator_controls(app):
    w = _window(app)
    try:
        left = w.main_splitter.widget(0)
        lay = left.layout()
        assert isinstance(lay, QVBoxLayout)
        order = [lay.itemAt(i).widget() for i in range(lay.count()) if lay.itemAt(i).widget() is not None]
        assert order == [w.status_dock, w.navigator_dock, w.controls_scroll, w.history_section]
        assert w.frame_section.isVisibleTo(w.status_dock.widget())
    finally:
        w.close()


def test_no_right_column_and_two_main_children(app):
    w = _window(app)
    try:
        assert w.main_splitter.count() == 2
        assert w.main_splitter.widget(1) is w.centre_splitter
        assert not w.controls_scroll.isHidden()
        assert w.controls_scroll.parent() is not None
        assert not any(w.main_splitter.widget(i) is w.controls_scroll for i in range(w.main_splitter.count()))
    finally:
        w.close()


def test_frame_empty_state_then_filled_with_name_camera_state_and_cache(app):
    w = _window(app)
    try:
        assert w.frame_name.text() == M.FRAME_NONE_TEXT
        w.raw_path = 'C:/raw/demo.rw2'
        w._probe = w.services.frames.probe('C:/raw/demo.rw2')
        w._update_frame_info()
        assert w.frame_name.text() == 'demo.rw2'
        assert 'Processed data' in w.frame_cache.text()
        assert w.frame_camera.text().strip() != ''
        assert w.frame_state.text() != ''
    finally:
        w.close()


def test_camera_warning_text_lives_in_frame_section(app):
    w = _window(app)
    try:
        assert w.camera_warning.parent() is not None
        frame_widgets = w.frame_section.findChildren(type(w.info_label))
        assert w.camera_warning in frame_widgets and w.info_label in frame_widgets
    finally:
        w.close()


def test_min_window_1100x700_controls_inside_parent(app):
    w = _window(app)
    try:
        for widget in (w.controls_scroll, w.navigator_dock, w.status_dock):
            geo = widget.geometry()
            parent_rect = widget.parentWidget().rect()
            assert parent_rect.contains(geo.topLeft()) and geo.bottom() <= parent_rect.bottom() + 1
    finally:
        w.close()


def test_frame_area_grows_so_wrapped_warning_is_not_cut_off(app):
    """V0101B-W13-V: a long camera warning wraps; the Frame area must be tall enough to show every line."""
    import time
    w = _window(app)
    try:
        w.camera_warning.setText('Camera not tested: colours may be off. ' * 4)
        for _ in range(6):
            app.processEvents(); time.sleep(0.02)
        label = w.camera_warning
        need = label.heightForWidth(label.width())
        assert label.height() >= need, (label.height(), need)
        assert w.status_dock.verticalScrollBar().maximum() == 0  # nothing hidden below the fold
    finally:
        w.close()
