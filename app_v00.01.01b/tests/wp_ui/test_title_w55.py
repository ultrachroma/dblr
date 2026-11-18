"""W55: the window title reads exactly 'DBLR v00.01.01b' (no ' - DBLR' suffix from Qt on Windows)."""
from __future__ import annotations

import ctypes
import sys

import pytest
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QApplication

from app.tests.wp_ui.fakes import services
from app.version import APP_TITLE
from app.wp_integration.main import configure_app_name
from app.wp_ui.window import MainWindow


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


def test_app_title_constant_is_exact():
    assert APP_TITLE == 'DBLR v00.01.01b'


def test_window_title_is_exact_with_display_name_set(app):
    configure_app_name(app)
    w = MainWindow(services())
    w.show()
    app.processEvents()
    try:
        assert w.windowTitle() == 'DBLR v00.01.01b'
    finally:
        w.close()


@pytest.mark.skipif(sys.platform != 'win32', reason='native title bar is Windows-only')
def test_native_title_bar_text_is_exact(app):
    if QGuiApplication.platformName() != 'windows':
        pytest.skip('native title bar needs the windows Qt platform, not offscreen')
    configure_app_name(app)
    w = MainWindow(services())
    w.show()
    app.processEvents()
    try:
        buf = ctypes.create_unicode_buffer(256)
        ctypes.windll.user32.GetWindowTextW(int(w.winId()), buf, 256)
        assert buf.value == 'DBLR v00.01.01b'
    finally:
        w.close()
