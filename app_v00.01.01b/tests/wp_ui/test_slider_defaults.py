"""V0101B-W17 acceptance: "Save as my default" / "Reset to my default" per section (note 19, decision S7).
Offscreen, fake services."""
from __future__ import annotations

import os

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QPushButton

from app.tests.wp_ui.fakes import services
from app.wp_ui.window import MainWindow


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


def window(app):
    w = MainWindow(services())
    w.resize(1100, 760)
    w.show()
    for c in w.adjust_controls:
        c.setEnabled(True)
    app.processEvents()
    return w


def section_button(w, section, text):
    return next(b for b in w.sections[section].body.findChildren(QPushButton) if b.text() == text)


def test_save_default_stores_section_only_and_leaves_open_frame(app):
    w = window(app)
    try:
        prefs_store = w.services.appfiles
        w.sliders['overall_amount'].setValue(500)           # live Amount, not in Detail section
        w.sliders['detail_sigma_px'].setValue(90 * 1000)
        app.processEvents()
        QTest.mouseClick(section_button(w, 'Detail', 'Save as my default'), Qt.MouseButton.LeftButton)
        app.processEvents()
        saved = prefs_store.load_preferences().default_params
        assert saved.detail_sigma_px == pytest.approx(90.0)
        assert saved.overall_amount == pytest.approx(1.0)  # Amount not altered by saving Detail
        assert w.params.detail_sigma_px == pytest.approx(90.0)  # open frame unchanged by save
        assert w.params.overall_amount == pytest.approx(0.5)
    finally:
        w.close()


def test_new_frame_starts_with_saved_detail(app):
    w = window(app)
    try:
        w.sliders['detail_sigma_px'].setValue(90 * 1000)
        app.processEvents()
        QTest.mouseClick(section_button(w, 'Detail', 'Save as my default'), Qt.MouseButton.LeftButton)
        w.sliders['detail_sigma_px'].setValue(20 * 1000)
        app.processEvents()
        w._apply_new_frame_defaults()
        app.processEvents()
        assert w.params.detail_sigma_px == pytest.approx(90.0)
        assert w.sliders['detail_sigma_px'].value() == 90 * 1000
    finally:
        w.close()


def test_reset_to_my_default_restores_only_that_section(app):
    w = window(app)
    try:
        prefs_store = w.services.appfiles
        w.sliders['detail_sigma_px'].setValue(90 * 1000)
        app.processEvents()
        QTest.mouseClick(section_button(w, 'Detail', 'Save as my default'), Qt.MouseButton.LeftButton)
        w.sliders['detail_sigma_px'].setValue(30 * 1000)
        w.sliders['overall_amount'].setValue(500)
        app.processEvents()
        QTest.mouseClick(section_button(w, 'Detail', 'Reset to my default'), Qt.MouseButton.LeftButton)
        app.processEvents()
        assert w.params.detail_sigma_px == pytest.approx(90.0)
        assert w.params.overall_amount == pytest.approx(0.5)  # other section untouched
        assert prefs_store.load_preferences().default_params.detail_sigma_px == pytest.approx(90.0)
    finally:
        w.close()
