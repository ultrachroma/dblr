"""V0101B-W16A: overlay preferences are saved on change (debounced), flushed on close, not on launch, and cleared by Reset."""
from __future__ import annotations

import os

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import pytest
from PySide6.QtCore import QPoint
from PySide6.QtGui import QColor
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMessageBox

from app.contracts.appfiles import Preferences
from app.contracts.params import GainParams
from app.tests.wp_ui.fakes import services
from app.wp_integration.main import DeBlurWindow
from app.wp_ui import window as window_module
from app.wp_ui.window import MainWindow


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


def window(app, s=None, cls=MainWindow):
    w = cls(s or services()); w.resize(1100, 760); w.show(); app.processEvents(); return w


def yes(monkeypatch):
    monkeypatch.setattr(QMessageBox, 'question', lambda *a, **k: QMessageBox.StandardButton.Yes)


def test_opacity_change_is_saved_by_flush_not_before(app):
    s = services(); w = window(app, s)
    try:
        w.overlay_opacity.setValue(60)
        assert w._prefs_timer.isActive()
        assert s.appfiles.prefs.overlay_opacity == pytest.approx(.35)
        w.flush_preferences()
        assert s.appfiles.prefs.overlay_opacity == pytest.approx(.6)
        assert not w._prefs_timer.isActive()
    finally: w.close()


def test_opacity_change_is_saved_after_debounce_delay(app):
    s = services(); w = window(app, s)
    try:
        w.overlay_opacity.setValue(44)
        QTest.qWait(window_module.PREFS_SAVE_DELAY_MS + 300); app.processEvents()
        assert s.appfiles.prefs.overlay_opacity == pytest.approx(.44)
    finally: w.close()


def test_hide_overlay_change_is_saved(app):
    s = services(); w = window(app, s)
    try:
        w.overlay_hide.setChecked(True)
        w.flush_preferences()
        assert s.appfiles.prefs.overlay_visible is False
    finally: w.close()


def test_colour_change_is_saved(app, monkeypatch):
    s = services(); w = window(app, s)
    monkeypatch.setattr(window_module.QColorDialog, 'getColor', lambda *a, **k: QColor('#00ff00'))
    try:
        w._choose_overlay_colour()
        w.flush_preferences()
        assert s.appfiles.prefs.overlay_colour.lower() == '#00ff00'
    finally: w.close()


def test_launch_does_not_mark_or_write_preferences(app):
    s = services(); s.appfiles.prefs = Preferences(overlay_opacity=.81, overlay_visible=False, overlay_colour='#00FF00')
    w = window(app, s)
    try:
        assert not w._prefs_timer.isActive()
        saved = s.appfiles.prefs
        w.flush_preferences()
        assert s.appfiles.prefs is saved
        assert w.overlay_opacity.value() == 81 and w.overlay_hide.isChecked()
    finally: w.close()


def test_flush_keeps_other_preferences(app):
    s = services()
    s.appfiles.prefs = Preferences(navigator_size_px=300, default_params=GainParams(overall_amount=.5), show_full=False, link_pan_zoom=False)
    w = window(app, s)
    try:
        w.overlay_opacity.setValue(70); w.flush_preferences()
        p = s.appfiles.prefs
        assert p.overlay_opacity == pytest.approx(.7)
        assert p.navigator_size_px == 300 and p.default_params.overall_amount == .5 and p.show_full is False and p.link_pan_zoom is False
    finally: w.close()


def test_reset_clears_pending_change(app, monkeypatch):
    s = services(); w = window(app, s); yes(monkeypatch); monkeypatch.setattr('app.wp_ui.window._ask_reset', lambda *a, **k: True)
    try:
        w.overlay_opacity.setValue(60)
        assert w._prefs_timer.isActive()
        w.reset_preferences()
        assert not w._prefs_timer.isActive()
        w.flush_preferences()
        assert s.appfiles.prefs.overlay_opacity == pytest.approx(.35)
    finally: w.close()


def test_close_flushes_pending_change(app):
    s = services(); w = window(app, s, cls=DeBlurWindow)
    w.overlay_opacity.setValue(80)
    assert w._prefs_timer.isActive()
    w.close(); app.processEvents()
    assert s.appfiles.prefs.overlay_opacity == pytest.approx(.8)


# --- round 2: app-wide viewport flags (Navigator, Inset, Full frame, Link pan/zoom) ----------

from app.contracts.params import BrushMode, BrushSettings, FrameSettings, ViewportState


@pytest.mark.parametrize('check,attr', [('navigator', 'show_navigator'), ('inset', 'show_inset'), ('full', 'show_full')])
def test_shown_viewport_flag_change_is_saved(app, check, attr):
    s = services(); w = window(app, s)
    try:
        w.show_checks[check].setChecked(not getattr(Preferences(), attr))
        assert w._prefs_timer.isActive()
        w.flush_preferences()
        assert getattr(s.appfiles.prefs, attr) is (not getattr(Preferences(), attr))
    finally: w.close()


def test_link_pan_change_is_saved(app):
    s = services(); w = window(app, s)
    try:
        w.link_pan_check.setChecked(False)
        w.flush_preferences()
        assert s.appfiles.prefs.link_pan_zoom is False
    finally: w.close()


def test_launch_applies_viewport_flags_without_writing(app):
    s = services(); s.appfiles.prefs = Preferences(show_navigator=False, show_inset=True, show_full=False, link_pan_zoom=False)
    w = window(app, s)
    try:
        assert not w.show_checks['navigator'].isChecked() and not w.show_checks['full'].isChecked() and not w.link_pan_check.isChecked()
        assert not w._prefs_timer.isActive()
        saved = s.appfiles.prefs
        w.flush_preferences()
        assert s.appfiles.prefs is saved
    finally: w.close()


def test_opening_frame_does_not_change_app_wide_flags(app):
    s = services(); s.appfiles.prefs = Preferences(show_navigator=False, show_full=False, link_pan_zoom=False)
    w = window(app, s)
    try:
        # per-frame settings from an old settings.json that still carries the four flags with other values
        old = FrameSettings(viewports=ViewportState(show_navigator=True, show_full=True, link_pan_zoom=True, inset_center=(300.0, 400.0)),
                            brush=BrushSettings(20, 0, 1.0, 0.5), brush_mode=BrushMode.RESTORE)
        w._load_settings(old)
        assert not w.show_checks['navigator'].isChecked() and not w.show_checks['full'].isChecked() and not w.link_pan_check.isChecked()
        assert not w._prefs_timer.isActive()
        w.flush_preferences()
        p = s.appfiles.prefs
        assert p.show_navigator is False and p.show_full is False and p.link_pan_zoom is False
    finally: w.close()
