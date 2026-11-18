"""V0101B-W16B acceptance: Settings menu items, Reset preferences split (all prefs vs mask tools), folder labels.

Reset dialogs are patched through window_module._ask_reset (Cancel is the default button; test_default_button_is_cancel)."""
from __future__ import annotations

import os
from pathlib import Path

import pytest
from PySide6.QtWidgets import QApplication, QMessageBox, QPushButton

from app.contracts.appfiles import Preferences
from app.contracts.params import GainParams
from app.tests.wp_ui.fakes import services
from app.wp_ui import messages as M
from app.wp_ui import window as window_module
from app.wp_ui.window import MainWindow


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


def window(app, s=None):
    w = MainWindow(s or services()); w.resize(1100, 760); w.show(); app.processEvents()
    return w


def settings_menu_actions(w):
    for action in w.menuBar().actions():
        if action.text() == 'Settings / Help':
            return {a.text(): a for a in action.menu().actions() if a.text()}
    raise AssertionError('Settings / Help menu missing')


def confirm(monkeypatch, answer, seen=None):
    def fake(parent, title, text, ok_text):
        if seen is not None:
            seen.append((title, ok_text))
        return answer
    monkeypatch.setattr(window_module, '_ask_reset', fake)


def test_menu_has_new_items_and_no_old_app_folder_label(app):
    w = window(app)
    try:
        names = set(settings_menu_actions(w))
        assert {M.MENU_RESET_PREFS_TEXT, M.MENU_APP_DATA_TEXT, M.MENU_INSTALL_TEXT} <= names
        assert 'Open app folder' not in names
    finally:
        w.close()


def test_reset_preferences_action_has_no_shortcut(app):
    w = window(app)
    try:
        assert settings_menu_actions(w)[M.MENU_RESET_PREFS_TEXT].shortcut().isEmpty()
    finally:
        w.close()


def test_reset_preferences_removed_from_files_section(app):
    w = window(app)
    try:
        texts = [b.text() for b in w.findChildren(QPushButton)]
        assert 'Reset preferences' not in texts
        assert not any(t.startswith('Reset preferences') for t in texts)
        assert M.MENU_APP_DATA_TEXT in texts and M.MENU_INSTALL_TEXT in texts
    finally:
        w.close()


def test_reset_mask_button_is_in_mask_section(app):
    w = window(app)
    try:
        assert w.reset_mask_button.text() == M.RESET_MASK_BUTTON_TEXT
        assert w.reset_mask_button.isVisibleTo(w.sections['Mask'])
    finally:
        w.close()


def test_default_button_is_cancel(app, monkeypatch):
    seen = {}

    def fake_exec(box):
        seen['default'] = box.defaultButton().text()
        seen['escape'] = box.escapeButton().text()
        seen['buttons'] = [b.text() for b in box.buttons()]
        return 0

    monkeypatch.setattr(QMessageBox, 'exec', fake_exec)
    assert window_module._ask_reset(None, 'T', 'x', M.RESET_PREFS_OK) is False
    assert seen['default'] == M.RESET_CANCEL_TEXT and seen['escape'] == M.RESET_CANCEL_TEXT
    assert M.RESET_PREFS_OK in seen['buttons'] and M.RESET_CANCEL_TEXT in seen['buttons']


def test_cancel_keeps_preferences(app, monkeypatch):
    s = services(); s.appfiles.prefs = Preferences(overlay_opacity=.81, show_full=False)
    w = window(app, s); confirm(monkeypatch, False)
    try:
        before = s.appfiles.prefs
        w.reset_preferences()
        assert ('reset',) not in s.appfiles.actions
        assert s.appfiles.prefs is before and w.overlay_opacity.value() == 81
    finally:
        w.close()


def test_confirm_resets_all_preferences(app, monkeypatch):
    s = services(); s.appfiles.prefs = Preferences(overlay_opacity=.81, show_full=False, default_params=GainParams(overall_amount=.5))
    w = window(app, s); seen = []
    confirm(monkeypatch, True, seen)
    try:
        w.reset_preferences()
        assert seen == [(M.RESET_PREFS_TITLE, M.RESET_PREFS_OK)]
        assert ('reset',) in s.appfiles.actions
        assert w.overlay_opacity.value() == 35 and w.show_checks['full'].isChecked()
    finally:
        w.close()


def test_mask_reset_leaves_default_params_and_mask_alone(app, monkeypatch):
    s = services(); s.appfiles.prefs = Preferences(default_params=GainParams(overall_amount=.5))
    w = window(app, s); confirm(monkeypatch, True)
    try:
        w.overlay_opacity.setValue(60); w.overlay_hide.setChecked(True); w.brush_size.setValue(300); w.brush_mode_combo.setCurrentIndex(2)
        params_before = w.params
        w.reset_mask_tools()
        assert w.overlay_opacity.value() == 35 and not w.overlay_hide.isChecked()
        assert w.brush_size.value() == 100 and w.brush_mode_combo.currentIndex() == 0 and w.gray_value.value() == .5
        assert w.params == params_before
        assert s.appfiles.prefs.default_params == GainParams(overall_amount=.5)
    finally:
        w.close()


def test_mask_reset_cancel_changes_nothing(app, monkeypatch):
    w = window(app); confirm(monkeypatch, False)
    try:
        w.overlay_opacity.setValue(60)
        w.reset_mask_tools()
        assert w.overlay_opacity.value() == 60
    finally:
        w.close()


def test_install_folder_is_app_folder_with_launcher(app, monkeypatch):
    opened = []
    monkeypatch.setattr(os, 'startfile', lambda p: opened.append(p), raising=False)
    w = window(app)
    try:
        w.open_install_folder()
        assert opened == [str(Path(window_module.__file__).resolve().parents[1])]
        assert os.path.isfile(os.path.join(opened[0], 'run_deblur.cmd'))
    finally:
        w.close()
