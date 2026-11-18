"""V0101B-W43: destructive confirms default to No; Return/Escape never clear; clears and resets are logged."""
import logging
from types import SimpleNamespace

import pytest
from PySide6.QtCore import Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMessageBox

from app.contracts.frames import FrameStatus
from app.tests.wp_ui.fakes import FakeArrays, services
from app.wp_ui import window as window_module
from app.wp_ui.window import MainWindow


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


def window(app, s=None):
    w = MainWindow(s or services()); w.resize(1100, 760); w.show(); app.processEvents(); return w


def answer_dialog(key=None, button=None, seen=None):
    """Schedule one user action on the modal confirm: a key press, or a click on a standard button."""
    def act():
        box = QApplication.activeModalWidget()
        if seen is not None: seen.append(type(box).__name__)
        if box is None: return
        if button is not None: box.button(button).click()
        else: QTest.keyClick(box, key)
    QTimer.singleShot(150, act)


def open_complete_frame(w):
    w.raw_path = 'frame.rw2'; w.set_frame(FakeArrays(), 'frame.rw2', 'frame_data')
    w.services.frames.frame_dirs['frame.rw2'] = 'frame_data'; w.services.frames.status = FrameStatus.COMPLETE


# --- helper -------------------------------------------------------------------------------------

def test_helper_default_and_escape_are_no(app, monkeypatch):
    captured = {}
    def fake_question(parent, title, text, buttons, default):
        captured.update(buttons=buttons, default=default); return QMessageBox.StandardButton.No
    monkeypatch.setattr(QMessageBox, 'question', fake_question)
    assert window_module._ask_destructive(None, 'T', 'x') is False
    assert captured['default'] == QMessageBox.StandardButton.No


@pytest.mark.parametrize('key', [Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Escape])
def test_helper_return_and_escape_never_confirm(app, key):
    seen = []; answer_dialog(key=key, seen=seen)
    result = window_module._ask_destructive(None, 'Clear all', 'Clear model outputs (1 B)?')
    assert seen == ['QMessageBox'] and result is False


# --- real dialogs: Return must not clear -----------------------------------------------------------

def test_clear_cache_return_does_not_clear(app):
    w = window(app); open_complete_frame(w); seen = []
    try:
        answer_dialog(key=Qt.Key.Key_Return, seen=seen); w.clear_cache()
        assert seen == ['QMessageBox']
        assert w.services.frames.cleared_dirs == []
    finally: w.close()


def test_clear_cache_escape_does_not_clear(app):
    w = window(app); open_complete_frame(w); seen = []
    try:
        answer_dialog(key=Qt.Key.Key_Escape, seen=seen); w.clear_cache()
        assert seen == ['QMessageBox'] and w.services.frames.cleared_dirs == []
    finally: w.close()


def test_clear_all_return_does_not_clear(app):
    s = services(); s.appfiles.registered = [SimpleNamespace(frame_dir='frame_data', missing=False)]
    w = window(app, s); seen = []
    try:
        answer_dialog(key=Qt.Key.Key_Return, seen=seen); w.clear_all()
        assert seen == ['QMessageBox'] and s.frames.cleared_dirs == []
    finally: w.close()


def test_clear_all_escape_does_not_clear(app):
    s = services(); s.appfiles.registered = [SimpleNamespace(frame_dir='frame_data', missing=False)]
    w = window(app, s); seen = []
    try:
        answer_dialog(key=Qt.Key.Key_Escape, seen=seen); w.clear_all()
        assert seen == ['QMessageBox'] and s.frames.cleared_dirs == []
    finally: w.close()


def test_reset_preferences_return_does_not_reset(app):
    s = services(); w = window(app, s); seen = []
    try:
        answer_dialog(key=Qt.Key.Key_Return, seen=seen); w.reset_preferences()
        assert seen == ['QMessageBox'] and not any(a[0] == 'reset' for a in s.appfiles.actions)
    finally: w.close()


def test_recover_prompt_return_does_not_discard(app, monkeypatch):
    s = services(); w = window(app, s); seen = []; discarded = []
    probe = SimpleNamespace(status=FrameStatus.INCOMPLETE, frame_dir='frame_data')
    s.frames.probe = lambda path: probe
    s.frames.discard_for_redo = lambda *a, **k: discarded.append(a)
    monkeypatch.setattr(window_module.QFileDialog, 'getOpenFileName', lambda *a, **k: ('frame.rw2', ''))
    monkeypatch.setattr(window_module.QMessageBox, 'warning', lambda *a, **k: None)
    try:
        answer_dialog(key=Qt.Key.Key_Return, seen=seen); w.open_raw()
        assert seen == ['QMessageBox'] and discarded == []
    finally: w.close()


# --- Yes still works and is logged -----------------------------------------------------------------

def test_clear_cache_yes_clears_and_logs(app, caplog):
    w = window(app); open_complete_frame(w)
    caplog.set_level(logging.INFO, logger='deblur')
    try:
        answer_dialog(button=QMessageBox.StandardButton.Yes); w.clear_cache()
        assert w.services.frames.cleared_dirs == ['frame_data']
        assert any('clear cache: frames=1 bytes_freed=123' in r.getMessage() for r in caplog.records)
    finally: w.close()


def test_reset_preferences_yes_logs(app, monkeypatch, caplog):
    s = services(); w = window(app, s)
    caplog.set_level(logging.INFO, logger='deblur')
    monkeypatch.setattr(window_module, '_ask_reset', lambda *a, **k: True)
    try:
        w.reset_preferences()
        assert any('reset preferences: frames=0 bytes_freed=0' in r.getMessage() for r in caplog.records)
    finally: w.close()


# --- V0101B-W43-V: the remaining confirms (Return must pick the safe button) ------------------------

def test_redownload_confirm_return_does_not_confirm(app):
    from app.contracts.deps import DepState, DependencyItem, DepStatus
    w = window(app); seen = []
    item = DependencyItem('mlwnet', 'MLWNet', 'x', 10, None, frozenset(), {'kind': 'gdrive_file'})
    try:
        answer_dialog(key=Qt.Key.Key_Return, seen=seen)
        assert w._confirm_redownload('Redownload dependency', [DepStatus(item, DepState.MISSING, None, 'missing')]) is False
        assert seen == ['QMessageBox']
    finally: w.close()


def test_reset_mask_tools_return_does_not_reset(app, monkeypatch):
    w = window(app); seen = []; ran = []
    real = w._set_params
    monkeypatch.setattr(w, '_set_params', lambda *a, **k: (ran.append(1), real(*a, **k))[1])
    try:
        answer_dialog(key=Qt.Key.Key_Return, seen=seen); w.reset_mask_tools()
        assert seen == ['QMessageBox'] and ran == []
    finally: w.close()


def test_cache_conflict_dialog_return_is_cancel(app):
    seen = []; answer_dialog(key=Qt.Key.Key_Return, seen=seen)
    assert window_module.ask_cache_conflict(None, 'conflict') == 'cancel' and seen == ['QMessageBox']
