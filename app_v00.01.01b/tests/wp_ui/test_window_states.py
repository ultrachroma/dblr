"""W36 window wiring: File menu texts and shortcut uniqueness. Offscreen."""
from __future__ import annotations

import os

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import pytest
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QApplication

from app.tests.wp_ui.fakes import services
from app.wp_ui import messages as M
from app.wp_ui.window import MainWindow


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


def test_file_menu_has_state_items_and_shortcuts_are_unique(app):
    w = MainWindow(services())
    try:
        file_menu = next(a.menu() for a in w.menuBar().actions() if a.text() == 'File')
        texts = [a.text() for a in file_menu.actions() if a.text()]
        for text in (M.MENU_SAVE_STATE_TEXT, M.MENU_SAVE_STATE_AS_TEXT, M.MENU_LOAD_STATE_TEXT):
            assert text in texts, text
        shortcuts = []
        for act in w.findChildren(QAction):
            if not act.shortcut().isEmpty():
                shortcuts.append(act.shortcut().toString())
        assert len(shortcuts) == len(set(shortcuts)), shortcuts
        assert 'Ctrl+S' in shortcuts and 'Ctrl+Shift+S' in shortcuts and 'Ctrl+Shift+O' in shortcuts
    finally:
        w.close()


def test_load_without_frame_and_cancelled_picker_does_nothing(app, monkeypatch):
    w = MainWindow(services())
    monkeypatch.setattr('app.wp_ui.window.QFileDialog.getOpenFileName', lambda *a, **k: ('', ''))
    try:
        w.load_state()  # W36 rule (c): no frame -> state picker; cancel -> nothing opens
        assert w.raw_path is None
    finally:
        w.close()


# ---- window-level rules (W36-V) -----------------------------------------------------------------
import numpy as np
from app.contracts.frames import FrameStatus
from app.tests.wp_ui.fakes import FakeArrays
from app.wp_appfiles import states as S


def _complete_window(tmp_path, name='a.rw2'):
    raw = tmp_path / name
    raw.write_bytes(b'rawbytes')
    w = MainWindow(services())
    w.services.frames.status = FrameStatus.COMPLETE
    w.services.frames.frame_dirs[str(raw)] = str(tmp_path / 'frame')
    w.services.frames.arrays_by_dir[str(tmp_path / 'frame')] = FakeArrays()
    return w, raw


def _write_state(w, raw, tmp_path, value=0.5, name='s.deblurstate'):
    st = os.stat(raw)
    return S.write_state(tmp_path / name, raw_name=raw.name, raw_size=st.st_size, raw_mtime=st.st_mtime, raw_path=str(raw),
                         settings=w._current_settings_json(), mask=np.full((600, 400), value, np.float32), app_version='t')


def test_load_with_no_frame_opens_recorded_raw_and_applies(app, tmp_path, monkeypatch):
    w, raw = _complete_window(tmp_path)
    state = _write_state(w, raw, tmp_path)
    before = (raw.read_bytes(), os.stat(raw).st_mtime_ns)
    calls = []
    monkeypatch.setattr('app.wp_ui.window.QFileDialog.getOpenFileName', lambda *a, **k: calls.append(a[1]) or (str(state), ''))
    try:
        assert w.raw_path is None
        w.load_state()
        assert w.raw_path == str(raw) and calls == ['Load state']  # RAW opened without a second picker
        pushes = [x for x in w.services.history.calls if x[0] == 'push']
        assert len(pushes) == 1 and float(pushes[0][1].after[0, 0]) == 0.5  # applied as one undoable patch
        assert list((tmp_path / 'frame' / 'states').glob('_before_load_*.deblurstate'))
        assert (raw.read_bytes(), os.stat(raw).st_mtime_ns) == before  # RAW untouched
    finally:
        w.close()


def test_load_with_no_frame_and_missing_raw_asks_for_raw(app, tmp_path, monkeypatch):
    w, raw = _complete_window(tmp_path)
    state = _write_state(w, raw, tmp_path)
    moved = tmp_path / 'b.rw2'; raw.rename(moved)
    w.services.frames.frame_dirs[str(moved)] = str(tmp_path / 'frame')
    seq = iter([(str(state), ''), (str(moved), '')]); titles = []
    monkeypatch.setattr('app.wp_ui.window.QFileDialog.getOpenFileName', lambda *a, **k: titles.append(a[1]) or next(seq))
    monkeypatch.setattr('app.wp_ui.window.QMessageBox.exec', lambda self: 0)  # mismatch dialog (name differs) -> default Cancel
    try:
        w.load_state()
        assert titles == ['Load state', 'Open the RAW for this state'] and w.raw_path == str(moved)
        assert not [x for x in w.services.history.calls if x[0] == 'push']  # mismatch dialog cancelled: nothing applied
    finally:
        w.close()


def test_load_matching_frame_applies_one_undoable_patch_and_backup_failure_aborts(app, tmp_path, monkeypatch):
    w, raw = _complete_window(tmp_path)
    monkeypatch.setattr('app.wp_ui.window.QFileDialog.getOpenFileName', lambda *a, **k: (str(raw), ''))
    w.open_raw()
    state = _write_state(w, raw, tmp_path, 0.7)
    monkeypatch.setattr('app.wp_ui.window.QFileDialog.getOpenFileName', lambda *a, **k: (str(state), ''))
    try:
        monkeypatch.setattr(S, 'write_backup', lambda *a, **k: (_ for _ in ()).throw(S.StateError('disk full')))
        monkeypatch.setattr('app.wp_ui.window.QMessageBox.warning', lambda *a, **k: None)
        w.load_state()
        assert w.services.mask.mask[0, 0] == 0.0 and not [x for x in w.services.history.calls if x[0]=='push']  # aborted, nothing changed
        monkeypatch.undo()
        monkeypatch.setattr('app.wp_ui.window.QFileDialog.getOpenFileName', lambda *a, **k: (str(state), ''))
        w.load_state()
        pushes = [x for x in w.services.history.calls if x[0] == 'push']
        assert len(pushes) == 1
        patch = pushes[0][1]
        assert np.array_equal(patch.before, np.zeros((600, 400), np.float32)) and float(patch.after[0, 0]) == np.float32(0.7)
    finally:
        w.close()


def test_recorded_raw_path_rejects_unc_device_and_relative():
    from app.wp_ui.window import _is_local_abs_path
    b=chr(92)
    for bad in (b*2+"host"+b+"share"+b+"a.rw2", "//host/share/a.rw2", b*2+"?"+b+"C:"+b+"a.rw2", b*2+"."+b+"C:"+b+"a.rw2", "a.rw2", "sub"+b+"a.rw2", "", "C:a.rw2"):
        assert not _is_local_abs_path(bad), bad
    assert _is_local_abs_path("C:"+b+"photos"+b+"a.rw2")
