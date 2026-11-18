"""H-UI3: window dialogs take their text from messages.py; new-frame defaults; start and cancel guards during quiesce."""
from __future__ import annotations

import errno
import os
import re
import time
from dataclasses import replace
from threading import Event

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import pytest
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox

from app.contracts.appfiles import Preferences
from app.contracts.errors import WorkerError
from app.contracts.frames import FrameStatus
from app.contracts.params import FrameSettings, GainParams
from app.contracts.worker import Stage, WorkerEvent
from app.tests.wp_ui.fakes import FakeArrays, services
from app.wp_ui import messages as M
from app.wp_ui.messages import user_message
from app.wp_ui.window import MainWindow


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


class Dialogs:
    """Records every modal dialog instead of showing it. question() answers with `answer` (default Yes)."""

    def __init__(self, monkeypatch, answer=None):
        self.calls = []
        self.answer = answer
        for kind in ('warning', 'critical', 'information'):
            monkeypatch.setattr(QMessageBox, kind, self._recorder(kind))
        monkeypatch.setattr(QMessageBox, 'question', self._question)

    def _recorder(self, kind):
        def record(parent, title, text, *args, **kwargs):
            self.calls.append((kind, title, text))
            return QMessageBox.StandardButton.Ok
        return record

    def _question(self, parent, title, text, *args, **kwargs):
        self.calls.append(('question', title, text))
        return self.answer if self.answer is not None else QMessageBox.StandardButton.Yes

    def find(self, title):
        return [c for c in self.calls if c[1] == title]


def pump(app, done, timeout=5.0):
    """Run the Qt loop (timers and queued signals) until done() or timeout."""
    end = time.monotonic() + timeout
    while not done() and time.monotonic() < end:
        app.processEvents()
        time.sleep(0.01)
    app.processEvents()
    return done()


def assert_plain(text):
    """No OS codes, tracebacks, reprs, enum names or enum value strings in user-facing text."""
    for bad in ('WinError', 'Errno', 'Traceback', '<', 'Enum', 'FrameStatus.', 'DepState.', 'Stage.', '_'):
        assert bad not in text, f'{bad!r} leaked into: {text}'
    for member in (*FrameStatus, *Stage):
        assert not re.search(rf'\b{re.escape(member.value)}\b', text), f'enum value {member.value!r} leaked: {text}'


def open_with(monkeypatch, path='C:/raw/a.rw2'):
    monkeypatch.setattr(QFileDialog, 'getOpenFileName', lambda *a, **k: (path, ''))


def test_export_to_denied_folder_text_from_messages(app, monkeypatch):
    dialogs = Dialogs(monkeypatch)
    s = services()

    def denied(*args, **kwargs):
        raise PermissionError(errno.EACCES, 'Permission denied', 'C:/locked/out.dng')
    s.exporter.export_dng = denied
    monkeypatch.setattr(QFileDialog, 'getSaveFileName', lambda *a, **k: ('C:/locked/out.dng', 'Digital Negative (*.dng)'))
    w = MainWindow(s)
    try:
        w.set_frame(FakeArrays((600, 400)), 'C:/raw/a.rw2', 'C:/frames/a')
        w.export_current()
        assert pump(app, lambda: dialogs.find('Operation failed'))
        text = dialogs.find('Operation failed')[0][2]
        assert text == user_message(PermissionError(errno.EACCES, 'Permission denied', 'C:/locked/out.dng'))
        assert 'out.dng' in text
        assert_plain(text)
    finally:
        w.close()


def test_open_unreadable_raw_text_from_messages(app, monkeypatch):
    dialogs = Dialogs(monkeypatch)
    s = services()

    def unreadable(path):
        raise PermissionError(errno.EACCES, 'Permission denied', 'C:/raw/locked.rw2')
    s.raw.validate_input = unreadable
    open_with(monkeypatch, 'C:/raw/locked.rw2')
    w = MainWindow(s)
    try:
        w.open_raw()
        calls = dialogs.find('Cannot open RAW')
        assert len(calls) == 1
        assert calls[0][2] == user_message(PermissionError(errno.EACCES, 'Permission denied', 'C:/raw/locked.rw2'))
        assert 'locked.rw2' in calls[0][2]
        assert_plain(calls[0][2])
    finally:
        w.close()


def test_worker_error_text_from_messages(app, monkeypatch):
    dialogs = Dialogs(monkeypatch)
    ev = WorkerEvent('error', Stage.DECODE, None, 0.5, 'Traceback (most recent call last): [WinError 5] Access is denied', {})
    s = services(worker_events=[ev])
    open_with(monkeypatch)
    w = MainWindow(s)
    try:
        w.open_raw()
        calls = dialogs.find('Processing failed')
        assert len(calls) == 1
        assert calls[0][2] == user_message(WorkerError('x', Stage.DECODE, -1))
        assert 'Decoding the RAW file' in calls[0][2]
        assert_plain(calls[0][2])
    finally:
        w.close()


def test_preview_error_text_from_messages(app, monkeypatch):
    dialogs = Dialogs(monkeypatch)
    s = services()

    def no_space(*args, **kwargs):
        raise OSError(errno.ENOSPC, 'No space left on device')
    s.region.render_full = no_space
    w = MainWindow(s)
    try:
        w.set_frame(FakeArrays((600, 400)), 'C:/raw/a.rw2', 'C:/frames/a')
        w.preview_full()
        assert pump(app, lambda: dialogs.find('Preview failed'))
        text = dialogs.find('Preview failed')[0][2]
        assert text == user_message(OSError(errno.ENOSPC, 'No space left on device'))
        assert_plain(text)
    finally:
        w.close()


def test_recover_prompt_text_from_messages(app, monkeypatch):
    dialogs = Dialogs(monkeypatch, answer=QMessageBox.StandardButton.No)
    s = services()
    s.frames.status = FrameStatus.INCOMPLETE
    open_with(monkeypatch)
    w = MainWindow(s)
    try:
        w.open_raw()
        prompts = dialogs.find('Recover frame data')
        assert len(prompts) == 1
        assert prompts[0][2] == M.recover_prompt(FrameStatus.INCOMPLETE)
        assert_plain(prompts[0][2])
    finally:
        w.close()


def test_new_frame_uses_default_params(app, monkeypatch):
    Dialogs(monkeypatch)
    s = services()
    s.frames.status = FrameStatus.NEW
    open_with(monkeypatch)
    w = MainWindow(s)
    try:
        s.appfiles.prefs = Preferences(default_params=replace(GainParams(), overall_amount=0.42))
        w.open_raw()
        assert w.params.overall_amount == pytest.approx(0.42)
        assert w.sliders['overall_amount'].value() == 420
    finally:
        w.close()


def test_existing_frame_keeps_saved_params(app, monkeypatch):
    Dialogs(monkeypatch)
    s = services()
    s.frames.status = FrameStatus.COMPLETE
    saved = replace(FrameSettings(), params=replace(GainParams(), overall_amount=0.2))
    s.frames.load_settings = lambda frame_dir: saved
    open_with(monkeypatch)
    w = MainWindow(s)
    try:
        s.appfiles.prefs = Preferences(default_params=replace(GainParams(), overall_amount=0.42))
        w.open_raw()
        assert w.params.overall_amount == pytest.approx(0.2)
        assert w.sliders['overall_amount'].value() == 200
    finally:
        w.close()


def test_start_blocked_while_quiescing(app, monkeypatch):
    Dialogs(monkeypatch)
    s = services()
    started = []
    real_start = s.worker.start

    def spy_start(*args, **kwargs):
        started.append(args)
        return real_start(*args, **kwargs)
    s.worker.start = spy_start
    w = MainWindow(s)
    try:
        w.raw_path = 'C:/raw/a.rw2'
        w._quiescing = True
        w.start_processing()
        assert started == []
        assert w.statusBar().currentMessage() == M.START_BLOCKED_TEXT
    finally:
        w._quiescing = False
        w.close()


def test_cancelled_service_job_reported(app, monkeypatch):
    dialogs = Dialogs(monkeypatch)
    s = services()
    w = MainWindow(s)
    gate = Event()
    started = [Event(), Event()]

    def blocker(i):
        started[i].set()
        gate.wait(5)
    try:
        for i in range(2):
            w._region_executor.submit(blocker, i)
        assert pump(app, lambda: all(e.is_set() for e in started))
        # Both workers are busy, so this job is still queued when quiesce cancels it.
        w._run_service_async(lambda: 'done', lambda result: None)
        assert w._quiesce(0.5)
        calls = dialogs.find('Operation failed')
        assert len(calls) == 1
        assert calls[0][2] == M.QUEUED_CANCELLED_TEXT
        assert_plain(calls[0][2])
    finally:
        gate.set()
        w.close()
