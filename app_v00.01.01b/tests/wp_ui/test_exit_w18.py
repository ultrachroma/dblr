"""V0101B-W18 acceptance: File > Exit and window X share one path (request_exit) with data-loss checks (note 27)."""
import pytest
from PySide6.QtGui import QKeySequence
from PySide6.QtWidgets import QApplication

from app.tests.wp_ui.fakes import FakeArrays, FakeJob, services
from app.wp_ui.window import MainWindow


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


def window(app, **kwargs):
    w = MainWindow(services(**kwargs)); w.resize(1100, 760); w.show(); app.processEvents(); return w


def exit_action(w):
    for menu_action in w.menuBar().actions():
        if menu_action.text() == 'File':
            for a in menu_action.menu().actions():
                if a.text() == 'Exit': return a
    raise AssertionError('File > Exit missing')


def fail_if_asked(*a, **k):
    raise AssertionError('dialog must not open when idle')


def test_idle_exit_closes_without_dialog(app, monkeypatch):
    w = window(app); monkeypatch.setattr(MainWindow, '_ask_exit', fail_if_asked)
    w.request_exit()
    assert not w.isVisible()


def test_exit_shortcut_is_ctrl_q(app):
    w = window(app)
    try:
        assert exit_action(w).shortcut() == QKeySequence('Ctrl+Q')
    finally: w.close()


def test_running_job_asks_with_three_buttons_and_stay_keeps_window_and_job(app, monkeypatch):
    w = window(app); seen = []
    w._job_generation = 1; w._busy_owner = ('job', 1); w.job = FakeJob(lambda ev: None, []); w._set_busy(True, ('job', 1))
    monkeypatch.setattr(MainWindow, '_ask_exit', lambda self, blockers: (seen.append(list(blockers)), 'stay')[1])
    try:
        w.request_exit()
        assert seen == [['job']]
        assert w.isVisible()
        assert w.job.cancels == 0 and w.job.running
    finally:
        w.job.running = False; w._busy_owner = None; w.close()


def test_cancel_job_and_exit_cancels_then_closes(app, monkeypatch):
    w = window(app)
    w._job_generation = 1; w._busy_owner = ('job', 1); w.job = FakeJob(lambda ev: None, []); w._set_busy(True, ('job', 1))
    monkeypatch.setattr(MainWindow, '_ask_exit', lambda self, blockers: 'cancel')
    w.request_exit()
    assert w.job.cancels == 1 and not w.job.running
    assert not w.isVisible()


def test_wait_exits_once_nothing_runs(app, monkeypatch):
    w = window(app)
    w._job_generation = 1; w._busy_owner = ('job', 1); w.job = FakeJob(lambda ev: None, []); w._set_busy(True, ('job', 1))
    monkeypatch.setattr(MainWindow, '_ask_exit', lambda self, blockers: 'wait')
    try:
        w.request_exit()
        assert w.isVisible() and w.job.cancels == 0
        w.job.running = False; w._busy_owner = None
        w._exit_wait_tick()
        assert not w.isVisible()
    finally: w.close()


def test_menu_and_window_x_follow_identical_call_sequence(app, monkeypatch):
    def record(w, calls):
        real_exit_now = w._exit_now
        def spy_exit_now():
            calls.append('_exit_now'); real_exit_now()
        real_request = w.request_exit
        def spy_request():
            calls.append('request_exit'); real_request()
        monkeypatch.setattr(w, '_exit_now', spy_exit_now)
        monkeypatch.setattr(w, 'request_exit', spy_request)

    menu_calls, x_calls = [], []
    w1 = window(app); record(w1, menu_calls); exit_action(w1).trigger()
    w2 = window(app); record(w2, x_calls); w2.close(); app.processEvents(); app.processEvents()
    assert menu_calls == x_calls == ['request_exit', '_exit_now']
    assert not w1.isVisible() and not w2.isVisible()


def test_exit_flushes_preferences(app, monkeypatch):
    w = window(app); flushed = []
    real_flush = w.flush_preferences
    monkeypatch.setattr(w, 'flush_preferences', lambda: (flushed.append(1), real_flush())[1])
    w.request_exit()
    assert flushed == [1] and not w.isVisible()


def test_exited_job_with_unhandled_done_event_still_blocks_exit(app, monkeypatch):
    """V0101B-W18-V: process exit precedes the UI 'done' handler (commit_processing); exiting in that gap would lose the processed frame."""
    w = window(app)
    w._job_generation = 1; w._busy_owner = ('job', 1); w.job = FakeJob(lambda ev: None, []); w._set_busy(True, ('job', 1))
    try:
        w.job.running = False   # process has exited, handler has not run yet
        assert w._exit_blockers() == ['job']
        seen = []
        monkeypatch.setattr(MainWindow, '_ask_exit', lambda self, blockers: (seen.append(list(blockers)), 'stay')[1])
        w.request_exit()
        assert seen == [['job']] and w.isVisible()
        w._busy_owner = None   # handler ran
        assert w._exit_blockers() == []
    finally: w.close()
