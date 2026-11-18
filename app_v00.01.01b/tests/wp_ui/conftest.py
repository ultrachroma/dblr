"""V0101B-W18-V: test windows are closed while FakeJob/preview state may still be busy. W18's close path would then open a real modal
dialog on a later event-loop pass and hang the suite. Default to 'cancel' (same result as the old close); W18 tests monkeypatch _ask_exit themselves."""
import pytest


@pytest.fixture(autouse=True)
def _exit_dialog_never_blocks(monkeypatch):
    from app.wp_ui.window import MainWindow
    monkeypatch.setattr(MainWindow, '_ask_exit', lambda self, blockers: 'cancel')


@pytest.fixture(autouse=True)
def _finish_test_windows():
    """V0101B-W22B: MainWindow.closeEvent only defers to request_exit (QTimer 0), and the fixture above makes that a cancel path,
    so tests that end with w.close() leave live top-level windows. Those windows were still alive when the interpreter finalised
    and Qt tore the QApplication down under them: native access violation (exit 139 / 0xC0000005), after the tests had passed.
    Finish every MainWindow the way the real exit path ends (_closing set, then close), then delete it and drain deferred deletes."""
    yield
    from PySide6.QtCore import QCoreApplication, QEvent
    from PySide6.QtWidgets import QApplication
    from app.wp_ui.window import MainWindow
    app = QApplication.instance()
    if app is None:
        return
    for w in app.topLevelWidgets():
        if isinstance(w, MainWindow):
            try:
                w._closing = True; w._exit_timer.stop()
                try: w._quiesce(2.0)
                except Exception: pass  # some tests plant stub futures/threads; teardown must still close and delete the window
                w.close(); w.deleteLater()
            except RuntimeError:
                pass  # already deleted by the test
    app.processEvents()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
