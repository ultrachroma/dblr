"""V0101B-W22B: real exit path (window X -> deferred request_exit -> _exit_now -> app quit) neither crashes nor loses the save.

Background: pytest sometimes exited 139 (access violation at interpreter finalisation) after passing tests, because test windows
were left alive (see conftest._finish_test_windows). The real app exit was checked here and is clean."""
import os
import pathlib
import subprocess
import sys

import pytest
from PySide6.QtWidgets import QApplication

from app.tests.wp_ui.fakes import FakeArrays, services
from app.wp_ui.window import MainWindow

APP_DIR = pathlib.Path(__file__).resolve().parents[2]


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


def test_window_x_saves_frame_settings_and_closes(app):
    s = services(); w = MainWindow(s); w.resize(1100, 760); w.show(); app.processEvents()
    w.set_frame(FakeArrays(), 'frame.rw2', 'frame_data')
    slider = w.sliders['overall_amount']; slider.setValue(slider.value() + 1)
    s.frames.saved.clear()  # only saves made by the exit itself count
    w.close()          # the X button: closeEvent only schedules request_exit
    assert w.isVisible()
    app.processEvents()   # deferred request_exit runs
    assert not w.isVisible() and w._closing
    assert any(k == 'settings' for k, _ in s.frames.saved), 'frame settings must be saved on exit'


def test_finish_fixture_leaves_no_live_window_between_tests(app):
    """Guard for the harness fix: previous tests ended with w.close() (cancelled/deferred); nothing may survive into this test."""
    assert [w for w in app.topLevelWidgets() if isinstance(w, MainWindow)] == []


_SCRIPT = r'''
import sys
sys.path.insert(0, {app_dir!r})
import _bootstrap; _bootstrap.register_app_package()
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import QTimer
from app.tests.wp_ui.fakes import FakeArrays, services
from app.wp_ui.window import MainWindow
def main():
    app = QApplication(sys.argv)          # same shape as wp_integration.main.main
    window = MainWindow(services()); window.show()
    window.set_frame(FakeArrays(), 'frame.rw2', 'frame_data')
    QTimer.singleShot(200, window.close)  # user presses X
    return app.exec()
sys.exit(main())
'''


def test_real_app_exit_process_returns_zero_without_native_crash(tmp_path):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='-1', QT_QPA_PLATFORM='offscreen', PYTHONFAULTHANDLER='1',
               DEBLUR_FRAME_ROOT=str(tmp_path / 'frames'), DEBLUR_APP_DIR=str(tmp_path / 'appdir'))
    script = tmp_path / 'exit_run.py'; script.write_text(_SCRIPT.format(app_dir=str(APP_DIR)), encoding='utf-8')
    for _ in range(3):
        r = subprocess.run([sys.executable, '-X', 'faulthandler', str(script)], env=env, capture_output=True, text=True, timeout=120)
        assert r.returncode == 0, (r.returncode, r.stderr[-800:])
        assert 'fatal' not in r.stderr.lower()
