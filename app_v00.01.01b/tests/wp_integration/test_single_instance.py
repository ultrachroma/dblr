"""Single-instance guard (note 39). Offscreen only; no GPU, no real frames.

Server + client in ONE process crashes Qt (segfault) when a QApplication is recreated later in the same
pytest run, so the raise round-trip runs across two processes instead.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import QCoreApplication, QDir
from PySide6.QtNetwork import QLocalServer
from PySide6.QtWidgets import QApplication

from app.version import APP_VERSION
from app.wp_integration.single_instance import SingleInstance, default_key

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BOOTSTRAP = os.path.join(ROOT, "_bootstrap.py")


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def _key(tag):
    return f"DeBlurTest-{tag}-{os.getpid()}-{time.time_ns()}"


def _holder_source(key):
    """Child process: bootstrap the 'app' package, take the guard, print RAISED on a raise request."""
    return "\n".join([
        "import sys, os, importlib.util",
        "os.environ['QT_QPA_PLATFORM'] = 'offscreen'",
        f"_s = importlib.util.spec_from_file_location('_b', {BOOTSTRAP!r})",
        "_m = importlib.util.module_from_spec(_s); _s.loader.exec_module(_m); _m.register_app_package()",
        "from PySide6.QtWidgets import QApplication",
        "from PySide6.QtCore import QTimer",
        "from app.wp_integration.single_instance import SingleInstance",
        "app = QApplication([])",
        f"g = SingleInstance({key!r})",
        "print('ACQ', g.acquire(), flush=True)",
        "g.raise_requested.connect(lambda: (print('RAISED', flush=True), app.quit()))",
        "QTimer.singleShot(15000, app.quit)",
        "app.exec()",
        "g.release()",
    ])


def test_default_key_is_per_version_and_per_user():
    key = default_key("Some User/x")
    assert key == f"DeBlur-{APP_VERSION}-Some_User_x"
    assert default_key("a") != default_key("b")


def test_raise_reaches_running_process(qapp):
    key = _key("proc")
    proc = subprocess.Popen(
        [sys.executable, "-c", _holder_source(key)],
        cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        env={**os.environ, "PYTHONPATH": ROOT},
    )
    try:
        assert "ACQ True" in proc.stdout.readline()
        second = SingleInstance(key)
        assert second.acquire() is False
        assert "RAISED" in proc.stdout.readline()
    finally:
        proc.wait(timeout=30)
    assert proc.returncode == 0


def test_release_allows_next_launch(qapp):
    key = _key("release")
    first = SingleInstance(key)
    assert first.acquire() is True
    assert first.listening is True
    first.release()
    assert first.listening is False
    again = SingleInstance(key)
    assert again.acquire() is True
    again.release()


def test_release_is_idempotent(qapp):
    guard = SingleInstance(_key("idem"))
    assert guard.acquire() is True
    guard.release()
    guard.release()


@pytest.mark.skipif(sys.platform == "win32", reason="stale endpoint is a file only on POSIX local sockets")
def test_stale_endpoint_does_not_block_launch(qapp):
    key = _key("stale")
    stale_path = os.path.join(QDir.tempPath(), key)
    with open(stale_path, "w") as fh:
        fh.write("stale")
    try:
        guard = SingleInstance(key)
        assert guard.acquire() is True
        assert guard.listening is True
        guard.release()
    finally:
        QLocalServer.removeServer(key)
        if os.path.exists(stale_path):
            os.remove(stale_path)
