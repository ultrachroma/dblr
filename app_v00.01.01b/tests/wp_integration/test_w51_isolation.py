"""V0101B-W51: tests never touch the user's live app; the already-open path does not block headless."""
import getpass
import logging
import os
import subprocess
import sys
import time

import pytest

from app.version import APP_VERSION
from app.wp_integration import main as app_main
from app.wp_integration import single_instance as si
from tests.wp_integration.test_single_instance import ROOT, _holder_source


class _FakeApp:
    def __init__(self, argv):
        pass

    def setApplicationDisplayName(self, name):
        pass

    def exec(self):
        return 0


def _platform(monkeypatch, name):
    monkeypatch.setattr(app_main, "QApplication", _FakeApp)
    monkeypatch.setattr(app_main.QGuiApplication, "platformName", staticmethod(lambda: name), raising=False)


def _start_holder(key):
    proc = subprocess.Popen([sys.executable, "-c", _holder_source(key)], cwd=ROOT,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                            env={**os.environ, "PYTHONPATH": ROOT})
    assert "ACQ True" in proc.stdout.readline()
    return proc


def test_already_open_headless_logs_and_returns_without_dialog(monkeypatch, caplog):
    key = f"DeBlurTest-w51-headless-{time.time_ns()}"
    holder = _start_holder(key)
    try:
        _platform(monkeypatch, "offscreen")
        monkeypatch.setattr(app_main.QMessageBox, "information",
                            lambda *a, **k: pytest.fail("headless already-open path must not show a dialog"))
        caplog.set_level(logging.INFO, logger="deblur")
        assert app_main.main(["deblur"], instance_key=key) == 0
        assert any("already open" in r.getMessage() for r in caplog.records)
    finally:
        holder.kill(); holder.wait(timeout=30)


def test_already_open_on_desktop_still_shows_notice(monkeypatch):
    key = f"DeBlurTest-w51-desktop-{time.time_ns()}"
    holder = _start_holder(key)
    shown = []
    try:
        _platform(monkeypatch, "windows")
        monkeypatch.setattr(app_main.QMessageBox, "information", lambda *a, **k: shown.append(a[2]))
        assert app_main.main(["deblur"], instance_key=key) == 0
    finally:
        holder.kill(); holder.wait(timeout=30)
    assert shown == ["DBLR is already open. The open window was brought to the front."]


def test_guard_refuses_production_instance_key():
    prod = f"DeBlur-{APP_VERSION}-{si._safe(getpass.getuser())}"
    with pytest.raises(RuntimeError, match="production single-instance key"):
        si.SingleInstance(prod).acquire()


def test_fixtures_use_unique_default_key():
    assert si.default_key() != f"DeBlur-{APP_VERSION}-{si._safe(getpass.getuser())}"
