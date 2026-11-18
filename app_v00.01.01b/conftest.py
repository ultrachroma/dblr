"""pytest bootstrap: load this folder's _bootstrap.py by path and register package `app` before tests import it."""
import importlib.util
import pathlib

_HERE = pathlib.Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("_deblur_bootstrap", _HERE / "_bootstrap.py")
_boot = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_boot)
_boot.register_app_package()


# --- W51: no test may reach the user's live DeBlur instance -------------------------------------------
# The production single-instance key (per user, per version) belongs to the running app. Every test gets
# a unique key, and any attempt to acquire the production key fails the test instead of raising a dialog.
import os as _os
import time as _time

import pytest as _pytest

from app.wp_integration import single_instance as _si

_PRODUCTION_KEY = _si.default_key()


@_pytest.fixture(autouse=True)
def _isolate_single_instance(monkeypatch, request):
    unique = f"DeBlurTest-{_os.getpid()}-{_time.time_ns()}-{abs(hash(request.node.nodeid)) % 10**8}"
    monkeypatch.setattr(_si, "default_key", lambda user=None: unique)
    real_acquire = _si.SingleInstance.acquire

    def guarded_acquire(self, timeout_ms=_si.PROBE_TIMEOUT_MS):
        if self.key == _PRODUCTION_KEY:
            raise RuntimeError("test attempted to use the production single-instance key")
        return real_acquire(self, timeout_ms)

    monkeypatch.setattr(_si.SingleInstance, "acquire", guarded_acquire)
    yield
