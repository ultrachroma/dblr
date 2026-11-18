"""I4: run_deblur.cmd --check must propagate the child's exit code (validator V-WORKABLE-11 defect)."""
import os
import subprocess
import sys

import pytest

CMD = os.path.join(os.path.dirname(__file__), "..", "..", "run_deblur.cmd")
pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="Windows launcher")


def _run(python):
    env = dict(os.environ, DEBLUR_PYTHON=python)
    return subprocess.run(["cmd", "/c", os.path.abspath(CMD), "--check"], capture_output=True, text=True, env=env, timeout=120)


def test_check_good_interpreter_exits_zero_and_prints_ok():
    r = _run(sys.executable)
    if r.returncode != 0 and "No module" in r.stderr:
        pytest.skip("test interpreter lacks app deps")
    assert r.returncode == 0 and "OK" in r.stdout


def test_check_failing_child_propagates_nonzero():
    r = _run(os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "where.exe"))
    assert r.returncode != 0


def test_check_missing_python_exits_2():
    assert _run(r"C:\definitely\missing\python.exe").returncode == 2
