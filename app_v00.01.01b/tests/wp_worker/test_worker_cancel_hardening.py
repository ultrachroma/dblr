"""H-WRK / N1: cancel() cleanup hardening. CPU-only, stub child processes; no GPU, no model run."""
import logging
import subprocess
import sys
import time
from pathlib import Path

import pytest

import app.wp_worker.worker as worker_mod
from app.wp_worker.worker import _Job


def _spawn(tmp_path, source):
    script = tmp_path / "stub_child.py"
    script.write_text(source, encoding="utf-8")
    proc = subprocess.Popen([sys.executable, str(script)], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, encoding="utf-8", bufsize=1,
                            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0,
                            start_new_session=sys.platform != "win32")
    events = []
    return _Job(proc, tmp_path, events.append), events


def _exited_job(tmp_path):
    job, events = _spawn(tmp_path, "import sys\nsys.exit(0)\n")
    assert job.wait(120) == 0
    return job, events


def _running_job(tmp_path):
    job, events = _spawn(tmp_path, "import time\ntime.sleep(60)\n")
    time.sleep(0.2)
    assert job.running
    return job, events


def _flaky_unlink(monkeypatch, name, failures):
    """Path.unlink raises PermissionError `failures` times for `name`, then delegates to the real unlink."""
    real = Path.unlink
    state = {"left": failures, "calls": 0}

    def fake(self, *args, **kwargs):
        if self.name == name:
            state["calls"] += 1
            if state["left"] > 0:
                state["left"] -= 1
                raise PermissionError(13, "locked (stub)", str(self))
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", fake)
    return state


def test_cancel_survives_locked_part(tmp_path, monkeypatch):
    part = tmp_path / "frame.part"
    part.write_text("partial")
    job, _ = _exited_job(tmp_path)
    state = _flaky_unlink(monkeypatch, "frame.part", failures=3)
    job.cancel()  # must not raise
    assert not part.exists()
    assert state["calls"] == 4  # 3 PermissionError then success


def test_cancel_locked_part_permanent_is_bounded_and_logged(tmp_path, monkeypatch, caplog):
    part = tmp_path / "frame.part"
    part.write_text("partial")
    job, _ = _exited_job(tmp_path)
    _flaky_unlink(monkeypatch, "frame.part", failures=10**9)
    caplog.set_level(logging.WARNING, logger="deblur")
    started = time.monotonic()
    job.cancel()  # must not raise
    elapsed = time.monotonic() - started
    assert elapsed <= worker_mod.PART_CLEANUP_BUDGET_S + 60  # W48: generous ceiling, bounded but not a timing gate
    assert part.exists()  # residue left in place
    assert any(r.name == "deblur" and r.levelno == logging.WARNING and "frame.part" in r.getMessage()
               for r in caplog.records)


def test_cancel_idempotent(tmp_path, monkeypatch):
    job, events = _running_job(tmp_path)
    kills = []
    real_kill = _Job._kill_child

    def spy(self, process_job):
        kills.append(1)
        return real_kill(self, process_job)

    monkeypatch.setattr(_Job, "_kill_child", spy)
    job.cancel()
    job.cancel()  # second call: no re-kill, no raise
    job.cancel()
    assert len(kills) == 1
    assert job.wait(120) is not None
    assert not job.running
    # W48: the 'cancelled' event is emitted by the reader thread after the process exits; poll with a ceiling.
    deadline = time.monotonic() + 120
    while sum(1 for e in events if e.kind == "cancelled") == 0 and time.monotonic() < deadline:
        time.sleep(.05)
    assert sum(1 for e in events if e.kind == "cancelled") == 1


def test_repeat_cancel_retries_cleanup_after_exit(tmp_path, monkeypatch):
    part = tmp_path / "frame.part"
    part.write_text("partial")
    job, _ = _running_job(tmp_path)
    _flaky_unlink(monkeypatch, "frame.part", failures=10**9)  # locked during first cancel
    job.cancel()
    assert job.wait(120) is not None
    assert part.exists()  # residue after bounded cleanup
    # lock released; repeat cancel must retry cleanup without re-killing
    monkeypatch.undo()
    kills = []
    monkeypatch.setattr(_Job, "_kill_child", lambda self, pj: kills.append(1))
    job.cancel()
    assert kills == []
    assert not part.exists()


def test_cancel_after_worker_already_exited(tmp_path, monkeypatch):
    part = tmp_path / "frame.part"
    part.write_text("partial")
    job, events = _exited_job(tmp_path)
    kills = []
    monkeypatch.setattr(_Job, "_kill_child", lambda self, pj: kills.append(1))
    job.cancel()  # no raise, no kill of an exited process
    assert kills == []
    assert not part.exists()
    assert not any(e.kind == "cancelled" for e in events)  # reader only reports cancel when cancelled was set
