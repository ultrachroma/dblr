import json
import hashlib
import io
import os
import subprocess
import sys
import time

import cv2
import numpy as np
import pytest

from app.wp_worker.worker import _Job, _spawn_in_kill_job, REQUIRED_VRAM_BYTES, Worker
from app.contracts.worker import RuntimeConfig, VramStatus
from app.contracts.errors import GpuUnavailableError, VramInsufficientError
P = '@@DEBLUR1 '
from app.wp_worker.child import _loader_argv, _run_ordered_models, _v04_model_input


def launch(tmp_path, source):
    script = tmp_path / "fake_child.py"
    script.write_text(source, encoding="utf-8")
    proc, process_job = _spawn_in_kill_job([sys.executable, str(script)], stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, text=True, encoding="utf-8", bufsize=1,
        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0,
        start_new_session=sys.platform != "win32")
    events = []
    return _Job(proc, tmp_path, events.append, process_job), events


def test_events_order_and_malformed_line(tmp_path):
    stages = ["decode", "mlwnet", "misc", "face_mask", "ready"]
    lines = "\n".join(f"print({json.dumps(P + json.dumps({'v':1,'kind':'progress','stage':s,'fraction':1,'elapsed_s':i}))}, flush=True)" for i,s in enumerate(stages))
    job, events = launch(tmp_path, "print('bad-json', flush=True)\nprint('@@DEBLUR1 {not json', flush=True)\n" + lines + "\n")
    assert job.wait(3) == 0
    assert [e.stage.value for e in events if e.kind == "progress"] == stages
    assert any(e.kind == "log" and "Malformed" in e.message for e in events)


def test_crash_reports_stage_and_stderr(tmp_path):
    job, events = launch(tmp_path, "import sys\nprint('diagnostic tail', file=sys.stderr)\nsys.exit(7)\n")
    assert job.wait(120) == 7  # W48: generous ceiling, not a timing gate
    event = next(e for e in events if e.kind == "error")
    assert event.payload["stage"] == "decode"
    assert "diagnostic tail" in event.payload["tail"]


def test_cancel_removes_part_and_only_child_tree(tmp_path):
    part = tmp_path / "partial.part"
    part.write_text("partial")
    job, events = launch(tmp_path, "import time\nprint('@@DEBLUR1 {\"kind\":\"progress\",\"stage\":\"misc\",\"elapsed_s\":0}', flush=True)\ntime.sleep(30)\n")
    assert os.name != "nt" or job._process_job is not None
    time.sleep(.1)
    job.cancel()  # W48: no wall-clock gate on cancel; the wait below has a generous ceiling
    assert job.wait(120) is not None
    assert not part.exists()
    deadline = time.monotonic() + 120  # W48: event delivered by reader thread after exit; poll with a ceiling
    while not any(e.kind == "cancelled" for e in events) and time.monotonic() < deadline:
        time.sleep(.05)
    assert any(e.kind == "cancelled" for e in events)


def test_cancel_kills_own_grandchild(tmp_path):
    pid_file = tmp_path / "grandchild.pid"
    source = ("import subprocess,sys,time\n"
        "grandchild=subprocess.Popen([sys.executable,'-c','import time; time.sleep(30)'])\n"
        f"open({str(pid_file)!r},'w').write(str(grandchild.pid))\n"
        "time.sleep(30)\n")
    job, _ = launch(tmp_path, source)
    assert os.name != "nt" or job._process_job is not None
    # The pid file is created before it is written and a loaded machine can delay interpreter start-up:
    # wait (bounded) for a complete numeric pid instead of reading an absent or empty file.
    pid = _wait_pid(pid_file)
    try:
        assert pid is not None, "grandchild never reported its pid"
        assert _pid_alive(pid), "grandchild must be running before cancel"
        job.cancel()
        # The assertion proper: the grandchild is dead within a bound of cancel() returning. Job termination
        # is asynchronous by a few ms; on a starved machine the bound must not be what fails.
        deadline = time.monotonic() + 10
        while _pid_alive(pid) and time.monotonic() < deadline:
            time.sleep(.05)
        assert not _pid_alive(pid), "grandchild survived cancel"
    finally:
        job.cancel()


@pytest.mark.skipif(os.name != "nt", reason="Windows job object")
def test_cancel_kills_grandchild_spawned_before_job_assignment(tmp_path, monkeypatch):
    """Race seen under load: the child spawns before this process assigns it to the kill job."""
    import app.wp_worker.worker as worker_module
    real_assign = worker_module._assign_kill_job
    monkeypatch.setattr(worker_module, "_assign_kill_job", lambda proc: (time.sleep(2.0), real_assign(proc))[1])
    pid_file = tmp_path / "grandchild.pid"
    source = ("import subprocess,sys,time\n"
        "grandchild=subprocess.Popen([sys.executable,'-c','import time; time.sleep(30)'])\n"
        f"open({str(pid_file)!r},'w').write(str(grandchild.pid))\n"
        "time.sleep(30)\n")
    job, _ = launch(tmp_path, source)  # child starts suspended, so the slow assignment cannot be raced
    pid = _wait_pid(pid_file)
    assert pid is not None, "grandchild never reported its pid"
    try:
        assert _pid_alive(pid), "grandchild must be running before cancel"
        job.cancel()
        deadline = time.monotonic() + 10
        while _pid_alive(pid) and time.monotonic() < deadline:
            time.sleep(.05)
        assert not _pid_alive(pid), "grandchild spawned before job assignment survived cancel"
    finally:
        job.cancel()
        if _pid_alive(pid):  # test-owned process, only reached on failure
            subprocess.run(["taskkill", "/F", "/PID", str(pid)], capture_output=True)


def _wait_pid(pid_file, timeout=15):
    """Bounded wait for a complete numeric pid (the file exists before its content does)."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            text = pid_file.read_text(encoding="utf-8").strip()
        except FileNotFoundError:
            text = ""
        if text.isdigit():
            return int(text)
        time.sleep(.01)
    return None


def _pid_alive(pid):
    """Exact-PID liveness (no tasklist text matching; no subprocess that can time out under load)."""
    if os.name == "nt":
        import ctypes
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.restype = ctypes.c_void_p
        kernel.OpenProcess.argtypes = (ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32)
        kernel.WaitForSingleObject.argtypes = (ctypes.c_void_p, ctypes.c_uint32)
        kernel.CloseHandle.argtypes = (ctypes.c_void_p,)
        handle = kernel.OpenProcess(0x100000 | 0x1000, 0, pid)  # SYNCHRONIZE | QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        try:
            return kernel.WaitForSingleObject(handle, 0) == 258  # WAIT_TIMEOUT: still running
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def test_only_frame_folder_changes(tmp_path):
    before = {p.name for p in tmp_path.iterdir()}
    job, _ = launch(tmp_path, "print('noise', flush=True)\n")
    assert job.wait(3) == 0
    after = {p.name for p in tmp_path.iterdir()}
    assert after - before == {"fake_child.py"}


def test_misc_loader_receives_checkpoint_tag_not_child_flags():
    child_argv = ["child.py", "--raw", "frame.RW2", "--frame-dir", "frame"]
    assert _loader_argv("run_miscfilter.py", child_argv) == ["worker", "RealBlur_J"]
    assert _loader_argv("run_mlwnet.py", child_argv) == child_argv


def test_production_model_adapter_stages_are_ordered_with_stubs():
    events = []
    encoded_view = np.array([[[0.1234567, 0.654321, 0.999999]]], dtype=np.float32)
    buffer = io.BytesIO()
    np.save(buffer, encoded_view.astype(np.float16))
    buffer.seek(0)
    expected = np.load(buffer).astype(np.float32)
    model_input = _v04_model_input(encoded_view)
    assert np.array_equal(model_input, expected)
    captured = {}
    def loader(stage):
        events.append((stage, "load"))
        return stage + "-model"
    def runner(stage, model, image):
        events.append((stage, "run", model))
        captured[stage] = image.copy()
        return stage + "-output"
    outputs = _run_ordered_models(loader, runner,
        lambda stage, fraction, message: events.append((stage, "progress", fraction)), model_input)
    assert events == [
        ("mlwnet", "progress", 0), ("mlwnet", "load"), ("mlwnet", "run", "mlwnet-model"),
        ("misc", "progress", 0), ("misc", "load"), ("misc", "run", "misc-model"),
    ]
    assert outputs == {"mlwnet": "mlwnet-output", "misc": "misc-output"}
    assert np.array_equal(captured["mlwnet"], expected)
    assert np.array_equal(captured["misc"], expected)


def test_check_vram_uses_measured_requirement_and_free_memory(monkeypatch):
    monkeypatch.setattr("app.wp_worker.worker.subprocess.check_output", lambda *args, **kwargs: "Test GPU, 7000, 24000\n")
    status = Worker(RuntimeConfig("python", "python", "repo")).check_vram()
    assert status.measured
    assert status.required_bytes == REQUIRED_VRAM_BYTES
    assert status.free_bytes == 7000 * 1024**2
    assert status.ok


def test_check_vram_reports_insufficient_memory(monkeypatch):
    monkeypatch.setattr("app.wp_worker.worker.subprocess.check_output", lambda *args, **kwargs: "Test GPU, 6000, 24000\n")
    status = Worker(RuntimeConfig("python", "python", "repo")).check_vram()
    assert status.measured and not status.ok
    assert status.required_bytes == REQUIRED_VRAM_BYTES


def test_check_vram_query_failure_is_gpu_unavailable(monkeypatch):
    def fail(*args, **kwargs): raise OSError("nvidia-smi unavailable")
    monkeypatch.setattr("app.wp_worker.worker.subprocess.check_output", fail)
    with pytest.raises(GpuUnavailableError, match="nvidia-smi unavailable"):
        Worker(RuntimeConfig("python", "python", "repo")).check_vram()


def test_start_blocks_before_launch_when_vram_is_low(tmp_path, monkeypatch):
    config = RuntimeConfig("python", "python", str(tmp_path))
    status = VramStatus("Test GPU", 1, 24000, REQUIRED_VRAM_BYTES, False, True, "low")
    monkeypatch.setattr(Worker, "check_vram", lambda self: status)
    def forbidden(*args, **kwargs): raise AssertionError("child launched with insufficient VRAM")
    monkeypatch.setattr("app.wp_worker.worker.subprocess.Popen", forbidden)
    with pytest.raises(VramInsufficientError) as error:
        Worker(config).start("input.RW2", str(tmp_path / "frame"), lambda event: None)
    assert error.value.free_bytes == 1
    assert error.value.required_bytes == REQUIRED_VRAM_BYTES
    assert not (tmp_path / "frame").exists()


def test_worker_launch_prevents_bytecode_outside_frame_dir(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "bytecode_probe.py").write_text("VALUE = 1\n", encoding="utf-8")
    child = tmp_path / "fake_worker_child.py"
    child.write_text(
        "import argparse, json, sys, time\n"
        "p=argparse.ArgumentParser(); p.add_argument('--repo-root'); p.add_argument('--raw'); p.add_argument('--frame-dir'); p.add_argument('--python-decode'); p.add_argument('--face-models')\n"
        "a=p.parse_args(); sys.path.insert(0,a.repo_root); import bytecode_probe\n"
        "print('@@DEBLUR1 '+json.dumps({'v':1,'kind':'done','stage':'ready','elapsed_s':0.0}),flush=True)\n",
        encoding="utf-8")
    config = RuntimeConfig(sys.executable, sys.executable, str(repo))
    status = VramStatus("Test GPU", REQUIRED_VRAM_BYTES, 24000, REQUIRED_VRAM_BYTES, True, True, "ok")
    monkeypatch.setattr(Worker, "check_vram", lambda self: status)
    events = []
    job = Worker(config, child_path=child).start("input.RW2", str(tmp_path / "frame"), events.append)
    assert job.wait(5) == 0
    assert any(event.kind == "done" for event in events)
    assert not (repo / "__pycache__").exists()


@pytest.mark.gpu
@pytest.mark.realdata
def test_8882_pipeline_matches_v04(tmp_path, monkeypatch):
    manifest_path = __import__("pathlib").Path(__file__).parents[2] / "fixtures" / "real_fixtures_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    fixture = manifest["frames"]["_S5_8882"]["files"]
    for item in fixture:
        path = __import__("pathlib").Path(item["path"])
        if not path.is_file() or path.stat().st_size != item["bytes"]:
            pytest.skip(f"fixture unavailable or size mismatch: {item['path']}")
    paths = {item["role"]: item["path"] for item in fixture}
    root = tmp_path / "frames"
    frame_dir = root / "_S5_8882_deblur"
    frame_dir.mkdir(parents=True)
    monkeypatch.setenv("DEBLUR_FRAME_ROOT", str(root))
    monkeypatch.setenv("DEBLUR_APP_DIR", str(tmp_path / "app"))
    raw = paths["raw_source_READ_ONLY"]
    before = hashlib.sha256(__import__("pathlib").Path(raw).read_bytes()).hexdigest()
    python = r"N:\projects-cx-2026\ULTRACHROMA_2026_DeBlur\v03\motion_cmp\.venv_motion\Scripts\python.exe"
    config = RuntimeConfig(python, python, manifest["repo_root"])
    events = []
    started = time.monotonic()
    job = Worker(config).start(raw, str(frame_dir), events.append, face_models_available=True)
    returncode = job.wait(300)
    assert returncode == 0, [event.payload for event in events if event.kind == "error"]
    wall = time.monotonic() - started
    assert wall <= 300
    done = next(event for event in events if event.kind == "done")
    assert done.payload["peak_vram_bytes"] > 0
    assert set(done.payload["stage_seconds"]) == {"decode", "mlwnet", "misc", "face_mask"}
    view = np.load(frame_dir / "view.npy").astype(np.float32)
    keep = np.load(frame_dir / "keep.npy").astype(np.float32)
    mlwnet = np.load(frame_dir / "mlwnet.npy").astype(np.float32)
    misc = np.load(frame_dir / "misc.npy").astype(np.float32)
    view_diff = np.abs(view - np.load(paths["view.npy equivalent"]).astype(np.float32))
    assert np.mean(view_diff) <= 1e-5
    assert np.mean(view_diff > 1e-3) <= 1e-4
    assert np.max(np.abs(keep - np.load(paths["keep.npy equivalent"]).astype(np.float32))) <= 1e-3
    assert np.mean(np.abs(mlwnet - np.load(paths["mlwnet.npy equivalent"]).astype(np.float32))) <= 2e-3
    assert np.mean(np.abs(misc - np.load(paths["misc.npy equivalent"]).astype(np.float32))) <= 2e-3
    info = json.loads((frame_dir / "decode_info.json").read_text(encoding="utf-8"))
    oracle_stats = json.loads(open(paths["tiling stats"], encoding="utf-8").read())["stats"]
    for model in ("mlwnet", "misc"):
        for key in ("overlap_diff_mean", "overlap_diff_max"):
            assert abs(info["tiles"][model][key] - oracle_stats[model if model == "mlwnet" else "miscfilter_RealBlur_J_win1280"][key]) <= 0.1 * oracle_stats[model if model == "mlwnet" else "miscfilter_RealBlur_J_win1280"][key]
    got = np.load(frame_dir / "auto_mask.npy") > .5
    expected = cv2.imread(paths["v04 auto face mask, 8-bit PNG (w*255+0.5); /255 -> float mask"], cv2.IMREAD_GRAYSCALE) > 127
    assert np.logical_and(got, expected).sum() / max(1, np.logical_or(got, expected).sum()) >= .99
    assert hashlib.sha256(__import__("pathlib").Path(raw).read_bytes()).hexdigest() == before
    assert all(frame_dir in path.parents for path in tmp_path.rglob("*") if path.is_file())
