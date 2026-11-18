"""Subprocess supervisor for the DeBlur model pipeline."""
from __future__ import annotations

import json
import logging
import os
import subprocess
import threading
import time
from pathlib import Path
from typing import Optional

from app.contracts.errors import GpuUnavailableError, VramInsufficientError, WorkerError
from app.contracts.worker import RuntimeConfig, Stage, VramStatus, WorkerEvent

MEASURED_PEAK_VRAM_BYTES = 6_449_551_360
REQUIRED_VRAM_BYTES = (MEASURED_PEAK_VRAM_BYTES * 11 + 9) // 10

log = logging.getLogger("deblur")
PART_CLEANUP_BUDGET_S = 2.0  # total bounded wall time for *.part cleanup (N1)
PART_RETRY_FIRST_S = 0.02
PART_RETRY_MAX_S = 0.5


def _assign_kill_job(process):
    if os.name != "nt":
        return None
    import ctypes

    class BasicLimit(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_longlong), ("PerJobUserTimeLimit", ctypes.c_longlong),
                    ("LimitFlags", ctypes.c_uint32), ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", ctypes.c_uint32),
                    ("Affinity", ctypes.c_size_t), ("PriorityClass", ctypes.c_uint32),
                    ("SchedulingClass", ctypes.c_uint32)]

    class IoCounters(ctypes.Structure):
        _fields_ = [(name, ctypes.c_uint64) for name in
                    ("ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
                     "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]

    class ExtendedLimit(ctypes.Structure):
        _fields_ = [("BasicLimitInformation", BasicLimit), ("IoInfo", IoCounters),
                    ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.argtypes = (ctypes.c_void_p, ctypes.c_wchar_p)
    kernel.CreateJobObjectW.restype = ctypes.c_void_p
    kernel.SetInformationJobObject.argtypes = (ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32)
    kernel.SetInformationJobObject.restype = ctypes.c_int
    kernel.AssignProcessToJobObject.argtypes = (ctypes.c_void_p, ctypes.c_void_p)
    kernel.AssignProcessToJobObject.restype = ctypes.c_int
    kernel.CloseHandle.argtypes = (ctypes.c_void_p,)
    kernel.CloseHandle.restype = ctypes.c_int
    handle = kernel.CreateJobObjectW(None, None)
    if not handle:
        return None
    limits = ExtendedLimit()
    limits.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if not kernel.SetInformationJobObject(handle, 9, ctypes.byref(limits), ctypes.sizeof(limits)):
        kernel.CloseHandle(handle)
        return None
    if not kernel.AssignProcessToJobObject(handle, ctypes.c_void_p(int(process._handle))):
        kernel.CloseHandle(handle)
        return None
    return int(handle)


def _spawn_in_kill_job(args, **kwargs):
    """Popen that is inside the kill job before its first instruction runs: (process, job_handle_or_None).

    A plain Popen-then-assign leaves a window (the parent can be descheduled on a loaded machine) in
    which the child may spawn a grandchild that never joins the job and survives cancel().
    Windows: start suspended, assign, resume. Elsewhere the process group handles the tree.
    """
    if os.name != "nt":
        return subprocess.Popen(args, **kwargs), None
    import ctypes
    kwargs["creationflags"] = kwargs.get("creationflags", 0) | 0x4  # CREATE_SUSPENDED
    process = subprocess.Popen(args, **kwargs)
    try:
        job = _assign_kill_job(process)
        ntdll = ctypes.WinDLL("ntdll")
        ntdll.NtResumeProcess.argtypes = (ctypes.c_void_p,)
        ntdll.NtResumeProcess.restype = ctypes.c_long
        status = ntdll.NtResumeProcess(ctypes.c_void_p(int(process._handle)))
        if status != 0:
            raise OSError(f"NtResumeProcess failed: 0x{status & 0xffffffff:08x}")
    except BaseException:
        _close_kill_job(locals().get("job"))
        process.kill()
        process.wait()
        raise
    return process, job


def _close_kill_job(handle):
    if handle and os.name == "nt":
        import ctypes
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.CloseHandle.argtypes = (ctypes.c_void_p,)
        kernel.CloseHandle.restype = ctypes.c_int
        kernel.CloseHandle(ctypes.c_void_p(handle))


PROTO_PREFIX = "@@DEBLUR1 "  # W49: must equal wp_worker.child.PROTO_PREFIX (tested)


class _Job:
    def __init__(self, process, frame_dir, callback, process_job=None):
        self.process, self.frame_dir, self.callback = process, Path(frame_dir), callback
        self.started = time.monotonic()
        self.stderr_tail = []
        self.stage = Stage.DECODE
        self._cancelled = False
        self._lock = threading.Lock()
        self._process_job = process_job if process_job is not None else _assign_kill_job(process)
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()

    @property
    def running(self):
        return self.process.poll() is None

    def _emit(self, kind, stage=None, fraction=None, message="", payload=None, elapsed=None):
        self.callback(WorkerEvent(kind, stage, fraction, time.monotonic()-self.started if elapsed is None else elapsed,
                                  message, payload or {}))

    def _read(self):
        def stderr_read():
            for line in self.process.stderr:
                self.stderr_tail.append(line.rstrip())
                self.stderr_tail[:] = self.stderr_tail[-40:]
        err = threading.Thread(target=stderr_read, daemon=True)
        err.start()
        for line in self.process.stdout:
            if not line.startswith(PROTO_PREFIX):  # W49: library noise on stdout is logged and skipped, never a failure
                if line.strip(): log.info("worker non-protocol output ignored: %s", line.rstrip()[:300])
                continue
            try:
                data = json.loads(line[len(PROTO_PREFIX):])
                kind = data["kind"]
                stage = Stage(data["stage"]) if data.get("stage") else None
                if kind == "progress" and stage:
                    self.stage = stage
                self._emit(kind, stage, data.get("fraction"), data.get("message", ""), data.get("payload"), data.get("elapsed_s"))
            except (ValueError, KeyError, TypeError) as exc:
                self._emit("log", self.stage, message=f"Malformed worker message: {exc}: {line.rstrip()}")
        self.process.wait()
        err.join(timeout=.2)
        with self._lock:
            cancelled = self._cancelled
            process_job, self._process_job = self._process_job, None
        _close_kill_job(process_job)
        if cancelled:
            self._emit("cancelled", self.stage, message="Worker cancelled")
        elif self.process.returncode:
            raise_error = WorkerError("Model worker subprocess failed", self.stage.value, self.process.returncode,
                                      "\n".join(self.stderr_tail))
            self._emit("error", self.stage, message=str(raise_error), payload={"stage": raise_error.stage,
                       "returncode": raise_error.returncode, "tail": raise_error.tail})

    def wait(self, timeout: Optional[float] = None):
        try:
            self.process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            return None
        self._reader.join(timeout=1)
        return self.process.returncode

    def cancel(self) -> None:
        # Never raises for cleanup (N1). Kill path runs once; repeat calls only retry *.part cleanup after exit.
        with self._lock:
            if not self._cancelled and self.running:
                self._cancelled = True
                process_job, self._process_job = self._process_job, None
                kill = True
            else:
                process_job, kill = None, False
        if kill:
            self._kill_child(process_job)
        if self.process.poll() is not None:
            self._cleanup_parts()

    def _cleanup_parts(self) -> None:
        """Remove *.part files with bounded per-file retry (<= PART_CLEANUP_BUDGET_S). Residue is logged, not raised."""
        deadline = time.monotonic() + PART_CLEANUP_BUDGET_S
        try:
            from app.wp_frames.store import _real_subdir  # V0101B-W29-V: do not follow a faces/ link out of the frame folder
            faces_dir = _real_subdir(self.frame_dir, "faces")
            pending = list(self.frame_dir.glob("*.part")) + (list(faces_dir.glob("*.part")) if faces_dir is not None else [])
        except OSError as exc:
            log.warning("Could not list partial files in %s: %s", self.frame_dir, exc)
            return
        delay = PART_RETRY_FIRST_S
        while pending:
            still = []
            for part in pending:
                try:
                    part.unlink(missing_ok=True)
                except OSError:
                    still.append(part)
            pending = still
            remaining = deadline - time.monotonic()
            if not pending or remaining <= 0:
                break
            time.sleep(min(delay, remaining))
            delay = min(delay * 2, PART_RETRY_MAX_S)
        for part in pending:
            log.warning("Partial file left in place after bounded cleanup (locked?): %s", part)

    def _kill_child(self, process_job) -> None:
        if process_job:
            _close_kill_job(process_job)
        elif os.name == "nt":
            killer = subprocess.Popen(["taskkill", "/T", "/F", "/PID", str(self.process.pid)],
                                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            deadline = time.monotonic() + 1.8
            while self.process.poll() is None and time.monotonic() < deadline:
                time.sleep(.02)
            try:
                killer.wait(timeout=max(0.0, deadline-time.monotonic()))
            except subprocess.TimeoutExpired:
                pass
        else:
            import signal
            os.killpg(self.process.pid, signal.SIGTERM)
        try:
            self.process.wait(timeout=.15)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()


class Worker:
    def __init__(self, config: RuntimeConfig, child_path=None):
        self.config = config
        self.child_path = child_path

    def check_vram(self):
        try:
            out = subprocess.check_output(["nvidia-smi", "--id=0", "--query-gpu=name,memory.free,memory.total", "--format=csv,noheader,nounits"], text=True, timeout=5)
            name, free, total = out.splitlines()[0].split(",")
            free_bytes, total_bytes = int(free)*1024**2, int(total)*1024**2
            ok = free_bytes >= REQUIRED_VRAM_BYTES
            message = ("Measured requirement met" if ok else "Free VRAM is below measured requirement")
            return VramStatus(name.strip(), free_bytes, total_bytes, REQUIRED_VRAM_BYTES, ok, True, message)
        except (OSError, subprocess.SubprocessError, ValueError, IndexError) as exc:
            raise GpuUnavailableError(f"Unable to query GPU: {exc}") from exc

    def _spawn_child(self, args, folder, on_event, stage=None):
        child = Path(self.child_path) if self.child_path else Path(__file__).with_name("child.py")
        env = os.environ.copy()
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        proc, process_job = _spawn_in_kill_job([self.config.python_models, "-B", str(child), *args],
             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace",
             bufsize=1, creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0,
             start_new_session=os.name != "nt", env=env)
        job = _Job(proc, folder, on_event, process_job)
        if stage is not None:
            job.stage = stage
        return job

    def start(self, raw_path, frame_dir, on_event, face_models_available=True):
        status = self.check_vram()
        if not status.ok:
            required = status.required_bytes or REQUIRED_VRAM_BYTES
            raise VramInsufficientError(status.message, status.free_bytes, required)
        folder = Path(frame_dir)
        folder.mkdir(parents=True, exist_ok=True)
        return self._spawn_child(["--raw", str(Path(raw_path).resolve()),
             "--frame-dir", str(folder.resolve()), "--repo-root", str(Path(self.config.repo_root).resolve()),
             "--python-decode", self.config.python_decode, "--face-models", str(bool(face_models_available))],
             folder, on_event)

    # --- v00.01.01b FaceJobWorker (W25 contract, W29): jobs on the cached misc.npy, CPU only, no VRAM check ---------
    def _face_job_args(self, job, frame_dir):
        folder = Path(frame_dir)
        if not (folder / "misc.npy").is_file():
            raise WorkerError("cache_missing: misc.npy is gone; process the frame again", Stage.FACE_MASK.value, 3)
        return folder, ["--job", job, "--frame-dir", str(folder.resolve()),
                        "--repo-root", str(Path(self.config.repo_root).resolve())]

    def detect_faces(self, frame_dir, params, replace, on_event):
        folder, args = self._face_job_args("faces", frame_dir)
        args += ["--face-min-score", repr(float(params.min_score)), "--face-min-rel", repr(float(params.min_rel_size)),
                 "--face-max", str(int(params.max_faces)), "--replace", str(bool(replace))]
        return self._spawn_child(args, folder, on_event, Stage.FACE_MASK)

    def add_face(self, frame_dir, x, y, on_event):
        folder, args = self._face_job_args("add_face", frame_dir)
        args += ["--x", repr(float(x)), "--y", repr(float(y))]
        return self._spawn_child(args, folder, on_event, Stage.FACE_MASK)

    @staticmethod
    def ensure_bokeh(frame_dir) -> bool:
        """Old frames: create bokeh.npy from view.npy once (CPU, ~2 s); second call is a no-op. True if it computed.
        Runs in the caller's process (no models); call from a background thread."""
        from app.wp_worker import facejobs
        return facejobs.ensure_bokeh(frame_dir)
