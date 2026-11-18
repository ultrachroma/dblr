"""WP-07 model worker contract: decode + MLWNet + MISC + face mask in a SUBPROCESS (spec 3, 4.2, 10).

The parent API (ModelWorker) runs in the app process; the child is a separate python process started with
RuntimeConfig interpreters. Child -> parent messages: one JSON object per stdout line
(schemas/worker_messages.schema.json). stderr is captured for logs/WorkerError.tail.

Child outputs (into frame_dir, each as <name>.part then os.replace): view.npy, keep.npy (from v04 v4lib decode_v4 /
exposure / views / oog_keep), mlwnet.npy, misc.npy (v04 run_tiled_v4 tiling 1280 / overlap 256, float16),
auto_mask.npy (v04 chain_v4.face_mask recipe; zeros if no face or face models missing), decode_info.json last.
The child never writes the manifest; the parent's caller (integration) calls FrameStore.commit_processing on 'done'.

Cancel: terminate ONLY the child process tree started by this worker (by PID/handle; never by process name).
Never touch Lightroom, Photoshop, ComfyUI or any other process.
"""
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, Optional, Protocol, runtime_checkable

from .params import FaceDetectParams


class JobKind(str, Enum):
    """Child job kinds. PREP = the v1 job (decode + models + face mask). FACES and ADD_FACE (W25) run on the cached
    misc.npy only (error 'cache_missing' if it is gone) and are cancellable; progress uses Stage.FACE_MASK."""
    PREP = "prep"
    FACES = "faces"          # re-detect with FaceDetectParams; writes faces.json, faces/face_<n>.npy and auto_mask.npy per the Keep/Replace choice
    ADD_FACE = "add_face"    # click-to-add: window centred at the click (x, y in upright image pixels)


class Stage(str, Enum):
    DECODE = "decode"
    MLWNET = "mlwnet"
    MISC = "misc"
    FACE_MASK = "face_mask"
    READY = "ready"


STAGE_LABELS = {Stage.DECODE: "Decode", Stage.MLWNET: "MLWNet", Stage.MISC: "MISC",
                Stage.FACE_MASK: "Face mask", Stage.READY: "Ready"}


@dataclass(frozen=True)
class WorkerEvent:
    """kind: 'progress' | 'log' | 'done' | 'error' | 'cancelled'. fraction: 0..1 within the stage or None.
    elapsed_s: since job start. payload: kind-specific (done: {'outputs': {...}, 'stage_seconds': {...},
    'peak_vram_bytes': int, 'face_mask_status': 'ok'|'no_face'|'models_missing', 'faces': int (W25, optional)};
    error: {'tail': str}). decode_info.json gets the optional integer 'faces' (count of detected faces) in v00.01.01b."""
    kind: str
    stage: Optional[Stage]
    fraction: Optional[float]
    elapsed_s: float
    message: str = ""
    payload: Dict[str, Any] = field(default_factory=dict)


WorkerEventCallback = Callable[[WorkerEvent], None]


@dataclass(frozen=True)
class RuntimeConfig:
    """Interpreters and roots. python_models: venv with torch (+CUDA) for MLWNet/MISC/face mask.
    python_decode: venv with rawpy for decode (may equal python_models). repo_root: MAIN checkout (weights, repos, v04)."""
    python_models: str
    python_decode: str
    repo_root: str


@dataclass(frozen=True)
class VramStatus:
    """free/total from the CUDA driver at check time. required_bytes: MEASURED peak + 10 % margin, recorded in
    app/DECISIONS.md by WP-07. Until measured: required_bytes=None, measured=False, ok=True, and message says the
    requirement is unmeasured (no invented threshold; spec 10 says the figure must be MEASURED)."""
    gpu_name: str
    free_bytes: int
    total_bytes: int
    required_bytes: Optional[int]
    ok: bool
    measured: bool
    message: str


@runtime_checkable
class JobHandle(Protocol):

    def cancel(self) -> None:
        """Terminate the child process tree; partial *.part files are removed; emits a 'cancelled' event."""
        ...

    def wait(self, timeout: Optional[float] = None) -> Optional[int]:
        """Block until the child exits (or timeout); returns returncode or None."""
        ...

    @property
    def running(self) -> bool: ...


@runtime_checkable
class ModelWorker(Protocol):

    def check_vram(self) -> VramStatus:
        """Query free VRAM without loading models (e.g. nvidia-smi or a short child). Raises errors.GpuUnavailableError."""
        ...

    def start(self, raw_path: str, frame_dir: str, on_event: WorkerEventCallback,
              face_models_available: bool = True) -> JobHandle:
        """Start the child. on_event is called from a reader thread (callers marshal to the UI thread).
        Raises errors.VramInsufficientError before starting if check_vram().ok is False.
        Total wall time target <= conventions.MAX_SECONDS_PER_IMAGE (v04 measured 93-123 s)."""
        ...


@runtime_checkable
class FaceJobWorker(Protocol):
    """v00.01.01b additions (W25), implemented by the real worker in W29; separate from ModelWorker so v1 fakes still
    satisfy ModelWorker. Both jobs need the cached misc.npy and a COMPLETE frame; on_event as in ModelWorker.start.
    Result of 'done': payload {'faces': int, 'face_mask_status': ...}; files written as .part then os.replace."""

    def detect_faces(self, frame_dir: str, params: "FaceDetectParams", replace: bool,
                     on_event: WorkerEventCallback) -> JobHandle:
        """Job FACES. replace=True rewrites faces.json/crops and auto_mask.npy; False (Keep) adds new faces only and
        leaves existing faces, masks and edits alone."""
        ...

    def add_face(self, frame_dir: str, x: float, y: float, on_event: WorkerEventCallback) -> JobHandle:
        """Job ADD_FACE at (x, y) upright image pixels."""
        ...
