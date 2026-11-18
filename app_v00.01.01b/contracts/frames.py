"""WP-05 frame store contract: frame folder, versioned settings, crash recovery, reopen (spec 9).

LAYOUT: <dir of RAW>\\<RAW stem>_deblur\\ (or <DEBLUR_FRAME_ROOT>\\<stem>_deblur when that env var is set; tests MUST set it).
Files: conventions.FRAME_FILES. Exported DNGs: directly in the frame folder.

WRITE PROTOCOL (crash safety)
  begin_processing(): creates the folder if needed, writes WRITING_MARKER, deletes any stale frame_manifest.json.
  The worker (WP-07) writes view/mlwnet/misc/keep/auto_mask .npy and decode_info.json as <name>.part, then os.replace().
  commit_processing(): validates every model file (exists, npy header dtype/shape match conventions and decode_info),
  writes mask.npy (= auto_mask copy if absent) and settings.json (defaults if absent), writes frame_manifest.json
  LAST (atomic), then removes WRITING_MARKER. A folder is COMPLETE only if the manifest exists, the marker does not,
  and every manifest file exists with the recorded byte size except settings.json. For both COMPLETE and
  CACHE_CLEARED, settings.json must exist and pass schema validation; its recorded byte size is advisory.
  save_mask(): atomic (.part + os.replace), never touches model outputs.
  save_settings(): validates the schema, then atomically replaces settings.json alone (.part + os.replace).
  It leaves the manifest and model outputs unchanged.

The RAW itself is never opened for writing; nothing is written outside the frame folder.

v00.01.01b SIDECARS (W25, additive; FRAME_SCHEMA_VERSION stays 1; see FrameSidecarStore)
  Optional files next to the v1 files: settings_ext.json, faces.json, faces\\face_<n>.npy, param_history.json, states\\,
  and the optional model output bokeh.npy. They are never listed in manifest["files"], never required by probe or
  commit, a missing or corrupt sidecar reads as absent (never an error), and every write is atomic (.part + os.replace).
  settings.json and preferences.json keep their v1 shape so a v1 build opens frames saved by this version.
  clear_model_outputs removes bokeh.npy (it is in MODEL_OUTPUT_FILES) and keeps every sidecar; discard_for_redo
  additionally removes faces.json and faces\\ and keeps settings_ext.json, param_history.json and states\\.
"""
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Protocol, runtime_checkable

import numpy as np

from .datatypes import FaceInfo, FrameArrays
from .params import ExtParams, FrameSettings


class FrameStatus(str, Enum):
    NEW = "new"                          # no frame folder (or empty one): process
    COMPLETE = "complete"                # restore mask + settings, skip models
    CACHE_CLEARED = "cache_cleared"      # manifest says model outputs were cleared; mask/settings kept; models must rerun
    INCOMPLETE = "incomplete"            # marker, missing/invalid manifest or file, or wrong size (except settings.json)
    STALE_SCHEMA = "stale_schema"        # manifest schema_version != conventions.FRAME_SCHEMA_VERSION -> redo
    CORRUPT_MASK = "corrupt_mask"        # probe: unreadable/invalid NPY, wrong dtype/shape or truncated payload
    CORRUPT_SETTINGS = "corrupt_settings"  # settings.json unreadable or fails schema
    UNWRITABLE = "unwritable"            # folder cannot be created / written (spec 8)


@dataclass
class FrameProbe:
    """Result of probing a RAW's frame folder. details: USER-readable reasons. sizes: file name -> bytes."""
    status: FrameStatus
    raw_path: str
    frame_dir: str
    details: List[str] = field(default_factory=list)
    manifest: Optional[Dict[str, Any]] = None
    sizes: Dict[str, int] = field(default_factory=dict)


@runtime_checkable
class FrameStore(Protocol):

    def frame_dir_for(self, raw_path: str) -> str:
        """Absolute frame folder path for a RAW (honours DEBLUR_FRAME_ROOT). Pure; creates nothing."""
        ...

    def probe(self, raw_path: str) -> FrameProbe:
        """Classify the frame folder. Never modifies anything. Must finish in < 1 s for a 1 GB folder
        (NPY headers and sizes only for arrays). Check mask.npy structure without scanning its values;
        COMPLETE or CACHE_CLEARED does not certify the mask's finiteness or range."""
        ...

    def begin_processing(self, raw_path: str) -> str:
        """Create/prepare the folder for a model run; returns frame_dir. Raises errors.FrameFolderError if it cannot
        be created or written (then nothing is written anywhere)."""
        ...

    def commit_processing(self, frame_dir: str) -> FrameProbe:
        """Validate worker outputs and mark the folder COMPLETE (see WRITE PROTOCOL). Raises errors.FrameCorruptError."""
        ...

    def discard_for_redo(self, frame_dir: str, keep_user_data: bool) -> None:
        """Prepare a redo after INCOMPLETE / STALE_SCHEMA / CORRUPT_*: delete model outputs, manifest and marker.
        keep_user_data=True keeps mask.npy and settings.json when they are valid. Exported DNGs are NEVER deleted."""
        ...

    def load_arrays(self, frame_dir: str) -> FrameArrays:
        """Memory-map model outputs read-only and parse decode_info.json. Requires COMPLETE."""
        ...

    def load_mask(self, frame_dir: str) -> np.ndarray:
        """Load float32 (H, W) and validate finite values in [0, 1].
        Raises errors.FrameCorruptError(kind='corrupt_mask') for invalid structure or values.
        On reopen, route this error to mask corruption recovery.
        """
        ...

    def save_mask(self, frame_dir: str, mask: np.ndarray) -> None:
        """Validate float32 dtype, frame shape and finite values in [0, 1], then atomically replace mask.npy."""
        ...

    def load_settings(self, frame_dir: str) -> FrameSettings:
        """Parse settings.json (schemas/settings.schema.json). Raises FrameCorruptError(kind='corrupt_settings')."""
        ...

    def save_settings(self, frame_dir: str, settings: FrameSettings) -> None:
        """Validate against schemas/settings.schema.json, then atomically replace only settings.json.
        Include schema, schema_version, app_version, contract_version and updated_utc; leave the manifest unchanged.
        """
        ...

    def clear_model_outputs(self, frame_dir: str) -> int:
        """Delete conventions.MODEL_OUTPUT_FILES, keep masks/settings/DNGs, update manifest to cache_cleared.
        Returns bytes freed (sum of deleted file sizes).
        Raises errors.FrameFolderError (CCR-HARDENING-5):
        - a model output file is in use: deletion stops there and the manifest is not rewritten, so
          probe is still COMPLETE if nothing was deleted and never COMPLETE if some files were;
        - ownership of the folder for this RAW cannot be confirmed: nothing is deleted.
        If the manifest is missing or unreadable but decode_info.json raw_path confirms ownership, delete the
        model outputs, write no manifest and return the bytes freed."""
        ...

    def model_output_bytes(self, frame_dir: str) -> int:
        """Current on-disk bytes of MODEL_OUTPUT_FILES."""
        ...


@runtime_checkable
class FrameSidecarStore(Protocol):
    """v00.01.01b additions to the frame store (W25). Implemented by wp_frames.FileFrameStore; kept separate from
    FrameStore so v1 fakes still satisfy FrameStore. Every load_* returns None (or the v1 meaning) for a missing
    or corrupt file; every save_* is atomic and never touches model outputs, manifest or settings.json."""

    def has_ext_params(self, frame_dir: str) -> bool:
        """True when a valid settings_ext.json exists."""
        ...

    def load_ext_params(self, frame_dir: str) -> ExtParams:
        """settings_ext.json -> ExtParams. Missing or corrupt -> params.V1_EXT_PARAMS (bokeh_protect 0.0: a frame
        saved by v1 renders exactly as before). A NEW frame gets the app default (AppFiles.load_ext_preferences) written
        by the caller at first open via save_ext_params."""
        ...

    def save_ext_params(self, frame_dir: str, ext: ExtParams) -> None:
        """Validate (bokeh_protect 0..1, min_score/min_rel_size 0..1, max_faces 1..8), atomically replace settings_ext.json."""
        ...

    def load_sidecar(self, frame_dir: str, name: str) -> Optional[Dict[str, Any]]:
        """name in conventions.SIDECAR_JSON_FILES. Parsed JSON object whose schema/schema_version match, else None."""
        ...

    def save_sidecar(self, frame_dir: str, name: str, value: Dict[str, Any]) -> None:
        """Atomically write; schema, schema_version and updated_utc are set by the store. param_history.json needs an
        'entries' list. Raises errors.ContractViolation for an unknown name or an invalid value."""
        ...

    def load_bokeh(self, frame_dir: str) -> Optional[np.ndarray]:
        """bokeh.npy as a read-only float16 (H, W) memmap, validated against decode_info shape; None if absent/invalid."""
        ...

    def save_bokeh(self, frame_dir: str, bokeh: np.ndarray) -> None:
        """Validate float16 (H, W) matching decode_info (finite, 0..1), then atomically replace bokeh.npy."""
        ...

    def load_faces(self, frame_dir: str) -> Optional[List[FaceInfo]]:
        """faces.json -> FaceInfo list ordered by index; None if absent or invalid."""
        ...

    def save_faces(self, frame_dir: str, faces: List[FaceInfo]) -> None:
        """Validate and atomically replace faces.json (indexes unique, source auto|click). Crops are saved separately."""
        ...

    def load_face_crop(self, frame_dir: str, index: int) -> Optional[np.ndarray]:
        """faces/face_<index>.npy float16 (h, w) 0..1 (the face's mask window values), None if absent/invalid."""
        ...

    def save_face_crop(self, frame_dir: str, index: int, crop: np.ndarray) -> None:
        """Validate float16 2-D finite 0..1, atomically write faces/face_<index>.npy (creates faces/)."""
        ...

    def clear_faces(self, frame_dir: str) -> None:
        """Remove faces.json and faces/* (used by re-detect with Replace). Keeps everything else."""
        ...
