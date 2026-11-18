"""Plain-language messages for user-facing dialogs (N6, part 1).

Pure formatter: no Qt imports, no I/O besides logging. Originals are logged via logger "deblur".

- user_message(exc) -> str  : one short sentence for any exception the window may show.
- status_text(value) -> str : one short sentence for a FrameStatus, DepState or worker Stage value.

Output never contains OS error codes, reprs, tracebacks, enum names or full paths (file name only).
"""

from __future__ import annotations

import errno
import logging
import re
from typing import Optional, Type, TypeVar

from app.contracts.deps import DepState
from app.contracts.errors import (
    AppFilesError,
    ContractViolation,
    DeBlurError,
    DependencyMissingError,
    DownloadError,
    ExportError,
    FrameCorruptError,
    FrameFolderError,
    GpuUnavailableError,
    HashMismatchError,
    OperationCancelled,
    OverwriteRefused,
    UnsupportedInputError,
    VramInsufficientError,
    WorkerError,
)
from app.contracts.frames import FrameStatus
from app.contracts.worker import Stage

logger = logging.getLogger("deblur")

GENERIC = "Something went wrong. Details are in the log."
UNKNOWN_STATUS = "This status could not be shown. Details are in the log."

# Window dialog and status texts (moved here from window.py, H-UI3).
BUSY_TEXT = "The app is still working on this frame. Wait a moment and try again. Nothing was deleted."
EXPORT_BUSY_TEXT = "An export is using this frame. Wait for it to finish, then try again. Nothing was deleted."
PROCESSING_BUSY_TEXT = "This frame is being processed. Wait for it to finish or cancel it, then try again. Nothing was deleted."
NO_CACHE_TEXT = "There is no saved processing data to clear for this frame."
CLOSED_SUFFIX = " The frame was closed. Open the RAW again to continue."
START_BLOCKED_TEXT = "The app is clearing data for this frame. Wait a moment, then press Process again."
QUEUED_CANCELLED_TEXT = "A background task was cancelled before it started. Nothing was changed. Try again when the app is idle."
PREFERENCES_UNREADABLE_TEXT = "Saved preferences could not be read. Defaults are used."

# Dependencies chip, banner and check (V0101B-W12, notes 22 and 7). "Redownload" never appears when nothing is missing.
DEPS_OK_TEXT = "Dependencies OK"
DEPS_MISSING_TEXT = "Dependencies missing ({n})"
DEPS_CHECK_TEXT = "Check for updates"
DEPS_BANNER_TEXT = "{n} dependency file(s) missing or changed. Processing needs them. Nothing downloads until you press a Download button."
DEPS_DETAILS_TEXT = "Details"
DEPS_DOWNLOAD_SELECTED_TEXT = "Download selected"
DEPS_DOWNLOAD_ALL_TEXT = "Download all"
DEPS_RETRY_TEXT = "Retry"
DEPS_PROCESS_TIP = "Processing needs missing dependencies. Use the banner above to download them."

# Frame section (V0101B-W13, notes 8, 23). Empty state is never a blank box.
FRAME_NONE_TEXT = "No frame open"
FRAME_NO_CACHE_TEXT = "Processed data: none"


def frame_cache_text(nbytes):
    """Cache size line for the Frame section. Pure formatter."""
    if not nbytes:
        return FRAME_NO_CACHE_TEXT
    return f"Processed data: {nbytes / (1024 * 1024):.1f} MB"
INVALID_NAME_TEXT = ("That file name cannot be used. Choose a shorter name without reserved words such as CON, "
                     "without the characters < > : \" / \\ | ? *, and without a trailing dot or space.")
MISSING_FOLDER_TEXT = "The folder to save to does not exist. Choose an existing folder and try again."
_MISSING_FOLDER_PREFIX = "output folder does not exist"
_INVALID_NAME_PREFIX = "invalid file name:"  # ExportError text from export._check_file_name

# Tokens that must never reach a user-facing string.
_FORBIDDEN = ("WinError", "Errno", "Traceback", "<", "Enum", "FrameStatus.", "DepState.", "Stage.")

_CODE_PREFIX = re.compile(r"\[(?:WinError|Errno) -?\d+\]\s*")
_WIN_PATH = re.compile(r"(?:(?<![A-Za-z])[A-Za-z]:[\\/]|\\\\)[^\s'\"<>|?*]*")
_POSIX_PATH = re.compile(r"(?<![\w.])/(?:[^\s'\"/]+/)+[^\s'\"/]*")
_BELONGS_TO = "Frame folder belongs to"

_E = TypeVar("_E", bound=DeBlurError)


class QueuedJobCancelled(DeBlurError):
    """A background service job was cancelled while still queued (it never started)."""


# --- text helpers --------------------------------------------------------------------------

def _basename(token: str) -> str:
    parts = [p for p in re.split(r"[\\/]", token.rstrip(".,;:)'\"")) if p]
    return parts[-1] if parts else ""


def _plain(text: str) -> Optional[str]:
    """Strip OS codes and reduce paths to file names. None if nothing usable or a forbidden token remains."""
    out = _CODE_PREFIX.sub("", text)
    out = _WIN_PATH.sub(lambda m: _basename(m.group(0)), out)
    out = _POSIX_PATH.sub(lambda m: _basename(m.group(0)), out)
    out = " ".join(out.split())
    if not out or any(tok in out for tok in _FORBIDDEN):
        return None
    return out


def _enum(cls, value):
    try:
        return cls(value)
    except (ValueError, TypeError):
        return None


def _file_name(exc: BaseException) -> str:
    fn = getattr(exc, "filename", None)
    return _basename(str(fn)) if fn else ""


def _phrase(name: str) -> str:
    return f"the file {name}" if name else "the file"


def _The(name: str) -> str:
    # Capitalise only the leading word; str.capitalize() would lowercase the file name.
    return "The " + _phrase(name)[len("the "):]


# --- status wording ------------------------------------------------------------------------

_FRAME_TEXT = {
    FrameStatus.NEW: "No saved data for this frame yet. It will be processed.",
    FrameStatus.COMPLETE: "Saved results were found and restored.",
    FrameStatus.CACHE_CLEARED: "Model results were cleared. They will be recomputed; the mask and settings are kept.",
    FrameStatus.INCOMPLETE: "Saved data is partial. Processing will be redone.",
    FrameStatus.STALE_SCHEMA: "Saved data is from an older app version. Processing will be redone.",
    FrameStatus.CORRUPT_MASK: "The saved mask is damaged. Redo processing to rebuild it.",
    FrameStatus.CORRUPT_SETTINGS: "The saved settings are damaged. Redo processing to rebuild them.",
    FrameStatus.UNWRITABLE: "The frame folder cannot be written to.",
}

_DEP_TEXT = {
    DepState.OK: "Installed. The size matches; the checksum was not checked.",
    DepState.VERIFIED: "Installed and checksum checked.",
    DepState.MISSING: "Not installed yet.",
    DepState.SIZE_MISMATCH: "The installed file has the wrong size. Download it again.",
    DepState.HASH_MISMATCH: "The installed file failed its checksum. Download it again.",
    DepState.NOT_DOWNLOADABLE: "This component cannot be downloaded. Set it up by following the install steps.",
}

_STAGE_TEXT = {
    Stage.DECODE: "Decoding the RAW file.",
    Stage.MLWNET: "Running the first model.",
    Stage.MISC: "Running the second model.",
    Stage.FACE_MASK: "Building the face mask.",
    Stage.READY: "Finishing.",
}

_STATUS_TABLES = (_FRAME_TEXT, _DEP_TEXT, _STAGE_TEXT)


def status_text(value) -> str:
    """Plain words for a FrameStatus, DepState or Stage member (or its raw value). Unknown -> generic, logged."""
    for table in _STATUS_TABLES:
        try:
            text = table.get(value)
        except TypeError:
            text = None
        if text is not None:
            return text
    logger.warning("status without user wording: %r", value)
    return UNKNOWN_STATUS


# --- exception wording ---------------------------------------------------------------------

def _map_os(exc: OSError) -> Optional[str]:
    name = _file_name(exc)
    win = getattr(exc, "winerror", None)
    if exc.errno == errno.ENOSPC or win == 112:
        return "Not enough free disk space. Free some space and try again."
    if win == 32:
        return f"{_The(name)} is in use by another program. Close it and try again."
    if isinstance(exc, FileNotFoundError) or exc.errno == errno.ENOENT:
        return f"{_The(name)} was not found. It may have been moved or deleted."
    if isinstance(exc, PermissionError) or win == 5 or exc.errno in (errno.EACCES, errno.EPERM):
        return (f"Access to {_phrase(name)} was denied. "
                "Check that the folder is not read-only, then try again.")
    return None


def _cache_conflict(message: str, path: str = "") -> str:
    """Note 36 wording: names the other file and the folder holding its processed data."""
    rest = message[len(_BELONGS_TO):].strip(" :")
    other = _plain(rest) or "another RAW"
    folder = _plain(path.replace("/", "\\").rsplit("\\", 1)[0]) if path else None
    where = f"in {folder}" if folder else "in this cache folder"
    return (f"A different file with the same name ({other}, {where}) already has processed data here; "
            "this cache folder cannot be used for this file.")


def _map(exc: BaseException) -> Optional[str]:
    if isinstance(exc, QueuedJobCancelled):
        return QUEUED_CANCELLED_TEXT
    if isinstance(exc, OverwriteRefused):
        name = _basename(str(getattr(exc, "path", "") or ""))
        target = f"{name} already exists" if name else "The output file already exists"
        return f"{target} and was not replaced. Choose another name or confirm the overwrite."
    if isinstance(exc, ExportError):
        message = str(exc)
        if message.startswith(_INVALID_NAME_PREFIX):
            return INVALID_NAME_TEXT
        if message.startswith(_MISSING_FOLDER_PREFIX):
            return MISSING_FOLDER_TEXT
        return _plain(message) or "The DNG could not be written. No partial file was kept."
    if isinstance(exc, FrameFolderError):
        message = str(exc)
        if message.startswith(_BELONGS_TO):
            return _cache_conflict(message, getattr(exc, "path", "") or "")
        return _plain(message) or "The frame folder cannot be used. Details are in the log."
    if isinstance(exc, FrameCorruptError):
        status = _enum(FrameStatus, getattr(exc, "kind", None))
        return _FRAME_TEXT.get(status) if status is not None else None
    if isinstance(exc, ContractViolation):
        return "The frame data does not match what the app expects. Check the input and try again."
    if isinstance(exc, WorkerError):
        step = _enum(Stage, getattr(exc, "stage", None))
        if step is None:
            return "Processing failed. Details are in the log."
        return f"Processing stopped. Step: {_STAGE_TEXT[step]} Details are in the log."
    if isinstance(exc, VramInsufficientError):
        return _plain(str(exc)) or "Not enough free GPU memory for this frame. Close other GPU programs and try again."
    if isinstance(exc, GpuUnavailableError):
        return "No usable CUDA GPU was found. Processing needs one."
    if isinstance(exc, DependencyMissingError):
        return "A required component is missing. Install it from the dependency list and try again."
    if isinstance(exc, HashMismatchError):
        return "A download failed its checksum and was removed. Try the download again."
    if isinstance(exc, DownloadError):
        return "The download failed. Check the connection and try again."
    if isinstance(exc, OperationCancelled):
        return "The operation was cancelled. Partial files were removed."
    if isinstance(exc, UnsupportedInputError):
        return "This file type is not supported. Open a camera RAW file."
    if isinstance(exc, AppFilesError):
        return "Saved settings could not be read. Defaults are used."
    if isinstance(exc, OSError):
        return _map_os(exc)
    return None


def inset_failed_text(plain: str) -> str:
    return "Inset preview failed: " + plain


def recover_prompt(status) -> str:
    return f"{status_text(status)} Redo processing now?"


def settings_not_saved(exc: BaseException) -> str:
    return "Settings were not saved. " + user_message(exc)


def clear_some_failed(problems, closed: bool) -> str:
    return "Some frames were not cleared. " + " ".join(dict.fromkeys(problems)) + (CLOSED_SUFFIX if closed else "")


def human_size(n) -> str:
    """Byte count in plain units (1024 base), e.g. 483848192 -> '461 MB'."""
    try:
        size = float(n)
    except (TypeError, ValueError):
        return "unknown size"
    if size < 1024:
        return f"{int(size)} B"
    for unit in ("KB", "MB", "GB", "TB"):
        size /= 1024
        if size < 1024 or unit == "TB":
            return f"{size:.0f} {unit}" if size >= 100 else f"{size:.1f} {unit}"


def export_saved(path) -> str:
    return f"Saved to {_basename(str(path))}"


def display_text(exc: BaseException) -> str:
    """Mapped hardening text if one exists; any unclassified exception goes through user_message (generic, logged)."""
    return user_message(exc)


def user_message(exc: BaseException) -> str:
    """One short plain sentence for exc. Unknown or unmappable errors -> generic sentence, original logged."""
    logger.debug("user_message source: %r", exc)
    try:
        text = _map(exc)
    except Exception:  # defensive: the formatter must never raise into a dialog
        text = None
    if not text:
        logger.warning("error shown generically: %r", exc, exc_info=exc)
        return GENERIC
    return text


# --- pane placeholder and opening text (W14: notes 1, 26) ---------------------------------

NO_FRAME_TEXT = "Open a RAW frame"


def mmss(seconds) -> str:
    s = max(0, int(seconds))
    return f"{s // 60:02d}:{s % 60:02d}"


def eta_phrase(seconds) -> str:
    """Rounded, honest ETA: nearest 10 s (never below 00:10) up to 90 s, then whole minutes."""
    if seconds > 90:
        return f"about {int(seconds / 60 + 0.5)} min"
    return f"about {mmss(max(10, int(seconds / 10 + 0.5) * 10))}"


def opening_text(filename, eta_s=None) -> str:
    """ETA is an estimate from stage progress; 'estimating...' until the estimator trusts it."""
    tail = "estimating..." if eta_s is None else f"{eta_phrase(eta_s)} left"
    return f"Opening {filename} - {tail}"


# Typical stage durations in seconds, measured on the real GPU pipeline (RTX 3090, portrait and landscape RAW):
# decode 1.36/1.46, mlwnet 22.9/22.8, misc 25.7/25.8, face_mask 7.5/7.6
# (validation_artifacts/VH-INT-A/REPORT.md, "Full runs" (c)). Only the ratios matter.
ETA_STAGE_WEIGHTS = {Stage.DECODE: 1.4, Stage.MLWNET: 22.9, Stage.MISC: 25.7, Stage.FACE_MASK: 7.5}
_ETA_MIN_STAGE_FRACTION = 0.1   # below this a stage's own rate is too noisy; use the whole-job rate
_ETA_UPDATE_EVERY_S = 1.0       # displayed value changes at most once per second


class EtaEstimator:
    """Remaining-time estimate from per-stage weights and the measured rate; may rise as well as fall.

    update(stage, fraction, elapsed_s) -> displayed seconds or None ("estimating..."). The clock is the event's
    elapsed_s, so behaviour is deterministic. Stage fractions are per stage (contracts/worker.py).
    """

    def __init__(self):
        self.total = sum(ETA_STAGE_WEIGHTS.values())
        self.reset()

    def reset(self):
        self.done, self.starts, self.shown, self.shown_at = set(), {}, None, None

    def update(self, stage, fraction, elapsed_s):
        weight = ETA_STAGE_WEIGHTS.get(stage)
        if weight is None or fraction is None:
            return self.shown
        self.starts.setdefault(stage, elapsed_s)
        if fraction >= 1:
            self.done.add(stage)
        cur = 0.0 if stage in self.done else max(0.0, fraction)
        expected = sum(ETA_STAGE_WEIGHTS[s] for s in self.done) + weight * cur
        # No number from DECODE alone (short and disk-bound: its rate says nothing about the model stages); a number
        # needs a finished model stage or a model stage past _ETA_MIN_STAGE_FRACTION.
        model_ready = bool(self.done - {Stage.DECODE}) or (stage != Stage.DECODE and cur >= _ETA_MIN_STAGE_FRACTION)
        if expected <= 0 or expected >= self.total or not model_ready:
            return self.shown
        stage_elapsed = elapsed_s - self.starts[stage]
        if cur >= _ETA_MIN_STAGE_FRACTION and stage_elapsed > 0:
            rate = stage_elapsed / (weight * cur)      # measured rate of the stage running now
        else:
            rate = elapsed_s / expected                # whole-job rate so far
        raw = rate * (self.total - expected)
        if self.shown_at is None or elapsed_s - self.shown_at >= _ETA_UPDATE_EVERY_S:
            self.shown, self.shown_at = raw, elapsed_s
        return self.shown


def cache_cleared_text(filename) -> str:
    return f"Cache cleared for {filename}. Process the frame to generate previews."

# Menus and reset dialogs (V0101B-W16B, notes 25, 32). Cancel is always the default button; reset has no shortcut.
RESET_CANCEL_TEXT = "Cancel"
RESET_PREFS_TITLE = "Reset preferences"
RESET_PREFS_TEXT = ("This resets all app preferences to their defaults: overlay opacity, colour and visibility; "
                    "which views show; link pan and zoom; the default adjustment values for new frames; the navigator size. "
                    "Open frames are not changed. Cancel keeps everything as it is.")
RESET_PREFS_OK = "Reset all preferences"
RESET_MASK_TITLE = "Reset mask editing tools"
RESET_MASK_TEXT = ("This resets the mask overlay (opacity, colour, hide) and the brush settings (mode, size, feather, "
                   "opacity, gray value) to their defaults. The mask itself and your default adjustment values are not changed.")
RESET_MASK_OK = "Reset mask tools"
RESET_MASK_BUTTON_TEXT = "Reset mask editing tools"
MENU_RESET_PREFS_TEXT = "Reset preferences..."
MENU_APP_DATA_TEXT = "Open app data folder"
MENU_INSTALL_TEXT = "Open install folder"

# State files (V0101B-W36, DECISIONS.md S2). "State" = a saved, explicit version of the editing state.
MENU_SAVE_STATE_TEXT = "Save state"
MENU_SAVE_STATE_AS_TEXT = "Save state as..."
MENU_LOAD_STATE_TEXT = "Load state..."
STATE_NEED_FRAME_TEXT = "Open a RAW frame first. Then use Load state."
STATE_NOTHING_TEXT = "Nothing to save yet for this frame."
STATE_UNPROCESSED_TEXT = "This frame has no processed data. Process now and apply the state afterwards?"
STATE_PROCESS_AND_APPLY = "Process and apply"
STATE_CANCEL = "Cancel"
STATE_APPLY_ANYWAY = "Apply anyway"
STATE_APPLIED_TEXT = "State loaded. Previous state saved as a _before_load backup in states\\."
STATE_HELD_TEXT = "State will be applied when processing completes."
STATE_BACKUP_FAILED_TEXT = "Could not save the current state as a backup. Load was cancelled and nothing changed."


def state_mismatch_text(state_name, frame_name):
    return (f"This state was saved for {state_name}, but the open frame is {frame_name}. "
            "Apply it anyway?")

# Mask view aids (V0101B-W28, decision S12 + S13). Session-only; not saved to preferences.
MASK_VIEW_TEXT = "Show mask as black and white"
MASK_VIEW_BADGE = "Mask view"

# Faces panel (V0101B-W34, decisions S4 + S5). Dialog and status texts; wording per DECISIONS.md S4/S5.
FACES_DETECT_TITLE = "Detect faces"
FACES_DETECT_TEXT = "Keep the brush edits you made, or replace the whole mask with the new face mask?"
FACES_KEEP_TEXT = "Keep my brush edits"
FACES_REPLACE_TEXT = "Replace mask"
FACES_CANCEL_TEXT = "Cancel"
FACES_ADD_HINT = "Click the inset to add a face. Esc cancels."
FACES_ADD_CANCELLED = "Add face cancelled. Nothing was changed."
FACES_BUSY_TEXT = "A face job is already running. Wait for it to finish."
FACES_NO_MISC_TEXT = "Detect faces needs the saved processing data. Process the frame again first."
FACES_JOB_FAILED_TEXT = "The face job did not finish. Nothing was changed. Try again."
FACES_NO_FRAME_TEXT = "Open and process a frame to use the face tools."

# V0101B-W37 compare with a history state or snapshot (inset footer)
COMPARE_LABEL = "Compare with"
COMPARE_ORIGINAL = "Original"
COMPARE_HOLD_TEXT = "Hold to compare"
