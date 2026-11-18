"""Exception hierarchy shared by all WPs. Every app error derives from DeBlurError. No logic beyond field storage."""


class DeBlurError(Exception):
    """Base class. str(e) must be a USER-readable one-line message."""


class ContractViolation(DeBlurError):
    """Caller passed data breaking a contract (wrong dtype, shape, range, orientation)."""


class OperationCancelled(DeBlurError):
    """A cancelable operation stopped because its CancelToken was set. Partial outputs were removed."""


class UnsupportedInputError(DeBlurError):
    """Input is not a RAW the app accepts (DNG, JPEG, TIFF, PNG input is rejected; spec 1)."""


# --- frame store ---------------------------------------------------------------------------
class FrameFolderError(DeBlurError):
    """Frame folder cannot be created or written (read-only or missing location). Nothing was written elsewhere (spec 8)."""

    def __init__(self, message: str, path: str):
        super().__init__(message)
        self.path = path


class FrameCorruptError(DeBlurError):
    """Frame folder content is unreadable or inconsistent. kind: one of frames.FrameStatus values."""

    def __init__(self, message: str, path: str, kind: str):
        super().__init__(message)
        self.path = path
        self.kind = kind


# --- worker -------------------------------------------------------------------------------
class WorkerError(DeBlurError):
    """The model worker subprocess failed. stage: worker.Stage value; tail: last lines of its stderr."""

    def __init__(self, message: str, stage: str, returncode: int, tail: str = ""):
        super().__init__(message)
        self.stage = stage
        self.returncode = returncode
        self.tail = tail


class VramInsufficientError(DeBlurError):
    """Free VRAM is below the measured requirement. No CPU fallback exists (spec 10)."""

    def __init__(self, message: str, free_bytes: int, required_bytes: int):
        super().__init__(message)
        self.free_bytes = free_bytes
        self.required_bytes = required_bytes


class GpuUnavailableError(DeBlurError):
    """No CUDA device usable. No CPU fallback (spec 10)."""


# --- dependencies --------------------------------------------------------------------------
class DependencyMissingError(DeBlurError):
    """A feature was requested whose dependency is missing. keys: dependency keys (dependencies.json)."""

    def __init__(self, message: str, keys):
        super().__init__(message)
        self.keys = tuple(keys)


class DownloadError(DeBlurError):
    """A download failed (network, source unreachable). Nothing was moved into place."""


class HashMismatchError(DownloadError):
    """Downloaded file has wrong size or SHA-256 and was rejected (deleted)."""

    def __init__(self, message: str, key: str, expected_sha256: str, actual_sha256: str, expected_bytes: int, actual_bytes: int):
        super().__init__(message)
        self.key = key
        self.expected_sha256 = expected_sha256
        self.actual_sha256 = actual_sha256
        self.expected_bytes = expected_bytes
        self.actual_bytes = actual_bytes


# --- export ---------------------------------------------------------------------------------
class ExportError(DeBlurError):
    """DNG writing failed. No partial DNG is left behind."""


class OverwriteRefused(ExportError):
    """Target file exists and overwrite was not confirmed (spec 4.5: never overwrite without asking)."""

    def __init__(self, message: str, path: str):
        super().__init__(message)
        self.path = path


# --- app files ------------------------------------------------------------------------------
class AppFilesError(DeBlurError):
    """Preferences / registry / log file problem. Corrupt preferences fall back to defaults and raise nothing."""
