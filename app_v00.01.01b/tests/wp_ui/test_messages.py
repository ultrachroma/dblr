from __future__ import annotations

import errno
import logging
import re

import pytest

from app.contracts.deps import DepState
from app.contracts.errors import (
    AppFilesError,
    ContractViolation,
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
from app.wp_ui.messages import GENERIC, UNKNOWN_STATUS, status_text, user_message

FORBIDDEN = ("WinError", "Errno", "Traceback", "<", "Enum", "FrameStatus.", "DepState.", "Stage.")
PATH = r"N:\projects-cx-2026\ULTRACHROMA_2026_DeBlur\.worktrees\h-msg\frames\_S5_8882.RW2"
FILE = "_S5_8882.RW2"
OTHER = "_S5_8883.RW2"


class _Win5(PermissionError):
    winerror = 5

    def __str__(self) -> str:
        return f"[WinError 5] Access is denied: '{PATH}'"


class _Win32(PermissionError):
    winerror = 32

    def __str__(self) -> str:
        return f"[WinError 32] The process cannot access the file: '{PATH}'"


class _Win112(OSError):
    winerror = 112


def _assert_clean(text: str) -> None:
    assert isinstance(text, str) and text.strip()
    for token in FORBIDDEN:
        assert token not in text, f"forbidden token {token!r} in {text!r}"
    assert "\\" not in text and "/" not in text, f"path leaked in {text!r}"
    assert "C:" not in text and "N:" not in text, f"drive leaked in {text!r}"


# --- user_message: every listed exception type ---------------------------------------------

EXCEPTION_CASES = [
    pytest.param(_Win5(errno.EACCES, "Access is denied", PATH), FILE, id="winerror5"),
    pytest.param(_Win32(errno.EACCES, "in use", PATH), FILE, id="winerror32"),
    pytest.param(_Win112(errno.ENOSPC, "disk full", PATH), None, id="winerror112-disk-full"),
    pytest.param(PermissionError(errno.EACCES, "Permission denied", PATH), FILE, id="permission"),
    pytest.param(_Win5(errno.EACCES, "x", PATH), "Access to the file " + FILE, id="winerror5-cased"),
    pytest.param(FileNotFoundError(errno.ENOENT, "No such file", PATH), FILE, id="not-found"),
    pytest.param(OSError(errno.ENOSPC, "No space left on device", PATH), None, id="enospc"),
    pytest.param(OSError(errno.EIO, "I/O error", PATH), None, id="other-oserror-generic"),
    pytest.param(ExportError(f"cannot write {PATH}"), FILE, id="export-with-path"),
    pytest.param(ExportError("[WinError 112] disk full"), None, id="export-strips-code"),
    pytest.param(ExportError("x"), None, id="export-plain"),
    pytest.param(OverwriteRefused("exists", PATH), FILE, id="overwrite"),
    pytest.param(FrameFolderError("files are in use; close the frame and retry", PATH), None, id="ff-in-use"),
    pytest.param(FrameFolderError("previous files are still in use; retry shortly", PATH), None, id="ff-retry"),
    pytest.param(FrameFolderError(f"cannot confirm this cache belongs to {FILE}", PATH), FILE, id="ff-confirm"),
    pytest.param(FrameFolderError(f"output folder is not writable: {PATH}", PATH), FILE, id="ff-folder-path"),
    pytest.param(FrameFolderError("[WinError 5] denied: " + PATH, PATH), FILE, id="ff-winerror-path"),
    pytest.param(FrameFolderError(f"Frame folder belongs to {OTHER}", PATH), OTHER, id="ff-cache-conflict"),
    pytest.param(FrameFolderError(f"Frame folder belongs to {PATH}", PATH), FILE, id="ff-cache-conflict-path"),
    pytest.param(FrameFolderError("Frame folder belongs to <file>", PATH), "another RAW", id="ff-cache-placeholder"),
    pytest.param(FrameCorruptError("bad", PATH, FrameStatus.CORRUPT_MASK.value), None, id="corrupt-mask"),
    pytest.param(FrameCorruptError("bad", PATH, FrameStatus.CORRUPT_SETTINGS.value), None, id="corrupt-settings"),
    pytest.param(ContractViolation("shape (3,) != (4,)"), None, id="contract"),
    pytest.param(WorkerError("died", Stage.MLWNET.value, 1, "Traceback: stderr"), None, id="worker-stage"),
    pytest.param(WorkerError("died", "bogus", 1), None, id="worker-bad-stage"),
    pytest.param(VramInsufficientError("low", 1, 2), None, id="vram"),
    pytest.param(GpuUnavailableError("none"), None, id="gpu"),
    pytest.param(DependencyMissingError("missing", ["mlwnet"]), None, id="dep-missing"),
    pytest.param(HashMismatchError("bad", "k", "a", "b", 1, 2), None, id="hash"),
    pytest.param(DownloadError("net"), None, id="download"),
    pytest.param(OperationCancelled("stop"), None, id="cancelled"),
    pytest.param(UnsupportedInputError("dng"), None, id="unsupported"),
    pytest.param(AppFilesError("prefs"), None, id="appfiles"),
]


@pytest.mark.parametrize("exc,expect", EXCEPTION_CASES)
def test_user_message_clean_for_every_exception(exc, expect):
    text = user_message(exc)
    _assert_clean(text)
    if expect:
        assert expect in text


def test_cache_conflict_is_not_permission_wording():
    text = user_message(FrameFolderError(f"Frame folder belongs to {OTHER}", PATH))
    assert text.startswith("A different file with the same name (" + OTHER + ", in ")  # note 36 wording (W20)
    for word in ("permission", "writable", "in use", "read-only", "denied"):
        assert word not in text.lower()


def test_in_use_and_disk_wording():
    assert "in use" in user_message(_Win32(errno.EACCES, "x", PATH))
    assert "denied" in user_message(_Win5(errno.EACCES, "x", PATH))
    assert "disk space" in user_message(OSError(errno.ENOSPC, "x", PATH))


def test_unknown_exception_is_generic_and_logged(caplog):
    caplog.set_level(logging.WARNING, logger="deblur")
    text = user_message(ValueError("secret detail " + PATH))
    assert text == GENERIC
    assert "Details are in the log." in text
    assert any("secret detail" in r.getMessage() for r in caplog.records)


def test_unknown_deblur_subclass_is_generic(caplog):
    class Odd(Exception):
        pass

    caplog.set_level(logging.WARNING, logger="deblur")
    assert user_message(Odd("odd")) == GENERIC
    assert any(r.levelno == logging.WARNING for r in caplog.records)


# --- status_text: every member of each enum -------------------------------------------------

ALL_MEMBERS = list(FrameStatus) + list(DepState) + list(Stage)


@pytest.mark.parametrize("member", ALL_MEMBERS, ids=lambda m: f"{type(m).__name__}.{m.name}")
def test_status_text_clean_for_every_member(member):
    text = status_text(member)
    _assert_clean(text)
    assert text.endswith(".")
    raw = re.escape(str(member.value))
    assert not re.search(rf"\b{raw}\b", text, re.IGNORECASE), f"raw value leaked: {text!r}"
    assert text != UNKNOWN_STATUS


def test_status_text_unknown_is_generic_and_logged(caplog):
    caplog.set_level(logging.WARNING, logger="deblur")
    assert status_text("nonsense") == UNKNOWN_STATUS
    assert status_text(object()) == UNKNOWN_STATUS
    _assert_clean(UNKNOWN_STATUS)
    assert any("nonsense" in r.getMessage() for r in caplog.records)


def test_paths_reduce_to_file_name_only():
    for exc in (ExportError(f"cannot write {PATH}"), FrameFolderError(f"output folder is not writable: {PATH}", PATH)):
        text = user_message(exc)
        assert PATH not in text
        assert "h-msg" not in text
