"""FIX-H3: unclassified exceptions reach the dialog as plain generic text (original logged to 'deblur');
invalid export names map to a plain sentence; display_text routes through user_message."""
from __future__ import annotations

import logging

from app.contracts import errors
from app.wp_ui import messages as M

RAW_TOKENS = ("Access is denied", "boom", "WinError", "Errno", "C:\\", "secret", "x.npy", "Traceback")


def _assert_plain(text: str):
    for tok in RAW_TOKENS:
        assert tok not in text, f"raw token {tok!r} leaked into {text!r}"
    assert "Details are in the log." in text


def test_runtime_error_is_generic_and_logged(caplog):
    with caplog.at_level(logging.DEBUG, logger="deblur"):
        text = M.display_text(RuntimeError("boom"))
    assert text == M.GENERIC
    _assert_plain(text)
    assert any("boom" in r.getMessage() for r in caplog.records if r.name == "deblur")


def test_oserror_raw_phrase_and_path_are_generic_and_logged(caplog):
    exc = OSError(5, "Access is denied", "C:\\secret\\x.npy")
    with caplog.at_level(logging.DEBUG, logger="deblur"):
        text = M.user_message(exc)
        shown = M.display_text(exc)
    assert text == M.GENERIC and shown == M.GENERIC
    _assert_plain(text)
    originals = [str(r.exc_info[1]) for r in caplog.records if r.name == "deblur" and r.exc_info]
    assert any("secret" in o and "Access is denied" in o for o in originals)  # original kept in the log only


def test_already_plain_hardening_message_passes_through():
    exc = errors.UnsupportedInputError("x.rw2: file not found or not a file")
    assert M.display_text(exc) == "This file type is not supported. Open a camera RAW file."


def test_invalid_name_maps_to_plain_sentence():
    for name in ("CON.dng", "a<b>.dng", "x" * 300 + ".dng"):
        text = M.user_message(errors.ExportError(f"invalid file name: {name}"))
        assert text == M.INVALID_NAME_TEXT
        assert "file name" in text
        assert "output folder" not in text
        assert "Traceback" not in text and "Errno" not in text


def test_overwrite_refused_still_names_file_only():
    text = M.user_message(errors.OverwriteRefused("late.dng exists; not overwritten", "C:/out/late.dng"))
    assert "late.dng" in text and "C:/" not in text
