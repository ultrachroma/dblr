"""FIX-H3: output file names are validated before any write (reserved names, bad characters, trailing dot/space, length),
and an existing read-only destination is reported by its own name, never by the internal .part temp name."""
from __future__ import annotations

import os
import stat

import numpy as np
import pytest

from app.contracts import errors
from app.wp_export import export as E


def _out(tmp_path, name):
    # string join: pathlib treats "a:b.dng" as drive-relative on Windows and would drop the folder
    return str(tmp_path) + os.sep + name


def _raw_missing(tmp_path):
    # RAW that does not exist: the name check must fire before any RAW read, so the file need not exist.
    return str(tmp_path / "source.rw2")


@pytest.mark.parametrize("name", [
    "CON.dng", "nul.DNG", "com1.dng", "PRN.dng", "aux.tif", "LPT9.dng", "COM5", "CON .dng", "nul",
])
def test_reserved_device_names_rejected(tmp_path, name):
    out = _out(tmp_path, name)
    with pytest.raises(errors.ExportError, match=r"^invalid file name: "):
        E.ExporterImpl().export_dng(_raw_missing(tmp_path), np.ones((4, 4), np.float32), out)
    assert os.listdir(tmp_path) == []


@pytest.mark.parametrize("bad", ["a<b>.dng", "a>b.dng", 'a"b.dng', "a|b.dng", "a?b.dng", "a*b.dng", "a:b.dng",
                                 "tab\tname.dng", "ctl\x01.dng", "del\x7f.dng"])
def test_invalid_characters_rejected(tmp_path, bad):
    with pytest.raises(errors.ExportError, match=r"^invalid file name: "):
        E.ExporterImpl().export_dng(_raw_missing(tmp_path), np.ones((4, 4), np.float32), _out(tmp_path, bad))
    assert os.listdir(tmp_path) == []


@pytest.mark.parametrize("bad", ["trailing.dot.", "trailing_space.dng ", "dot_only.", "space_only "])
def test_trailing_dot_or_space_rejected(tmp_path, bad):
    with pytest.raises(errors.ExportError, match=r"^invalid file name: "):
        E.ExporterImpl().export_dng(_raw_missing(tmp_path), np.ones((4, 4), np.float32), _out(tmp_path, bad))
    assert os.listdir(tmp_path) == []


def test_name_over_platform_limit_rejected(tmp_path):
    name = "x" * 300 + ".dng"
    with pytest.raises(errors.ExportError, match=r"^invalid file name: "):
        E.ExporterImpl().export_dng(_raw_missing(tmp_path), np.ones((4, 4), np.float32), _out(tmp_path, name))
    assert os.listdir(tmp_path) == []


def test_name_at_limit_is_not_a_name_error():
    E._check_file_name("C:/x/" + "y" * (E.MAX_NAME_LEN - 4) + ".dng")  # exactly 255 chars: accepted


@pytest.mark.parametrize("good", ["CONTRAST.dng", "console.dng", "com10.dng", "nul-x.dng", "photo_01.DNG"])
def test_ordinary_names_accepted(good):
    E._check_file_name(os.path.join("C:/out", good))  # no exception


def test_read_only_existing_destination_names_file_not_part(tmp_path):
    from app.wp_ui.messages import user_message

    out = tmp_path / "keep.dng"
    out.write_bytes(b"foreign")
    os.chmod(out, stat.S_IREAD)
    part = tmp_path / ("keep.dng.0123456789ab" + E.conventions.PART_SUFFIX)
    part.write_bytes(b"new")
    try:
        with pytest.raises(errors.ExportError) as info:
            E._publish(str(part), _raw_missing(tmp_path), str(out), overwrite=True)
        text = user_message(info.value)
    finally:
        os.chmod(out, stat.S_IREAD | stat.S_IWRITE)
    assert "keep.dng" in text
    assert ".part" not in text
    assert "folder" not in text.lower()
    assert "read-only" in text or "cannot be replaced" in text
    assert out.read_bytes() == b"foreign"  # destination untouched
