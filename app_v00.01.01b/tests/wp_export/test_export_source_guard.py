"""I4: export must never write to / replace the source RAW (validator V-WORKABLE-11 defect). CPU only."""
import os
import sys

import numpy as np
import pytest

from app.contracts import errors
from app.wp_export import ExporterImpl
from app.wp_export import export as ex
from app.tests.wp_export.test_export_default import fake_raw  # noqa: F401  (fixture)

GAIN = np.ones((8, 12), np.float32)


def _export(fake_raw, out, overwrite=True):
    return ExporterImpl(dcp_path=fake_raw["dcp"]).export_dng(fake_raw["raw_path"], GAIN, str(out), overwrite=overwrite)


def _assert_untouched(fake_raw, original):
    assert open(fake_raw["raw_path"], "rb").read() == original
    assert not os.path.exists(fake_raw["raw_path"] + ".part")


@pytest.fixture
def original(fake_raw):
    return open(fake_raw["raw_path"], "rb").read()


@pytest.mark.parametrize("overwrite", [True, False])
def test_same_path_refused(fake_raw, original, overwrite):
    with pytest.raises(errors.ExportError, match="source RAW"):
        _export(fake_raw, fake_raw["raw_path"], overwrite)
    _assert_untouched(fake_raw, original)


@pytest.mark.skipif(sys.platform != "win32", reason="case-insensitive file system")
def test_different_case_refused(fake_raw, original):
    with pytest.raises(errors.ExportError):
        _export(fake_raw, fake_raw["raw_path"].swapcase())
    _assert_untouched(fake_raw, original)


def test_relative_vs_absolute_refused(fake_raw, original, monkeypatch):
    monkeypatch.chdir(fake_raw["dir"])
    with pytest.raises(errors.ExportError):
        _export(fake_raw, os.path.basename(fake_raw["raw_path"]))
    with pytest.raises(errors.ExportError):
        _export(fake_raw, os.path.join(".", "sub", "..", os.path.basename(fake_raw["raw_path"])))
    _assert_untouched(fake_raw, original)


def test_hardlink_to_raw_refused(fake_raw, original):
    link = fake_raw["dir"] / "alias.dng"
    try:
        os.link(fake_raw["raw_path"], link)
    except OSError:
        pytest.skip("hardlinks unavailable")
    with pytest.raises(errors.ExportError, match="source RAW"):
        _export(fake_raw, link)
    _assert_untouched(fake_raw, original)


def test_raw_extension_destination_refused(fake_raw, original):
    other = fake_raw["dir"] / "other_frame.RW2"
    other.write_bytes(b"another raw")
    with pytest.raises(errors.ExportError, match="RAW/sidecar"):
        _export(fake_raw, other)
    assert other.read_bytes() == b"another raw"
    _assert_untouched(fake_raw, original)


def test_part_temp_target_is_guarded(fake_raw, original):
    # a RAW literally named "<x>.dng.part": destination "<x>.dng" would write its temp file over the RAW
    raw = fake_raw["dir"] / "weird.dng.part"
    raw.write_bytes(b"raw-like")
    with pytest.raises(errors.ExportError, match="source RAW"):
        ExporterImpl(dcp_path=fake_raw["dcp"]).export_dng(str(raw), GAIN, str(fake_raw["dir"] / "weird.dng"), overwrite=True)
    assert raw.read_bytes() == b"raw-like"


def test_normal_export_still_works(fake_raw, original):
    out = fake_raw["dir"] / "_S5_test_deblur.dng"
    res = _export(fake_raw, out)
    assert out.exists() and res.bytes > 0
    out2 = fake_raw["dir"] / "relative_ok.dng"
    assert _export(fake_raw, out2, overwrite=False).path == str(out2)
    _assert_untouched(fake_raw, original)


def test_preexisting_part_hardlinked_to_other_raw_is_never_written_through(fake_raw, original):
    # I5 (V-WORKABLE-11R2): <dest>.part pre-exists as a hardlink to ANOTHER RAW; the temp write must not touch it
    other = fake_raw["dir"] / "other.RW2"
    other.write_bytes(b"OTHER-RAW-BYTES" * 50)
    other_bytes = other.read_bytes()
    out = fake_raw["dir"] / "out.dng"
    part = fake_raw["dir"] / "out.dng.part"
    try:
        os.link(other, part)
    except OSError:
        pytest.skip("hardlinks unavailable")
    try:
        _export(fake_raw, out, overwrite=False)
    except errors.ExportError:
        pass  # clean refusal is acceptable; corruption is not
    assert other.read_bytes() == other_bytes
    assert part.read_bytes() == other_bytes  # pre-existing .part untouched, not deleted
    assert open(fake_raw["raw_path"], "rb").read() == original
    assert out.exists()  # fresh temp name: export succeeds
