"""H-EXP hardening: no-clobber publish (D1) and bounded temp-name creation (N2). CPU only."""
import os
import time

import numpy as np
import pytest

from app.contracts import errors
from app.wp_export import ExporterImpl
from app.wp_export import export as ex
from app.tests.wp_export.test_export_default import fake_raw  # noqa: F401  (fixture)

GAIN = np.ones((8, 12), np.float32)
_REAL_OS_OPEN = os.open


def _export(fake_raw, out, overwrite=False, progress=None):
    return ExporterImpl(dcp_path=fake_raw["dcp"]).export_dng(
        fake_raw["raw_path"], GAIN, str(out), overwrite=overwrite, progress=progress)


def _parts(folder):
    return sorted(p for p in os.listdir(folder) if p.endswith(".part"))


# --- D1: no-clobber publish --------------------------------------------------------------------
def test_late_destination_not_replaced(fake_raw):
    raw_bytes = open(fake_raw["raw_path"], "rb").read()
    out = fake_raw["dir"] / "late.dng"

    def create_late(progress):
        if progress.stage == "write DNG" and not out.exists():
            out.write_bytes(b"LATE-USER-FILE")

    with pytest.raises(errors.OverwriteRefused):
        _export(fake_raw, out, overwrite=False, progress=create_late)
    assert out.read_bytes() == b"LATE-USER-FILE"
    assert open(fake_raw["raw_path"], "rb").read() == raw_bytes
    assert _parts(fake_raw["dir"]) == []


def test_overwrite_true_still_replaces(fake_raw):
    out = fake_raw["dir"] / "replace_me.dng"
    out.write_bytes(b"OLD")
    res = _export(fake_raw, out, overwrite=True)
    assert out.read_bytes() != b"OLD"
    assert out.stat().st_size == res.bytes > 0
    assert _parts(fake_raw["dir"]) == []


# --- N2: bounded, exclusive temp-name creation --------------------------------------------------
def test_unwritable_folder_fails_fast(fake_raw, monkeypatch):
    def deny(path, flags, mode=0o777):
        raise PermissionError(13, "Access is denied", path)

    monkeypatch.setattr(ex.os, "open", deny)
    out = fake_raw["dir"] / "denied.dng"
    t0 = time.monotonic()
    with pytest.raises(errors.ExportError, match="output folder is not writable"):
        _export(fake_raw, out)
    assert time.monotonic() - t0 < 2.0
    assert not out.exists()


def test_existing_part_hardlink_untouched(fake_raw, monkeypatch):
    other = fake_raw["dir"] / "other.RW2"
    other.write_bytes(b"OTHER-RAW-BYTES" * 40)
    other_bytes = other.read_bytes()
    squatter = fake_raw["dir"] / "h.dng.aaaaaa.part"  # the first name the loop will try
    try:
        os.link(other, squatter)
    except OSError:
        pytest.skip("hardlinks unavailable")
    tokens = iter(["aaaaaa", "bbbbbb"])
    monkeypatch.setattr(ex.secrets, "token_hex", lambda n: next(tokens))
    out = fake_raw["dir"] / "h.dng"
    res = _export(fake_raw, out)
    assert res.path == str(out) and out.exists()
    assert other.read_bytes() == other_bytes
    assert squatter.read_bytes() == other_bytes  # not opened, written or deleted
    assert _parts(fake_raw["dir"]) == [squatter.name]


def test_part_name_collision_retries(fake_raw, monkeypatch):
    calls = {"n": 0}

    def colliding_then_real(path, flags, mode=0o777):
        if str(path).endswith(".part") and calls["n"] < 3:
            calls["n"] += 1
            raise FileExistsError(17, "File exists", path)
        return _REAL_OS_OPEN(path, flags, mode)

    monkeypatch.setattr(ex.os, "open", colliding_then_real)
    out = fake_raw["dir"] / "collide.dng"
    res = _export(fake_raw, out)
    assert calls["n"] == 3
    assert out.exists() and res.bytes > 0
    assert _parts(fake_raw["dir"]) == []


def test_collision_limit_exhausted_raises(fake_raw, monkeypatch):
    calls = {"n": 0}

    def always_collide(path, flags, mode=0o777):
        if str(path).endswith(".part"):
            calls["n"] += 1
            raise FileExistsError(17, "File exists", path)
        return _REAL_OS_OPEN(path, flags, mode)

    monkeypatch.setattr(ex.os, "open", always_collide)
    out = fake_raw["dir"] / "exhaust.dng"
    with pytest.raises(errors.ExportError, match="after 100 attempts"):
        _export(fake_raw, out)
    assert calls["n"] == ex.PART_CREATE_TRIES == 100
    assert not out.exists()
    assert _parts(fake_raw["dir"]) == []
