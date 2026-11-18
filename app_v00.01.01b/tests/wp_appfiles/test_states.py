"""W36 state files: pure-module tests (no Qt). Offscreen-free; uses tmp_path only."""
from __future__ import annotations

import datetime as dt
import io
import zipfile

import numpy as np
import pytest

from app.wp_appfiles import states as S


def _mask(h=6, w=8, seed=0):
    rng = np.random.default_rng(seed)
    return rng.random((h, w), dtype=np.float32)


def _write(path, mask=None, **over):
    kw = dict(raw_name="IMG_1.RW2", raw_size=123, raw_mtime=1.5, raw_path="N:/x/IMG_1.RW2",
              settings={"params": {"detail": 0.5}}, mask=_mask() if mask is None else mask, app_version="00.01.01b")
    kw.update(over)
    return S.write_state(path, **kw)


def test_round_trip_is_lossless(tmp_path):
    m = _mask()
    p = _write(tmp_path / "a.deblurstate", mask=m)
    got = S.read_state(p, expected_shape=m.shape)
    assert np.array_equal(got.mask, m)
    assert got.raw_name == "IMG_1.RW2" and got.raw_size == 123 and got.settings == {"params": {"detail": 0.5}}


def test_save_twice_gives_two_files_and_never_overwrites(tmp_path):
    root = tmp_path / "states"
    now = dt.datetime(2026, 11, 16, 9, 0, 0)
    name = S.new_state_name("IMG_1", now)
    _write(root / name)
    with pytest.raises(S.StateError):
        _write(root / name)  # same timestamp must not replace the first save
    _write(root / S.new_state_name("IMG_1", now + dt.timedelta(seconds=1)))
    assert len(list(root.glob("*.deblurstate"))) == 2


def test_backup_is_unique_exclusive_and_verified(tmp_path):
    fd = tmp_path / "frame"
    m = _mask()
    kw = dict(raw_name="a", raw_size=1, raw_mtime=0.0, raw_path="p", settings={}, mask=m, app_version="v")
    b1 = S.write_backup(fd, **kw)
    b2 = S.write_backup(fd, **kw)
    assert b1 != b2 and b1.exists() and b2.exists()
    assert b1.name.startswith(S.BACKUP_PREFIX)


def test_backup_failure_raises_state_error(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise OSError("disk full")
    monkeypatch.setattr(S, "write_state", boom)
    with pytest.raises(S.StateError, match="Load aborted"):
        S.write_backup(tmp_path, raw_name="a", raw_size=1, raw_mtime=0.0, raw_path="p", settings={}, mask=_mask(), app_version="v")


@pytest.mark.parametrize("bad", [
    np.array([[np.nan, 0.1]], np.float32),
    np.array([[1.5, 0.1]], np.float32),
    np.array([[-0.1, 0.1]], np.float32),
])
def test_non_finite_or_out_of_range_mask_rejected(tmp_path, bad):
    buf = io.BytesIO()
    np.savez_compressed(buf, mask=bad)
    p = tmp_path / "bad.deblurstate"
    with zipfile.ZipFile(p, "w") as zf:
        zf.writestr("state.json", '{"schema":"deblur.state","schema_version":1,"raw":{"name":"a","size":1,"mtime":0,"path":"p"},"settings":{}}')
        zf.writestr("mask.npz", buf.getvalue())
    with pytest.raises(S.StateError):
        S.read_state(p)


def test_wrong_dtype_rejected(tmp_path):
    buf = io.BytesIO()
    np.savez_compressed(buf, mask=np.zeros((2, 2), np.float64))
    p = tmp_path / "d.deblurstate"
    with zipfile.ZipFile(p, "w") as zf:
        zf.writestr("state.json", '{"schema":"deblur.state","schema_version":1,"raw":{"name":"a","size":1,"mtime":0,"path":"p"},"settings":{}}')
        zf.writestr("mask.npz", buf.getvalue())
    with pytest.raises(S.StateError):
        S.read_state(p)


def test_shape_mismatch_refused(tmp_path):
    p = _write(tmp_path / "s.deblurstate", mask=_mask(6, 8))
    with pytest.raises(S.StateError, match="does not match"):
        S.read_state(p, expected_shape=(4, 4))


def test_corrupt_and_foreign_files_raise_state_error(tmp_path):
    bad_zip = tmp_path / "corrupt.deblurstate"
    bad_zip.write_bytes(b"not a zip at all")
    with pytest.raises(S.StateError):
        S.read_state(bad_zip)
    foreign = tmp_path / "foreign.deblurstate"
    with zipfile.ZipFile(foreign, "w") as zf:
        zf.writestr("readme.txt", "hello")
    with pytest.raises(S.StateError):
        S.read_state(foreign)
    truncated = tmp_path / "trunc.deblurstate"
    good = _write(tmp_path / "good.deblurstate")
    truncated.write_bytes(good.read_bytes()[:40])
    with pytest.raises(S.StateError):
        S.read_state(truncated)


def test_no_leftover_part_file_after_write(tmp_path):
    _write(tmp_path / "p.deblurstate")
    assert not (tmp_path / "p.deblurstate.part").exists()


def test_oversized_mask_member_rejected_before_parse(tmp_path):
    p = tmp_path / "big.deblurstate"
    with zipfile.ZipFile(p, "w") as zf:
        zf.writestr("state.json", '{"schema":"deblur.state","schema_version":1,"raw":{"name":"a","size":1,"mtime":0,"path":"p"},"settings":{}}')
        zf.writestr("mask.npz", b"\0" * 200_000)
    with pytest.raises(S.StateError):
        S.read_state(p, expected_shape=(2, 2))


def test_nested_npy_bomb_rejected(tmp_path):
    inner = io.BytesIO()
    with zipfile.ZipFile(inner, "w", compression=zipfile.ZIP_DEFLATED) as nz:
        nz.writestr("mask.npy", b"\0" * 300_000)
    p = tmp_path / "nested.deblurstate"
    with zipfile.ZipFile(p, "w") as zf:
        zf.writestr("state.json", '{"schema":"deblur.state","schema_version":1,"raw":{"name":"a","size":1,"mtime":0,"path":"p"},"settings":{}}')
        zf.writestr("mask.npz", inner.getvalue())
    with pytest.raises(S.StateError):
        S.read_state(p, expected_shape=(2, 2))
