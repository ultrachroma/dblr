"""H-FRM hardening: cache identity (D2), locked clears (D3), missing manifest (N3), write-check and .part residue (HYP-1, N1)."""
import json
import os
import time
from pathlib import Path

import numpy as np
import pytest

from app.contracts import conventions
from app.contracts.errors import FrameFolderError
from app.contracts.frames import FrameStatus
from app.fixtures import synthetic as S
from app.wp_frames import FileFrameStore

OUTPUTS = conventions.REQUIRED_MODEL_OUTPUT_FILES  # W25: bokeh.npy is optional


@pytest.fixture
def store():
    return FileFrameStore()


@pytest.fixture
def env(tmp_path, monkeypatch):
    frames = tmp_path / "frames"
    raws = tmp_path / "raws"
    frames.mkdir()
    raws.mkdir()
    monkeypatch.setenv(conventions.FRAME_ROOT_ENV, str(frames))
    return raws


def _raw(raws, name, size=4096, fill=b"a"):
    path = raws / name
    path.write_bytes(fill * size)
    return str(path)


def _worker_outputs(frame_dir, raw, h=20, w=12):
    fa = S.frame_arrays(h=h, w=w)
    fa["decode_info"]["raw_path"] = raw
    for filename, key in (("view.npy", "view"), ("mlwnet.npy", "mlwnet"), ("misc.npy", "misc"), ("keep.npy", "keep"), ("auto_mask.npy", "auto_mask")):
        part = Path(frame_dir) / (filename + ".part")
        with part.open("wb") as stream:
            np.save(stream, fa[key], allow_pickle=False)
        os.replace(part, Path(frame_dir) / filename)
    part = Path(frame_dir) / "decode_info.json.part"
    part.write_text(json.dumps(fa["decode_info"]), encoding="utf-8")
    os.replace(part, Path(frame_dir) / "decode_info.json")


def _commit(store, raw):
    frame_dir = store.begin_processing(raw)
    _worker_outputs(frame_dir, raw)
    probe = store.commit_processing(frame_dir)
    assert probe.status == FrameStatus.COMPLETE
    return frame_dir


def _snapshot(folder):
    return sorted((p.name, p.stat().st_size) for p in Path(folder).iterdir())


@pytest.fixture
def two_raws(env):
    rw2 = _raw(env, "x.RW2")
    nef_dir = env / "other"
    nef_dir.mkdir()
    nef = _raw(nef_dir, "x.NEF")
    return rw2, nef


# ---------------------------------------------------------------- D2 identity

@pytest.mark.parametrize("same_size", [True, False])
def test_same_stem_other_raw_not_complete(env, store, same_size):
    rw2 = _raw(env, "x.RW2", size=4096)
    nef = _raw(env, "x.NEF", size=4096 if same_size else 5000)
    frame_dir = _commit(store, rw2)
    assert store.frame_dir_for(nef) == frame_dir
    foreign = store.probe(nef)
    assert foreign.status == FrameStatus.UNWRITABLE
    assert foreign.details[-1].startswith("Frame folder belongs to x.RW2")
    assert store.probe(rw2).status == FrameStatus.COMPLETE


def test_begin_processing_refuses_foreign_folder(two_raws, store):
    rw2, nef = two_raws
    frame_dir = _commit(store, rw2)
    before = _snapshot(frame_dir)
    with pytest.raises(FrameFolderError) as caught:
        store.begin_processing(nef)
    assert "belongs to x.RW2" in str(caught.value)
    assert _snapshot(frame_dir) == before
    assert not (Path(frame_dir) / conventions.WRITING_MARKER).exists()


def test_discard_and_clear_refuse_foreign_folder(two_raws, store):
    rw2, nef = two_raws
    frame_dir = _commit(store, rw2)
    store.probe(nef)  # the UI probes the selected RAW before acting on it
    before = _snapshot(frame_dir)
    manifest = (Path(frame_dir) / "frame_manifest.json").read_bytes()
    for action in (lambda: store.discard_for_redo(frame_dir, keep_user_data=True),
                   lambda: store.discard_for_redo(frame_dir, keep_user_data=False),
                   lambda: store.clear_model_outputs(frame_dir)):
        with pytest.raises(FrameFolderError):
            action()
        assert _snapshot(frame_dir) == before
        assert (Path(frame_dir) / "frame_manifest.json").read_bytes() == manifest


@pytest.mark.parametrize("touch", ["size", "mtime"])
def test_changed_source_not_complete(env, store, touch):
    rw2 = _raw(env, "x.RW2")
    _commit(store, rw2)
    assert store.probe(rw2).status == FrameStatus.COMPLETE
    st = os.stat(rw2)
    if touch == "size":
        Path(rw2).write_bytes(b"b" * 5000)
        os.utime(rw2, (st.st_atime, st.st_mtime))
    else:
        os.utime(rw2, (st.st_atime, st.st_mtime + 3600))
    changed = store.probe(rw2)
    assert changed.status == FrameStatus.INCOMPLETE
    assert changed.details[-1] == "The RAW file changed since this cache was made; redo is required."


def test_marker_only_foreign_folder_detected(two_raws, store):
    rw2, nef = two_raws
    frame_dir = store.begin_processing(rw2)  # interrupted run: marker only, no manifest, no decode_info
    assert store.probe(rw2).status == FrameStatus.INCOMPLETE
    foreign = store.probe(nef)
    assert foreign.status == FrameStatus.UNWRITABLE
    assert foreign.details[-1].startswith("Frame folder belongs to x.RW2")
    with pytest.raises(FrameFolderError):
        store.begin_processing(nef)
    assert (Path(frame_dir) / conventions.WRITING_MARKER).exists()


def test_incomplete_decode_info_only_foreign_folder_detected(two_raws, store):
    rw2, nef = two_raws
    frame_dir = Path(store.begin_processing(rw2))
    (frame_dir / conventions.WRITING_MARKER).write_text("processing\n")  # legacy marker without provenance
    info = S.decode_info(8, 8, raw_path=rw2)
    (frame_dir / "decode_info.json").write_text(json.dumps(info))
    assert store.probe(nef).status == FrameStatus.UNWRITABLE
    assert store.probe(rw2).status == FrameStatus.INCOMPLETE


def test_unverifiable_folder_never_complete_and_not_destroyed(env, store):
    raw = _raw(env, "x.RW2")
    frame_dir = Path(store.frame_dir_for(raw))
    frame_dir.mkdir()
    (frame_dir / conventions.WRITING_MARKER).write_text("processing\n")  # legacy: no provenance anywhere
    (frame_dir / "mask.npy").write_bytes(b"user data")
    probe = store.probe(raw)
    assert probe.status == FrameStatus.INCOMPLETE
    assert probe.details[-1] == "Cache ownership cannot be verified; redo is required."
    before = _snapshot(frame_dir)
    for action in (lambda: store.begin_processing(raw), lambda: store.discard_for_redo(str(frame_dir), True),
                   lambda: store.clear_model_outputs(str(frame_dir))):
        with pytest.raises(FrameFolderError):
            action()
    assert _snapshot(frame_dir) == before


def test_trivial_unverifiable_folder_is_adopted(env, store):
    raw = _raw(env, "x.RW2")
    frame_dir = Path(store.frame_dir_for(raw))
    frame_dir.mkdir()
    (frame_dir / conventions.WRITING_MARKER).write_text("processing\n")
    assert store.begin_processing(raw) == str(frame_dir)  # nothing of value to protect
    assert store.probe(raw).status == FrameStatus.INCOMPLETE


# ---------------------------------------------------------------- D3 locked clear

def _deny_unlink(monkeypatch, names):
    real = Path.unlink

    def guarded(self, *args, **kwargs):
        if self.name in names:
            raise PermissionError(13, "file in use", str(self))
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", guarded)
    return lambda: monkeypatch.setattr(Path, "unlink", real)


@pytest.mark.parametrize("locked,deleted_first", [("view.npy", False), ("keep.npy", True)])
def test_clear_lock_monkeypatched(env, store, monkeypatch, locked, deleted_first):
    raw = _raw(env, "x.RW2")
    frame_dir = _commit(store, raw)
    manifest = (Path(frame_dir) / "frame_manifest.json").read_bytes()
    release = _deny_unlink(monkeypatch, {locked})
    with pytest.raises(FrameFolderError) as caught:
        store.clear_model_outputs(frame_dir)
    assert str(caught.value) == "files are in use; close the frame and retry"
    assert (Path(frame_dir) / "frame_manifest.json").read_bytes() == manifest
    status = store.probe(raw).status
    if deleted_first:
        assert not (Path(frame_dir) / "view.npy").exists()
        assert status == FrameStatus.INCOMPLETE
    else:
        assert all((Path(frame_dir) / n).exists() for n in OUTPUTS)
        assert status == FrameStatus.COMPLETE
    release()
    store.clear_model_outputs(frame_dir)  # retry after the lock goes away
    assert store.probe(raw).status == FrameStatus.CACHE_CLEARED


@pytest.mark.skipif(os.name != "nt", reason="mmap file locking is Windows behaviour")
def test_clear_lock_first_file_stays_complete(env, store):
    raw = _raw(env, "x.RW2")
    frame_dir = _commit(store, raw)
    held = np.load(Path(frame_dir) / "view.npy", mmap_mode="r")
    try:
        with pytest.raises(FrameFolderError):
            store.clear_model_outputs(frame_dir)
        assert all((Path(frame_dir) / n).exists() for n in OUTPUTS)
        assert store.probe(raw).status == FrameStatus.COMPLETE
    finally:
        del held
    assert store.clear_model_outputs(frame_dir) > 0


@pytest.mark.skipif(os.name != "nt", reason="mmap file locking is Windows behaviour")
def test_clear_lock_later_file_not_complete(env, store):
    raw = _raw(env, "x.RW2")
    frame_dir = _commit(store, raw)
    held = np.load(Path(frame_dir) / "keep.npy", mmap_mode="r")
    try:
        with pytest.raises(FrameFolderError):
            store.clear_model_outputs(frame_dir)
        assert not (Path(frame_dir) / "view.npy").exists()
        status = store.probe(raw).status
        assert status == FrameStatus.INCOMPLETE
    finally:
        del held
    store.clear_model_outputs(frame_dir)
    assert store.probe(raw).status == FrameStatus.CACHE_CLEARED


# ---------------------------------------------------------------- N3 missing manifest

def test_clear_on_never_committed_frame(env, store):
    raw = _raw(env, "x.RW2")
    frame_dir = store.begin_processing(raw)
    _worker_outputs(frame_dir, raw)  # worker finished, commit never ran: no manifest
    expected = sum((Path(frame_dir) / n).stat().st_size for n in OUTPUTS)
    freed = store.clear_model_outputs(frame_dir)
    assert freed == expected > 0
    assert not (Path(frame_dir) / "frame_manifest.json").exists()
    assert not any((Path(frame_dir) / n).exists() for n in OUTPUTS)
    assert store.clear_model_outputs(frame_dir) == 0  # idempotent retry


def test_clear_unreadable_manifest_with_confirmed_owner(env, store):
    raw = _raw(env, "x.RW2")
    frame_dir = _commit(store, raw)
    (Path(frame_dir) / "frame_manifest.json").write_text("{ broken")
    assert store.clear_model_outputs(frame_dir) > 0
    assert not any((Path(frame_dir) / n).exists() for n in OUTPUTS)


def test_clear_on_never_committed_unverifiable_refuses(env, store):
    raw = _raw(env, "x.RW2")
    frame_dir = Path(store.frame_dir_for(raw))
    frame_dir.mkdir()
    for name in OUTPUTS:
        np.save(frame_dir / name, np.zeros((2, 2), np.float16))
    before = _snapshot(frame_dir)
    with pytest.raises(FrameFolderError) as caught:
        store.clear_model_outputs(str(frame_dir))
    assert "cannot confirm this cache belongs to" in str(caught.value)
    assert _snapshot(frame_dir) == before


# ---------------------------------------------------------------- HYP-1 write check

def test_begin_processing_unwritable_fails_fast(env, store, monkeypatch):
    raw = _raw(env, "x.RW2")
    real_open = os.open

    def deny(path, flags, mode=0o777, *a, **k):
        if ".deblur-write-check-" in str(path):
            raise PermissionError(13, "denied", str(path))
        return real_open(path, flags, mode, *a, **k)

    monkeypatch.setattr(os, "open", deny)
    started = time.monotonic()
    with pytest.raises(FrameFolderError) as caught:
        store.begin_processing(raw)
    assert time.monotonic() - started < 2
    assert "cannot be written" in str(caught.value)
    assert not Path(store.frame_dir_for(raw)).exists()


def test_write_check_collision_retries(env, store, monkeypatch):
    raw = _raw(env, "x.RW2")
    real_open = os.open
    calls = {"n": 0}

    def collide(path, flags, mode=0o777, *a, **k):
        if ".deblur-write-check-" in str(path):
            calls["n"] += 1
            if calls["n"] <= 3:
                raise FileExistsError(17, "exists", str(path))
            assert flags & os.O_EXCL and mode == 0o600
        return real_open(path, flags, mode, *a, **k)

    monkeypatch.setattr(os, "open", collide)
    frame_dir = store.begin_processing(raw)
    assert calls["n"] == 4
    assert not [p for p in Path(frame_dir).parent.iterdir() if p.name.startswith(".deblur-write-check-")]


def test_write_check_gives_up_after_bounded_tries(env, store, monkeypatch):
    raw = _raw(env, "x.RW2")
    real_open = os.open
    calls = {"n": 0}

    def always(path, flags, mode=0o777, *a, **k):
        if ".deblur-write-check-" in str(path):
            calls["n"] += 1
            raise FileExistsError(17, "exists", str(path))
        return real_open(path, flags, mode, *a, **k)

    monkeypatch.setattr(os, "open", always)
    with pytest.raises(FrameFolderError):
        store.begin_processing(raw)
    assert calls["n"] == 100


# ---------------------------------------------------------------- N1 sibling: .part residue

def _hold_part(frame_dir, name="view.npy.part"):
    """A handle without delete-share: unlink fails on Windows while held."""
    return open(Path(frame_dir) / name, "wb")


@pytest.mark.skipif(os.name != "nt", reason="open-handle delete denial is Windows behaviour")
def test_discard_for_redo_locked_part(env, store):
    raw = _raw(env, "x.RW2")
    frame_dir = _commit(store, raw)
    handle = _hold_part(frame_dir)
    try:
        started = time.monotonic()
        store.discard_for_redo(frame_dir, keep_user_data=True)  # must not raise
        assert time.monotonic() - started < 3
        assert (Path(frame_dir) / "view.npy.part").exists()
    finally:
        handle.close()


def test_discard_for_redo_locked_part_monkeypatched(env, store, monkeypatch):
    raw = _raw(env, "x.RW2")
    frame_dir = _commit(store, raw)
    (Path(frame_dir) / "view.npy.part").write_bytes(b"x")
    _deny_unlink(monkeypatch, {"view.npy.part"})
    started = time.monotonic()
    store.discard_for_redo(frame_dir, keep_user_data=True)
    assert time.monotonic() - started < 3
    assert (Path(frame_dir) / "view.npy.part").exists()
    assert not (Path(frame_dir) / "frame_manifest.json").exists()


def test_discard_for_redo_part_vanishes_mid_way(env, store):
    raw = _raw(env, "x.RW2")
    frame_dir = _commit(store, raw)
    store.discard_for_redo(frame_dir, keep_user_data=True)  # no .part present at all: no error


def test_begin_processing_blocks_on_residual_part(env, store, monkeypatch):
    raw = _raw(env, "x.RW2")
    frame_dir = _commit(store, raw)
    store.discard_for_redo(frame_dir, keep_user_data=True)
    (Path(frame_dir) / "view.npy.part").write_bytes(b"x")
    release = _deny_unlink(monkeypatch, {"view.npy.part"})
    with pytest.raises(FrameFolderError) as caught:
        store.begin_processing(raw)
    assert str(caught.value) == "previous files are still in use; retry shortly"
    assert not (Path(frame_dir) / conventions.WRITING_MARKER).exists()
    release()
    assert store.begin_processing(raw) == frame_dir  # released: cleanup succeeds and processing starts
    assert not (Path(frame_dir) / "view.npy.part").exists()


@pytest.mark.skipif(os.name != "nt", reason="open-handle delete denial is Windows behaviour")
def test_begin_processing_blocks_on_real_locked_part(env, store):
    raw = _raw(env, "x.RW2")
    frame_dir = _commit(store, raw)
    store.discard_for_redo(frame_dir, keep_user_data=True)
    handle = _hold_part(frame_dir)
    try:
        with pytest.raises(FrameFolderError, match="still in use"):
            store.begin_processing(raw)
    finally:
        handle.close()
    assert store.begin_processing(raw) == frame_dir
