"""FIX-H1 part A: discard_for_redo fails safely (FrameFolderError) when files are locked, and the folder stays truthful."""
import json
import os
from pathlib import Path

import numpy as np
import pytest

from app.contracts import conventions
from app.contracts.errors import FrameFolderError
from app.contracts.frames import FrameStatus
from app.fixtures import synthetic as S
from app.wp_frames import FileFrameStore

OUTPUTS = conventions.REQUIRED_MODEL_OUTPUT_FILES  # W25: bokeh.npy is optional
MESSAGE = "files are in use; close the frame and retry"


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


def _commit(store, raws):
    raw = raws / "x.RW2"
    raw.write_bytes(b"a" * 4096)
    raw = str(raw)
    frame_dir = store.begin_processing(raw)
    fa = S.frame_arrays(h=20, w=12)
    fa["decode_info"]["raw_path"] = raw
    for filename, key in (("view.npy", "view"), ("mlwnet.npy", "mlwnet"), ("misc.npy", "misc"),
                          ("keep.npy", "keep"), ("auto_mask.npy", "auto_mask")):
        part = Path(frame_dir) / (filename + ".part")
        with part.open("wb") as stream:
            np.save(stream, fa[key], allow_pickle=False)
        os.replace(part, Path(frame_dir) / filename)
    (Path(frame_dir) / "decode_info.json").write_text(json.dumps(fa["decode_info"]), encoding="utf-8")
    assert store.commit_processing(frame_dir).status == FrameStatus.COMPLETE
    export = Path(frame_dir) / "out.dng"
    export.write_bytes(b"export")
    return raw, frame_dir


def _deny_unlink(monkeypatch, names):
    real = Path.unlink

    def guarded(self, *args, **kwargs):
        if self.name in names:
            raise PermissionError(13, "file in use", str(self))
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", guarded)
    return lambda: monkeypatch.setattr(Path, "unlink", real)


def _assert_truthful(store, raw, frame_dir):
    root = Path(frame_dir)
    status = store.probe(raw).status
    if status == FrameStatus.COMPLETE:
        assert all((root / n).exists() for n in OUTPUTS) and (root / "frame_manifest.json").exists()
    assert (root / "out.dng").read_bytes() == b"export"  # exports are never touched


@pytest.mark.parametrize("locked", ["frame_manifest.json", "view.npy", "keep.npy", conventions.WRITING_MARKER])
@pytest.mark.parametrize("keep_user_data", [True, False])
def test_locked_file_raises_frame_folder_error(env, store, monkeypatch, locked, keep_user_data):
    raw, frame_dir = _commit(store, env)
    root = Path(frame_dir)
    if locked == conventions.WRITING_MARKER:
        (root / locked).write_text(json.dumps({"raw_path": raw}))
    release = _deny_unlink(monkeypatch, {locked})
    with pytest.raises(FrameFolderError) as caught:
        store.discard_for_redo(frame_dir, keep_user_data=keep_user_data)
    assert str(caught.value) == MESSAGE
    # User data is never lost on a failed discard, whatever the flag says.
    assert (root / "mask.npy").exists() and (root / "settings.json").exists()
    _assert_truthful(store, raw, frame_dir)
    if locked == "frame_manifest.json":  # nothing touched: still COMPLETE
        assert store.probe(raw).status == FrameStatus.COMPLETE
        assert all((root / n).exists() for n in OUTPUTS)
    else:  # manifest already gone: can never be COMPLETE with missing files
        assert store.probe(raw).status != FrameStatus.COMPLETE
    release()
    store.discard_for_redo(frame_dir, keep_user_data=keep_user_data)  # retry after the lock goes away works
    assert not any((root / n).exists() for n in OUTPUTS)
    assert (root / "out.dng").exists()
    assert (root / "mask.npy").exists() == keep_user_data


def test_locked_user_data_raises_and_exports_survive(env, store, monkeypatch):
    raw, frame_dir = _commit(store, env)
    root = Path(frame_dir)
    release = _deny_unlink(monkeypatch, {"mask.npy"})
    with pytest.raises(FrameFolderError) as caught:
        store.discard_for_redo(frame_dir, keep_user_data=False)
    assert str(caught.value) == MESSAGE
    assert (root / "mask.npy").exists()
    _assert_truthful(store, raw, frame_dir)
    assert store.probe(raw).status != FrameStatus.COMPLETE
    release()
    store.discard_for_redo(frame_dir, keep_user_data=False)
    assert not (root / "mask.npy").exists() and (root / "out.dng").exists()


def test_transient_lock_is_retried(env, store, monkeypatch):
    raw, frame_dir = _commit(store, env)
    real = Path.unlink
    calls = {"n": 0}

    def flaky(self, *args, **kwargs):
        if self.name == "view.npy" and calls["n"] < 2:
            calls["n"] += 1
            raise PermissionError(13, "file in use", str(self))
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", flaky)
    store.discard_for_redo(frame_dir, keep_user_data=True)
    assert calls["n"] == 2
    assert not any((Path(frame_dir) / n).exists() for n in OUTPUTS)


@pytest.mark.skipif(os.name != "nt", reason="memmap delete denial is Windows behaviour")
@pytest.mark.parametrize("locked", ["view.npy", "mask.npy", "frame_manifest.json"])
def test_real_mmap_lock(env, store, locked):
    raw, frame_dir = _commit(store, env)
    root = Path(frame_dir)
    if locked == "frame_manifest.json":
        handle = open(root / locked, "rb")  # plain open handle, no delete-share
        release = handle.close
    else:
        mapped = np.load(root / locked, mmap_mode="r")
        release = lambda: mapped._mmap.close()  # noqa: E731
    try:
        with pytest.raises(FrameFolderError) as caught:
            store.discard_for_redo(frame_dir, keep_user_data=(locked != "mask.npy"))
        assert str(caught.value) == MESSAGE
        assert (root / "mask.npy").exists() and (root / "settings.json").exists()
        _assert_truthful(store, raw, frame_dir)
    finally:
        release()
        if locked != "frame_manifest.json":
            del mapped
    store.discard_for_redo(frame_dir, keep_user_data=True)
    assert not any((root / n).exists() for n in OUTPUTS)
