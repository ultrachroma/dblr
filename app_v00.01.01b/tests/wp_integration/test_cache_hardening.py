"""H-FRM: registry bytes stay equal to what is on disk after a clear (success and partial)."""
import json
import os
from pathlib import Path

import numpy as np
import pytest

from app.contracts import conventions
from app.contracts.errors import FrameFolderError
from app.fixtures import synthetic as S
from app.wp_frames import FileFrameStore
from app.wp_integration.services import IntegratedFrameStore


class FakeAppFiles:
    def __init__(self):
        self._entries = []

    def upsert(self, entry):
        self._entries = [e for e in self._entries if e.raw_path.lower() != entry.raw_path.lower()]
        self._entries.append(entry)

    def entries(self):
        return list(self._entries)


def _committed(tmp_path, monkeypatch):
    frames = tmp_path / "frames"
    frames.mkdir()
    monkeypatch.setenv(conventions.FRAME_ROOT_ENV, str(frames))
    raw = tmp_path / "x.RW2"
    raw.write_bytes(b"a" * 1024)
    raw = str(raw)
    appfiles = FakeAppFiles()
    store = IntegratedFrameStore(FileFrameStore(), appfiles)
    frame_dir = store.begin_processing(raw)
    fa = S.frame_arrays(h=20, w=12)
    fa["decode_info"]["raw_path"] = raw
    for filename, key in (("view.npy", "view"), ("mlwnet.npy", "mlwnet"), ("misc.npy", "misc"), ("keep.npy", "keep"), ("auto_mask.npy", "auto_mask")):
        np.save(Path(frame_dir) / filename, fa[key], allow_pickle=False)
    (Path(frame_dir) / "decode_info.json").write_text(json.dumps(fa["decode_info"]), encoding="utf-8")
    store.commit_processing(frame_dir)
    (entry,) = appfiles.entries()
    assert entry.model_output_bytes == store.model_output_bytes(frame_dir) > 0
    return store, appfiles, frame_dir


def test_registry_bytes_after_clear_success(tmp_path, monkeypatch):
    store, appfiles, frame_dir = _committed(tmp_path, monkeypatch)
    freed = store.clear_model_outputs(frame_dir)
    assert freed > 0
    assert [e.model_output_bytes for e in appfiles.entries()] == [store.model_output_bytes(frame_dir)] == [0]


def test_registry_bytes_after_partial_clear(tmp_path, monkeypatch):
    store, appfiles, frame_dir = _committed(tmp_path, monkeypatch)
    initial = appfiles.entries()[0].model_output_bytes
    real = Path.unlink

    def locked_keep(self, *args, **kwargs):
        if self.name == "keep.npy":
            raise PermissionError(13, "in use", str(self))
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", locked_keep)
    with pytest.raises(FrameFolderError):
        store.clear_model_outputs(frame_dir)
    remaining = store.model_output_bytes(frame_dir)
    assert 0 < remaining < initial
    assert remaining == (Path(frame_dir) / "keep.npy").stat().st_size
    assert [e.model_output_bytes for e in appfiles.entries()] == [remaining]


def test_registry_unchanged_when_nothing_deleted(tmp_path, monkeypatch):
    store, appfiles, frame_dir = _committed(tmp_path, monkeypatch)
    initial = appfiles.entries()[0].model_output_bytes
    real = Path.unlink

    def locked_first(self, *args, **kwargs):
        if self.name == "view.npy":
            raise PermissionError(13, "in use", str(self))
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", locked_first)
    with pytest.raises(FrameFolderError):
        store.clear_model_outputs(frame_dir)
    assert [e.model_output_bytes for e in appfiles.entries()] == [initial]
