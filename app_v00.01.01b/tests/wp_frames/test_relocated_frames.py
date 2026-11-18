"""W46 / W41-D1: a frame folder copied or moved together with its RAW must be accepted (no 'Frame cache
conflict', no 'Saved data is partial'); a different file with the same name is still a conflict."""
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pytest

from app.contracts import conventions
from app.contracts.errors import FrameFolderError
from app.contracts.frames import FrameStatus
from app.fixtures import synthetic as S
from app.wp_frames import FileFrameStore
from app.wp_frames.store import _validate_settings_json


@pytest.fixture(autouse=True)
def _default_layout(monkeypatch):
    monkeypatch.delenv(conventions.FRAME_ROOT_ENV, raising=False)  # frame folder sits next to the RAW


def _make_frame(folder: Path, name="_W46A001.RW2", size=4096):
    folder.mkdir(parents=True, exist_ok=True)
    raw = folder / name
    raw.write_bytes(os.urandom(size))
    fa = S.frame_arrays(h=20, w=12)
    fa["decode_info"]["raw_path"] = str(raw)
    store = FileFrameStore()
    frame_dir = store.begin_processing(str(raw))
    for filename, key in (("view.npy", "view"), ("mlwnet.npy", "mlwnet"), ("misc.npy", "misc"),
                          ("keep.npy", "keep"), ("auto_mask.npy", "auto_mask")):
        np.save(Path(frame_dir) / filename, fa[key], allow_pickle=False)
    (Path(frame_dir) / "decode_info.json").write_text(json.dumps(fa["decode_info"]), encoding="utf-8")
    assert store.commit_processing(frame_dir).status == FrameStatus.COMPLETE
    return raw, Path(frame_dir)


def _bytes_of(folder: Path):
    return {p.name: p.read_bytes() for p in folder.iterdir() if p.is_file()}


def _assert_v1_readable(store, frame_dir: Path):
    """Everything v1 reads must still accept the frame."""
    _validate_settings_json(json.loads((frame_dir / "settings.json").read_text(encoding="utf-8")))
    assert store.load_settings(str(frame_dir)) is not None
    assert store.load_mask(str(frame_dir)).shape == (20, 12)
    arrays = store.load_arrays(str(frame_dir))
    assert arrays.view.shape == (20, 12, 3)


def test_copy_to_new_folder_is_accepted_and_nothing_rewritten(tmp_path):
    raw, frame = _make_frame(tmp_path / "a")
    before = _bytes_of(frame)
    dst = tmp_path / "b"
    dst.mkdir()
    new_raw = Path(shutil.copy2(raw, dst / raw.name))
    new_frame = dst / frame.name
    shutil.copytree(frame, new_frame)
    store = FileFrameStore()
    probe = store.probe(str(new_raw))
    assert probe.status == FrameStatus.COMPLETE, probe.details
    assert store.begin_processing(str(new_raw)) == str(new_frame)  # redo allowed, not a conflict
    # restore the copied folder (begin_processing starts a redo) and check v1 reads on the copy
    shutil.rmtree(new_frame)
    shutil.copytree(frame, new_frame)
    probe = store.probe(str(new_raw))
    _assert_v1_readable(store, new_frame)
    assert _bytes_of(new_frame) == before  # read side only: stored absolute paths untouched
    assert json.loads((new_frame / "decode_info.json").read_text(encoding="utf-8"))["raw_path"] == str(raw)


def test_move_frame_and_raw_is_accepted(tmp_path):
    raw, frame = _make_frame(tmp_path / "a")
    dst = tmp_path / "moved"
    dst.mkdir()
    new_raw = Path(shutil.move(str(raw), str(dst / raw.name)))
    new_frame = Path(shutil.move(str(frame), str(dst / frame.name)))
    store = FileFrameStore()
    probe = store.probe(str(new_raw))
    assert probe.status == FrameStatus.COMPLETE, probe.details
    _assert_v1_readable(store, new_frame)


def test_raw_name_case_differs_after_copy(tmp_path):
    raw, frame = _make_frame(tmp_path / "a")
    dst = tmp_path / "b"
    dst.mkdir()
    new_raw = Path(shutil.copy2(raw, dst / raw.name.lower()))
    shutil.copytree(frame, dst / (new_raw.stem + conventions.FRAME_DIR_SUFFIX))
    assert FileFrameStore().probe(str(new_raw)).status == FrameStatus.COMPLETE


def test_different_file_same_name_is_still_a_conflict(tmp_path):
    raw, frame = _make_frame(tmp_path / "a", size=4096)
    dst = tmp_path / "b"
    dst.mkdir()
    other = dst / raw.name
    other.write_bytes(os.urandom(5000))  # same name, different file
    shutil.copytree(frame, dst / frame.name)
    store = FileFrameStore()
    probe = store.probe(str(other))
    assert probe.status == FrameStatus.UNWRITABLE
    assert any("belongs to" in d for d in probe.details)
    with pytest.raises(FrameFolderError):
        store.begin_processing(str(other))


def test_different_stem_in_foreign_folder_is_still_a_conflict(tmp_path):
    raw, frame = _make_frame(tmp_path / "a")
    dst = tmp_path / "b"
    dst.mkdir()
    other = dst / "_W46B002.RW2"
    other.write_bytes(raw.read_bytes())  # same size, different name
    shutil.copytree(frame, dst / (other.stem + conventions.FRAME_DIR_SUFFIX))
    store = FileFrameStore()
    assert store.probe(str(other)).status == FrameStatus.UNWRITABLE
    with pytest.raises(FrameFolderError):
        store.begin_processing(str(other))


def test_missing_raw_beside_frame_stays_conservative(tmp_path):
    raw, frame = _make_frame(tmp_path / "a")
    dst = tmp_path / "b"
    dst.mkdir()
    shutil.copytree(frame, dst / frame.name)
    ghost = dst / raw.name  # not present
    assert FileFrameStore().probe(str(ghost)).status == FrameStatus.UNWRITABLE
