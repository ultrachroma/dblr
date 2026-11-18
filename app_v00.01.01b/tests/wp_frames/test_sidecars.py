"""V0101B-W25: v00.01.01b sidecars (settings_ext.json, faces.json + crops, param_history.json, bokeh.npy)."""
import json
import os
from pathlib import Path

import numpy as np
import pytest

from app.contracts import conventions
from app.contracts.datatypes import FaceInfo
from app.contracts.errors import ContractViolation
from app.contracts.frames import FrameSidecarStore, FrameStatus
from app.contracts.params import ExtParams, FaceDetectParams, FrameSettings, V1_EXT_PARAMS
from app.fixtures import synthetic as S
from app.wp_frames import FileFrameStore
from app.wp_frames.store import _validate_settings_json

H, W = 20, 12


@pytest.fixture
def store():
    return FileFrameStore()


def _frame(store, tmp_path, monkeypatch, stem="_SC"):
    monkeypatch.setenv(conventions.FRAME_ROOT_ENV, str(tmp_path))
    raw = f"C:/raw/{stem}.RW2"
    fa = S.frame_arrays(h=H, w=W)
    fa["decode_info"]["raw_path"] = raw
    frame_dir = store.begin_processing(raw)
    for filename, key in (("view.npy", "view"), ("mlwnet.npy", "mlwnet"), ("misc.npy", "misc"),
                          ("keep.npy", "keep"), ("auto_mask.npy", "auto_mask")):
        part = Path(frame_dir) / (filename + ".part")
        with part.open("wb") as stream:
            np.save(stream, fa[key], allow_pickle=False)
        os.replace(part, Path(frame_dir) / filename)
    (Path(frame_dir) / "decode_info.json").write_text(json.dumps(fa["decode_info"]), encoding="utf-8")
    result = store.commit_processing(frame_dir)
    assert result.status == FrameStatus.COMPLETE
    return raw, frame_dir


def _face(i=0, enabled=True, source="auto"):
    return FaceInfo(index=i, box=(1.0, 2.0, 9.0, 12.5), score=0.83, rel_size=1.0 if i == 0 else 0.4,
                    enabled=enabled, source=source, window=(0, 0, 12, 12), parsed=True)


def test_protocol_conformance(store):
    assert isinstance(store, FrameSidecarStore)


def test_ext_params_roundtrip_and_absent_is_v1(store, tmp_path, monkeypatch):
    raw, fd = _frame(store, tmp_path, monkeypatch)
    assert not store.has_ext_params(fd)
    assert store.load_ext_params(fd) == V1_EXT_PARAMS and store.load_ext_params(fd).bokeh_protect == 0.0
    ext = ExtParams(bokeh_protect=0.4, show_bokeh=True, face_detect=FaceDetectParams(0.5, 0.2, 4))
    store.save_ext_params(fd, ext)
    assert store.has_ext_params(fd) and store.load_ext_params(fd) == ext
    assert not any(p.name.endswith(".part") for p in Path(fd).iterdir())


@pytest.mark.parametrize("bad", [ExtParams(bokeh_protect=1.5), ExtParams(bokeh_protect=-0.1), ExtParams(bokeh_protect=float("nan")),
                                 ExtParams(face_detect=FaceDetectParams(max_faces=9)), ExtParams(face_detect=FaceDetectParams(max_faces=0)),
                                 ExtParams(face_detect=FaceDetectParams(min_score=2.0))])
def test_ext_params_validation(store, tmp_path, monkeypatch, bad):
    raw, fd = _frame(store, tmp_path, monkeypatch)
    with pytest.raises(ContractViolation):
        store.save_ext_params(fd, bad)
    assert not (Path(fd) / conventions.SETTINGS_EXT_FILE).exists()


def test_v1_settings_json_unchanged_by_ext(store, tmp_path, monkeypatch):
    raw, fd = _frame(store, tmp_path, monkeypatch)
    store.save_ext_params(fd, ExtParams(bokeh_protect=0.9))
    store.save_settings(fd, FrameSettings())
    value = json.loads((Path(fd) / "settings.json").read_text(encoding="utf-8"))
    _validate_settings_json(value)  # the strict v1 validator accepts what this version writes
    assert set(value["params"]) == {"overall_amount", "face_amount", "detail_sigma_px", "gain_cap",
                                    "highlight_fade_start", "highlight_fade_end", "shadow_fade_start", "shadow_fade_end"}
    assert "bokeh_protect" not in json.dumps(value)
    assert store.load_settings(fd) == FrameSettings()


def test_sidecars_never_change_probe_or_manifest(store, tmp_path, monkeypatch):
    raw, fd = _frame(store, tmp_path, monkeypatch)
    before = json.loads((Path(fd) / "frame_manifest.json").read_text(encoding="utf-8"))
    store.save_ext_params(fd, ExtParams())
    store.save_faces(fd, [_face()])
    store.save_face_crop(fd, 0, np.ones((4, 4), np.float16))
    store.save_sidecar(fd, conventions.PARAM_HISTORY_FILE, {"entries": [{"t": 1}]})
    store.save_bokeh(fd, np.zeros((H, W), np.float16))
    (Path(fd) / "mystery.bin").write_bytes(b"x")
    (Path(fd) / "states").mkdir()
    (Path(fd) / "states" / "a.deblurstate").write_bytes(b"x")
    probe = store.probe(raw)
    assert probe.status == FrameStatus.COMPLETE and not probe.details[0].startswith("Frame manifest omits")
    assert json.loads((Path(fd) / "frame_manifest.json").read_text(encoding="utf-8")) == before
    assert not {"settings_ext.json", "faces.json", "param_history.json", "bokeh.npy"} & set(before["files"])
    assert store.load_arrays(fd).bokeh is not None


def test_v1_frame_folder_without_sidecars(store, tmp_path, monkeypatch):
    raw, fd = _frame(store, tmp_path, monkeypatch)
    assert store.probe(raw).status == FrameStatus.COMPLETE
    assert store.load_faces(fd) is None and store.load_bokeh(fd) is None
    assert store.load_sidecar(fd, conventions.PARAM_HISTORY_FILE) is None
    assert store.load_face_crop(fd, 0) is None
    assert store.load_arrays(fd).bokeh is None


def test_faces_roundtrip_and_crops(store, tmp_path, monkeypatch):
    raw, fd = _frame(store, tmp_path, monkeypatch)
    faces = [_face(1, enabled=False, source="click"), _face(0)]
    store.save_faces(fd, faces)
    assert store.load_faces(fd) == sorted(faces, key=lambda f: f.index)
    crop = (np.arange(16, dtype=np.float32).reshape(4, 4) / 16).astype(np.float16)
    store.save_face_crop(fd, 1, crop)
    assert np.array_equal(store.load_face_crop(fd, 1), crop) and store.load_face_crop(fd, 1).dtype == np.float16
    with pytest.raises(ContractViolation):
        store.save_faces(fd, [_face(0), _face(0)])
    with pytest.raises(ContractViolation):
        store.save_face_crop(fd, 0, crop.astype(np.float32))
    with pytest.raises(ContractViolation):
        store.save_face_crop(fd, 0, crop + np.float16(5))
    with pytest.raises(ContractViolation):
        store.save_faces(fd, [FaceInfo(0, (0, 0, 1, 1), 0.5, 1.0, True, "bogus", (0, 0, 1, 1))])


def test_param_history_roundtrip_and_validation(store, tmp_path, monkeypatch):
    raw, fd = _frame(store, tmp_path, monkeypatch)
    store.save_sidecar(fd, conventions.PARAM_HISTORY_FILE, {"entries": [{"overall_amount": 0.5}, {"overall_amount": 0.7}]})
    got = store.load_sidecar(fd, conventions.PARAM_HISTORY_FILE)
    assert got["entries"] == [{"overall_amount": 0.5}, {"overall_amount": 0.7}] and got["schema"] == "deblur.param_history"
    with pytest.raises(ContractViolation):
        store.save_sidecar(fd, conventions.PARAM_HISTORY_FILE, {"nope": 1})
    with pytest.raises(ContractViolation):
        store.save_sidecar(fd, "evil.json", {"entries": []})
    with pytest.raises(ContractViolation):
        store.save_sidecar(fd, conventions.PARAM_HISTORY_FILE, {"entries": [float("nan")]})


@pytest.mark.parametrize("name,content", [
    ("faces.json", "{not json"), ("faces.json", "[]"), ("faces.json", json.dumps({"schema": "deblur.faces", "schema_version": 2, "faces": []})),
    ("faces.json", json.dumps({"schema": "deblur.faces", "schema_version": 1, "faces": [{"index": 0}]})),
    ("param_history.json", "garbage"), ("param_history.json", json.dumps({"schema": "deblur.param_history", "schema_version": 1, "entries": 5})),
    ("settings_ext.json", "{"), ("settings_ext.json", json.dumps({"schema": "deblur.settings_ext", "schema_version": 1, "bokeh_protect": 9})),
])
def test_corrupt_sidecar_reads_as_absent(store, tmp_path, monkeypatch, name, content):
    raw, fd = _frame(store, tmp_path, monkeypatch)
    (Path(fd) / name).write_text(content, encoding="utf-8")
    assert store.probe(raw).status == FrameStatus.COMPLETE
    if name == "faces.json":
        assert store.load_faces(fd) is None
    elif name == "param_history.json":
        assert store.load_sidecar(fd, name) is None
    else:
        assert store.load_ext_params(fd) == V1_EXT_PARAMS and not store.has_ext_params(fd)


def test_corrupt_bokeh_and_crop_read_as_absent(store, tmp_path, monkeypatch):
    raw, fd = _frame(store, tmp_path, monkeypatch)
    (Path(fd) / "bokeh.npy").write_bytes(b"not an npy")
    assert store.load_bokeh(fd) is None and store.load_arrays(fd).bokeh is None
    np.save(Path(fd) / "bokeh.npy", np.zeros((H, W), np.float32))  # wrong dtype
    assert store.load_bokeh(fd) is None
    np.save(Path(fd) / "bokeh.npy", np.zeros((H + 1, W), np.float16))  # wrong shape
    assert store.load_bokeh(fd) is None
    (Path(fd) / "faces").mkdir()
    (Path(fd) / "faces" / "face_0.npy").write_bytes(b"junk")
    assert store.load_face_crop(fd, 0) is None


def test_bokeh_roundtrip_and_validation(store, tmp_path, monkeypatch):
    raw, fd = _frame(store, tmp_path, monkeypatch)
    b = np.linspace(0, 1, H * W, dtype=np.float32).reshape(H, W).astype(np.float16)
    store.save_bokeh(fd, b)
    got = store.load_bokeh(fd)
    assert got.dtype == np.float16 and np.array_equal(got, b) and not got.flags.writeable
    for bad in (b.astype(np.float32), b[:-1], b + np.float16(2), np.full((H, W), np.nan, np.float16)):
        with pytest.raises(ContractViolation):
            store.save_bokeh(fd, bad)
    assert np.array_equal(store.load_bokeh(fd), b)


def _populate_all(store, fd):
    store.save_ext_params(fd, ExtParams(bokeh_protect=0.3))
    store.save_faces(fd, [_face()])
    store.save_face_crop(fd, 0, np.ones((4, 4), np.float16))
    store.save_sidecar(fd, conventions.PARAM_HISTORY_FILE, {"entries": [{"a": 1}]})
    store.save_bokeh(fd, np.zeros((H, W), np.float16))
    (Path(fd) / "states").mkdir()
    (Path(fd) / "states" / "s.deblurstate").write_bytes(b"state")
    (Path(fd) / "x.dng").write_bytes(b"dng")


def test_clear_cache_removes_bokeh_keeps_everything_else(store, tmp_path, monkeypatch):
    raw, fd = _frame(store, tmp_path, monkeypatch)
    _populate_all(store, fd)
    root = Path(fd)
    keep = ("auto_mask.npy", "mask.npy", "settings.json", "settings_ext.json", "faces.json", "param_history.json",
            "decode_info.json", "x.dng", "faces/face_0.npy", "states/s.deblurstate")
    hashes = {n: (root / n).read_bytes() for n in keep}
    freed = store.clear_model_outputs(fd)
    assert not (root / "bokeh.npy").exists()
    assert freed > 0
    assert all((root / n).read_bytes() == hashes[n] for n in keep)
    assert store.probe(raw).status == FrameStatus.CACHE_CLEARED
    assert store.model_output_bytes(fd) == 0


def test_clear_cache_counts_bokeh_bytes(store, tmp_path, monkeypatch):
    raw, fd = _frame(store, tmp_path, monkeypatch)
    store.save_bokeh(fd, np.zeros((H, W), np.float16))
    expected = sum((Path(fd) / n).stat().st_size for n in conventions.MODEL_OUTPUT_FILES)
    assert store.model_output_bytes(fd) == expected
    assert store.clear_model_outputs(fd) == expected


@pytest.mark.parametrize("keep_user_data", [True, False])
def test_discard_for_redo_removes_stale_faces_keeps_user_sidecars(store, tmp_path, monkeypatch, keep_user_data):
    raw, fd = _frame(store, tmp_path, monkeypatch)
    _populate_all(store, fd)
    root = Path(fd)
    ext_bytes = (root / "settings_ext.json").read_bytes()
    hist_bytes = (root / "param_history.json").read_bytes()
    store.discard_for_redo(fd, keep_user_data=keep_user_data)
    for gone in ("faces.json", "bokeh.npy", "view.npy", "frame_manifest.json"):
        assert not (root / gone).exists(), gone
    assert not (root / "faces").exists()
    assert (root / "settings_ext.json").read_bytes() == ext_bytes
    assert (root / "param_history.json").read_bytes() == hist_bytes
    assert (root / "states" / "s.deblurstate").exists() and (root / "x.dng").exists()
    assert (root / "mask.npy").exists() == keep_user_data


def test_clear_faces(store, tmp_path, monkeypatch):
    raw, fd = _frame(store, tmp_path, monkeypatch)
    _populate_all(store, fd)
    store.clear_faces(fd)
    assert store.load_faces(fd) is None and not (Path(fd) / "faces").exists()
    assert store.has_ext_params(fd) and (Path(fd) / "mask.npy").exists()
    store.clear_faces(fd)  # idempotent


def test_frame_schema_version_unchanged():
    assert conventions.FRAME_SCHEMA_VERSION == 1
    assert "bokeh.npy" in conventions.MODEL_OUTPUT_FILES and "bokeh.npy" not in conventions.REQUIRED_MODEL_OUTPUT_FILES


def test_faces_dir_link_is_never_followed(store, tmp_path, monkeypatch):
    import subprocess
    import sys
    raw, fd = _frame(store, tmp_path, monkeypatch)
    outside = tmp_path / "outside"
    outside.mkdir()
    victim = outside / "face_0.npy"
    victim.write_bytes(b"precious")
    link = Path(fd) / "faces"
    if sys.platform == "win32":
        r = subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(outside)], capture_output=True)
        if r.returncode != 0:
            pytest.skip("cannot create a junction here")
    else:
        os.symlink(outside, link, target_is_directory=True)
    with pytest.raises(Exception):
        store.save_face_crop(fd, 1, np.ones((2, 2), np.float16))
    assert store.load_face_crop(fd, 0) is None
    store.clear_faces(fd)
    store.discard_for_redo(fd, keep_user_data=True)
    assert victim.read_bytes() == b"precious" and not (outside / "face_1.npy").exists()


def test_only_face_crop_names_are_deleted(store, tmp_path, monkeypatch):
    raw, fd = _frame(store, tmp_path, monkeypatch)
    store.save_face_crop(fd, 0, np.ones((2, 2), np.float16))
    (Path(fd) / "faces" / "notes.txt").write_text("keep", encoding="utf-8")
    store.clear_faces(fd)
    assert not (Path(fd) / "faces" / "face_0.npy").exists() and (Path(fd) / "faces" / "notes.txt").exists()
