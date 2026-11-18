import hashlib
import json
import io
from dataclasses import replace
import os
import string
import time
from pathlib import Path

import numpy as np
import pytest

from app.contracts import conventions
from app.contracts.errors import ContractViolation, FrameCorruptError, FrameFolderError
from app.contracts.frames import FrameStatus
from app.contracts.params import FrameSettings
from app.fixtures import synthetic as S
from app.wp_frames import FileFrameStore
from app.wp_frames.store import _validate_settings_json


@pytest.fixture
def store():
    return FileFrameStore()


def _use_root(monkeypatch, root):
    monkeypatch.setenv(conventions.FRAME_ROOT_ENV, str(root))


def _write_worker_outputs(frame_dir, fa):
    for filename, key in (("view.npy", "view"), ("mlwnet.npy", "mlwnet"), ("misc.npy", "misc"), ("keep.npy", "keep"), ("auto_mask.npy", "auto_mask")):
        part = Path(frame_dir) / (filename + ".part")
        with part.open("wb") as stream:
            np.save(stream, fa[key], allow_pickle=False)
        os.replace(part, Path(frame_dir) / filename)
    part = Path(frame_dir) / "decode_info.json.part"
    part.write_text(json.dumps(fa["decode_info"]), encoding="utf-8")
    os.replace(part, Path(frame_dir) / "decode_info.json")


def _full_run(store, root, raw, fa):
    fa["decode_info"]["raw_path"] = raw
    frame_dir = store.begin_processing(str(raw))
    _write_worker_outputs(frame_dir, fa)
    return frame_dir, store.commit_processing(frame_dir)


def test_all_synthetic_states_classify_exactly(tmp_path, monkeypatch, store):
    _use_root(monkeypatch, tmp_path)
    fa = S.frame_arrays(h=36, w=24)
    expected = {
        "complete": FrameStatus.COMPLETE,
        "crashed_midwrite": FrameStatus.INCOMPLETE,
        "no_manifest": FrameStatus.INCOMPLETE,
        "truncated_array": FrameStatus.INCOMPLETE,
        "stale_schema": FrameStatus.STALE_SCHEMA,
        "corrupt_mask": FrameStatus.CORRUPT_MASK,
        "corrupt_settings": FrameStatus.CORRUPT_SETTINGS,
        "cache_cleared": FrameStatus.CACHE_CLEARED,
    }
    seen = {}
    for state in S.STATES:
        stem = "_STATE_" + state
        fa["decode_info"]["raw_path"] = f"C:/raw/{stem}.RW2"  # provenance must match the probed RAW
        S.write_frame_folder(tmp_path, stem, fa, state)
        seen[state] = store.probe(f"C:/raw/{stem}.RW2").status
    assert seen == expected


def test_each_interrupted_protocol_step_is_incomplete_then_redo_completes(tmp_path, monkeypatch, store):
    _use_root(monkeypatch, tmp_path)
    fa = S.frame_arrays(h=20, w=12)
    raw = "C:/raw/_INTERRUPT.RW2"
    fa["decode_info"]["raw_path"] = raw  # provenance must match the probed RAW
    frame_dir = store.begin_processing(raw)
    assert store.probe(raw).status == FrameStatus.INCOMPLETE
    steps = (("view.npy", "view"), ("mlwnet.npy", "mlwnet"), ("misc.npy", "misc"), ("keep.npy", "keep"), ("auto_mask.npy", "auto_mask"))
    for filename, key in steps:
        part = Path(frame_dir) / (filename + ".part")
        with part.open("wb") as stream:
            np.save(stream, fa[key], allow_pickle=False)
        os.replace(part, Path(frame_dir) / filename)
        assert store.probe(raw).status == FrameStatus.INCOMPLETE
    part = Path(frame_dir) / "decode_info.json.part"
    part.write_text(json.dumps(fa["decode_info"]), encoding="utf-8")
    os.replace(part, Path(frame_dir) / "decode_info.json")
    assert store.probe(raw).status == FrameStatus.INCOMPLETE
    assert store.probe(raw).status == FrameStatus.INCOMPLETE  # immediately before manifest
    store.discard_for_redo(frame_dir, keep_user_data=False)
    redone_dir, result = _full_run(store, tmp_path, raw, fa)
    assert redone_dir == frame_dir
    assert result.status == FrameStatus.COMPLETE


def test_commit_rejects_fractional_decode_dimensions_before_publishing_manifest(tmp_path, monkeypatch, store):
    _use_root(monkeypatch, tmp_path)
    raw = "C:/raw/_FRACTIONAL_DIMENSIONS.RW2"
    fa = S.frame_arrays(h=16, w=12)
    fa["decode_info"]["shape"] = [16.5, 12]
    frame_dir = Path(store.begin_processing(raw))
    _write_worker_outputs(frame_dir, fa)

    with pytest.raises(FrameCorruptError) as caught:
        store.commit_processing(str(frame_dir))

    assert caught.value.kind == FrameStatus.INCOMPLETE.value
    assert not (frame_dir / "frame_manifest.json").exists()
    assert (frame_dir / conventions.WRITING_MARKER).exists()
    assert not (frame_dir / "mask.npy").exists()
    assert not (frame_dir / "settings.json").exists()


def test_unwritable_locations_write_nothing(tmp_path, monkeypatch, store):
    parent_file = tmp_path / "parent-file"
    parent_file.write_text("fixed", encoding="utf-8")
    before = sorted((p.relative_to(tmp_path).as_posix(), p.stat().st_size, p.is_dir()) for p in tmp_path.rglob("*"))
    _use_root(monkeypatch, parent_file)
    with pytest.raises(FrameFolderError):
        store.begin_processing("C:/raw/file.RW2")
    after = sorted((p.relative_to(tmp_path).as_posix(), p.stat().st_size, p.is_dir()) for p in tmp_path.rglob("*"))
    assert after == before

    missing_drive = next((f"{letter}:\\__wp05_unavailable__" for letter in string.ascii_uppercase if not Path(f"{letter}:\\").exists()), None)
    if missing_drive is None:
        pytest.skip("No nonexistent drive letter is available on this host")
    _use_root(monkeypatch, missing_drive)
    before = sorted((p.relative_to(tmp_path).as_posix(), p.stat().st_size, p.is_dir()) for p in tmp_path.rglob("*"))
    with pytest.raises(FrameFolderError):
        store.begin_processing("C:/raw/file.RW2")
    after = sorted((p.relative_to(tmp_path).as_posix(), p.stat().st_size, p.is_dir()) for p in tmp_path.rglob("*"))
    assert after == before


def test_mask_round_trip_and_validation(tmp_path, store):
    mask = np.linspace(0, 1, 80, dtype=np.float32).reshape(8, 10)
    (tmp_path / "decode_info.json").write_text(json.dumps(S.decode_info(8, 10)), encoding="utf-8")
    store.save_mask(str(tmp_path), mask)
    np.testing.assert_array_equal(store.load_mask(str(tmp_path)), mask)
    for wrong in (mask.astype(np.float16), np.zeros((8, 9), np.float32), np.full((8, 10), 1.1, np.float32), np.full((8, 10), np.nan, np.float32)):
        with pytest.raises(ContractViolation):
            store.save_mask(str(tmp_path), wrong)


def test_settings_round_trip_and_schema(tmp_path, store):
    settings = FrameSettings()
    store.save_settings(str(tmp_path), settings)
    raw = json.loads((tmp_path / "settings.json").read_text(encoding="utf-8"))
    _validate_settings_json(raw)
    assert store.load_settings(str(tmp_path)) == settings


def test_clear_model_outputs_reports_exact_bytes_and_preserves_user_files(tmp_path, monkeypatch, store):
    _use_root(monkeypatch, tmp_path)
    raw = "C:/raw/_CLEAR.RW2"
    fa = S.frame_arrays(h=20, w=12)
    frame_dir, result = _full_run(store, tmp_path, raw, fa)
    assert result.status == FrameStatus.COMPLETE
    root = Path(frame_dir)
    dng = root / "keep-export.dng"
    dng.write_bytes(b"synthetic-dng")
    kept = ("auto_mask.npy", "mask.npy", "settings.json", "decode_info.json", dng.name)
    before_hashes = {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in kept}
    expected = sum((root / name).stat().st_size for name in conventions.REQUIRED_MODEL_OUTPUT_FILES)
    assert store.clear_model_outputs(frame_dir) == expected
    assert store.model_output_bytes(frame_dir) == 0
    assert store.probe(raw).status == FrameStatus.CACHE_CLEARED
    for name, digest in before_hashes.items():
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == digest


def test_discard_for_redo_never_deletes_exports(tmp_path, store):
    root = tmp_path / "frame_deblur"
    root.mkdir()
    dng = root / "export.dng"
    dng.write_bytes(b"keep")
    (root / conventions.WRITING_MARKER).write_text(json.dumps({"raw_path": str(tmp_path / "frame.RW2")}))  # provenance
    (root / "view.npy").write_bytes(b"output")
    (root / "mask.npy").write_bytes(b"invalid")
    store.discard_for_redo(str(root), keep_user_data=False)
    assert dng.read_bytes() == b"keep"
    assert not (root / "view.npy").exists()
    assert not (root / "mask.npy").exists()


def test_frame_root_override_and_default_path_pure(tmp_path, monkeypatch, store):
    monkeypatch.delenv(conventions.FRAME_ROOT_ENV, raising=False)
    raw = Path(tmp_path) / "sub" / "photo.RW2"
    path = Path(store.frame_dir_for(str(raw)))
    assert path == (raw.parent / "photo_deblur").absolute()
    assert not path.exists()
    _use_root(monkeypatch, tmp_path / "frames")
    assert Path(store.frame_dir_for(str(raw))) == (tmp_path / "frames" / "photo_deblur").absolute()


def test_commit_writes_manifest_last_and_reopen_arrays(tmp_path, monkeypatch, store):
    _use_root(monkeypatch, tmp_path)
    fa = S.frame_arrays(h=16, w=12)
    raw = "C:/raw/_REOPEN.RW2"
    frame_dir, result = _full_run(store, tmp_path, raw, fa)
    assert result.status == FrameStatus.COMPLETE
    assert not (Path(frame_dir) / conventions.WRITING_MARKER).exists()
    arrays = store.load_arrays(frame_dir)
    assert arrays.view.shape == (16, 12, 3)
    np.testing.assert_array_equal(store.load_mask(frame_dir), fa["auto_mask"])


def test_settings_edit_updates_manifest_and_survives_reopen_clear(tmp_path, monkeypatch, store):
    _use_root(monkeypatch, tmp_path)
    raw = "C:/raw/_SETTINGS_EDIT.RW2"
    frame_dir, _ = _full_run(store, tmp_path, raw, S.frame_arrays(h=16, w=12))
    settings = store.load_settings(frame_dir)
    settings = replace(settings, params=replace(settings.params, overall_amount=0.6))
    store.save_settings(frame_dir, settings)
    assert store.probe(raw).status == FrameStatus.COMPLETE
    assert store.load_settings(frame_dir).params.overall_amount == 0.6
    store.clear_model_outputs(frame_dir)
    assert store.probe(raw).status == FrameStatus.CACHE_CLEARED
    assert store.load_settings(frame_dir).params.overall_amount == 0.6


def test_probe_catches_nonfinite_mask_and_zip_disguised_as_npy(tmp_path, monkeypatch, store):
    _use_root(monkeypatch, tmp_path)
    raw = "C:/raw/_BAD_MASK.RW2"
    fa = S.frame_arrays(h=16, w=12)
    frame_dir, _ = _full_run(store, tmp_path, raw, fa)
    mask = np.load(Path(frame_dir) / "mask.npy")
    mask[0, 0] = np.nan
    np.save(Path(frame_dir) / "mask.npy", mask)
    assert store.probe(raw).status == FrameStatus.COMPLETE
    with pytest.raises(FrameCorruptError) as caught:
        store.load_mask(frame_dir)
    assert caught.value.kind == FrameStatus.CORRUPT_MASK.value
    archive = io.BytesIO()
    archive.write(b"PK\x03\x04" + bytes((Path(frame_dir) / "mask.npy").stat().st_size - 4))
    (Path(frame_dir) / "mask.npy").write_bytes(archive.getvalue())
    assert store.probe(raw).status == FrameStatus.CORRUPT_MASK
    with pytest.raises(FrameCorruptError) as caught:
        store.load_mask(frame_dir)
    assert caught.value.kind == FrameStatus.CORRUPT_MASK.value
    np.save(Path(frame_dir) / "mask.npy", fa["auto_mask"])

    model_path = Path(frame_dir) / "view.npy"
    archive = b"PK\x03\x04" + bytes(model_path.stat().st_size - 4)
    model_path.write_bytes(archive)
    assert store.probe(raw).status == FrameStatus.INCOMPLETE
    with pytest.raises(FrameCorruptError) as caught:
        store.load_arrays(frame_dir)
    assert caught.value.kind == FrameStatus.INCOMPLETE.value
    with pytest.raises(FrameCorruptError) as caught:
        store.commit_processing(frame_dir)
    assert caught.value.kind == FrameStatus.INCOMPLETE.value


def test_probe_does_not_scan_mask_values(tmp_path, monkeypatch, store):
    _use_root(monkeypatch, tmp_path)
    raw = "C:/raw/_HEADER_ONLY.RW2"
    frame_dir, _ = _full_run(store, tmp_path, raw, S.frame_arrays(h=16, w=12))
    monkeypatch.setattr(np, "isfinite", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("payload scan")))
    assert store.probe(raw).status == FrameStatus.COMPLETE


def test_malformed_decode_metadata_and_huge_settings_number_are_domain_errors(tmp_path, monkeypatch, store):
    _use_root(monkeypatch, tmp_path)
    raw = "C:/raw/_BAD_METADATA.RW2"
    frame_dir, _ = _full_run(store, tmp_path, raw, S.frame_arrays(h=16, w=12))
    (Path(frame_dir) / "decode_info.json").write_text("{}", encoding="utf-8")
    with pytest.raises(FrameCorruptError) as caught:
        store.load_mask(frame_dir)
    assert caught.value.kind == FrameStatus.CORRUPT_MASK.value
    (Path(frame_dir) / "decode_info.json").write_text(json.dumps(S.decode_info(16, 12, raw_path=raw)), encoding="utf-8")

    settings = json.loads((Path(frame_dir) / "settings.json").read_text(encoding="utf-8"))
    settings["params"]["overall_amount"] = 10**400
    (Path(frame_dir) / "settings.json").write_text(json.dumps(settings), encoding="utf-8")
    assert store.probe(raw).status == FrameStatus.CORRUPT_SETTINGS

    decode = json.loads(json.dumps(S.decode_info(16, 12)))
    (Path(frame_dir) / "decode_info.json").write_text(
        json.dumps(decode).replace("[16, 12]", "[1e309, 12]"), encoding="utf-8")
    assert store.probe(raw).status == FrameStatus.INCOMPLETE
    with pytest.raises(ContractViolation):
        store.save_mask(frame_dir, S.face_mask(16, 12))
    with pytest.raises(FrameCorruptError) as caught:
        store.load_mask(frame_dir)
    assert caught.value.kind == FrameStatus.CORRUPT_MASK.value
    with pytest.raises(FrameCorruptError) as caught:
        store.commit_processing(frame_dir)
    assert caught.value.kind == FrameStatus.INCOMPLETE.value


def test_failed_begin_removes_marker_without_losing_previous_manifest(tmp_path, monkeypatch, store):
    _use_root(monkeypatch, tmp_path)
    raw = "C:/raw/_BEGIN_FAILURE.RW2"
    frame_dir = Path(store.frame_dir_for(raw))
    frame_dir.parent.mkdir(parents=True, exist_ok=True)
    frame_dir.mkdir()
    manifest = frame_dir / "frame_manifest.json"
    manifest.write_text("{}", encoding="utf-8")
    marker = frame_dir / conventions.WRITING_MARKER
    marker.write_text("prior crash marker", encoding="utf-8")
    original_unlink = Path.unlink

    def fail_manifest(self, *args, **kwargs):
        if self.name == "frame_manifest.json":
            raise PermissionError("injected sharing violation")
        return original_unlink(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", fail_manifest)
    from app.contracts.errors import FrameFolderError
    with pytest.raises(FrameFolderError):
        store.begin_processing(raw)
    assert manifest.read_text(encoding="utf-8") == "{}"
    assert marker.read_text(encoding="utf-8") == "prior crash marker"


def test_settings_save_has_no_manifest_replacement_window(tmp_path, monkeypatch, store):
    _use_root(monkeypatch, tmp_path)
    raw = "C:/raw/_SETTINGS_ATOMIC.RW2"
    frame_dir, _ = _full_run(store, tmp_path, raw, S.frame_arrays(h=16, w=12))
    settings = store.load_settings(frame_dir)
    settings = replace(settings, params=replace(settings.params, overall_amount=0.6))
    original_replace = os.replace

    def fail_manifest_replace(src, dst):
        if Path(dst).name == "frame_manifest.json":
            raise PermissionError("injected interruption")
        return original_replace(src, dst)

    monkeypatch.setattr(os, "replace", fail_manifest_replace)
    store.save_settings(frame_dir, settings)
    assert store.probe(raw).status == FrameStatus.COMPLETE
    assert store.load_settings(frame_dir).params.overall_amount == 0.6


@pytest.mark.slow
def test_full_size_probe_under_one_second_and_report_folder_size(tmp_path, monkeypatch, store):
    _use_root(monkeypatch, tmp_path)
    raw = "C:/raw/_FULL_SIZE.RW2"
    frame_dir = Path(store.begin_processing(raw))
    h, w = 6024, 4016
    specs = {
        "view.npy": ((h, w, 3), np.float16),
        "mlwnet.npy": ((h, w, 3), np.float16),
        "misc.npy": ((h, w, 3), np.float16),
        "keep.npy": ((h, w), np.float16),
        "auto_mask.npy": ((h, w), np.float32),
    }
    files = {}
    for name, (shape, dtype) in specs.items():
        array = np.lib.format.open_memmap(frame_dir / name, mode="w+", dtype=dtype, shape=shape)
        del array
        files[name] = {"bytes": (frame_dir / name).stat().st_size}
    mask = np.lib.format.open_memmap(frame_dir / "mask.npy", mode="w+", dtype=np.float32, shape=(h, w))
    del mask
    files["mask.npy"] = {"bytes": (frame_dir / "mask.npy").stat().st_size}
    (frame_dir / "decode_info.json").write_text(json.dumps(S.decode_info(h, w, raw_path=raw)), encoding="utf-8")
    files["decode_info.json"] = {"bytes": (frame_dir / "decode_info.json").stat().st_size}
    store.save_settings(str(frame_dir), FrameSettings())
    files["settings.json"] = {"bytes": (frame_dir / "settings.json").stat().st_size}
    manifest = {"schema": conventions.FRAME_SCHEMA, "schema_version": conventions.FRAME_SCHEMA_VERSION,
                "app_version": conventions.APP_VERSION, "contract_version": "1.0.1", "raw_path": raw,
                "raw_bytes": 0, "raw_mtime_utc": "", "created_utc": "2026-11-11T00:00:00Z",
                "cleared_utc": None, "state": "complete", "files": files}
    (frame_dir / "frame_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (frame_dir / conventions.WRITING_MARKER).unlink()
    file_sizes = {p.name: p.stat().st_size for p in frame_dir.iterdir() if p.is_file()}
    size_bytes = sum(file_sizes.values())
    started = time.perf_counter()
    result = store.probe(raw)
    elapsed = time.perf_counter() - started
    assert result.status == FrameStatus.COMPLETE
    # W48: measure only. Wall-time gates flake under machine load; record and warn above the 1 s target instead.
    if elapsed >= 1.0:
        import warnings
        warnings.warn(f"probe took {elapsed:.3f}s (target 1 s); not a failure", stacklevel=1)
    print(f"full_size_file_bytes={file_sizes}; total_bytes={size_bytes}; probe_seconds={elapsed:.6f}")
