"""WP-06 acceptance tests (synthetic, CPU only). All files go under pytest tmp_path."""
import glob
import hashlib
import logging
import os
import sys
import time

import pytest

from app.contracts.appfiles import CacheEntry, Preferences
from app.contracts.params import GainParams
from app.wp_appfiles import AppFilesImpl, SchemaError, validate_against

UTC = "2026-11-11T09:30:00Z"


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


@pytest.fixture
def env(tmp_path, monkeypatch):
    app_dir = tmp_path / "app"
    decoy = tmp_path / "decoy_localappdata"
    decoy.mkdir()
    monkeypatch.setenv("DEBLUR_APP_DIR", str(app_dir))
    monkeypatch.setenv("LOCALAPPDATA", str(decoy))
    frames = tmp_path / "frames"
    frames.mkdir()
    yield {"tmp": tmp_path, "app": app_dir, "decoy": decoy, "frames": frames}
    logger = logging.getLogger("deblur")
    for h in list(logger.handlers):
        logger.removeHandler(h)
        h.close()


def make_entry(tmp, name, frame_ok=True, raw_ok=True, nbytes=1000):
    raw = tmp / f"{name}.RW2"
    frame = tmp / f"{name}_deblur"
    if raw_ok:
        raw.write_bytes(b"raw")
    if frame_ok:
        frame.mkdir(exist_ok=True)
    return CacheEntry(str(raw), str(frame), UTC, nbytes, False)


# 1. all files under DEBLUR_APP_DIR; decoy LOCALAPPDATA stays empty
def test_writes_only_under_app_dir(env):
    store = AppFilesImpl()
    store.upsert(make_entry(env["frames"], "a"))
    store.save_preferences(Preferences())
    store.configure_logging("INFO")
    logging.getLogger("deblur").info("hello")
    assert store.app_dir() == str(env["app"])
    assert os.listdir(env["decoy"]) == []
    names = sorted(os.listdir(env["app"]))
    assert names == ["deblur.log", "images_cache.json", "preferences.json"]


# 2. written JSON passes the schemas
def test_written_json_schema_valid(env):
    store = AppFilesImpl()
    store.upsert(make_entry(env["frames"], "a"))
    store.save_preferences(Preferences())
    import json
    with open(env["app"] / "images_cache.json", encoding="utf-8") as f:
        validate_against("images_cache.schema.json", json.load(f))
    with open(env["app"] / "preferences.json", encoding="utf-8") as f:
        validate_against("preferences.schema.json", json.load(f))


def test_schema_checker_rejects_bad_registry(env):
    bad = {"schema": "deblur.images_cache", "schema_version": 1,
           "entries": [{"raw_path": "x", "frame_dir": "y", "processed_utc": "11-11-2026",
                        "model_output_bytes": 1, "missing": False}]}
    with pytest.raises(SchemaError):
        validate_against("images_cache.schema.json", bad)


# 3. leftover .part from a simulated crash does not corrupt reads; next write succeeds
def test_leftover_part_file_ignored(env):
    store = AppFilesImpl()
    store.upsert(make_entry(env["frames"], "a"))
    part = env["app"] / ("images_cache.json" + ".part")
    part.write_text("{ truncated crash garbage", encoding="utf-8")
    assert [e.raw_path for e in store.entries()] == [make_entry(env["frames"], "a").raw_path]
    store.upsert(make_entry(env["frames"], "b"))
    assert len(store.entries()) == 2
    assert not part.exists()


# 4. corrupt preferences -> defaults, file renamed, log line written
def test_corrupt_preferences_defaults_renamed_logged(env):
    store = AppFilesImpl()
    store.configure_logging("INFO")
    (env["app"]).mkdir(parents=True, exist_ok=True)
    (env["app"] / "preferences.json").write_text("{not json", encoding="utf-8")
    prefs = store.load_preferences()
    assert prefs == Preferences()
    assert not (env["app"] / "preferences.json").exists()
    renamed = glob.glob(str(env["app"] / "preferences.json.corrupt-*"))
    assert len(renamed) == 1
    logtext = (env["app"] / "deblur.log").read_text(encoding="utf-8")
    assert "corrupt" in logtext and "defaults used" in logtext


def test_invalid_fade_invariant_treated_as_corrupt(env):
    store = AppFilesImpl()
    store.save_preferences(Preferences())
    import json
    p = env["app"] / "preferences.json"
    data = json.loads(p.read_text(encoding="utf-8"))
    data["default_params"]["shadow_fade_start"] = 0.2
    data["default_params"]["shadow_fade_end"] = 0.1
    p.write_text(json.dumps(data), encoding="utf-8")
    assert store.load_preferences() == Preferences()
    assert glob.glob(str(p) + ".corrupt-*")


# 5. reset_preferences: SHA-256 of images_cache.json and the log unchanged
def test_reset_touches_only_preferences(env):
    store = AppFilesImpl()
    store.configure_logging("INFO")
    store.upsert(make_entry(env["frames"], "a"))
    store.save_preferences(Preferences(overlay_opacity=0.9))
    logging.getLogger("deblur").info("before reset")
    for h in logging.getLogger("deblur").handlers:
        h.flush()
    cache_before = sha256(env["app"] / "images_cache.json")
    log_before = sha256(env["app"] / "deblur.log")
    result = store.reset_preferences()
    assert result == Preferences()
    assert store.load_preferences() == Preferences()
    assert sha256(env["app"] / "images_cache.json") == cache_before
    assert sha256(env["app"] / "deblur.log") == log_before


# 6. scan flags missing RAW or frame folder, keeps entry, excludes from total
def test_scan_flags_missing_and_excludes_from_total(env):
    store = AppFilesImpl()
    good = make_entry(env["frames"], "good", nbytes=500)
    gone_raw = make_entry(env["frames"], "gone_raw", nbytes=700)
    gone_frame = make_entry(env["frames"], "gone_frame", nbytes=900)
    for e in (good, gone_raw, gone_frame):
        store.upsert(e)
    os.remove(gone_raw.raw_path)
    os.rmdir(gone_frame.frame_dir)
    result = {e.raw_path: e for e in store.scan()}
    assert len(result) == 3
    assert result[good.raw_path].missing is False
    assert result[gone_raw.raw_path].missing is True
    assert result[gone_frame.raw_path].missing is True
    assert store.total_registered_bytes() == 500
    # flag persisted and entries not dropped
    assert len(store.entries()) == 3


def test_case_insensitive_registry_key_on_windows(env):
    if sys.platform != "win32":
        pytest.skip("case-insensitive keys are a Windows rule")
    store = AppFilesImpl()
    e = make_entry(env["frames"], "CaseTest")
    store.upsert(e)
    store.upsert(CacheEntry(e.raw_path.upper(), e.frame_dir.upper(), UTC, 42, False))
    assert len(store.entries()) == 1
    assert store.entries()[0].model_output_bytes == 42


def test_remove(env):
    store = AppFilesImpl()
    e = make_entry(env["frames"], "rm")
    store.upsert(e)
    store.remove(e.raw_path)
    assert store.entries() == []


# 7. 1000 entries: file < 1 MB; load + save < 0.2 s
def test_thousand_entries_size_and_time(env):
    store = AppFilesImpl()
    entries = []
    for i in range(1000):
        entries.append(CacheEntry(
            raw_path=str(env["frames"] / f"S5_{i:05d}.RW2"),
            frame_dir=str(env["frames"] / f"S5_{i:05d}_deblur"),
            processed_utc=UTC,
            model_output_bytes=123_456_789 + i,
            missing=False,
        ))
    store.save_entries(entries)
    size = os.path.getsize(env["app"] / "images_cache.json")
    assert size < 1024 * 1024
    t0 = time.perf_counter()
    loaded = store.entries()
    store.save_entries(loaded)
    dt = time.perf_counter() - t0
    assert len(loaded) == 1000
    print(f"\n[measure] 1000 entries: file {size} bytes, load+save {dt:.4f} s")
    assert dt < 0.2


# 8. log rotation at 5 MB, verified with a small configured size
def test_log_rotation_small_size(env):
    store = AppFilesImpl(log_max_bytes=2000)
    path = store.configure_logging("INFO")
    logger = logging.getLogger("deblur")
    for i in range(200):
        logger.info("line %04d %s", i, "x" * 100)
    for h in logger.handlers:
        h.flush()
    assert os.path.exists(path + ".1")
    assert os.path.getsize(path) <= 2000 + 200
    assert not os.path.exists(path + ".6")  # backupCount 5


def test_log_default_is_5_by_5_mb(env):
    store = AppFilesImpl()
    store.configure_logging("INFO")
    handlers = [h for h in logging.getLogger("deblur").handlers if getattr(h, "_deblur_app_handler", False)]
    assert len(handlers) == 1
    assert handlers[0].maxBytes == 5 * 1024 * 1024
    assert handlers[0].backupCount == 5


def test_configure_logging_is_idempotent(env):
    store = AppFilesImpl()
    store.configure_logging("INFO")
    store.configure_logging("INFO")
    handlers = [h for h in logging.getLogger("deblur").handlers if getattr(h, "_deblur_app_handler", False)]
    assert len(handlers) == 1


def test_preferences_round_trip(env):
    store = AppFilesImpl()
    p = Preferences(default_params=GainParams(overall_amount=0.6, face_amount=0.8),
                    overlay_colour="#00FF00", overlay_opacity=0.5, show_inset=False)
    store.save_preferences(p)
    assert store.load_preferences() == p
