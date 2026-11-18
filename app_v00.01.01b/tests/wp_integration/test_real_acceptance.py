import hashlib
import json
import os
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import rawpy
import tifffile
from PIL import Image

from app.contracts import conventions
from app.contracts.datatypes import FrameArrays
from app.contracts.frames import FrameStatus
from app.contracts.params import GainParams, Rect
from app.fixtures import oracle_v04_gain as v04_oracle
from app.fixtures import synthetic as S
from app.wp_core import CoreGainLibrary
from app.wp_integration.services import IntegratedGainLibrary, build_services


ROOT = Path(os.environ.get(conventions.REPO_ROOT_ENV, conventions.REPO_ROOT_DEFAULT))
MANIFEST = ROOT / "app" / "fixtures" / "real_fixtures_manifest.json"


def _fixture(frame_id):
    if not MANIFEST.is_file():
        pytest.skip(f"real fixture manifest missing: {MANIFEST}")
    data = json.loads(MANIFEST.read_text(encoding="utf-8"))
    frame = data["frames"][frame_id]
    paths = {}
    for item in frame["files"]:
        path = Path(item["path"])
        if not path.is_file():
            pytest.skip(f"fixture missing: {path}")
        if path.stat().st_size != item["bytes"]:
            pytest.skip(f"fixture size differs from manifest: {path}")
        paths[item["role"]] = path
    raw = next(p for role, p in paths.items() if role == "raw_source_READ_ONLY")
    view = next(p for role, p in paths.items() if role == "view.npy equivalent")
    v04_dng = next(p for role, p in paths.items() if "v04 DNG at defaults" in role)
    v04_mask = next(p for role, p in paths.items() if "v04 auto face mask" in role)
    a06_dng = next((p for role, p in paths.items() if "v04 DNG overall 0.6" in role), None)
    return raw, view, v04_dng, v04_mask, a06_dng


def _array_fixture(frame_id, role):
    if not MANIFEST.is_file():
        pytest.skip(f"real fixture manifest missing: {MANIFEST}")
    data = json.loads(MANIFEST.read_text(encoding="utf-8"))
    item = next((entry for entry in data["frames"][frame_id]["files"] if entry["role"] == role), None)
    if item is None:
        pytest.skip(f"fixture role missing for {frame_id}: {role}")
    path = Path(item["path"])
    if not path.is_file():
        pytest.skip(f"fixture missing: {path}")
    if path.stat().st_size != item["bytes"]:
        pytest.skip(f"fixture size differs from manifest: {path}")
    return path


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _dng_diff(actual_path, expected_path):
    a = tifffile.imread(actual_path)
    b = tifffile.imread(expected_path)
    assert a.shape == b.shape
    delta = np.abs(a.astype(np.int32) - b.astype(np.int32))
    return float(np.mean(delta == 0)), int(delta.max())


def _run_acceptance_row(failures, name, check):
    """Run one independent acceptance row and retain its diagnostic for the final summary."""
    try:
        return check()
    except Exception as exc:
        failures.append(f"{name}: {type(exc).__name__}: {exc}")
        return None


def _gain_oracle_error(view, blended, keep, mask, params, gain):
    """Compare G to v04 using the exact blended intermediate supplied to the gain path."""
    at_default = params.overall_amount == 1.0 and params.face_amount == 1.0
    expected = v04_oracle.v04_gain(
        view, blended, keep=keep, strength=params.overall_amount,
        face_strength=None if at_default else params.face_amount,
        face_mask=None if at_default else mask,
        sigma=params.detail_sigma_px, cap=params.gain_cap,
        hl=(params.highlight_fade_start, params.highlight_fade_end),
        sh=(params.shadow_fade_start, params.shadow_fade_end),
        v04_skip_amount_at_one=at_default)
    if gain.shape != expected.shape:
        raise AssertionError(f"gain shape {gain.shape} != v04 oracle shape {expected.shape}")
    error = float(np.max(np.abs(gain - expected)))
    if not np.isfinite(error):
        raise AssertionError(f"gain-vs-oracle max absolute error is not finite: {error}")
    return error


# Empirical, USER-authorized loose guard for live CFA rows (CCR-4); not a parity claim.
LIVE_CFA_MIN_EQUAL = 0.995
LIVE_CFA_MAX_DN = 64


def _run_dng_cfa_row(failures, name, services, raw_path, gain, frame_dir,
                     filename, expected_path=None, source_identity=False):
    def export():
        assert gain is not None, f"{name} gain calculation unavailable"
        result = services.exporter.export_dng(str(raw_path), gain, str(Path(frame_dir) / filename))
        assert result is not None, f"exporter returned no {name} DNG result"
        return result

    result = _run_acceptance_row(failures, f"{name} DNG export", export)

    def compare():
        assert result is not None, f"{name} DNG export unavailable"
        if source_identity:
            with rawpy.imread(str(raw_path)) as source:
                expected = source.raw_image_visible.copy()
            actual = tifffile.imread(result.path)
            assert np.array_equal(expected, actual), "zero-amount CFA differs from source RAW"
            return True
        assert expected_path is not None, f"{name} expected DNG unavailable"
        equal, maximum = _dng_diff(result.path, expected_path)
        # CCR-4 (USER-authorized 2026-11-12): strict >=99.999% / 1 DN applies to fixed-input v04 replay only.
        # Live end-to-end CFA parity is reported as measured, with an empirical loose regression guard that
        # catches gross breakage (gain x1.001: 36%/16 DN; amount 0.95: 39%/239 DN; mask off: 95%/3759 DN).
        assert equal >= LIVE_CFA_MIN_EQUAL and maximum <= LIVE_CFA_MAX_DN, (
            f"live CFA equality {equal:.8%}, max {maximum} DN; regression guard >={LIVE_CFA_MIN_EQUAL:.1%}, "
            f"<={LIVE_CFA_MAX_DN} DN (KNOWN-LIMITATION vs strict 99.999%/1 DN, see CCR-4)")
        return equal, maximum

    cfa = _run_acceptance_row(failures, f"{name} CFA parity", compare)
    return result, cfa


def _run_live_gain_oracle(failures, name, services, frame, mask, params):
    def calculate():
        blended_values = []
        original_blend = services.gain._gain.blend

        def capture_blend(*args, **kwargs):
            blended = original_blend(*args, **kwargs)
            blended_values.append(blended)
            return blended

        with patch.object(services.gain._gain, "blend", side_effect=capture_blend) as blend_spy:
            gain = services.gain.gain_map(frame, mask, params)
            assert blend_spy.call_count == len(blended_values) == 1, "integration gain did not blend exactly once"
        return gain, blended_values[0]

    result = _run_acceptance_row(failures, f"{name} gain calculation", calculate)
    if result is None:
        return None, None
    gain, blended = result
    error = _run_acceptance_row(
        failures, f"{name} gain vs v04 oracle",
        lambda: _gain_oracle_error(frame.view, blended, frame.keep, mask, params, gain))
    if error is not None and not error <= 1e-4:
        failures.append(f"{name} gain oracle threshold: max abs vs v04 oracle {error:.6g} > 1e-4")
    return gain, error


def test_independent_acceptance_rows_continue_after_failures():
    failures, ran = [], []
    rows = ("default CFA", "nondefault CFA", "unity", "ISO", "RAW hash", "timings")
    def check(name):
        ran.append(name)
        if name in rows[:2]:
            raise AssertionError(f"{name} mismatch")
        return name

    result = [_run_acceptance_row(failures, name, lambda name=name: check(name)) for name in rows]
    assert ran == list(rows) and result == [None, None, *rows[2:]]
    assert failures == [f"{name}: AssertionError: {name} mismatch" for name in rows[:2]]


def test_live_gain_oracle_uses_production_wrapper_blend():
    arrays = S.frame_arrays(h=80, w=60, seed=61)
    frame = FrameArrays(**arrays)
    services = SimpleNamespace(gain=IntegratedGainLibrary(CoreGainLibrary()))
    for params in (GainParams(), GainParams(overall_amount=0.6, face_amount=0.8)):
        failures = []
        gain, error = _run_live_gain_oracle(failures, "synthetic", services, frame, frame.auto_mask, params)
        assert failures == [] and gain is not None and error is not None and error <= 1e-4


def test_gain_oracle_rejects_nonfinite_error_and_shape_mismatch():
    view = np.full((8, 9, 3), 0.4, dtype=np.float32)
    blended = np.full_like(view, 0.5)
    keep = np.ones((8, 9), dtype=np.float32)
    mask = np.zeros((8, 9), dtype=np.float32)
    params = GainParams(detail_sigma_px=0.0)
    with pytest.raises(AssertionError, match="not finite"):
        _gain_oracle_error(view, blended, keep, mask, params, np.full((8, 9), np.nan, dtype=np.float32))
    with pytest.raises(AssertionError, match="gain shape"):
        _gain_oracle_error(view, blended, keep, mask, params, np.ones((8, 8), dtype=np.float32))


@pytest.mark.realdata
@pytest.mark.parametrize("frame_id", ["_S5_8882", "_S5_8401"])
def test_cached_default_gain_matches_v04_oracle(frame_id):
    """Offline cached-array gain comparison; separate from the live worker/CFA check."""
    view = np.load(_array_fixture(frame_id, "view.npy equivalent"), mmap_mode="r")
    keep = np.load(_array_fixture(frame_id, "keep.npy equivalent"), mmap_mode="r")
    hybrid = np.load(_array_fixture(frame_id, "v04 blended output (float16, blended in float32 then rounded)"),
                     mmap_mode="r")
    mask_path = _array_fixture(frame_id, "v04 auto face mask, 8-bit PNG (w*255+0.5); /255 -> float mask")
    mask = np.asarray(Image.open(mask_path).convert("L"), dtype=np.float32) / 255.0
    core = CoreGainLibrary()
    cases = [("defaults", GainParams())]
    if frame_id == "_S5_8882":
        cases.append(("a0.6_f0.8", GainParams(overall_amount=0.6, face_amount=0.8)))
    for label, params in cases:
        gain = core.gain_map(view, hybrid, keep, mask, params)
        error = _gain_oracle_error(view, hybrid, keep, mask, params, gain)
        print(f"\nWP11_OFFLINE_GAIN {frame_id} {label} max_abs_vs_v04={error:.6g}")
        assert error <= 1e-4, f"{frame_id} {label} gain max abs vs v04 oracle {error:.6g} > 1e-4"


@pytest.mark.gpu
@pytest.mark.realdata
@pytest.mark.parametrize("frame_id", ["_S5_8882", "_S5_8401"])
def test_production_chain_reopen_preview_export(tmp_path, monkeypatch, frame_id):
    raw_path, v04_view_path, v04_dng, v04_mask_path, a06_dng = _fixture(frame_id)
    frame_root = tmp_path / "frames"
    app_dir = tmp_path / "appdata"
    frame_root.mkdir()
    monkeypatch.setenv(conventions.FRAME_ROOT_ENV, str(frame_root))
    monkeypatch.setenv(conventions.APP_DIR_ENV, str(app_dir))
    monkeypatch.setenv(conventions.REPO_ROOT_ENV, str(ROOT))
    services = build_services(repo_root=str(ROOT), app_dir=str(app_dir))
    raw_hash_before = _sha256(raw_path)
    events = []
    started = time.perf_counter()
    frame_dir = services.frames.begin_processing(str(raw_path))
    job = services.worker.start(str(raw_path), frame_dir, events.append)
    code = job.wait(timeout=conventions.MAX_SECONDS_PER_IMAGE)
    if code is None:
        job.cancel()
        job.wait(timeout=10)
        pytest.fail(f"worker exceeded {conventions.MAX_SECONDS_PER_IMAGE}s for {frame_id}")
    assert code == 0, next((e.message for e in events if e.kind == "error"), f"worker exit {code}")
    worker_seconds = time.perf_counter() - started
    done = next(e for e in reversed(events) if e.kind == "done")
    committed = services.frames.commit_processing(frame_dir)
    assert committed.status is FrameStatus.COMPLETE
    entries = services.appfiles.entries()
    assert len(entries) == 1 and entries[0].raw_path == str(raw_path)
    assert entries[0].model_output_bytes == services.frames.model_output_bytes(frame_dir)

    # Reopen takes the saved path and restores settings/mask without starting worker.
    reopened = services.frames.probe(str(raw_path))
    assert reopened.status is FrameStatus.COMPLETE
    frame = services.frames.load_arrays(frame_dir)
    mask = services.frames.load_mask(frame_dir)
    saved_settings = services.frames.load_settings(frame_dir)
    assert np.array_equal(mask, frame.auto_mask)
    assert saved_settings.params == GainParams()
    h, w = frame.view.shape[:2]
    assert (h > w) == (frame_id == "_S5_8882")
    assert np.array_equal(frame.view, np.load(v04_view_path, mmap_mode="r"))
    thumb = services.region.thumbnail(frame.view, 1024)
    assert (thumb.shape[0] > thumb.shape[1]) == (frame_id == "_S5_8882")
    services.mask.reset(frame.auto_mask, mask)

    inset_rect = Rect(max(0, w // 2 - 512), max(0, h // 2 - 512), min(1024, w), min(1024, h))
    inset_started = time.perf_counter()
    inset = services.region.render_region(frame, mask, GainParams(), inset_rect)
    inset_seconds = time.perf_counter() - inset_started
    full_started = time.perf_counter()
    full = services.region.render_full(frame, mask, GainParams())
    full_seconds = time.perf_counter() - full_started
    assert inset.before.shape[:2] == (inset_rect.h, inset_rect.w)
    assert full.after.shape == frame.view.shape

    failures = []
    default_gain, default_oracle_error = _run_live_gain_oracle(
        failures, "live default", services, frame, mask, GainParams())
    exported, default_cfa = _run_dng_cfa_row(
        failures, "default", services, raw_path, default_gain, frame_dir,
        f"{frame_id}_default.dng", expected_path=v04_dng)

    a06_gain = a06_export = a06_cfa = a06_oracle_error = None
    if frame_id == "_S5_8882":
        def load_v04_mask():
            return np.asarray(Image.open(v04_mask_path).convert("L"), dtype=np.float32) / 255.0

        v04_mask = _run_acceptance_row(failures, "0.6/0.8 v04 mask load", load_v04_mask)
        if v04_mask is not None:
            a06_gain, a06_oracle_error = _run_live_gain_oracle(
                failures, "live 0.6/0.8", services, frame, v04_mask,
                GainParams(overall_amount=0.6, face_amount=0.8))
        a06_export, a06_cfa = _run_dng_cfa_row(
            failures, "0.6/0.8", services, raw_path, a06_gain, frame_dir,
            "_S5_8882_a0.6_f0.8.dng", expected_path=a06_dng)

    unity_cfa = "not applicable"
    iso_result = "not applicable"
    if frame_id == "_S5_8882":
        unity_gain = _run_acceptance_row(
            failures, "unity gain calculation",
            lambda: services.gain.gain_map(frame, mask, replace(GainParams(), overall_amount=0.0, face_amount=0.0)))
        _, unity_cfa = _run_dng_cfa_row(
            failures, "unity", services, raw_path, unity_gain, frame_dir,
            "_S5_8882_zero.dng", source_identity=True)
    else:
        def check_iso_metadata():
            info = services.raw.white_level_info(str(raw_path))
            assert info.extended_iso
            assert abs(info.baseline_exposure - (-0.9557)) <= 1e-4
            assert exported is not None, "default DNG export unavailable for ISO metadata check"
            assert exported.white_level == 8447
            assert abs(exported.baseline_exposure - (-0.9557)) <= 1e-4
            return True

        iso_result = _run_acceptance_row(failures, "ISO 50 metadata", check_iso_metadata)

    def check_raw_hash():
        actual = _sha256(raw_path)
        assert actual == raw_hash_before, "RAW SHA-256 changed"
        return actual

    raw_hash_after = _run_acceptance_row(failures, "RAW hash unchanged", check_raw_hash)

    def collect_timings():
        return {
            "worker_s": worker_seconds,
            "stages": done.payload.get("stage_seconds"),
            "peak_vram_bytes": done.payload.get("peak_vram_bytes"),
            "folder_bytes": sum(p.stat().st_size for p in Path(frame_dir).iterdir() if p.is_file()),
            "inset_s": inset_seconds,
            "full_preview_s": full_seconds,
            "default_export_s": getattr(exported, "seconds", None),
            "a06_export_s": getattr(a06_export, "seconds", None),
        }

    timings = _run_acceptance_row(failures, "timing collection", collect_timings)
    print(f"WP11_REAL {frame_id} worker_s={worker_seconds:.3f} stages={done.payload.get('stage_seconds')} "
          f"timings={timings} live_default_gain_oracle_max_abs={default_oracle_error} "
          f"default_CFA={default_cfa} live_a06_gain_oracle_max_abs={a06_oracle_error} a06_CFA={a06_cfa} "
          f"unity_CFA={unity_cfa} ISO50={iso_result} raw_hash_unchanged={raw_hash_after is not None}")
    assert not failures, "WP-11 acceptance failures:\n - " + "\n - ".join(failures)
