"""WP-09 default tests: CPU-only, no real RAW. Fake rawpy object monkeypatched into the export module."""
import os
import types

import numpy as np
import pytest

from app.contracts import errors
from app.contracts.params import GainParams
from app.wp_export import export as ex
from app.wp_export import RawInspectorImpl, ExporterImpl, apply_gain_cfa


class _FakeRaw:
    def __init__(self, shape=(8, 12), white=1000, flip=0, values=None):
        h, w = shape
        self.sizes = types.SimpleNamespace(flip=flip, crop_left_margin=0, crop_top_margin=0,
                                           crop_width=w, crop_height=h)
        self.raw_image_visible = values if values is not None else np.full(shape, 100, np.uint16)
        self.raw_colors_visible = np.array([[0, 1] * (w // 2), [3, 2] * (w // 2)] * (h // 2), np.uint8)
        self.black_level_per_channel = [0, 0, 0, 0]
        self.white_level = white
        self.camera_whitebalance = [1.0, 1.0, 1.0, 1.0]
        # unflipped half-res decode used by the orientation self-check (asymmetric gradient, sensor orientation)
        yy, xx = np.mgrid[0:h // 2, 0:w // 2].astype(np.float32)
        self.ref_luma = 1.0 + xx / (w // 2) + 2.0 * (yy / (h // 2)) ** 2 + 0.3 * (xx * yy) / (h * w)

    def postprocess(self, **kw):
        assert kw.get("user_flip") == 0 and kw.get("half_size") is True
        return np.repeat(self.ref_luma[:, :, None], 3, axis=2).astype(np.uint16)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _fake_dcp_module():
    return types.SimpleNamespace(
        read_dcp=lambda p: {50708: (2, 1, "Panasonic DC-S5")},
        extratags=lambda dt, skip=(50708,): [],
    )


def _fake_exif_module(fail=False):
    def add_exif(path, fields):
        if fail:
            raise RuntimeError("simulated mid-write failure")
    return types.SimpleNamespace(read_rw2_exif=lambda p: {}, add_exif=add_exif)


@pytest.fixture
def fake_raw(monkeypatch, tmp_path):
    raw_path = tmp_path / "_S5_test.RW2"
    raw_path.write_bytes(b"not a real raw; validate_input is patched")
    state = {"raw": _FakeRaw()}
    monkeypatch.setattr(ex.rawpy, "imread", lambda p: state["raw"])
    monkeypatch.setattr(RawInspectorImpl, "validate_input", lambda self, p: None)
    monkeypatch.setattr(RawInspectorImpl, "camera_identity",
                        lambda self, p: ex.CameraIdentity("Panasonic", "DC-S5", True, ""))

    def fake_load(path, name):
        return _fake_dcp_module() if name == "wp09_dcp" else _fake_exif_module()
    monkeypatch.setattr(ex, "_load_module", fake_load)
    dcp = tmp_path / "fake.dcp"
    dcp.write_bytes(b"x")
    return {"raw_path": str(raw_path), "state": state, "dcp": str(dcp), "dir": tmp_path}


# --- input validation -------------------------------------------------------------------------
@pytest.mark.parametrize("ext", [".dng", ".jpg", ".jpeg", ".tif", ".tiff", ".png", ".DNG"])
def test_validate_input_rejects_non_raw_extensions(tmp_path, ext):
    p = tmp_path / f"frame{ext}"
    p.write_bytes(b"x")
    with pytest.raises(errors.UnsupportedInputError):
        RawInspectorImpl().validate_input(str(p))


def test_validate_input_rejects_unreadable_file(tmp_path):
    p = tmp_path / "broken.RW2"
    p.write_bytes(b"garbage")
    with pytest.raises(errors.UnsupportedInputError):
        RawInspectorImpl().validate_input(str(p))


def test_validate_input_rejects_missing_file(tmp_path):
    with pytest.raises(errors.UnsupportedInputError):
        RawInspectorImpl().validate_input(str(tmp_path / "missing.RW2"))


# --- file name ------------------------------------------------------------------------------
def test_default_filename_matches_template():
    name = ExporterImpl().default_filename("_S5_8882", GainParams(overall_amount=0.6, face_amount=0.8))
    assert name == "_S5_8882_hybrid_v4_a0.6_f0.8.dng"


def test_default_filename_defaults():
    assert ExporterImpl().default_filename("_S5_8401", GainParams()) == "_S5_8401_hybrid_v4_a1_f1.dng"


# --- gain math (pure) -------------------------------------------------------------------------
def test_gain_one_is_identity_on_mosaic():
    rng = np.random.default_rng(0)
    raw = rng.integers(0, 16000, size=(16, 24)).astype(np.float32)
    bl = np.full(raw.shape, 510, np.float32)
    out = apply_gain_cfa(raw, np.ones(raw.shape, np.float32), bl, 16319.0)
    assert np.array_equal(out, raw.astype(np.uint16))


def test_saturated_pixels_keep_value_and_nothing_exceeds_white():
    raw = np.array([[100, 16318, 16319, 16400]], np.float32)
    gain = np.full(raw.shape, 3.0, np.float32)
    bl = np.zeros(raw.shape, np.float32)
    out = apply_gain_cfa(raw, gain, bl, 16319.0)
    assert out[0, 1] == 16318 and out[0, 2] == 16319 and out[0, 3] == 16400
    assert out[0, 0] == 300
    assert out[0, 1:3].max() <= 16319


# --- exporter behaviour -------------------------------------------------------------------------
def test_existing_target_without_overwrite_is_refused(fake_raw):
    target = fake_raw["dir"] / "out.dng"
    target.write_bytes(b"original")
    gain = np.ones((8, 12), np.float32)
    with pytest.raises(errors.OverwriteRefused):
        ExporterImpl(dcp_path=fake_raw["dcp"]).export_dng(fake_raw["raw_path"], gain, str(target))
    assert target.read_bytes() == b"original"


def test_exception_mid_write_leaves_no_part_and_no_target(fake_raw, monkeypatch):
    target = fake_raw["dir"] / "out.dng"
    monkeypatch.setattr(ex, "_load_module",
                        lambda path, name: _fake_dcp_module() if name == "wp09_dcp" else _fake_exif_module(fail=True))
    gain = np.ones((8, 12), np.float32)
    with pytest.raises(RuntimeError):
        ExporterImpl(dcp_path=fake_raw["dcp"]).export_dng(fake_raw["raw_path"], gain, str(target))
    assert not target.exists()
    assert not (fake_raw["dir"] / "out.dng.part").exists()


def test_happy_path_writes_target_and_no_part(fake_raw):
    target = fake_raw["dir"] / "out.dng"
    gain = np.ones((8, 12), np.float32)
    res = ExporterImpl(dcp_path=fake_raw["dcp"]).export_dng(fake_raw["raw_path"], gain, str(target))
    assert target.exists() and res.bytes == os.path.getsize(target)
    assert not (fake_raw["dir"] / "out.dng.part").exists()
    assert res.rot90_k == 0 and res.extended_iso is False and res.baseline_exposure is None


def test_gain_shape_mismatch_is_contract_violation(fake_raw):
    gain = np.ones((12, 8), np.float32)
    with pytest.raises(errors.ContractViolation):
        ExporterImpl(dcp_path=fake_raw["dcp"]).export_dng(fake_raw["raw_path"], gain,
                                                          str(fake_raw["dir"] / "x.dng"))


def test_non_dc_s5_export_refused(fake_raw, monkeypatch):
    monkeypatch.setattr(RawInspectorImpl, "camera_identity",
                        lambda self, p: ex.CameraIdentity("Canon", "EOS R5", False, "not tested"))
    with pytest.raises(errors.ExportError):
        ExporterImpl(dcp_path=fake_raw["dcp"]).export_dng(fake_raw["raw_path"], np.ones((8, 12), np.float32),
                                                          str(fake_raw["dir"] / "x.dng"))


def test_cancel_removes_part(fake_raw):
    class Cancelled:
        def is_cancelled(self):
            return True
    target = fake_raw["dir"] / "out.dng"
    with pytest.raises(errors.OperationCancelled):
        ExporterImpl(dcp_path=fake_raw["dcp"]).export_dng(fake_raw["raw_path"], np.ones((8, 12), np.float32),
                                                          str(target), cancel=Cancelled())
    assert not target.exists() and not (fake_raw["dir"] / "out.dng.part").exists()


# --- orientation (I3, USER-authorized 2026-11-12): flip 6 and correlation-chosen k ---------------------------

def _sensor_ref(shape=(8, 12)):
    h, w = shape
    return _FakeRaw(shape).ref_luma.repeat(2, axis=0).repeat(2, axis=1)  # (8, 12) smooth sensor-orientation map


def _export_with_flip(fake_raw, flip, gain, shape=(8, 12)):
    fake_raw["state"]["raw"] = _FakeRaw(shape, flip=flip)
    target = fake_raw["dir"] / f"flip{flip}.dng"
    res = ExporterImpl(dcp_path=fake_raw["dcp"]).export_dng(fake_raw["raw_path"], gain, str(target))
    import tifffile
    with tifffile.TiffFile(str(target)) as t:
        orient = t.pages[0].tags[274].value
        cfa = t.pages[0].asarray()
    return res, orient, cfa


def test_flip6_flat_gain_uses_k1_orientation6_and_identity_cfa(fake_raw):
    res, orient, cfa = _export_with_flip(fake_raw, 6, np.ones((12, 8), np.float32))
    assert res.rot90_k == 1 and orient == 6 and res.changed_fraction == 0.0
    assert np.array_equal(cfa, np.full((8, 12), 100, np.uint16))


@pytest.mark.parametrize("flip,k,orient", [(0, 0, 1), (3, 2, 3), (5, 3, 8), (6, 1, 6)])
def test_tabulated_flips_with_structured_gain_pass_selfcheck(fake_raw, flip, k, orient):
    ref = _sensor_ref()
    up = np.rot90(ref, -k).copy()  # upright gain whose rot90(k) is the sensor-orientation map
    res, o, _ = _export_with_flip(fake_raw, flip, up.astype(np.float32))
    assert res.rot90_k == k and o == orient


def test_tabulated_flip_is_trusted_even_if_luma_correlation_disagrees(fake_raw):
    # I5 (V-WORKABLE-11R2): gain varies independently of source brightness, so a gain that correlates with the
    # k=3 luma map is still a VALID flip-6 gain. The table (k=1) wins; no correlation refusal for tabulated flips.
    up = np.rot90(_sensor_ref(), -3).copy()
    res, o, _ = _export_with_flip(fake_raw, 6, up.astype(np.float32))
    assert res.rot90_k == 1 and o == 6


def test_flip6_localized_gain_exports_k1_and_changes_cfa_only_where_gain_not_one(fake_raw):
    # I5: validator probe shape - localized (non-flat) valid upright gain on a portrait (flip 6) frame
    up = np.ones((12, 8), np.float32)
    up[2:6, 1:4] = 1.5
    res, orient, cfa = _export_with_flip(fake_raw, 6, up)
    assert res.rot90_k == 1 and orient == 6
    expected_changed = np.rot90(up, 1) != 1.0
    assert expected_changed.any()
    assert np.array_equal(cfa != 100, expected_changed)


@pytest.mark.parametrize("k,orient", [(0, 1), (1, 6), (2, 3), (3, 8)])
def test_untabulated_flip_chooses_k_by_correlation(fake_raw, k, orient):
    up = np.rot90(_sensor_ref(), -k).copy()
    res, o, _ = _export_with_flip(fake_raw, 99, up.astype(np.float32))
    assert res.rot90_k == k and o == orient


def test_untabulated_flip_flat_gain_is_refused(fake_raw):
    with pytest.raises(errors.ExportError, match="flat"):
        _export_with_flip(fake_raw, 99, np.ones((8, 12), np.float32))


def test_untabulated_flip_uncorrelated_gain_is_refused(fake_raw):
    rng = np.random.default_rng(1)
    with pytest.raises(errors.ExportError, match="ambiguous"):
        _export_with_flip(fake_raw, 99, (1 + rng.random((8, 12))).astype(np.float32))
