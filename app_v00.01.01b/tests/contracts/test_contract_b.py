"""V0101B-W25 contract extension B: types, schemas, protocol conformance, v1 shapes unchanged, DNG name rule."""
import dataclasses
import json

import numpy as np
import pytest

from app.contracts import conventions
from app.contracts.appfiles import AppExtFiles, AppFiles, Preferences
from app.contracts.datatypes import FaceInfo, FrameArrays
from app.contracts.export import Exporter
from app.contracts.params import (DEFAULT_GAIN_PARAMS, EXT_SLIDER_RANGES, V1_EXT_PARAMS, ExtParams, FaceDetectParams,
                                  GainParams)
from app.contracts.worker import FaceJobWorker, JobKind, ModelWorker
from app.wp_appfiles.store import AppFilesImpl, SchemaError, validate_against
from app.wp_export.export import ExporterImpl

V1_GAIN_FIELDS = ("overall_amount", "face_amount", "detail_sigma_px", "gain_cap", "highlight_fade_start",
                  "highlight_fade_end", "shadow_fade_start", "shadow_fade_end")


def test_gainparams_and_preferences_shape_unchanged(tmp_path):
    assert tuple(f.name for f in dataclasses.fields(GainParams)) == V1_GAIN_FIELDS
    assert tuple(f.name for f in dataclasses.fields(Preferences)) == (
        "default_params", "navigator_size_px", "overlay_colour", "overlay_opacity", "overlay_visible", "show_navigator",
        "show_inset", "show_full", "link_pan_zoom")
    files = AppFilesImpl(app_dir=str(tmp_path))
    files.save_preferences(Preferences())
    files.save_ext_preferences(ExtParams(bokeh_protect=0.9))
    prefs = json.loads((tmp_path / "preferences.json").read_text(encoding="utf-8"))
    validate_against("preferences.schema.json", prefs)  # v1 schema (additionalProperties false) still accepts it
    assert "bokeh_protect" not in json.dumps(prefs)
    assert files.load_preferences() == Preferences()


def test_defaults_and_ranges():
    e = ExtParams()
    assert (e.bokeh_protect, e.show_bokeh, e.face_detect) == (0.75, False, FaceDetectParams(0.30, 0.10, 8))
    assert V1_EXT_PARAMS.bokeh_protect == 0.0
    assert EXT_SLIDER_RANGES["bokeh_protect"][:2] == (0.0, 1.0) and EXT_SLIDER_RANGES["max_faces"][:2] == (1, 8)
    assert conventions.FRAME_SCHEMA_VERSION == 1 and conventions.MAX_FACES_CAP == 8


def test_frame_arrays_v1_construction_and_bokeh_default():
    a = np.zeros((2, 2), np.float16)
    fa = FrameArrays(view=a, mlwnet=a, misc=a, keep=a, auto_mask=None, decode_info={})
    assert fa.bokeh is None
    assert dataclasses.fields(FrameArrays)[-1].name == "bokeh"  # trailing, optional


def test_face_info_fields():
    f = FaceInfo(0, (0, 0, 1, 1), 0.5, 1.0, True, "auto", (0, 0, 2, 2))
    assert f.parsed is True and dataclasses.is_dataclass(f)
    with pytest.raises(dataclasses.FrozenInstanceError):
        f.enabled = False


def test_protocol_conformance(tmp_path):
    assert isinstance(AppFilesImpl(app_dir=str(tmp_path)), AppExtFiles)
    assert isinstance(AppFilesImpl(app_dir=str(tmp_path)), AppFiles)
    assert isinstance(ExporterImpl(), Exporter)
    assert [k.value for k in JobKind] == ["prep", "faces", "add_face"]
    assert FaceJobWorker and ModelWorker


def test_schemas_validate_samples_and_reject_unknown():
    fd = {"min_score": 0.3, "min_rel_size": 0.1, "max_faces": 8}
    validate_against("settings_ext.schema.json", {"schema": "deblur.settings_ext", "schema_version": 1, "app_version": "x",
                     "contract_version": "1", "updated_utc": "2026-11-15T10:00:00Z", "bokeh_protect": 0.75, "show_bokeh": False,
                     "face_detect": fd})
    validate_against("preferences_ext.schema.json", {"schema": "deblur.preferences_ext", "schema_version": 1, "app_version": "x",
                     "bokeh_protect": 0, "show_bokeh": True, "face_detect": fd})
    validate_against("faces.schema.json", {"schema": "deblur.faces", "schema_version": 1, "updated_utc": "2026-11-15T10:00:00Z",
                     "faces": [{"index": 0, "box": [0, 0, 1, 1], "score": 0.5, "rel_size": 1, "enabled": True, "source": "click",
                                "window": [0, 0, 2, 2], "parsed": True}]})
    validate_against("param_history.schema.json", {"schema": "deblur.param_history", "schema_version": 1,
                     "updated_utc": "2026-11-15T10:00:00Z", "entries": [{"a": 1}]})
    validate_against("preferences_ext.schema.json", {"schema": "deblur.preferences_ext", "schema_version": 1,
                     "app_version": "x", "bokeh_protect": 1, "show_bokeh": False, "face_detect": fd})
    with pytest.raises(SchemaError):
        validate_against("preferences_ext.schema.json", {"schema": "deblur.preferences_ext", "schema_version": 1, "app_version": "x",
                         "bokeh_protect": 1.2, "show_bokeh": False, "face_detect": fd})
    with pytest.raises(SchemaError):
        validate_against("faces.schema.json", {"schema": "deblur.faces", "schema_version": 1, "updated_utc": "2026-11-15T10:00:00Z",
                         "faces": [{"index": 0, "box": [0, 0, 1, 1], "score": 0.5, "rel_size": 1, "enabled": True, "source": "bogus",
                                    "window": [0, 0, 2, 2], "parsed": True}]})
    with pytest.raises(SchemaError):
        validate_against("settings_ext.schema.json", {"schema": "deblur.settings_ext"})


@pytest.mark.parametrize("overall,face", [(1.0, 1.0), (0.6, 0.8), (0.0, 0.0), (2.0, 0.25), (0.333, 1.5)])
def test_dng_name_v1_when_bokeh_zero_and_suffix_when_on(overall, face):
    ex = ExporterImpl()
    p = GainParams(overall_amount=overall, face_amount=face)
    v1 = conventions.DNG_NAME_TEMPLATE.format(stem="_S5_1", overall=overall, face=face)
    assert ex.default_filename("_S5_1", p) == v1
    assert ex.default_filename("_S5_1", p, bokeh_protect=0.0) == v1
    assert ex.default_filename("_S5_1", p, 0.75) == v1[:-4] + "_b0.75.dng"
    assert ex.default_filename("_S5_1", p, bokeh_protect=1.0).endswith("_b1.dng")


def test_dng_name_example():
    assert ExporterImpl().default_filename("_S5_8882", GainParams(0.6, 0.8), 0.75) == "_S5_8882_hybrid_v4_a0.6_f0.8_b0.75.dng"
    assert DEFAULT_GAIN_PARAMS == GainParams()
