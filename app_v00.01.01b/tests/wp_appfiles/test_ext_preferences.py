"""V0101B-W25: preferences_ext.json (app-level ExtParams defaults); preferences.json untouched."""
import json

from app.contracts.params import ExtParams, FaceDetectParams
from app.wp_appfiles.store import AppFilesImpl


def test_default_roundtrip_reset_and_isolation(tmp_path):
    f = AppFilesImpl(app_dir=str(tmp_path))
    assert f.load_ext_preferences() == ExtParams() and f.load_ext_preferences().bokeh_protect == 0.75
    f.save_preferences(f.load_preferences())
    before = (tmp_path / "preferences.json").read_bytes()
    ext = ExtParams(0.25, True, FaceDetectParams(0.4, 0.15, 3))
    f.save_ext_preferences(ext)
    assert f.load_ext_preferences() == ext
    assert (tmp_path / "preferences.json").read_bytes() == before
    assert f.reset_ext_preferences() == ExtParams() and f.load_ext_preferences() == ExtParams()
    assert (tmp_path / "preferences.json").read_bytes() == before
    assert not list(tmp_path.glob("*.part"))


def test_corrupt_file_is_quarantined_and_defaults_used(tmp_path):
    f = AppFilesImpl(app_dir=str(tmp_path))
    (tmp_path / "preferences_ext.json").write_text("{broken", encoding="utf-8")
    assert f.load_ext_preferences() == ExtParams()
    assert not (tmp_path / "preferences_ext.json").exists() and list(tmp_path.glob("preferences_ext.json.corrupt-*"))
    (tmp_path / "preferences_ext.json").write_text(json.dumps({"schema": "deblur.preferences_ext", "schema_version": 1,
        "app_version": "x", "bokeh_protect": 5, "show_bokeh": False,
        "face_detect": {"min_score": 0.3, "min_rel_size": 0.1, "max_faces": 8}}), encoding="utf-8")
    assert f.load_ext_preferences() == ExtParams()


def test_save_rejects_invalid(tmp_path):
    import pytest
    from app.contracts.errors import AppFilesError
    f = AppFilesImpl(app_dir=str(tmp_path))
    with pytest.raises(AppFilesError):
        f.save_ext_preferences(ExtParams(bokeh_protect=2.0))
    assert not (tmp_path / "preferences_ext.json").exists()
