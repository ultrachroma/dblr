"""Proves that tests import THIS copy (app_v00.01.01b), never the v1 package `<repo>\\app`."""
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parents[1]


def test_app_package_is_this_copy():
    mod_file = pathlib.Path(sys.modules["app"].__file__).resolve()
    assert mod_file.parent == HERE
    assert mod_file.parent.name == "app_v00.01.01b"


def test_version_constant_is_new_version():
    from app.version import APP_VERSION
    assert APP_VERSION == "00.01.01b"
