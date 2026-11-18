import pytest


@pytest.fixture(autouse=True)
def _isolated_app_env(tmp_path, monkeypatch):
    """Rule 8: never touch real frame folders or %LOCALAPPDATA%\\DeBlur."""
    monkeypatch.setenv("DEBLUR_FRAME_ROOT", str(tmp_path / "frames"))
    monkeypatch.setenv("DEBLUR_APP_DIR", str(tmp_path / "app"))
