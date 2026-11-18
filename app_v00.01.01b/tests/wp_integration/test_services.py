from pathlib import Path

import numpy as np
import pytest

from app.contracts import conventions
from app.contracts.appfiles import CacheEntry
from app.contracts.errors import FrameCorruptError
from app.contracts.datatypes import FrameArrays
from app.contracts.frames import FrameProbe, FrameStatus
from app.contracts.params import GainParams
from app.version import APP_TITLE
from app.wp_integration.services import IntegratedFrameStore, IntegratedGainLibrary, build_services, runtime_config
from app.wp_integration import main as app_main


class FakeStore:
    def __init__(self, status=FrameStatus.COMPLETE, corrupt=False):
        self.status = status
        self.corrupt = corrupt
        self.frame_dir = None

    def begin_processing(self, raw_path):
        self.frame_dir = str(Path(raw_path).with_name(Path(raw_path).stem + "_deblur"))
        return self.frame_dir

    def frame_dir_for(self, raw_path):
        return str(Path(raw_path).with_name(Path(raw_path).stem + "_deblur"))

    def probe(self, raw_path):
        self.frame_dir = self.frame_dir_for(raw_path)
        return FrameProbe(self.status, raw_path, self.frame_dir)

    def load_mask(self, frame_dir):
        if self.corrupt:
            raise FrameCorruptError("invalid mask values", frame_dir, "corrupt_mask")
        return np.zeros((2, 2), np.float32)

    def commit_processing(self, frame_dir):
        return FrameProbe(FrameStatus.COMPLETE, "raw.rw2", frame_dir)

    cleared = False

    def model_output_bytes(self, frame_dir):
        return 0 if self.cleared else 123

    def clear_model_outputs(self, frame_dir):
        self.cleared = True
        return 123


class FakeAppFiles:
    def __init__(self):
        self._entries = []

    def upsert(self, entry):
        self._entries = [e for e in self._entries if e.raw_path.lower() != entry.raw_path.lower()]
        self._entries.append(entry)

    def entries(self):
        return list(self._entries)


def test_runtime_config_uses_current_interpreter_and_main_root(tmp_path):
    config = runtime_config(str(tmp_path))
    assert config.python_models == config.python_decode
    assert config.repo_root == str(tmp_path.resolve())


def test_module_launcher_builds_services_and_runs_window(monkeypatch):
    seen = {}

    class FakeApplication:
        def __init__(self, argv):
            seen["argv"] = argv

        def setApplicationDisplayName(self, name):
            seen["display_name"] = name

        def exec(self):
            return 7

    class FakeWindow:
        def __init__(self, services):
            seen["services"] = services

        def show(self):
            seen["shown"] = True

    monkeypatch.setattr(app_main, "QApplication", FakeApplication)
    monkeypatch.setattr(app_main, "DeBlurWindow", FakeWindow)
    monkeypatch.setattr(app_main, "build_services", lambda: "real-services")
    assert app_main.main(["deblur"]) == 7
    assert seen == {"argv": ["deblur"], "display_name": APP_TITLE, "services": "real-services", "shown": True}


def test_build_services_constructs_real_implementations(tmp_path):
    services = build_services(repo_root=str(tmp_path), app_dir=str(tmp_path / "appdata"))
    assert services.gain._gain.__class__.__name__ == "CoreGainLibrary"
    assert services.region.__class__.__name__ == "Renderer"
    assert services.mask.__class__.__name__ == "NumpyMaskEngine"
    assert services.worker.config.repo_root == str(tmp_path.resolve())
    assert services.deps is not None and services.raw is services.exporter.inspector
    assert services.appfiles.app_dir() == str((tmp_path / "appdata").resolve())


def test_ui_frame_gain_call_adapts_to_core_gain_contract():
    class Core:
        def __init__(self):
            self.calls = []

        def blend(self, mlwnet, misc, mask):
            self.calls.append(("blend", mlwnet, misc, mask))
            return "blended"

        def gain_map(self, *args):
            self.calls.append(("gain_map",) + args)
            return "gain"

    core = Core()
    gain = IntegratedGainLibrary(core)
    frame = FrameArrays("view", "mlwnet", "misc", "keep", None, {})
    assert gain.gain_map(frame, "mask", GainParams()) == "gain"
    assert core.calls[0] == ("blend", "mlwnet", "misc", "mask")
    assert core.calls[1] == ("gain_map", "view", "blended", "keep", "mask", GainParams())


@pytest.mark.parametrize("status", [FrameStatus.COMPLETE, FrameStatus.CACHE_CLEARED])
def test_probe_routes_value_corrupt_mask_to_reopen_recovery(status):
    store = IntegratedFrameStore(FakeStore(status, corrupt=True), FakeAppFiles())
    probe = store.probe("/data/frame.rw2")
    assert probe.status is FrameStatus.CORRUPT_MASK
    assert "invalid mask values" in probe.details[0]


def test_commit_processing_registers_outputs_after_commit():
    raw_path = r"C:\source\frame.rw2"
    appfiles = FakeAppFiles()
    store = IntegratedFrameStore(FakeStore(), appfiles)
    frame_dir = store.begin_processing(raw_path)
    probe = store.commit_processing(frame_dir)
    assert probe.status is FrameStatus.COMPLETE
    assert len(appfiles._entries) == 1
    entry = appfiles._entries[0]
    assert isinstance(entry, CacheEntry)
    assert entry.raw_path == str(Path(raw_path).resolve())
    assert entry.frame_dir == str(Path(frame_dir).resolve())
    assert entry.model_output_bytes == 123
    assert entry.processed_utc.endswith("Z")


def test_clear_model_outputs_updates_registry_bytes():
    appfiles = FakeAppFiles()
    entries = []
    for stem in ("frame_a", "frame_b"):
        raw_path = rf"C:\source\{stem}.rw2"
        frame_dir = str(Path(raw_path).with_name(stem + "_deblur"))
        entries.append(CacheEntry(raw_path, frame_dir, "2026-01-01T00:00:00Z", 123))
        appfiles.upsert(entries[-1])
    store = IntegratedFrameStore(FakeStore(), appfiles)
    freed = sum(store.clear_model_outputs(entry.frame_dir) for entry in entries)
    assert freed == sum(entry.model_output_bytes for entry in entries) == 246
    assert [entry.model_output_bytes for entry in appfiles.entries()] == [0, 0]
