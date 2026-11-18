"""V0101B-W34 window wiring: Faces panel in the Mask section, add-face click, Detect faces Keep/Replace/Cancel,
toggle through undo. Fake frame store and fake worker; face jobs run synchronously via the fake's on_event."""
import numpy as np
import pytest
from PySide6.QtWidgets import QApplication, QMessageBox

from app.contracts.datatypes import FaceInfo
from app.contracts.worker import WorkerEvent
from app.tests.wp_ui.fakes import FakeArrays, services
from app.wp_ui import window as W
from app.wp_ui.window import MainWindow
from app.wp_worker import facejobs


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


class FaceStore:
    """Face API of the frame store (load_faces/save_faces/load_face_crop), dict-backed."""
    def __init__(self):
        self.infos = []
        self.crops = {}

    def load_faces(self, frame_dir):
        return list(self.infos)

    def save_faces(self, frame_dir, infos):
        self.infos = list(infos)

    def load_face_crop(self, frame_dir, index):
        return self.crops.get(index)


def _done():
    return WorkerEvent("done", None, None, 0.0, payload={"faces": 0})


def _setup(app, tmp_path, monkeypatch, ask=None):
    (tmp_path / "misc.npy").write_bytes(b"x")
    svc = services()
    store = FaceStore()
    svc.frames.load_faces = store.load_faces
    svc.frames.save_faces = store.save_faces
    svc.frames.load_face_crop = store.load_face_crop
    jobs = []

    def add_face(frame_dir, x, y, on_event):
        idx = max([f.index for f in store.infos], default=-1) + 1
        store.infos.append(FaceInfo(index=idx, box=(x - 5, y - 5, x + 5, y + 5), score=1.0, rel_size=1.0,
                                    enabled=True, source="click", window=(0, 0, 40, 40), parsed=True))
        store.crops[idx] = np.full((40, 40), 0.9, np.float16)
        jobs.append(("add", x, y))
        on_event(_done())
        return object()

    def detect_faces(frame_dir, params, replace, on_event):
        if replace:
            store.infos = []
        idx = max([f.index for f in store.infos], default=-1) + 1
        store.infos.append(FaceInfo(index=idx, box=(20, 20, 30, 30), score=0.8, rel_size=1.0, enabled=True,
                                    source="auto", window=(15, 15, 35, 35), parsed=True))
        store.crops[idx] = np.full((20, 20), 0.7, np.float16)
        jobs.append(("detect", replace))
        on_event(_done())
        return object()

    svc.worker.add_face = add_face
    svc.worker.detect_faces = detect_faces
    monkeypatch.setattr(facejobs, "save_auto_mask", lambda frame_dir, m: None)
    monkeypatch.setattr(facejobs, "union_enabled", lambda frame_dir, shape, infos: np.zeros(shape, np.float32))
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a, **k: None))
    monkeypatch.setattr(QMessageBox, "information", staticmethod(lambda *a, **k: None))
    w = MainWindow(svc)
    w.resize(1100, 760); w.show(); app.processEvents()
    w.set_frame(FakeArrays(), str(tmp_path / "raw.rw2"), str(tmp_path))
    if ask is not None:
        w._ask_detect = ask
    return w, svc, store, jobs


def test_panel_lists_faces_and_readout(app, tmp_path, monkeypatch):
    w, svc, store, _ = _setup(app, tmp_path, monkeypatch)
    store.infos = [FaceInfo(index=0, box=(1, 1, 9, 9), score=0.9, rel_size=1.0, enabled=True, source="auto",
                            window=(0, 0, 20, 20), parsed=True)]
    w._sync_faces()
    assert w.faces_panel.readout.text() == "Faces found: 1 (1 masked)"
    assert list(w.faces_panel.rows) == [0]
    assert w.inset_view.face_boxes and w.inset_view.face_boxes[0][4] is True


def test_detect_keep_adds_face_and_is_undoable(app, tmp_path, monkeypatch):
    w, svc, store, jobs = _setup(app, tmp_path, monkeypatch, ask=lambda parent: "keep")
    w._faces_detect()
    assert jobs == [("detect", False)]
    assert [f.index for f in store.infos] == [0]
    assert w.faces_panel.readout.text() == "Faces found: 1 (1 masked)"


def test_detect_cancel_changes_nothing(app, tmp_path, monkeypatch):
    w, svc, store, jobs = _setup(app, tmp_path, monkeypatch, ask=lambda parent: None)
    w._faces_detect()
    assert jobs == []
    assert store.infos == []


def test_detect_replace_passes_replace_flag(app, tmp_path, monkeypatch):
    w, svc, store, jobs = _setup(app, tmp_path, monkeypatch, ask=lambda parent: "replace")
    w._faces_detect()
    assert jobs == [("detect", True)]


def test_detect_without_misc_is_refused(app, tmp_path, monkeypatch):
    w, svc, store, jobs = _setup(app, tmp_path, monkeypatch, ask=lambda parent: "keep")
    (tmp_path / "misc.npy").unlink()
    w._sync_faces()
    assert not w.faces_panel.detect_btn.isEnabled()
    w._faces_detect()
    assert jobs == []


def test_add_face_click_flow(app, tmp_path, monkeypatch):
    w, svc, store, jobs = _setup(app, tmp_path, monkeypatch)
    w._faces_set_add_mode(True)
    assert w.inset_view.add_mode is True
    w._faces_clicked(12.0, 14.0)
    assert jobs == [("add", 12.0, 14.0)]
    assert w.inset_view.add_mode is False
    assert [f.index for f in store.infos] == [0]


def test_add_face_cancel_with_escape(app, tmp_path, monkeypatch):
    w, svc, store, jobs = _setup(app, tmp_path, monkeypatch)
    w._faces_set_add_mode(True)
    w._faces_cancel_add()
    assert w.inset_view.add_mode is False
    w._faces_clicked(1.0, 1.0)
    assert jobs == []


def test_toggle_from_panel_updates_store(app, tmp_path, monkeypatch):
    w, svc, store, jobs = _setup(app, tmp_path, monkeypatch)
    store.infos = [FaceInfo(index=0, box=(1, 1, 9, 9), score=0.9, rel_size=1.0, enabled=True, source="auto",
                            window=(0, 0, 20, 20), parsed=False)]
    w._sync_faces()
    w.faces_panel.rows[0].setChecked(False)
    assert store.infos[0].enabled is False


def test_toggle_then_window_undo_restores_flag_and_checkbox(app, tmp_path, monkeypatch):
    w, svc, store, jobs = _setup(app, tmp_path, monkeypatch)
    store.infos = [FaceInfo(index=0, box=(1, 1, 9, 9), score=0.9, rel_size=1.0, enabled=True, source="auto",
                            window=(0, 0, 20, 20), parsed=True)]
    store.crops[0] = np.full((20, 20), 1.0, np.float16)
    w._sync_faces()
    w.faces_panel.rows[0].setChecked(False)
    assert store.infos[0].enabled is False
    # fake history does not model undo: hand back the pushed patch, as the real PatchStore would
    pushed = [c[1] for c in svc.history.calls if c[0] == "push"]
    assert pushed, "flag-only toggle must still push one history step"
    svc.history.undo_patch = pushed[-1]
    w.undo()
    assert store.infos[0].enabled is True
    assert w.faces_panel.rows[0].isChecked() is True
