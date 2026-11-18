"""V0101B-W49: (1) Detect faces end to end through the REAL child process with library noise on stdout: the job finishes and the mask is replaced
and saved. (2) Offscreen confirmation of the two GUI checks W41-R2 could not decide: the 'Hold to compare' button and Add face on the inset."""
from __future__ import annotations

import os

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import sys
import time

import numpy as np
import pytest
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMessageBox

from app.contracts.worker import RuntimeConfig
from app.tests.wp_ui.fakes import FakeArrays, services
from app.tests.wp_ui.test_compare_w37 import SyncExecutor, add_state, pick_compare, render_now, window_with_frame, focus  # noqa: F401
from app.tests.wp_worker.test_faces_worker import make_frame
from app.tests.wp_worker.test_w49_protocol import _launcher
from app.wp_integration.main import DeBlurWindow  # noqa: F401
from app.wp_ui.window import MainWindow
from app.wp_mask.engine import NumpyMaskEngine
from app.wp_worker.worker import Worker
from app.wp_frames.store import FileFrameStore


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


def test_detect_faces_replace_through_noisy_child_replaces_and_saves_mask(app, tmp_path, monkeypatch):
    warnings = []
    monkeypatch.setattr(QMessageBox, 'warning', staticmethod(lambda *a, **k: warnings.append(a)))
    monkeypatch.setattr(QMessageBox, 'information', staticmethod(lambda *a, **k: warnings.append(a)))
    d, _ = make_frame(tmp_path, blobs=[(300, 300, 520, 560), (2300, 400, 2520, 660)])
    store = FileFrameStore()
    svc = services(); svc.mask = NumpyMaskEngine()  # real mask engine: the replacement must really change the mask
    svc.frames.load_faces, svc.frames.save_faces, svc.frames.load_face_crop = store.load_faces, store.save_faces, store.load_face_crop
    svc.worker.detect_faces = Worker(RuntimeConfig(sys.executable, sys.executable, str(tmp_path)), child_path=_launcher(tmp_path)).detect_faces
    w = MainWindow(svc); w.resize(1100, 760); w.show(); app.processEvents()
    w.set_frame(FakeArrays((1200, 3000)), str(tmp_path / 'raw.rw2'), str(d)); app.processEvents()
    w._ask_detect = lambda parent: 'replace'
    before = len(svc.frames.saved)
    w._faces_detect()
    deadline = time.monotonic() + 60
    while w._faces_busy and time.monotonic() < deadline:
        app.processEvents(); time.sleep(.02)
    app.processEvents()
    assert not w._faces_busy and warnings == []  # no "The face job did not finish" box
    assert (d / 'auto_mask.npy').is_file() and np.load(d / 'auto_mask.npy').any()
    saved = [s for s in svc.frames.saved[before:] if s[0] == 'mask']
    assert saved and saved[-1][2].any()  # mask.npy is replaced (save_mask called with the new union)
    assert w.mask.any()


def _press(widget, pos, kind):
    btn = Qt.MouseButton.LeftButton
    return QMouseEvent(kind, QPointF(*pos), QPointF(*pos), btn, btn if kind == QEvent.Type.MouseButtonPress else Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier)


def test_hold_to_compare_button_press_and_release(app, focus):
    w = window_with_frame(app)
    try:
        focus['window'] = w
        render_now(w); add_state(w, 'Overall 37', overall_amount=0.37); pick_compare(w, 'Overall 37'); app.processEvents()
        assert w.inset_view.after is not None
        QTest.mousePress(w.compare_hold_button, Qt.MouseButton.LeftButton)
        assert w._compare_hold is True and w.inset_view.after is None  # compare image over the whole inset
        QTest.mouseRelease(w.compare_hold_button, Qt.MouseButton.LeftButton)
        assert w._compare_hold is False and w.inset_view.after is not None
    finally:
        w.close()


def test_add_face_button_then_click_on_inset_starts_add_job(app, tmp_path, monkeypatch):
    monkeypatch.setattr(QMessageBox, 'warning', staticmethod(lambda *a, **k: None))
    (tmp_path / 'misc.npy').write_bytes(b'x')
    svc = services(); store = FileFrameStore()
    svc.frames.load_faces, svc.frames.save_faces, svc.frames.load_face_crop = store.load_faces, store.save_faces, store.load_face_crop
    jobs = []
    svc.worker.add_face = lambda frame_dir, x, y, on_event: jobs.append((x, y)) or object()
    w = MainWindow(svc); w.resize(1100, 760); w.show(); app.processEvents()
    w.set_frame(FakeArrays((600, 400)), str(tmp_path / 'raw.rw2'), str(tmp_path)); app.processEvents()
    w._region_executor = SyncExecutor(); render_now(w); assert w.inset_view.before is not None
    w.faces_panel.add_btn.click()  # the real Add face button
    assert w.inset_view.add_mode is True
    c = w.inset_view; pos = (c.width() / 2, c.height() / 2)
    c.mousePressEvent(_press(c, pos, QEvent.Type.MouseButtonPress))   # a drag starts with this press: the point is reported on press
    c.mouseReleaseEvent(_press(c, pos, QEvent.Type.MouseButtonRelease))
    assert len(jobs) == 1 and w.inset_view.add_mode is False
