"""H-UI1 view hardening: open_raw cancel order, per-frame pan centre, stale completions, cache-conflict gating."""
from __future__ import annotations

import os
from concurrent.futures import Future

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication, QMessageBox

from app.contracts.frames import FrameProbe, FrameStatus
from app.contracts.params import FrameSettings, Rect, ViewportState
from app.tests.wp_ui.fakes import FakeArrays, FakeFrames, services
from app.wp_ui.window import MainWindow


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


class ScriptedFrames(FakeFrames):
    """FakeFrames with per-RAW status/details and recorded settings."""
    def __init__(self):
        super().__init__(FrameStatus.NEW)
        self.status_by_raw = {}; self.details = {}; self.settings_by_dir = {}; self.saved_settings = []

    def probe(self, raw_path):
        return FrameProbe(self.status_by_raw.get(raw_path, self.status), raw_path,
                          self.frame_dir_for(raw_path), details=list(self.details.get(raw_path, [])))

    def load_settings(self, frame_dir):
        return self.settings_by_dir.get(frame_dir, FrameSettings())

    def save_settings(self, frame_dir, settings):
        self.saved.append(('settings', frame_dir)); self.saved_settings.append(settings)


def window(app, frames=None):
    s = services()
    if frames is not None:
        s.frames = frames
    w = MainWindow(s); w.resize(1100, 760); w.show(); app.processEvents()
    return w


def pick(monkeypatch, path):
    monkeypatch.setattr('app.wp_ui.window.QFileDialog.getOpenFileName', lambda *a, **k: (path, ''))


def record_warnings(monkeypatch):
    warned = []
    monkeypatch.setattr(QMessageBox, 'warning', lambda *a, **k: warned.append(a[2]))
    return warned


def failed_future(gen, key, message):
    fut = Future(); fut.set_exception(RuntimeError(message)); return fut, (gen, key)


# --- D7: open_raw cancels only after a valid new path -------------------------------------

def test_open_raw_esc_keeps_job(app, monkeypatch):
    w = window(app); w.set_frame(FakeArrays(), 'cur.rw2', 'cur_dir'); w.start_processing('cur.rw2')
    job = w.services.worker.handle; gen = w._job_generation; frame = w.frame
    pick(monkeypatch, '')
    try:
        w.open_raw()
        assert job.cancels == 0 and w._job_generation == gen
        assert w.frame is frame and w.raw_path == 'cur.rw2' and w._busy
    finally:
        w.close()


def test_open_raw_invalid_choice_keeps_job(app, monkeypatch):
    w = window(app); w.set_frame(FakeArrays(), 'cur.rw2', 'cur_dir'); w.start_processing('cur.rw2')
    job = w.services.worker.handle; gen = w._job_generation; frame = w.frame
    def reject(path): raise ValueError('not a camera file')
    w.services.raw.validate_input = reject
    warned = record_warnings(monkeypatch); pick(monkeypatch, 'notes.txt')
    try:
        w.open_raw()
        assert len(warned) == 1
        assert job.cancels == 0 and w._job_generation == gen and w.frame is frame and w.raw_path == 'cur.rw2' and w._busy
    finally:
        w.close()


def test_open_raw_valid_choice_cancels_then_opens(app, monkeypatch):
    w = window(app); w.start_processing('old.rw2')
    old_job = w.services.worker.handle
    pick(monkeypatch, 'new.rw2')
    try:
        w.open_raw()
        assert old_job.cancels == 1
        assert w.raw_path == 'new.rw2'
        assert w.services.worker.handle is not old_job and w._busy
    finally:
        w.close()


# --- D5 / N5: per-frame centre ------------------------------------------------------------

def test_landscape_after_portrait_center_valid(app, monkeypatch):
    frames = ScriptedFrames()
    frames.status_by_raw = {'p.rw2': FrameStatus.COMPLETE, 'l.rw2': FrameStatus.COMPLETE}
    frames.frame_dirs = {'p.rw2': 'p_dir', 'l.rw2': 'l_dir'}
    frames.arrays_by_dir = {'p_dir': FakeArrays((600, 400)), 'l_dir': FakeArrays((400, 600))}
    frames.masks_by_dir = {'p_dir': np.zeros((600, 400), np.float32), 'l_dir': np.zeros((400, 600), np.float32)}
    frames.settings_by_dir = {'p_dir': FrameSettings(viewports=ViewportState(inset_center=(150., 400.)))}
    w = window(app, frames)
    try:
        pick(monkeypatch, 'p.rw2'); w.open_raw()          # portrait: saved centre restored
        assert w.inset_center == pytest.approx((150., 400.))
        pick(monkeypatch, 'l.rw2'); w.open_raw()          # landscape: no saved centre -> its own default
        assert w.inset_center == pytest.approx((300., 200.))
        pick(monkeypatch, 'p.rw2'); w.open_raw()          # back to portrait: saved centre valid again
        assert w.inset_center == pytest.approx((150., 400.))
    finally:
        w.close()


def test_portrait_after_landscape_center_default(app, monkeypatch):
    frames = ScriptedFrames()
    frames.status_by_raw = {'p.rw2': FrameStatus.COMPLETE, 'l.rw2': FrameStatus.COMPLETE}
    frames.frame_dirs = {'p.rw2': 'p_dir', 'l.rw2': 'l_dir'}
    frames.arrays_by_dir = {'p_dir': FakeArrays((600, 400)), 'l_dir': FakeArrays((400, 600))}
    frames.masks_by_dir = {'p_dir': np.zeros((600, 400), np.float32), 'l_dir': np.zeros((400, 600), np.float32)}
    frames.settings_by_dir = {'l_dir': FrameSettings(viewports=ViewportState(inset_center=(500., 100.)))}
    w = window(app, frames)
    try:
        pick(monkeypatch, 'l.rw2'); w.open_raw()          # landscape: saved centre restored
        assert w.inset_center == pytest.approx((500., 100.))
        pick(monkeypatch, 'p.rw2'); w.open_raw()          # portrait: must not inherit landscape centre
        assert w.inset_center == pytest.approx((200., 300.))
    finally:
        w.close()


def test_stale_completion_ignored_after_switch(app):
    w = window(app); w.set_frame(FakeArrays(view_value=.2), 'A.rw2', 'A_dir')
    gen_a, key_a = w._render_generation, w._frame_key
    ok = Future(); ok.set_result(w.services.region.render_region(w.frame, w.mask, w.params, Rect(0, 0, 400, 600)))
    bad = Future(); bad.set_exception(RuntimeError('old frame failed'))
    w.set_frame(FakeArrays(view_value=.7), 'B.rw2', 'B_dir')
    before_obj, centre = w.inset_view.before, w.inset_center
    w._region_futures[ok] = (gen_a, key_a); w._region_futures[bad] = (gen_a, key_a)
    try:
        w._poll_region_threads()
        assert w.inset_view.before is before_obj
        assert w.inset_center == centre
        assert w.info_label.text() == ''
    finally:
        w.close()


def test_pan_clamped_and_persisted_clamped(app, monkeypatch):
    w = window(app); saved = []
    w.services.frames.save_settings = lambda d, s: saved.append(s)
    w.set_frame(FakeArrays(), 'frame.rw2', 'frame_data')      # h=600, w=400
    try:
        w.inset_view.set_center((-500., 9000.))                # drag past both edges
        assert w.inset_center == pytest.approx((0., 600.))
        assert w.inset_view.center == pytest.approx((0., 600.))
        assert saved[-1].viewports.inset_center == pytest.approx((0., 600.))

        w.navigator.move_to_image_point((9999., -9999.))       # navigator click outside frame
        assert w.inset_center == pytest.approx((400., 0.))
        assert saved[-1].viewports.inset_center == pytest.approx((400., 0.))

        w.link_pan_check.setChecked(True); w.full_view.set_center((50., 60.))   # linked full-frame pan
        assert w.inset_center == pytest.approx((50., 60.))
        assert w.inset_view.center == pytest.approx((50., 60.))
    finally:
        w.close()


def test_restored_invalid_center_clamped_and_persisted(app, monkeypatch):
    frames = ScriptedFrames()
    frames.status_by_raw = {'p.rw2': FrameStatus.COMPLETE}; frames.frame_dirs = {'p.rw2': 'p_dir'}
    frames.arrays_by_dir = {'p_dir': FakeArrays((600, 400))}
    frames.masks_by_dir = {'p_dir': np.zeros((600, 400), np.float32)}
    frames.settings_by_dir = {'p_dir': FrameSettings(viewports=ViewportState(inset_center=(-100., 2000.)))}
    w = window(app, frames)
    try:
        pick(monkeypatch, 'p.rw2'); w.open_raw()
        assert w.inset_center == pytest.approx((0., 600.))
        assert frames.saved_settings[-1].viewports.inset_center == pytest.approx((0., 600.))
    finally:
        w.close()


# --- N4: inset failure label -----------------------------------------------------------------

def test_stale_inset_failed_label_cleared(app):
    w = window(app); w.set_frame(FakeArrays(), 'A.rw2', 'A_dir')
    fut, meta = failed_future(w._render_generation, w._frame_key, 'boom')
    w._region_futures[fut] = meta
    try:
        w._poll_region_threads()
        # FIX-H3: unclassified RuntimeError now shows the generic message (raw text is logged, not shown)
        assert w.info_label.text() == 'Inset preview failed: Something went wrong. Details are in the log.'
        w.set_frame(FakeArrays(), 'B.rw2', 'B_dir')            # switching frame clears the old failure
        assert w.info_label.text() == ''
        fut, meta = failed_future(w._render_generation, w._frame_key, 'boom again')
        w._region_futures[fut] = meta; w._poll_region_threads()
        assert w.info_label.text() == 'Inset preview failed: Something went wrong. Details are in the log.'
        ok = w.services.region.render_region(w.frame, w.mask, w.params, Rect(0, 0, 400, 600))
        w._region_completed(w._render_generation, ok)          # successful render, same frame
        assert w.info_label.text() == ''
    finally:
        w.close()


def test_newer_error_not_erased(app):
    w = window(app); w.set_frame(FakeArrays(), 'A.rw2', 'A_dir')
    fut, meta = failed_future(w._render_generation, w._frame_key, 'boom')
    w._region_futures[fut] = meta
    try:
        w._poll_region_threads()
        w.info_label.setText('Frame folder cannot be written: disk full')     # newer, different error
        ok = w.services.region.render_region(w.frame, w.mask, w.params, Rect(0, 0, 400, 600))
        w._region_completed(w._render_generation, ok)
        assert w.info_label.text() == 'Frame folder cannot be written: disk full'
        w.set_frame(FakeArrays(), 'B.rw2', 'B_dir')
        assert w.info_label.text() == 'Frame folder cannot be written: disk full'
    finally:
        w.close()


# --- D2-UI / R9 / R10: foreign frame folder ----------------------------------------------------

def foreign_frames():
    frames = ScriptedFrames()
    frames.status_by_raw = {'x.rw2': FrameStatus.UNWRITABLE}
    frames.details = {'x.rw2': ['Frame folder belongs to other.rw2']}
    return frames


def test_foreign_frame_folder_warns_no_autoprocess(app, monkeypatch):
    import app.wp_ui.window as window_module
    warned = []
    # W20: the note-36 dialog is modal (exec), so the test captures its text and returns "Cancel" instead.
    monkeypatch.setattr(window_module, 'ask_cache_conflict', lambda parent, text: (warned.append(text), 'cancel')[1])
    w = window(app, foreign_frames())
    pick(monkeypatch, 'x.rw2')
    try:
        w.open_raw()
        assert w.services.worker.handle is None and not w._busy
        assert len(warned) == 1
        text = warned[0]
        assert 'same name (other.rw2, in ' in text  # W20: dialog wording changed per note 36
        assert not any(word in text.lower() for word in ('unwritable', 'permission', 'access'))
        assert w.info_label.text() == text
        assert not w.process_button.isEnabled()
    finally:
        w.close()


def test_foreign_frame_export_disabled(app, monkeypatch, tmp_path):
    import app.wp_ui.window as window_module
    warned = record_warnings(monkeypatch)
    # W20: the note-36 dialog is modal; stub it, recording its text in the same list the warnings used.
    monkeypatch.setattr(window_module, 'ask_cache_conflict', lambda parent, text: (warned.append(text), 'cancel')[1])
    w = window(app, foreign_frames())
    pick(monkeypatch, 'x.rw2')
    dialogs = []
    monkeypatch.setattr('app.wp_ui.window.QFileDialog.getSaveFileName',
                        lambda *a, **k: (dialogs.append(a) or (str(tmp_path / 'x.dng'), '')))
    try:
        w.open_raw()
        w.set_frame(FakeArrays(), 'x.rw2', 'x_dir')            # frame data present, probe still foreign
        assert not w.export_button.isEnabled()
        w.export_current()                                      # re-check before export refuses
        assert w.services.exporter.calls == []
        assert len(warned) >= 2
    finally:
        w.close()
