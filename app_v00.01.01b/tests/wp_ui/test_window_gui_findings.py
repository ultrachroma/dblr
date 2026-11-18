"""FIX-H4: native GUI findings GN-1, 2, 3, 5, 7, 8, 9 (offscreen, fakes; messages also checked against the real export text)."""
from __future__ import annotations

import os
import time

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import pytest
from PySide6.QtWidgets import QApplication, QMessageBox

from app.contracts.errors import ExportError
from app.contracts.frames import FrameStatus
from app.tests.wp_ui.fakes import FakeArrays, FakeFrames, services
from app.wp_ui import messages as M
from app.wp_ui.window import MainWindow


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


def window(app, frames=None):
    s = services()
    if frames is not None:
        s.frames = frames
    w = MainWindow(s); w.resize(1100, 760); w.show(); app.processEvents()
    return w


def _export(app, w, monkeypatch, tmp_path, picked, raw_name='a.rw2'):
    raw = tmp_path / raw_name; raw.write_bytes(b'')
    seen = []
    monkeypatch.setattr('app.wp_ui.window.QFileDialog.getSaveFileName',
                        lambda *a, **k: (seen.append(a[2]) or (str(picked) if picked else '', '')))
    monkeypatch.setattr(QMessageBox, 'question', lambda *a, **k: pytest.fail('no second overwrite question'))
    monkeypatch.setattr(QMessageBox, 'information', lambda *a, **k: None)
    w.raw_path = str(raw); w.set_frame(FakeArrays(), str(raw), str(tmp_path / 'cache'))
    w.export_current()
    for _ in range(100):
        app.processEvents(); time.sleep(.01)
        if not w._service_futures: break
    return seen


# --- GN-1 ---------------------------------------------------------------------------------
def test_gn1_saved_zero_centre_is_restored(app):
    w = window(app)
    try:
        assert w.inset_center is None
        w.inset_center = (0., 0.); w.set_frame(FakeArrays())
        assert w.inset_center == (0., 0.)
    finally: w.close()


def test_gn1_unsaved_centre_still_defaults_to_image_centre(app):
    w = window(app)
    try:
        w.set_frame(FakeArrays((600, 400)))
        assert w.inset_center == pytest.approx((200., 300.))
        w._reset_frame_state(); assert w.inset_center is None
    finally: w.close()


def test_gn1_zero_centre_round_trips_through_settings(app):
    from app.contracts.params import FrameSettings, ViewportState
    frames = FakeFrames(FrameStatus.COMPLETE)
    frames.load_settings = lambda d: FrameSettings(viewports=ViewportState(inset_center=(0., 0.)))
    w = window(app, frames)
    try:
        w._load_settings(frames.load_settings('d')); w.set_frame(FakeArrays())
        assert w.inset_center == (0., 0.)
    finally: w.close()


# --- GN-2 / GN-3 --------------------------------------------------------------------------
def test_gn2_existing_file_is_overwritten_after_picker_confirmation_only(app, monkeypatch, tmp_path):
    w = window(app)
    try:
        dest = tmp_path / 'out.dng'; dest.write_bytes(b'x')
        _export(app, w, monkeypatch, tmp_path, dest)
        assert [c[2] for c in w.services.exporter.calls] == [True]
    finally: w.close()


def test_gn2_new_file_keeps_no_clobber(app, monkeypatch, tmp_path):
    w = window(app)
    try:
        _export(app, w, monkeypatch, tmp_path, tmp_path / 'new.dng')
        assert [c[2] for c in w.services.exporter.calls] == [False]
    finally: w.close()


def test_gn3_default_folder_is_raw_folder_then_last_export_folder(app, monkeypatch, tmp_path):
    w = window(app)
    try:
        out = tmp_path / 'exports'; out.mkdir()
        seen = _export(app, w, monkeypatch, tmp_path, out / 'one.dng')
        assert os.path.dirname(seen[0]) == str(tmp_path)
        seen = _export(app, w, monkeypatch, tmp_path, None)
        assert os.path.dirname(seen[0]) == str(out)
        out.rmdir()
        seen = _export(app, w, monkeypatch, tmp_path, None)
        assert os.path.dirname(seen[0]) == str(tmp_path)  # remembered folder gone -> RAW folder
    finally: w.close()


# --- GN-5 ---------------------------------------------------------------------------------
def test_gn5_missing_folder_message_is_plain_sentence():
    text = M.user_message(ExportError('output folder does not exist: nofolder'))
    assert text == M.MISSING_FOLDER_TEXT and text.endswith('.') and text[0].isupper() and 'nofolder' not in text


def test_gn5_prefix_matches_real_export_text():
    from pathlib import Path
    src = (Path(__file__).parents[2] / 'wp_export' / 'export.py').read_text(encoding='utf-8')
    assert 'f"output folder does not exist: ' in src


# --- GN-7 ---------------------------------------------------------------------------------
@pytest.mark.parametrize('n,text', [(0, '0 B'), (900, '900 B'), (2048, '2.0 KB'), (483848192, '461 MB'),
                                    (967696384, '923 MB'), (5 * 1024 ** 3, '5.0 GB')])
def test_gn7_human_size(n, text):
    assert M.human_size(n) == text


def test_gn7_clear_dialogs_show_human_sizes(app, monkeypatch, tmp_path):
    frames = FakeFrames(FrameStatus.COMPLETE); frames.model_output_bytes = lambda d: 483848192
    w = window(app, frames); w.services.appfiles.total_registered_bytes = lambda: 967696384
    asked = []
    monkeypatch.setattr(QMessageBox, 'question', lambda p, t, text, *a, **k: asked.append(text) or QMessageBox.StandardButton.No)
    try:
        w.raw_path = str(tmp_path / 'a.rw2'); w.clear_cache(); w.clear_all()
        assert asked == ['Clear model cache (461 MB)?', 'Clear model outputs (923 MB)?']
    finally: w.close()


# --- GN-8 / GN-9 --------------------------------------------------------------------------
def test_gn8_progress_is_busy_while_running_and_empty_when_idle(app):
    w = window(app)
    try:
        assert (w.progress.minimum(), w.progress.maximum(), w.progress.value()) == (0, 100, 0)
        w._set_busy(True, ('job', 1)); assert w.progress.maximum() == 0
        w._set_busy(False, ('job', 1)); assert (w.progress.maximum(), w.progress.value()) == (100, 0)
    finally: w.close()


def test_gn9_cancel_enabled_only_while_a_job_runs(app):
    w = window(app)
    try:
        assert not w.cancel_button.isEnabled() and not w._busy
        w.set_frame(FakeArrays()); assert not w.cancel_button.isEnabled()
        w._set_busy(True, ('job', 1)); assert w.cancel_button.isEnabled()
        w._set_busy(False, ('job', 1)); assert not w.cancel_button.isEnabled()
    finally: w.close()
