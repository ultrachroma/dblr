"""H-UI2: cache clear lifecycle (quiesce before delete), clear gating, fade ordering, preferences at launch/reset, start refusal."""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from threading import Event
from types import SimpleNamespace

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import numpy as np
import pytest
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMessageBox

from app.contracts import conventions
from app.contracts.appfiles import Preferences
from app.contracts.errors import ContractViolation, FrameFolderError
from app.contracts.frames import FrameProbe, FrameStatus
from app.contracts.params import GainParams
from app.fixtures import synthetic as S
from app.tests.wp_ui.fakes import FakeAppFiles, FakeArrays, FakeExporter, FakeFrames, FakeRegion, event, services
from app.wp_frames import FileFrameStore
from app.wp_integration.services import IntegratedFrameStore
from app.wp_ui import window as window_module
from app.wp_ui.window import MainWindow


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


def window(app, s=None):
    w = MainWindow(s or services()); w.resize(1100, 760); w.show(); app.processEvents(); return w


def yes(monkeypatch):
    monkeypatch.setattr(QMessageBox, 'question', lambda *a, **k: QMessageBox.StandardButton.Yes)


def confirm_reset(monkeypatch, answer):
    monkeypatch.setattr('app.wp_ui.window._ask_reset', lambda *a, **k: answer)


def warnings(monkeypatch):
    shown = []
    monkeypatch.setattr(QMessageBox, 'warning', lambda *a, **k: shown.append(a[2]))
    return shown


class GatedRegion(FakeRegion):
    """Inset render blocks on `gate`; full render blocks on `full_gate`."""
    def __init__(self): super().__init__(); self.gate = Event(); self.inset_started = Event()
    def render_region(self, frame, mask, params, rect, cancel=None):
        self.inset_started.set(); self.gate.wait(5)
        return super().render_region(frame, mask, params, rect, cancel)


class RegistryAppFiles(FakeAppFiles):
    def __init__(self): super().__init__(); self._rows = []
    def upsert(self, entry):
        self._rows = [e for e in self._rows if e.raw_path.lower() != entry.raw_path.lower()] + [entry]
    def entries(self): return list(self._rows)
    def total_registered_bytes(self): return sum(e.model_output_bytes for e in self._rows)


def committed_frame(tmp_path, monkeypatch, name='x.RW2', h=20, w=12):
    """Real FileFrameStore frame (synthetic arrays, tiny RAW stub). Returns (store, appfiles, raw, frame_dir)."""
    frames = tmp_path / 'frames'; frames.mkdir(exist_ok=True)
    monkeypatch.setenv(conventions.FRAME_ROOT_ENV, str(frames))
    raw = tmp_path / name; raw.write_bytes(b'a' * 1024); raw = str(raw)
    appfiles = RegistryAppFiles(); store = IntegratedFrameStore(FileFrameStore(), appfiles)
    frame_dir = store.begin_processing(raw)
    fa = S.frame_arrays(h=h, w=w); fa['decode_info']['raw_path'] = raw
    for filename, key in (('view.npy', 'view'), ('mlwnet.npy', 'mlwnet'), ('misc.npy', 'misc'), ('keep.npy', 'keep'), ('auto_mask.npy', 'auto_mask')):
        np.save(Path(frame_dir) / filename, fa[key], allow_pickle=False)
    (Path(frame_dir) / 'decode_info.json').write_text(json.dumps(fa['decode_info']), encoding='utf-8')
    store.commit_processing(frame_dir)
    return store, appfiles, raw, frame_dir


def real_window(app, store, appfiles, raw, frame_dir, region=None):
    s = services(); s.frames = store; s.appfiles = appfiles
    if region is not None: s.region = region
    w = window(app, s); w.raw_path = raw; w._probe = store.probe(raw)
    w.set_frame(store.load_arrays(frame_dir), raw, frame_dir)
    return w


def pump(app, ms=60):
    QTest.qWait(ms); app.processEvents()


# --- D3 lifecycle ---------------------------------------------------------------------------

@pytest.mark.skipif(os.name != 'nt', reason='open memmap blocks deletion on Windows only')
def test_clear_cache_with_open_frame_windows(app, tmp_path, monkeypatch):
    store, appfiles, raw, frame_dir = committed_frame(tmp_path, monkeypatch)
    region = GatedRegion(); region.full_gate = Event()
    w = real_window(app, store, appfiles, raw, frame_dir, region)
    shown = warnings(monkeypatch); yes(monkeypatch)
    try:
        w._request_render(); pump(app, 80); assert region.inset_started.wait(1)
        w.preview_full(); assert region.full_started.wait(1)
        assert w._region_futures and w._render_thread.isRunning()
        assert (Path(frame_dir) / 'view.npy').is_file()
        release = threading.Timer(.3, lambda: (region.gate.set(), region.full_gate.set())); release.start()
        w.clear_cache()
        release.join()
        assert shown == []
        assert w.frame is None and w._frame_key is None and not w.export_button.isEnabled()
        assert not (Path(frame_dir) / 'view.npy').exists() and not (Path(frame_dir) / 'keep.npy').exists()
        remaining = store.model_output_bytes(frame_dir)
        assert [e.model_output_bytes for e in appfiles.entries()] == [remaining] == [0]
        assert w._probe.status == FrameStatus.CACHE_CLEARED
    finally:
        region.gate.set(); region.full_gate.set(); w.close()


def test_clear_busy_timeout_deletes_nothing(app, monkeypatch):
    w = window(app); gate = Event(); w.services.region.full_gate = gate
    w.set_frame(FakeArrays(), 'frame.rw2', 'frame_data'); w.services.frames.status = FrameStatus.COMPLETE
    shown = warnings(monkeypatch); yes(monkeypatch)
    monkeypatch.setattr(window_module, '_QUIESCE_TIMEOUT_S', .2)
    try:
        w.preview_full(); assert w.services.region.full_started.wait(1)
        w.clear_cache()
        assert w.services.frames.cleared_dirs == []
        assert shown == [window_module._BUSY_TEXT]
        assert w.frame is not None and w._frame_key == ('frame.rw2', 'frame_data') and w._ready
        shown.clear(); w.services.appfiles.registered = [SimpleNamespace(missing=False, frame_dir='frame_data')]
        w.clear_all()
        assert w.services.frames.cleared_dirs == [] and shown == [window_module._BUSY_TEXT] and w.frame is not None
    finally:
        gate.set(); pump(app, 150); w.close()


def test_clear_refused_during_export(app, monkeypatch):
    w = window(app); gate = Event()
    class SlowExporter(FakeExporter):
        def export_dng(self, *a, **k): gate.wait(5); return super().export_dng(*a, **k)
    w.services.exporter = SlowExporter()
    w.set_frame(FakeArrays(), 'frame.rw2', 'frame_data'); w.services.frames.status = FrameStatus.COMPLETE; w.services.frames.frame_dirs['frame.rw2'] = 'frame_data'
    shown = warnings(monkeypatch); yes(monkeypatch)
    monkeypatch.setattr('app.wp_ui.window.QFileDialog.getSaveFileName', lambda *a, **k: ('out.dng', ''))
    monkeypatch.setattr(QMessageBox, 'information', lambda *a, **k: None)
    monkeypatch.setattr(os.path, 'exists', lambda p: False if p == 'out.dng' else os.path.lexists(p))
    try:
        w.export_current(); pump(app, 50)
        assert w._export_in_flight()
        w.clear_cache(); assert shown == [window_module._EXPORT_TEXT]
        w.services.appfiles.registered = [SimpleNamespace(missing=False, frame_dir='frame_data')]
        w.clear_all(); assert shown[-1] == window_module._EXPORT_TEXT
        assert w.services.frames.cleared_dirs == [] and w.frame is not None
        gate.set(); pump(app, 150)
        assert not w._export_in_flight()
        w.clear_cache(); assert w.services.frames.cleared_dirs == ['frame_data']
    finally:
        gate.set(); w.close()


def test_clear_refused_while_processing(app, monkeypatch):
    w = window(app); w.services.frames.status = FrameStatus.COMPLETE
    shown = warnings(monkeypatch); yes(monkeypatch)
    try:
        w.start_processing('frame.rw2'); assert w._busy and w._processing_dir() == w.services.frames.frame_dir
        w.clear_cache()
        assert shown == [window_module._PROCESSING_TEXT] and w.services.frames.cleared_dirs == []
        w.services.appfiles.registered = [SimpleNamespace(missing=False, frame_dir=w.services.frames.frame_dir),
                                          SimpleNamespace(missing=False, frame_dir='other_dir')]
        shown.clear(); w.clear_all()
        assert w.services.frames.cleared_dirs == ['other_dir']
        assert shown and window_module._PROCESSING_TEXT in shown[0]
    finally: w.close()


def test_clear_all_with_recent_frame(app, tmp_path, monkeypatch):
    store, appfiles, raw, frame_dir = committed_frame(tmp_path, monkeypatch)
    other_store_dir = None
    # second committed frame in the same registry
    raw2 = tmp_path / 'y.RW2'; raw2.write_bytes(b'b' * 1024); raw2 = str(raw2)
    d2 = store.begin_processing(raw2); fa = S.frame_arrays(h=20, w=12); fa['decode_info']['raw_path'] = raw2
    for filename, key in (('view.npy', 'view'), ('mlwnet.npy', 'mlwnet'), ('misc.npy', 'misc'), ('keep.npy', 'keep'), ('auto_mask.npy', 'auto_mask')):
        np.save(Path(d2) / filename, fa[key], allow_pickle=False)
    (Path(d2) / 'decode_info.json').write_text(json.dumps(fa['decode_info']), encoding='utf-8'); store.commit_processing(d2)
    assert len(appfiles.entries()) == 2
    w = real_window(app, store, appfiles, raw, frame_dir)
    seen = []; real = store.clear_model_outputs
    def spy(d): seen.append((d, w.frame is None)); return real(d)
    store.clear_model_outputs = spy
    shown = warnings(monkeypatch); yes(monkeypatch)
    try:
        w.clear_all()
        assert shown == []
        assert len(seen) == 2 and all(released for _, released in seen)
        assert [e.model_output_bytes for e in appfiles.entries()] == [0, 0]
        assert not (Path(frame_dir) / 'view.npy').exists() and not (Path(d2) / 'view.npy').exists()
        assert w.frame is None and not w.export_button.isEnabled() and w._probe.status == FrameStatus.CACHE_CLEARED
    finally: w.close()


def test_clear_cache_never_committed(app, monkeypatch):
    w = window(app); w.raw_path = 'frame.rw2'
    shown = warnings(monkeypatch); yes(monkeypatch)
    try:
        for status in (FrameStatus.NEW, FrameStatus.STALE_SCHEMA, FrameStatus.CORRUPT_MASK):
            w.services.frames.status = status; w.clear_cache()
        assert len(shown) == 3 and shown[0] == window_module._NO_CACHE_TEXT
        assert w.services.frames.cleared_dirs == []
        class Foreign(FakeFrames):
            def probe(self, raw_path): return FrameProbe(FrameStatus.UNWRITABLE, raw_path, 'd', details=['Frame folder belongs to other.RW2'])
        w.services.frames = Foreign(); w.clear_cache()
        assert 'other.RW2' in shown[-1] and 'cache folder' in shown[-1] and w.services.frames.cleared_dirs == []
        class Boom(FakeFrames):
            def probe(self, raw_path): raise OSError('x')
        w.services.frames = Boom(); w.clear_cache()
        assert len(shown) == 5
    finally: w.close()


def test_clear_folder_error_shows_plain_message(app, monkeypatch):
    w = window(app); w.set_frame(FakeArrays(), 'frame.rw2', 'frame_data'); w.services.frames.status = FrameStatus.COMPLETE
    def locked(frame_dir): raise FrameFolderError('files are in use; close the frame and retry', frame_dir)
    w.services.frames.clear_model_outputs = locked
    shown = warnings(monkeypatch); yes(monkeypatch)
    try:
        w.clear_cache()
        assert len(shown) == 1 and 'files are in use; close the frame and retry' in shown[0]
        assert 'Traceback' not in shown[0] and 'FrameFolderError' not in shown[0] and 'frame_data' not in shown[0]
        assert w.frame is None and not w.export_button.isEnabled()
        shown.clear(); w.services.appfiles.registered = [SimpleNamespace(missing=False, frame_dir='a'), SimpleNamespace(missing=False, frame_dir='b')]
        w.clear_all()
        assert len(shown) == 1 and shown[0].count('files are in use') == 1
    finally: w.close()


def test_redo_with_open_frame_releases_then_discards(app, monkeypatch):
    order = []
    class Frames(FakeFrames):
        def discard_for_redo(self, frame_dir, keep_user_data):
            order.append(('discard', w.frame is None and w._render_thread is None and not w._region_futures))
    s = services(); s.frames = Frames(FrameStatus.INCOMPLETE); w = window(app, s)
    w.set_frame(FakeArrays(), 'frame.rw2', 'frame_data'); gate = Event(); w.services.region.full_gate = gate
    monkeypatch.setattr('app.wp_ui.window.QFileDialog.getOpenFileName', lambda *a, **k: ('new.rw2', ''))
    monkeypatch.setattr(QMessageBox, 'question', lambda *a, **k: QMessageBox.StandardButton.Yes)
    shown = warnings(monkeypatch)
    try:
        w.preview_full(); assert w.services.region.full_started.wait(1)
        threading.Timer(.2, gate.set).start()
        w.open_raw()
        assert order == [('discard', True)] and shown == []
        # a discard that raises is shown plainly and leaves the window usable
        def locked(frame_dir, keep): raise FrameFolderError('previous files are still in use; retry shortly', frame_dir)
        w.services.frames.discard_for_redo = locked
        w.open_raw()
        assert shown == ['previous files are still in use; retry shortly']
        assert w.raw_path == 'new.rw2'
    finally: gate.set(); w.close()


# --- D4 fades -------------------------------------------------------------------------------

@pytest.mark.parametrize('moved,partner,to,expected', [
    ('highlight_fade_start', 'highlight_fade_end', 1000, 980),   # start pushed past end -> end - one step (0.005)
    ('highlight_fade_start', 'highlight_fade_end', 985, 980),    # start == end
    ('highlight_fade_end', 'highlight_fade_start', 500, 935),    # end dragged to minimum -> start + one step
    ('highlight_fade_end', 'highlight_fade_start', 930, 935),    # end == start
])
def test_highlight_start_cannot_cross_end(app, moved, partner, to, expected):
    w = window(app)
    try:
        w.sliders[moved].setValue(to)
        assert w.sliders[moved].value() == expected
        assert getattr(w.params, moved) == pytest.approx(expected / 1000)
        assert w.params.highlight_fade_start < w.params.highlight_fade_end
        assert w.slider_values[moved].text() == f'{expected/1000:.3f}'
    finally: w.close()


@pytest.mark.parametrize('moved,to,expected', [
    ('shadow_fade_end', 0, 35),          # end to its minimum
    ('shadow_fade_end', 100, 100),       # valid move is untouched
    ('shadow_fade_start', 500, 95),      # start to its maximum
    ('shadow_fade_start', 100, 95),      # start == end
    ('shadow_fade_start', 20, 20),
])
def test_shadow_end_cannot_cross_start(app, moved, to, expected):
    w = window(app)
    try:
        w.sliders[moved].setValue(to)
        assert w.sliders[moved].value() == expected
        assert w.params.shadow_fade_start < w.params.shadow_fade_end
        assert w.slider_values[moved].text() == f'{expected/1000:.3f}'
    finally: w.close()


def test_fade_clamp_survives_save_reopen(app, tmp_path, monkeypatch):
    store, appfiles, raw, frame_dir = committed_frame(tmp_path, monkeypatch)
    w = real_window(app, store, appfiles, raw, frame_dir); shown = warnings(monkeypatch)
    try:
        w.sliders['highlight_fade_start'].setValue(1000); w.sliders['shadow_fade_end'].setValue(0)
        saved = store.load_settings(frame_dir)
        assert saved.params.highlight_fade_start == pytest.approx(.98) and saved.params.shadow_fade_end == pytest.approx(.035)
        assert saved.params.highlight_fade_start < saved.params.highlight_fade_end and saved.params.shadow_fade_start < saved.params.shadow_fade_end
        assert shown == [] and w.statusBar().currentMessage() == ''
    finally: w.close()
    s = services(); s.frames = store; s.appfiles = appfiles; w2 = window(app, s)
    monkeypatch.setattr('app.wp_ui.window.QFileDialog.getOpenFileName', lambda *a, **k: (raw, ''))
    try:
        w2.open_raw()
        assert w2.frame is not None
        assert w2.sliders['highlight_fade_start'].value() == 980 and w2.sliders['shadow_fade_end'].value() == 35
        assert w2.params.highlight_fade_start < w2.params.highlight_fade_end
    finally: w2.close()


def test_save_settings_contract_violation_is_a_status_line(app):
    w = window(app); w.set_frame(FakeArrays(), 'frame.rw2', 'frame_data')
    def bad(frame_dir, settings): raise ContractViolation('schema')
    w.services.frames.save_settings = bad
    try:
        w.sliders['overall_amount'].setValue(500)   # triggers _save_settings; must not raise
        assert 'not saved' in w.statusBar().currentMessage()
    finally: w.close()


# --- D6 preferences -------------------------------------------------------------------------

def test_launch_applies_saved_preferences(app):
    s = services()
    s.appfiles.prefs = Preferences(default_params=GainParams(overall_amount=.5, highlight_fade_end=.99), overlay_colour='#00FF00',
                                   overlay_opacity=.81, overlay_visible=False, show_navigator=False, link_pan_zoom=False)
    w = window(app, s)
    try:
        assert w.overlay_opacity.value() == 81 and w.overlay_opacity.parent() is not None
        assert w.overlay_hide.isChecked() and w.overlay_colour_value == '#00FF00'
        assert not w.show_checks['navigator'].isChecked() and w.show_checks['inset'].isChecked() and not w.link_pan_check.isChecked()
        assert w.params.overall_amount == .5 and w.sliders['overall_amount'].value() == 500 and w.sliders['highlight_fade_end'].value() == 990
        assert w.slider_values['overall_amount'].text() == '0.50'
    finally: w.close()


def test_reset_preferences_updates_live_controls(app, monkeypatch):
    s = services(); s.appfiles.prefs = Preferences(overlay_opacity=.81, overlay_visible=False, link_pan_zoom=False, default_params=GainParams(overall_amount=.5))
    w = window(app, s); yes(monkeypatch); confirm_reset(monkeypatch, True)
    try:
        assert w.overlay_opacity.value() == 81
        w.show_checks['full'].setChecked(False)
        w.reset_preferences()
        assert ('reset',) in w.services.appfiles.actions
        assert w.overlay_opacity.value() == 35 and not w.overlay_hide.isChecked() and w.link_pan_check.isChecked()
        assert all(c.isChecked() for c in w.show_checks.values())
        assert w.params == GainParams() and w.sliders['overall_amount'].value() == 1000
    finally: w.close()


def test_reset_preferences_keeps_open_frame_params(app, monkeypatch):
    w = window(app); w.set_frame(FakeArrays(), 'frame.rw2', 'frame_data'); yes(monkeypatch); confirm_reset(monkeypatch, True)
    try:
        w.sliders['overall_amount'].setValue(700); w.overlay_opacity.setValue(90)
        before = w.params
        w.reset_preferences()
        assert w.params == before and w.sliders['overall_amount'].value() == 700
        assert w.overlay_opacity.value() == 35
    finally: w.close()


# --- N1-UI ----------------------------------------------------------------------------------

def test_start_refused_residual_parts_plain_message(app, monkeypatch):
    w = window(app); w.raw_path = 'frame.rw2'; calls = []
    def refuse(raw_path):
        calls.append(raw_path)
        if len(calls) == 1: raise FrameFolderError(r'previous files are still in use; retry shortly', r'C:\frames\x_deblur')
        return w.services.frames.frame_dir
    w.services.frames.begin_processing = refuse
    shown = warnings(monkeypatch)
    try:
        w.start_processing()
        assert shown == ['previous files are still in use; retry shortly']
        assert not w._busy and w._busy_owner is None and not w._elapsed_timer.isActive() and w.progress.value() == 0
        assert w.process_button.isEnabled() and w.services.worker.handle is None
        w.start_processing()    # recoverable: a retry after the parts are gone starts the job
        assert w._busy and w.services.worker.handle is not None and len(calls) == 2
    finally: w.close()
