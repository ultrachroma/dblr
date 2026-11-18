"""FIX-H2: switching frames must release every reference to the previous frame's arrays (threads, futures, caches, closures)."""
from __future__ import annotations

import gc
import json
import os
import weakref
from pathlib import Path
from threading import Event
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox

from app.contracts import conventions
from app.contracts.frames import FrameStatus
from app.fixtures import synthetic as S
from app.tests.wp_ui.fakes import services
from app.tests.wp_ui.test_window_hardening_files import GatedRegion, RegistryAppFiles, pump, warnings, yes
from app.wp_frames import FileFrameStore
from app.wp_integration.services import IntegratedFrameStore
from app.wp_ui.window import MainWindow

_ARRAYS = ('view', 'mlwnet', 'misc', 'keep', 'auto_mask')


class NoRetainGain:
    """FakeGain keeps every frame it was given (fakes.py); the real gain service does not."""
    context_margin_px = 0
    def gain_map(self, frame, mask, params): return np.ones(mask.shape, np.float32)


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


def _commit(store, tmp_path, name):
    raw = tmp_path / name; raw.write_bytes(b'a' * 1024); raw = str(raw)
    frame_dir = store.begin_processing(raw)
    fa = S.frame_arrays(h=20, w=12); fa['decode_info']['raw_path'] = raw
    for key in _ARRAYS: np.save(Path(frame_dir) / f'{key}.npy', fa[key], allow_pickle=False)
    (Path(frame_dir) / 'decode_info.json').write_text(json.dumps(fa['decode_info']), encoding='utf-8')
    store.commit_processing(frame_dir)
    return raw, frame_dir


def _sequence(app, tmp_path, monkeypatch):
    """edit, full preview, cancelled full preview, export, switch, reopen, switch. Returns (window, store, appfiles, dir_a, weakrefs of A's arrays)."""
    frames = tmp_path / 'frames'; frames.mkdir(); monkeypatch.setenv(conventions.FRAME_ROOT_ENV, str(frames))
    appfiles = RegistryAppFiles(); store = IntegratedFrameStore(FileFrameStore(), appfiles)
    raw_a, dir_a = _commit(store, tmp_path, 'a.RW2'); raw_b, dir_b = _commit(store, tmp_path, 'b.RW2')
    tracked = []
    real_load = store.load_arrays
    def load(frame_dir):
        fa = real_load(frame_dir)
        if frame_dir == dir_a: tracked.extend([weakref.ref(fa)] + [weakref.ref(getattr(fa, k)) for k in _ARRAYS])
        return fa
    store.load_arrays = load
    s = services(); s.frames = store; s.appfiles = appfiles; s.gain = NoRetainGain(); s.region = region = GatedRegion(); region.full_gate = Event(); region.gate.set()
    w = MainWindow(s); w.resize(1100, 760); w.show(); app.processEvents()
    def open_(raw):
        with patch.object(QFileDialog, 'getOpenFileName', return_value=(raw, '')): w.open_raw()
        pump(app, 60)
    open_(raw_a)
    assert w.frame is not None and w._frame_key[1] == dir_a
    w.sliders['overall_amount'].setValue(500); pump(app, 60)                              # edit
    region.full_started.clear(); w.preview_full(); assert region.full_started.wait(2)    # full preview ...
    w.cancel_job(); region.full_gate.set(); pump(app, 150)                               # ... cancelled
    region.full_gate.set(); w.preview_full()                                              # full preview completes
    for _ in range(100):
        pump(app, 30)
        if not w._busy: break
    assert not w._busy and w.full_view.after is not None
    dest = tmp_path / 'out.dng'
    with patch.object(QFileDialog, 'getSaveFileName', return_value=(str(dest), '')), patch.object(QMessageBox, 'information'):
        w.export_current()
        for _ in range(100):
            pump(app, 30)
            if not w._service_futures and not w._export_futures: break
    assert s.exporter.calls
    open_(raw_b); open_(raw_a); open_(raw_b)                                             # switch, reopen, switch
    assert w._frame_key[1] == dir_b
    return w, store, appfiles, dir_a, tracked


def _check(app, tmp_path, monkeypatch):
    w, store, appfiles, dir_a, tracked = _sequence(app, tmp_path, monkeypatch)
    shown = warnings(monkeypatch); yes(monkeypatch)
    try:
        gc.collect(); pump(app, 50)
        assert len(tracked) == 12 and not [r for r in tracked if r() is not None], 'old frame arrays still referenced after switch'
        w.clear_all()
        assert shown == []
        assert store.model_output_bytes(dir_a) == 0 and appfiles.total_registered_bytes() == 0
        assert not (Path(dir_a) / 'view.npy').exists()
        assert store.probe(str(next(e.raw_path for e in appfiles.entries() if e.frame_dir == dir_a))).status == FrameStatus.CACHE_CLEARED
    finally: w.close()


def test_frame_switch_releases_previous_arrays_any_os(app, tmp_path, monkeypatch):
    _check(app, tmp_path, monkeypatch)


@pytest.mark.skipif(os.name != 'nt', reason='open memmap blocks deletion on Windows only')
def test_clear_all_after_frame_switch_windows_memmaps(app, tmp_path, monkeypatch):
    _check(app, tmp_path, monkeypatch)
