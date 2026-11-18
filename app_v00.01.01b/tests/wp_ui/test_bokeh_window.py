"""V0101B-W30: MainWindow wiring of bokeh protection (inset, Preview full, export). Offscreen, fake services."""
from __future__ import annotations

import dataclasses
import os
import threading
import time

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import numpy as np
import pytest
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMessageBox

from app.contracts.params import ExtParams
from app.tests.wp_ui.fakes import FakeArrays, FakeExporter, FakeGain, FakeRegion, services
from app.wp_ui.window import MainWindow


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


class BArrays(FakeArrays):
    bokeh = None   # a real FrameArrays always has the attribute


class RecRegion(FakeRegion):
    def __init__(self):
        super().__init__(); self.region_kw = []; self.full_kw = []

    def render_region(self, frame, mask, params, rect, cancel=None, **kw):
        self.region_kw.append(kw)
        return super().render_region(frame, mask, params, rect, cancel)

    def render_full(self, frame, mask, params, progress=None, cancel=None, **kw):
        self.full_kw.append((kw, frame.bokeh is not None))
        return super().render_full(frame, mask, params, progress, cancel)


class RecGain(FakeGain):
    def __init__(self):
        super().__init__(); self.kw = []; self.had_bokeh = []

    def gain_map(self, frame, mask, params, **kw):
        self.kw.append(kw); self.had_bokeh.append(frame.bokeh is not None)
        return super().gain_map(frame, mask, params)


class RecExporter(FakeExporter):
    def __init__(self):
        super().__init__(); self.names = []

    def default_filename(self, raw_stem, params, bokeh_protect=0.0):
        self.names.append(bokeh_protect)
        return super().default_filename(raw_stem, params)


def make(app, protect=0.75):
    s = dataclasses.replace(services(), region=RecRegion(), gain=RecGain(), exporter=RecExporter())
    gate = threading.Event(); loads = []; saves = []
    s.frames.load_bokeh = lambda d: (loads.append(d), gate.wait(3), None)[2]
    s.frames.save_bokeh = lambda d, b: saves.append((d, b.shape, b.dtype))
    s.frames.load_ext_params = lambda d: ExtParams(bokeh_protect=protect)
    w = MainWindow(s); w.resize(1100, 760); w.show(); app.processEvents()
    return w, s, gate, loads, saves


def wait_for(app, cond, timeout=6.0):
    end = time.time() + timeout
    while time.time() < end:
        app.processEvents(); QTest.qWait(20)
        if cond():
            return True
    return False


def test_protect_zero_renders_exactly_as_before(app):
    w, s, gate, loads, saves = make(app, protect=0.0)
    try:
        gate.set(); w.set_frame(BArrays(), 'frame.rw2', 'frame_dir')
        assert wait_for(app, lambda: s.region.region_kw)
        assert s.region.region_kw[0] == {} and loads == [] and 'bokeh' not in w.inset_view.badges   # no kwarg, no map work
        w.preview_full(); assert wait_for(app, lambda: s.region.full_kw)
        assert s.region.full_kw[0][0] == {}
    finally:
        w.close()


def test_inset_waits_with_busy_badge_then_renders_with_protection(app):
    w, s, gate, loads, saves = make(app)
    try:
        w.set_frame(BArrays(), 'frame.rw2', 'frame_dir')
        assert wait_for(app, lambda: loads)                  # old frame: the map is being computed
        assert w.inset_view.badges.get('bokeh') == 'Computing bokeh map...'
        QTest.qWait(150); app.processEvents()
        assert s.region.region_kw == []                      # never rendered with 0 while waiting
        gate.set()
        assert wait_for(app, lambda: s.region.region_kw)
        assert s.region.region_kw[-1] == {'bokeh_protect': 0.75} and 'bokeh' not in w.inset_view.badges
        assert len(saves) == 1 and saves[0][1] == (600, 400) and saves[0][2] == np.float16
        assert w.frame.bokeh is not None and len(loads) == 1
    finally:
        w.close()


def test_preview_full_and_export_wait_for_map_and_pass_protection(app, monkeypatch, tmp_path):
    w, s, gate, loads, saves = make(app)
    monkeypatch.setattr('app.wp_ui.window.QFileDialog.getSaveFileName', lambda *a, **k: (str(tmp_path / 'o.dng'), ''))
    monkeypatch.setattr(QMessageBox, 'information', lambda *a, **k: None)
    try:
        w.set_frame(BArrays(), 'frame.rw2', 'frame_dir')
        assert wait_for(app, lambda: loads)
        w.preview_full(); QTest.qWait(150); app.processEvents()
        assert s.region.full_kw == []                        # waits, does not skip
        gate.set()
        assert wait_for(app, lambda: s.region.full_kw)
        assert s.region.full_kw[0] == ({'bokeh_protect': 0.75}, True)
        w.export_current()
        assert wait_for(app, lambda: s.gain.kw and s.exporter.calls)
        assert wait_for(app, lambda: not w._service_futures)   # let the completion dialog fire while patched
        assert s.gain.kw[-1] == {'bokeh_protect': 0.75} and s.gain.had_bokeh[-1] and s.exporter.names == [0.75]
        assert s.exporter.calls[-1][0] == 'frame.rw2'
    finally:
        w.close()


def test_set_ext_params_marks_stale_and_rerenders(app):
    w, s, gate, loads, saves = make(app, protect=0.0)
    try:
        gate.set(); w.set_frame(BArrays(), 'frame.rw2', 'frame_dir')
        assert wait_for(app, lambda: s.region.region_kw)
        n = len(s.region.region_kw); w.set_ext_params(ExtParams(bokeh_protect=0.5))
        assert wait_for(app, lambda: len(s.region.region_kw) > n)
        assert s.region.region_kw[-1] == {'bokeh_protect': 0.5}
        n = len(s.region.region_kw); w.set_ext_params(ExtParams(bokeh_protect=0.0))
        assert wait_for(app, lambda: len(s.region.region_kw) > n) and s.region.region_kw[-1] == {}
    finally:
        w.close()
