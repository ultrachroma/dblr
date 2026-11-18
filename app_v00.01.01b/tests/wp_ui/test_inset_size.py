"""V0101B-W21 acceptance (offscreen): "Inset area" drives the inset render rect and the navigator white box;
default 1024 unchanged; clamp to the image short side; the value is saved with the frame."""
from __future__ import annotations

import os

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import pytest
from PySide6.QtWidgets import QApplication

from app.tests.wp_ui.fakes import FakeArrays, services
from app.wp_ui.window import MainWindow


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


def window_with_frame(app, shape=(1200, 1600)):
    w = MainWindow(services())
    w.resize(1100, 760)
    w.show()
    w.set_frame(FakeArrays(shape), 'x.rw2', 'x_dir')
    app.processEvents()
    return w


def captured_rect(w, monkeypatch):
    seen = []
    monkeypatch.setattr(w._region_executor, 'submit', lambda fn, *a, **k: seen.append(a[3]) or None)
    w._render_inset()
    return seen[-1]


def test_default_inset_is_1024(app, monkeypatch):
    w = window_with_frame(app)
    try:
        assert w.inset_side_px == 1024
        rect = captured_rect(w, monkeypatch)
        assert (rect.w, rect.h) == (1024, 1024)
    finally:
        w.close()


def test_512_changes_render_rect_and_navigator_box(app, monkeypatch):
    w = window_with_frame(app)
    try:
        w._set_inset_side(512)
        rect = captured_rect(w, monkeypatch)
        assert (rect.w, rect.h) == (512, 512)
        assert (w.navigator.viewport_rect.w, w.navigator.viewport_rect.h) == (512, 512)
    finally:
        w.close()


def test_value_clamps_to_short_side_and_range(app, monkeypatch):
    w = window_with_frame(app, shape=(600, 400))
    try:
        w._set_inset_side(2048)
        assert w.inset_side_px == 2048                     # stored value keeps what was asked
        rect = captured_rect(w, monkeypatch)
        assert (rect.w, rect.h) == (400, 400)              # but render clamps to the short side
        w._set_inset_side(10)
        assert w.inset_side_px == 256                      # range clamp
    finally:
        w.close()


def test_side_saved_in_settings_ext_and_other_ext_fields_kept(app):
    from dataclasses import replace
    from app.contracts.params import ExtParams
    w = window_with_frame(app)
    try:
        frames = w.services.frames
        fd = frames.frame_dir_for(w.raw_path)
        frames.save_ext_params(fd, ExtParams(bokeh_protect=0.4))  # some existing ext data
        w._set_inset_side(1536)
        saved = frames.load_ext_params(fd)
        assert saved.inset_side_px == 1536
        assert saved.bokeh_protect == 0.4                          # other ext fields preserved
    finally:
        w.close()


def test_viewport_block_unchanged_by_inset(app, monkeypatch):
    w = window_with_frame(app)
    try:
        saved = []
        monkeypatch.setattr(w.services.frames, 'save_settings', lambda d, s: saved.append(s))
        w._set_inset_side(512)
        w._save_settings()
        assert saved and not hasattr(saved[-1].viewports, 'inset_side_px')
    finally:
        w.close()
