"""V0101B-W33: Protect bokeh slider, Show bokeh map overlay, ext sidecar round-trip (S6 UI)."""
from __future__ import annotations

import os

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMessageBox

from app.contracts.params import ExtParams, V1_EXT_PARAMS
from app.tests.wp_ui.fakes import FakeAppFiles, FakeArrays, services
from app.wp_ui import canvas as canvas_module
from app.wp_ui import window as window_module
from app.wp_ui.controls import AMOUNT_KEYS
from app.wp_ui.window import MainWindow


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


class ExtFrames:
    """Stands in for the frame store's ext sidecar API (W25)."""
    def __init__(self):
        self.store = {}
        self.saves = 0

    def load_ext_params(self, frame_dir):
        if frame_dir in self.store:
            return self.store[frame_dir]
        return V1_EXT_PARAMS

    def save_ext_params(self, frame_dir, ext):
        self.saves += 1
        self.store[frame_dir] = ext
        Path(frame_dir, 'settings_ext.json').write_text('{}', encoding='utf-8')  # real store writes the file: marks the frame as not new

    def save_settings(self, frame_dir, settings):
        pass

    def frame_dir_for(self, raw_path):
        return raw_path


class ExtAppFiles(FakeAppFiles):
    def __init__(self):
        super().__init__(); self.ext_prefs = ExtParams()

    def load_ext_preferences(self):
        return self.ext_prefs

    def save_ext_preferences(self, ext):
        self.ext_prefs = ext


def make_services(frames=None, files=None):
    s = services()
    s.frames = frames or ExtFrames()
    s.appfiles = files or ExtAppFiles()
    return s


def window(app, s):
    w = MainWindow(s); w.resize(1100, 760); w.show(); app.processEvents(); return w


def new_frame_dir(tmp_path, name='new'):
    d = tmp_path / name; d.mkdir(); return str(d)


def v1_frame_dir(tmp_path, name='v1'):
    d = tmp_path / name; d.mkdir(); (d / 'settings.json').write_text('{"schema": "deblur.settings"}', encoding='utf-8'); return str(d)


def open_frame(w, frame_dir, bokeh=None):
    frame = FakeArrays()
    if bokeh is not None:
        frame.bokeh = np.full(frame.view.shape[:2], bokeh, np.float16)
    w.set_frame(frame, 'frame.rw2', frame_dir); app_wait(w)
    return frame


def app_wait(w):
    QApplication.processEvents()


# --- slider, defaults ---------------------------------------------------------------------

def test_slider_exists_and_new_frame_defaults_to_075(app, tmp_path):
    w = window(app, make_services())
    try:
        open_frame(w, new_frame_dir(tmp_path))
        assert w.bokeh_slider.value() == 750
        assert abs(w.ext_params.bokeh_protect - 0.75) < 1e-9
    finally: w.close()


def test_v1_frame_defaults_to_zero(app, tmp_path):
    w = window(app, make_services())
    try:
        open_frame(w, v1_frame_dir(tmp_path))
        assert w.bokeh_slider.value() == 0
        assert w.ext_params.bokeh_protect == 0.0
    finally: w.close()


def test_new_frame_gets_default_written_to_sidecar_store(app, tmp_path):
    frames = ExtFrames(); s = make_services(frames=frames)
    w = window(app, s)
    try:
        d = new_frame_dir(tmp_path)
        open_frame(w, d)
        assert frames.store[d].bokeh_protect == 0.75
    finally: w.close()


# --- moving, resetting, round-trip --------------------------------------------------------

def test_moving_slider_saves_and_rerenders(app, tmp_path):
    frames = ExtFrames(); w = window(app, make_services(frames=frames))
    try:
        d = new_frame_dir(tmp_path); open_frame(w, d)
        gen = w._render_generation
        w.bokeh_slider.setValue(500)
        assert w.ext_params.bokeh_protect == pytest.approx(0.5)
        assert frames.store[d].bokeh_protect == pytest.approx(0.5)
        assert w._render_generation > gen
    finally: w.close()


def test_double_click_resets_to_075(app, tmp_path):
    w = window(app, make_services())
    try:
        open_frame(w, new_frame_dir(tmp_path))
        w.bokeh_slider.setValue(100)
        QTest.mouseDClick(w.bokeh_slider, Qt.MouseButton.LeftButton)
        app_wait(w)
        assert w.bokeh_slider.value() == 750
    finally: w.close()


def test_reset_amounts_resets_bokeh(app, tmp_path):
    w = window(app, make_services())
    try:
        open_frame(w, new_frame_dir(tmp_path))
        assert 'bokeh_protect' in AMOUNT_KEYS
        w.bokeh_slider.setValue(100)
        w._reset_keys(AMOUNT_KEYS)
        assert w.bokeh_slider.value() == 750
    finally: w.close()


def test_bokeh_value_round_trips_through_sidecar(app, tmp_path):
    frames = ExtFrames(); files = ExtAppFiles(); s = make_services(frames=frames, files=files)
    w = window(app, s)
    d = new_frame_dir(tmp_path)
    try:
        open_frame(w, d)
        w.bokeh_slider.setValue(300)
    finally: w.close()
    w2 = window(app, s)
    try:
        open_frame(w2, d)
        assert w2.bokeh_slider.value() == 300
    finally: w2.close()


def test_settings_json_unchanged_by_bokeh_change(app, tmp_path):
    w = window(app, make_services())
    d = v1_frame_dir(tmp_path)
    before = (Path(d) / 'settings.json').read_bytes()
    try:
        open_frame(w, d)
        w.bokeh_slider.setValue(400)
    finally: w.close()
    assert (Path(d) / 'settings.json').read_bytes() == before


def test_tooltip_contains_default_and_range(app, tmp_path):
    w = window(app, make_services())
    try:
        open_frame(w, new_frame_dir(tmp_path))
        tip = w.bokeh_slider.toolTip() + ' ' + w.bokeh_slider.parent().toolTip() if w.bokeh_slider.parent() else w.bokeh_slider.toolTip()
        assert '0.75' in tip and '0.00' in tip and '1.00' in tip
    finally: w.close()


def test_save_as_my_default_stores_bokeh_for_new_frames(app, tmp_path):
    files = ExtAppFiles(); w = window(app, make_services(files=files))
    try:
        open_frame(w, new_frame_dir(tmp_path))
        w.bokeh_slider.setValue(200)
        w._save_default_keys(AMOUNT_KEYS)
        assert files.ext_prefs.bokeh_protect == pytest.approx(0.2)
    finally: w.close()


# --- Show bokeh map overlay ---------------------------------------------------------------

def test_bokeh_overlay_off_by_default(app, tmp_path):
    w = window(app, make_services())
    try:
        open_frame(w, new_frame_dir(tmp_path), bokeh=0.5)
        assert not w.show_bokeh_check.isChecked()
        assert w.inset_view.bokeh is None and w.full_view.bokeh is None
    finally: w.close()


def test_bokeh_overlay_on_tints_inset_and_full(app, tmp_path):
    frames = ExtFrames(); w = window(app, make_services(frames=frames))
    try:
        d = new_frame_dir(tmp_path); open_frame(w, d, bokeh=0.5)
        w.show_bokeh_check.setChecked(True); app_wait(w)
        assert w.inset_view.bokeh is not None and float(np.max(w.inset_view.bokeh)) == pytest.approx(0.5, abs=1e-3)
        assert w.full_view.bokeh is not None
        assert frames.store[d].show_bokeh is True
    finally: w.close()


def test_bokeh_overlay_off_removes_tint(app, tmp_path):
    w = window(app, make_services())
    try:
        open_frame(w, new_frame_dir(tmp_path), bokeh=0.5)
        w.show_bokeh_check.setChecked(True); w.show_bokeh_check.setChecked(False)
        assert w.inset_view.bokeh is None and w.full_view.bokeh is None
    finally: w.close()


def test_tint_is_blend_of_red_and_image_by_b():
    img = np.array([[[40, 120, 200]]], np.uint8)  # one RGB pixel (H=1, W=1)
    for b in (0.0, 0.25, 0.5, 0.75, 1.0):
        out = canvas_module.bokeh_blend(img, np.array([[b]], np.float32))
        expect = img[0, 0].astype(np.float32) * (1 - b) + np.array([255, 0, 0], np.float32) * b
        assert np.allclose(out[0, 0], expect, atol=1.0), (b, out, expect)


# --- W33-V regressions: the tint must follow the rendered crop and the Preview full image ----------------

def test_inset_tint_follows_rendered_region_after_pan(app, tmp_path):
    from types import SimpleNamespace
    from app.contracts.params import Rect
    w = window(app, make_services())
    try:
        frame = FakeArrays(shape=(1400, 2000))
        frame.bokeh = np.tile(np.linspace(0, 1, 2000, dtype=np.float16), (1400, 1))  # b varies with x
        w.set_frame(frame, 'frame.rw2', new_frame_dir(tmp_path)); app_wait(w)
        w.show_bokeh_check.setChecked(True)
        rect = Rect(700, 100, 1024, 1024)
        before = np.zeros((1024, 1024, 3), np.float32)
        w._render_generation += 1
        w._region_completed(w._render_generation, SimpleNamespace(rect=rect, before=before, after=before))
        assert np.array_equal(np.asarray(w.inset_view.bokeh), np.asarray(frame.bokeh[100:1124, 700:1724]))
    finally: w.close()


def test_full_frame_tint_appears_after_preview_full_completes(app, tmp_path):
    from types import SimpleNamespace
    w = window(app, make_services())
    try:
        open_frame(w, new_frame_dir(tmp_path), bokeh=0.5)
        w.show_bokeh_check.setChecked(True)
        img = np.zeros((300, 200, 3), np.float32)
        w.full_view.set_images(None); w.full_view.set_bokeh(None)
        w._preview_generation += 1
        w._preview_completed((w._preview_generation, w._frame_key, SimpleNamespace(before=img, after=img)))
        assert w.full_view.bokeh is not None and w.full_view.bokeh.shape == (300, 200)
    finally: w.close()


def test_bokeh_tint_not_hidden_by_hide_mask_overlay(app, tmp_path):
    w = window(app, make_services())
    try:
        open_frame(w, new_frame_dir(tmp_path), bokeh=0.5)
        w.show_bokeh_check.setChecked(True); w.overlay_hide.setChecked(True)
        assert w.inset_view.bokeh is not None  # tint state is independent of the mask overlay hide flag
        assert w.inset_view.overlay_hidden is True
    finally: w.close()
