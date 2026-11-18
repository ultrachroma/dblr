"""V0101B-W47: D3 face boxes clipped to the image, D4 stale conflict text cleared on frame change, D5 window geometry per monitor."""
from __future__ import annotations

import json
import os

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import numpy as np
import pytest
from PySide6.QtCore import QRect, Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QApplication, QMessageBox

from app.contracts.frames import FrameProbe, FrameStatus
from app.tests.wp_ui.fakes import FakeFrames, services
from app.wp_appfiles.store import AppFilesImpl
from app.wp_ui import canvas as C
from app.wp_ui.theme import T
from app.wp_ui.window import MainWindow


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


# ---- D3
def _canvas_small():
    c = C.ImageCanvas(); c.resize(400, 300)
    c.set_images(np.zeros((100, 200, 3), np.float32), origin=(0, 0)); c.set_center((100.0, 50.0)); c.set_scale_percent(50)
    return c


def _px(img, x, y):
    return img.pixelColor(int(round(x)), int(round(y)))


def test_face_box_not_drawn_outside_image(app):
    c = _canvas_small()
    c.set_face_boxes([((-40, -30, 80, 60), True)])  # left and top edges lie in the margin
    img = c.grab().toImage()
    lx, _ = c.image_to_view(-40, 0); _, ty = c.image_to_view(0, -30)
    cx, cy = c.image_to_view(40, 20)
    bg = img.pixelColor(2, 2)
    assert _px(img, lx, cy) == bg and _px(img, cx, ty) == bg  # margin untouched
    rx, _ = c.image_to_view(80, 0); by = c.image_to_view(0, 60)[1]
    assert _px(img, rx, cy).red() > 200 and _px(img, rx, cy).blue() < 80  # right edge inside the image is still yellow
    assert _px(img, cx, by).red() > 200 and _px(img, cx, by).blue() < 80


def test_face_box_inside_image_still_drawn(app):
    c = _canvas_small(); c.set_face_boxes([((20, 10, 60, 40), True)])
    img = c.grab().toImage(); x, y = c.image_to_view(20, 25)
    assert _px(img, x, y).red() > 200 and _px(img, x, y).blue() < 80


# ---- D4
class ForeignFrames(FakeFrames):
    foreign = True

    def probe(self, raw_path):
        if self.foreign:
            return FrameProbe(FrameStatus.UNWRITABLE, raw_path, r'C:\cache\x_deblur', details=['Frame folder belongs to other.RW2'])
        return super().probe(raw_path)


@pytest.fixture
def win(app, monkeypatch):
    monkeypatch.setattr(QMessageBox, 'exec', lambda self: 0)
    w = MainWindow(services()); w.resize(1100, 760); w.show(); w.services.frames = ForeignFrames(); app.processEvents()
    yield w


def test_conflict_text_cleared_when_next_frame_opens(win, app, monkeypatch):
    assert win._open_raw_path('a.RW2') is False
    assert 'belongs to' in win.info_label.text() or win.info_label.text()
    win.services.frames.foreign = False
    win._open_raw_path('b.RW2')
    assert win.info_label.text() == ''


def test_conflict_text_cleared_when_same_frame_opens_after_resolve(win, app):
    win._open_raw_path('a.RW2'); assert win.info_label.text()
    win.services.frames.foreign = False
    win._open_raw_path('a.RW2')
    assert win.info_label.text() == ''


# ---- D5
def _entry_screen():
    sc = QGuiApplication.primaryScreen()
    return sc, MainWindow._screen_key(sc), sc.availableGeometry()


def _store(tmp_path):
    return AppFilesImpl(str(tmp_path))


def _win_with(app, af):
    s = services(); s.appfiles.load_window_geometry = af.load_window_geometry; s.appfiles.save_window_geometry = af.save_window_geometry
    return s


def test_store_roundtrip_and_keeps_preferences_file_untouched(tmp_path):
    af = _store(tmp_path); assert af.load_window_geometry() == {}
    af.save_window_geometry({'last': 'k', 'screens': {'k': {'x': 1, 'y': 2, 'w': 3, 'h': 4, 'maximized': False}}})
    assert af.load_window_geometry()['screens']['k']['w'] == 3
    assert not (tmp_path / 'preferences.json').exists()
    (tmp_path / 'window_geometry.json').write_text('{bad', encoding='utf-8'); assert af.load_window_geometry() == {}


def test_saved_geometry_restored_on_next_launch(app, tmp_path):
    af = _store(tmp_path); sc, key, avail = _entry_screen()
    w = MainWindow(_win_with(app, af)); w.setGeometry(QRect(avail.x() + 30, avail.y() + 20, 1234, 777)); w.show(); app.processEvents()
    w._save_window_geometry(); w._closing = True; w.close()
    w2 = MainWindow(_win_with(app, af)); w2.show(); app.processEvents()
    assert (w2.width(), w2.height()) == (max(w2.minimumWidth(), min(1234, avail.width())), max(w2.minimumHeight(), min(777, avail.height())))  # offscreen screen is small: clamp is part of the contract


def test_maximized_state_restored(app, tmp_path):
    af = _store(tmp_path); sc, key, avail = _entry_screen()
    af.save_window_geometry({'last': key, 'screens': {key: {'x': avail.x(), 'y': avail.y(), 'w': 1300, 'h': 800, 'maximized': True}}})
    w = MainWindow(_win_with(app, af)); assert w.windowState() & Qt.WindowState.WindowMaximized


def test_offscreen_saved_position_falls_back_onto_screen(app, tmp_path):
    af = _store(tmp_path); sc, key, avail = _entry_screen()
    af.save_window_geometry({'last': key, 'screens': {key: {'x': avail.x() + 90000, 'y': avail.y() - 70000, 'w': 1300, 'h': 800, 'maximized': False}}})
    w = MainWindow(_win_with(app, af))
    assert w.geometry().intersected(avail).width() >= 100 and w.geometry().intersected(avail).height() >= 100


def test_unknown_monitor_uses_default_geometry(app, tmp_path):
    af = _store(tmp_path)
    af.save_window_geometry({'last': 'gone|1x1@0,0', 'screens': {'gone|1x1@0,0': {'x': 0, 'y': 0, 'w': 1111, 'h': 900, 'maximized': True}}})
    w = MainWindow(_win_with(app, af))
    assert (w.width(), w.height()) == (1500, 900) and not (w.windowState() & Qt.WindowState.WindowMaximized)


def test_oversize_saved_size_clamped_to_screen(app, tmp_path):
    af = _store(tmp_path); sc, key, avail = _entry_screen()
    af.save_window_geometry({'last': key, 'screens': {key: {'x': avail.x(), 'y': avail.y(), 'w': 99999, 'h': 99999, 'maximized': False}}})
    w = MainWindow(_win_with(app, af))
    assert w.width() <= max(avail.width(), w.minimumWidth()) and w.height() <= max(avail.height(), w.minimumHeight())


def test_exit_writes_geometry_for_current_monitor(app, tmp_path):
    af = _store(tmp_path); w = MainWindow(_win_with(app, af)); w.show(); app.processEvents()
    w._exit_now(); data = json.loads((tmp_path / 'window_geometry.json').read_text(encoding='utf-8'))
    assert data['last'] in data['screens'] and data['screens'][data['last']]['maximized'] is False
