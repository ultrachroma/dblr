"""V0101B-W44: maximize on a very wide (5120x2160) or portrait (2160x3840) monitor. The inset image must cover the pane as designed
(fit, centered), nothing stale may remain, and a settled resize repaints the whole window once."""
import os

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import time

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from app.tests.wp_ui.fakes import FakeArrays, services
from app.wp_ui import window as window_module
from app.wp_ui.window import MainWindow


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


def settle(app, w, seconds=.25):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        w._poll_region_threads(); app.processEvents(); time.sleep(.01)


def make(app):
    w = MainWindow(services()); w.show(); w.set_frame(FakeArrays((3000, 4000)), 'x.rw2', 'x_dir'); app.processEvents(); return w


def painted_extent(view):
    """Columns/rows of the grabbed canvas that differ from its background."""
    img = view.grab().toImage()
    a = np.frombuffer(img.constBits(), np.uint8).reshape(img.height(), img.bytesPerLine() // 4, 4)[:, :img.width(), :3].astype(int)
    changed = np.abs(a - a[0, 0]).sum(2) > 6
    cols = np.where(changed.any(0))[0]; rows = np.where(changed.any(1))[0]
    return cols.min(), cols.max(), rows.min(), rows.max()


@pytest.mark.parametrize('size', [(5120, 2160), (2160, 3840), (1500, 900)])
def test_inset_image_covers_the_pane_fit_and_centered_after_resize(app, size):
    w = make(app)
    try:
        w.resize(*size); settle(app, w); w._render_inset(); settle(app, w)
        v = w.inset_view
        assert v.before is not None
        x0, x1, y0, y1 = painted_extent(v)
        t = v._target
        # design: the square inset image is fitted to the shorter pane side and centered on the other (zoom 1 = fit)
        assert v.zoom == pytest.approx(1.0)
        assert t.width() == pytest.approx(t.height()) and max(t.width(), t.height()) == pytest.approx(min(v.width(), v.height()) * 1.0, abs=1)
        assert abs((t.left() + t.right()) / 2 - v.width() / 2) <= 1 and abs((t.top() + t.bottom()) / 2 - v.height() / 2) <= 1
        assert (x0, x1) == (int(t.left()), int(t.right()) - 1) or abs(x0 - t.left()) <= 2 and abs(x1 - t.right()) <= 2
        assert abs(y0 - t.top()) <= 2 and abs(y1 - t.bottom()) <= 2
    finally:
        w.close()


@pytest.mark.parametrize('size', [(5120, 2160), (2160, 3840)])
def test_panes_follow_window_size(app, size):
    w = make(app)
    try:
        w.resize(*size); settle(app, w)
        assert w.inset_view.width() > 0.3 * size[0] / 2 or size[0] < size[1]
        assert w.inset_dock.width() >= w.inset_view.width() and w.inset_dock.height() >= w.inset_view.height()
        assert w.full_view.width() == w.inset_view.width()
    finally:
        w.close()


def test_canvas_resize_requests_full_repaint(app):
    w = make(app); calls = []
    try:
        real = w.inset_view.update
        w.inset_view.update = lambda *a: (calls.append(a), real(*a))[1]
        w.resize(w.width() + 300, w.height() + 100); app.processEvents()
        assert calls  # full-widget update() with no region
        assert any(a == () for a in calls)
    finally:
        w.close()


def test_settled_resize_repaints_the_whole_window_once(app, monkeypatch):
    w = make(app); count = []
    try:
        settle(app, w)
        real = MainWindow._repaint_after_resize
        monkeypatch.setattr(MainWindow, '_repaint_after_resize', lambda self: (count.append(1), real(self))[1])
        for size in ((1700, 950), (2600, 1300), (5120, 2160)):  # a maximize arrives as many resizes
            w.resize(*size)
        assert count == []  # debounced: nothing yet
        settle(app, w, .3)
        assert count == [1]
    finally:
        w.close()
