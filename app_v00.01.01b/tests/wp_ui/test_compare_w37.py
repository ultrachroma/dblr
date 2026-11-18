"""V0101B-W37 acceptance (offscreen): compare with a history state or snapshot on the inset.
Original = unprocessed before side and no extra render; a saved state = one extra render with its params on the same rect;
changing params invalidates the compare cache; hold key shows the compare image and release restores; hold ignored in text
fields, on auto-repeat, and cleared on deactivate."""
from __future__ import annotations

import os

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from concurrent.futures import Future

import numpy as np
import pytest
from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import QApplication, QLineEdit

from app.tests.wp_ui.fakes import FakeArrays, services
from app.wp_ui.window import MainWindow


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


class SyncExecutor:
    """Runs each submitted render at once and returns a finished Future (region results are then polled by the test)."""

    def submit(self, fn, *args, **kwargs):
        future = Future()
        try:
            future.set_result(fn(*args, **kwargs))
        except Exception as exc:  # pragma: no cover - surfaces as a test failure through the result
            future.set_exception(exc)
        return future


def window_with_frame(app, shape=(1200, 1600)):
    w = MainWindow(services())
    w.resize(1100, 760)
    w.show()
    w.set_frame(FakeArrays(shape), 'x.rw2', 'x_dir')
    app.processEvents()
    w._region_executor = SyncExecutor()
    return w


def render_now(w):
    w._render_inset()
    w._poll_region_threads()


def add_state(w, label, **changes):
    params = dict(w._history_params())
    params.update(changes)
    w._param_history.record(label, params)
    w._refresh_history_panel()
    return params


def pick_compare(w, text):
    index = w.compare_combo.findText(text)
    assert index >= 0, text
    w.compare_combo.setCurrentIndex(index)
    w._poll_region_threads()  # the timer does this in the app; the sync executor finishes at once, so poll here


def key_event(kind, autorepeat=False):
    return QKeyEvent(kind, Qt.Key.Key_Backslash, Qt.KeyboardModifier.NoModifier, '', autorepeat)


@pytest.fixture
def focus(monkeypatch):
    """Control what the hold-key guard sees as focus and active window (offscreen has no real focus)."""
    state = {'focus': None, 'window': None}
    monkeypatch.setattr(QApplication, 'focusWidget', staticmethod(lambda: state['focus']))
    monkeypatch.setattr(QApplication, 'activeWindow', staticmethod(lambda: state['window']))
    return state


def test_original_selected_adds_no_compare_render(app):
    w = window_with_frame(app)
    try:
        render_now(w)
        assert w.compare_combo.currentIndex() == 0
        assert len(w.services.region.requests) == 1  # the main render only
        rect = w.services.region.requests[0][0]
        assert np.array_equal(w.inset_view.before, w.services.region.render_region(w.frame, w.mask, w.params, rect).before)
    finally:
        w.close()


def test_saved_state_before_side_is_render_with_its_params(app):
    w = window_with_frame(app)
    try:
        render_now(w)
        params = add_state(w, 'Overall 37', overall_amount=0.37)
        pick_compare(w, 'Overall 37')
        app.processEvents()
        compare_calls = [r for r in w.services.region.requests if r[1].overall_amount == pytest.approx(0.37)]
        assert len(compare_calls) == 1  # exactly one extra render with the saved state's params
        rect, used, _ = compare_calls[0]
        assert params['overall_amount'] == pytest.approx(0.37)
        expected = w.services.region.render_region(w.frame, w.mask, used, rect)
        assert np.array_equal(w.inset_view.before, expected.after)  # split before side = compare state's processed image
    finally:
        w.close()


def test_changing_params_invalidates_compare_cache(app):
    w = window_with_frame(app)
    try:
        render_now(w)
        add_state(w, 'Overall 37', overall_amount=0.37)
        pick_compare(w, 'Overall 37')
        app.processEvents()
        before_count = len(w.services.region.requests)
        w._request_render()
        render_now(w)
        assert len(w.services.region.requests) == before_count + 2  # main render and a fresh compare render
    finally:
        w.close()


def test_compare_render_is_not_repeated_for_the_same_request(app):
    w = window_with_frame(app)
    try:
        render_now(w)
        add_state(w, 'Overall 37', overall_amount=0.37)
        pick_compare(w, 'Overall 37')
        app.processEvents()
        count = len(w.services.region.requests)
        w._ensure_compare(); w._ensure_compare()
        assert len(w.services.region.requests) == count
    finally:
        w.close()


def test_hold_key_shows_compare_image_and_release_restores(app, focus):
    w = window_with_frame(app)
    try:
        focus['window'] = w
        render_now(w)
        add_state(w, 'Overall 37', overall_amount=0.37)
        pick_compare(w, 'Overall 37')
        app.processEvents()
        split_after = w.inset_view.after
        assert split_after is not None
        QApplication.sendEvent(w, key_event(QEvent.Type.KeyPress))
        assert w._compare_hold is True
        assert w.inset_view.after is None
        QApplication.sendEvent(w, key_event(QEvent.Type.KeyRelease))
        assert w._compare_hold is False
        assert w.inset_view.after is not None
    finally:
        w.close()


def test_hold_ignored_while_text_field_has_focus(app, focus):
    w = window_with_frame(app)
    field = QLineEdit()
    try:
        focus['window'] = w; focus['focus'] = field
        render_now(w)
        add_state(w, 'Overall 37', overall_amount=0.37)
        pick_compare(w, 'Overall 37')
        QApplication.sendEvent(w, key_event(QEvent.Type.KeyPress))
        assert w._compare_hold is False
    finally:
        field.deleteLater(); w.close()


def test_auto_repeat_does_not_toggle(app, focus):
    w = window_with_frame(app)
    try:
        focus['window'] = w
        render_now(w)
        add_state(w, 'Overall 37', overall_amount=0.37)
        pick_compare(w, 'Overall 37')
        QApplication.sendEvent(w, key_event(QEvent.Type.KeyPress, autorepeat=True))
        assert w._compare_hold is False
    finally:
        w.close()


def test_deactivate_clears_hold(app, focus):
    w = window_with_frame(app)
    try:
        focus['window'] = w
        render_now(w)
        add_state(w, 'Overall 37', overall_amount=0.37)
        pick_compare(w, 'Overall 37')
        QApplication.sendEvent(w, key_event(QEvent.Type.KeyPress))
        assert w._compare_hold is True
        app.applicationStateChanged.emit(Qt.ApplicationState.ApplicationInactive)
        assert w._compare_hold is False
    finally:
        w.close()


def test_compare_image_of_another_rect_is_not_paired_with_older_main_image(app):
    """V0101B-W37-V: pan -> the compare render of the new rect may land before the main render of that rect; the old main image must not be mixed with it."""
    from app.contracts.params import Rect
    w = window_with_frame(app)
    try:
        render_now(w)
        add_state(w, 'Overall 37', overall_amount=0.37)
        pick_compare(w, 'Overall 37')
        app.processEvents()
        gen, key, image, rect = w._compare_cache
        assert w._inset_last[0] == rect
        w._compare_cache = (gen, key, image, Rect(rect.x + 7, rect.y, rect.w, rect.h))  # compare image belongs to another position
        calls = []
        real = w.inset_view.set_images
        w.inset_view.set_images = lambda before, after=None, **kw: (calls.append(before), real(before, after, **kw))[1]
        w._compose_inset()
        assert calls and calls[-1] is w._inset_last[1]  # shows the main render's own before side, not the foreign compare image
    finally:
        w.close()
