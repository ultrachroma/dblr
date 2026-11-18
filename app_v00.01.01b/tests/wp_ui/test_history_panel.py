"""V0101B-W35 acceptance: History panel (S9, note 38). Offscreen, fake services, no GPU."""
from __future__ import annotations

import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from dataclasses import replace

import pytest
from PySide6.QtWidgets import QApplication

from app.tests.wp_ui.fakes import FakeArrays, services
from app.wp_history.param_history import HISTORY_CAP
from app.wp_ui.window import HISTORY_FILE, MainWindow


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


def _window(app, frame_dir, **kw):
    w = MainWindow(services(**kw)); w.resize(1100, 700); w.show(); app.processEvents()
    w.raw_path = 'C:/raw/demo.rw2'
    w.set_frame(FakeArrays(), 'C:/raw/demo.rw2', str(frame_dir))
    return w


def _move_and_release(w, value):
    w.sliders['detail_sigma_px'].setValue(round(value * 1000)); w._slider_released()


def test_release_adds_one_labelled_step(app, tmp_path):
    w = _window(app, tmp_path)
    try:
        before = len(w._param_history.entries)
        _move_and_release(w, 60.0)
        assert len(w._param_history.entries) == before + 1
        assert 'Detail sigma px' in w._param_history.entries[-1].label
    finally:
        w.close()


def test_three_quick_moves_then_release_is_one_step(app, tmp_path):
    w = _window(app, tmp_path)
    try:
        before = len(w._param_history.entries)
        for v in (50.0, 55.0, 60.0):
            w.sliders['detail_sigma_px'].setValue(round(v * 1000))
        w._slider_released()
        assert len(w._param_history.entries) == before + 1
        assert w._param_history.entries[-1].params['detail_sigma_px'] == 60.0
    finally:
        w.close()


def test_click_step_restores_params_and_appends_restored_step(app, tmp_path):
    w = _window(app, tmp_path)
    try:
        _move_and_release(w, 60.0)
        _move_and_release(w, 70.0)
        target = w._param_history.entries[-2].params  # the 60.0 step
        w.history_panel.restore_requested.emit(len(w._param_history.entries) - 2)
        assert asdict_subset(w.params) == {k: v for k, v in target.items() if k != 'bokeh_protect'}
        assert w._param_history.entries[-1].label.startswith('Restored:')
    finally:
        w.close()


def test_bokeh_slider_step_and_restore(app, tmp_path):
    w = _window(app, tmp_path)
    try:
        w.bokeh_slider.setValue(300); w._slider_released()
        w.bokeh_slider.setValue(900); w._slider_released()
        idx = next(i for i, e in enumerate(w._param_history.entries) if e.params.get('bokeh_protect') == 0.3)
        assert 'bokeh' in w._param_history.entries[idx].label.lower()
        w.history_panel.restore_requested.emit(idx)
        assert abs(w.ext_params.bokeh_protect - 0.3) < 1e-9
        assert w.bokeh_slider.value() == 300
        assert w._param_history.entries[-1].label.startswith('Restored:')
    finally:
        w.close()


def asdict_subset(params):
    from dataclasses import asdict
    return asdict(params)


def test_snapshot_survives_further_steps(app, tmp_path):
    w = _window(app, tmp_path)
    try:
        w._param_history.snapshot('keep me', w._history_params())
        for i in range(250):
            w.params = replace(w.params, detail_sigma_px=float(10 + i))
            w.record_history()
        assert any(e.snapshot == 'keep me' for e in w._param_history.entries)
        assert sum(1 for e in w._param_history.entries if e.snapshot is None) == HISTORY_CAP
    finally:
        w.close()


def test_reopen_restores_list(app, tmp_path):
    w = _window(app, tmp_path)
    _move_and_release(w, 60.0)
    _move_and_release(w, 70.0)
    w._history_flush(); n = len(w._param_history.entries); w.close()
    assert os.path.exists(os.path.join(tmp_path, HISTORY_FILE))
    w2 = _window(app, tmp_path)
    try:
        assert len(w2._param_history.entries) == n
    finally:
        w2.close()


def test_corrupt_sidecar_gives_empty_list(app, tmp_path):
    (tmp_path / HISTORY_FILE).write_text('{not json', encoding='utf-8')
    w = _window(app, tmp_path)
    try:
        assert w._param_history.entries == []
        assert not w.history_panel.empty.isHidden()
        assert w.history_panel.list.isHidden()
    finally:
        w.close()


def test_panel_does_not_touch_mask(app, tmp_path):
    w = _window(app, tmp_path)
    try:
        _move_and_release(w, 60.0)
        assert w.services.mask.patch_calls == []
        assert w.services.mask.patches == []
    finally:
        w.close()

