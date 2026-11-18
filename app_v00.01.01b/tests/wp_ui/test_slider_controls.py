"""V0101B-W09 acceptance: click-to-jump sliders, double-click reset (slider or name label),
per-section reset buttons, section captions. Notes 10, 13, 18, 33, 34 (offscreen, no GPU)."""
from __future__ import annotations

import os
from dataclasses import asdict

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import pytest
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLabel, QPushButton

from app.contracts.params import GainParams
from app.tests.wp_ui.fakes import services
from app.wp_ui.window import MainWindow


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


def window(app):
    w = MainWindow(services())
    w.resize(1100, 760)
    w.show()
    for c in w.adjust_controls:  # controls are disabled until a frame is open; enable them for interaction tests
        c.setEnabled(True)
    app.processEvents()
    return w


def label(w, text):
    return next(lbl for lbl in w.findChildren(QLabel) if lbl.text() == text)


def button(w, text):
    return next(b for b in w.findChildren(QPushButton) if b.text() == text)


def dclick(widget, pos=None):
    """Send a real MouseButtonDblClick (QTest.mouseDClick only sends presses here, so the reset path never fires)."""
    pos = pos or QPoint(widget.width() // 2, widget.height() // 2)
    ev = QMouseEvent(QEvent.Type.MouseButtonDblClick, QPointF(pos), QPointF(widget.mapToGlobal(pos)),
                     Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
    QApplication.sendEvent(widget, ev)


def frac(slider):
    return (slider.value() - slider.minimum()) / (slider.maximum() - slider.minimum())


def test_click_on_track_jumps_to_position_not_single_step(app):
    w = window(app)
    try:
        for name in ('detail_sigma_px', 'overall_amount'):
            s = w.sliders[name]
            s.setValue(s.minimum())
            QTest.mouseClick(s, Qt.MouseButton.LeftButton, pos=QPoint(round(s.width() * 0.75), s.height() // 2))
            app.processEvents()
            assert abs(frac(s) - 0.75) < 0.05, name
            QTest.mouseClick(s, Qt.MouseButton.LeftButton, pos=QPoint(round(s.width() * 0.25), s.height() // 2))
            app.processEvents()
            assert abs(frac(s) - 0.25) < 0.05, name
        ov = w.overlay_opacity
        QTest.mouseClick(ov, Qt.MouseButton.LeftButton, pos=QPoint(round(ov.width() * 0.75), ov.height() // 2))
        app.processEvents()
        assert abs(frac(ov) - 0.75) < 0.05
    finally:
        w.close()


def test_label_double_click_resets_only_that_control(app):
    w = window(app)
    try:
        defaults = GainParams()
        w.sliders['overall_amount'].setValue(300)
        w.sliders['detail_sigma_px'].setValue(round(80 * 1000))
        dclick(label(w, 'Detail scale'))
        app.processEvents()
        assert w.sliders['detail_sigma_px'].value() == round(defaults.detail_sigma_px * 1000)
        assert w.sliders['overall_amount'].value() == 300
        assert w.params.overall_amount == pytest.approx(0.3)
        assert w.params.detail_sigma_px == pytest.approx(defaults.detail_sigma_px)
    finally:
        w.close()


def test_slider_double_click_resets_only_that_control(app):
    w = window(app)
    try:
        defaults = GainParams()
        s = w.sliders['gain_cap']
        w.sliders['overall_amount'].setValue(300)
        s.setValue(round(6.0 * 1000))
        dclick(s)
        app.processEvents()
        assert s.value() == round(defaults.gain_cap * 1000)
        assert w.sliders['overall_amount'].value() == 300
    finally:
        w.close()


MOVED = {
    'overall_amount': 0.5, 'face_amount': 0.4,
    'detail_sigma_px': 90.0, 'gain_cap': 5.0,
    'highlight_fade_start': 0.6, 'highlight_fade_end': 0.9,
    'shadow_fade_start': 0.05, 'shadow_fade_end': 0.3,
}


@pytest.mark.parametrize('text,keys', [
    ('Reset amounts', ('overall_amount', 'face_amount')),
    ('Reset detail', ('detail_sigma_px', 'gain_cap')),
    ('Reset fades', ('highlight_fade_start', 'highlight_fade_end', 'shadow_fade_start', 'shadow_fade_end')),
])
def test_section_reset_changes_only_its_keys(app, text, keys):
    w = window(app)
    try:
        defaults = GainParams()
        for k, v in MOVED.items():
            w.sliders[k].setValue(round(v * (1000 if k != 'detail_sigma_px' else 1000)))
        app.processEvents()
        moved = asdict(w.params)
        QTest.mouseClick(button(w, text), Qt.MouseButton.LeftButton)
        app.processEvents()
        now = asdict(w.params)
        for k in keys:
            assert now[k] == pytest.approx(getattr(defaults, k), abs=1e-3), k
        for k in MOVED:
            if k not in keys:
                assert now[k] == pytest.approx(moved[k], abs=1e-3), k
        assert now['highlight_fade_start'] < now['highlight_fade_end']
        assert now['shadow_fade_start'] < now['shadow_fade_end']
    finally:
        w.close()


def test_section_captions_and_reset_labels_present(app):
    w = window(app)
    try:
        texts = w.all_widget_texts()
        assert texts.count('Applies to: whole frame') == 2
        assert 'Overall: whole frame. Face: where the mask is white' in texts
        for t in ('Reset amounts', 'Reset detail', 'Reset fades'):
            assert t in texts
        assert 'Reset to default' not in texts
    finally:
        w.close()
