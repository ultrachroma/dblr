"""V0101B-W10 tooltips: every control of MainWindow carries a non-empty tooltip; slider texts match the code's ranges and defaults.
Offscreen, fake services, no models."""
import pytest
from PySide6.QtWidgets import QApplication

from app.contracts.params import EXT_SLIDER_RANGES, SLIDER_RANGES, ExtParams, GainParams
from app.tests.wp_ui.fakes import services
from app.wp_ui import tooltips as T
from app.wp_ui.window import MainWindow


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def window(app, tmp_path, monkeypatch):
    monkeypatch.setenv("DEBLUR_APP_DIR", str(tmp_path))
    w = MainWindow(services())
    w.resize(1100, 760)
    w.show()
    app.processEvents()
    yield w
    w.close()


# Allow-list: pure labels only. QLabel is not a covered type, so this stays empty unless a covered control needs an exception.
ALLOW = ()


def test_every_covered_control_has_tooltip(window):
    assert T.missing_tooltips(window, allow=ALLOW) == []


def test_apply_tooltips_is_idempotent(window):
    before = {id(w): w.toolTip() for w in T._widgets(window)}
    T.apply_tooltips(window)
    after = {id(w): w.toolTip() for w in T._widgets(window)}
    assert before == after


def test_gain_slider_tooltips_match_code_ranges_and_defaults():
    tips = T.gain_slider_tips()
    assert set(tips) == set(SLIDER_RANGES)
    defaults = GainParams()
    for key, (lo, hi, step) in SLIDER_RANGES.items():
        d = T._decimals(step)
        text = tips[key]
        assert f"{getattr(defaults, key):.{d}f}" in text, key
        assert f"{lo:.{d}f}..{hi:.{d}f}" in text, key
        assert "Double-click to reset" in text, key


def test_detail_scale_tooltip_has_48_and_gaussian():
    text = T.gain_slider_tips()["detail_sigma_px"]
    assert "48" in text and "Gaussian" in text


def test_bokeh_tooltip_has_default_and_range():
    lo, hi, step = EXT_SLIDER_RANGES["bokeh_protect"]
    text = T.bokeh_slider_tip()
    assert f"{ExtParams().bokeh_protect:.2f}" in text
    assert f"{lo:.2f}..{hi:.2f}" in text


def test_slider_widgets_get_generated_text(window):
    tips = T.gain_slider_tips()
    for key, sl in window.sliders.items():
        assert sl.toolTip() == tips[key], key
    assert window.bokeh_slider.toolTip() == T.bokeh_slider_tip()


def test_state_actions_have_own_tooltip_not_just_their_text(window):
    """QAction.toolTip() falls back to the action text, so the enumeration alone cannot catch a missing tip."""
    from PySide6.QtGui import QAction
    by_text = {a.text(): a for a in window.findChildren(QAction) if a.text()}
    for name in ("Save state", "Save state as...", "Load state..."):
        assert name in by_text, name
        tip = by_text[name].toolTip()
        assert tip and tip != name and len(tip) > len(name) + 20, (name, tip)
