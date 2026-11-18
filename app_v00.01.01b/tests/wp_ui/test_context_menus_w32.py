"""V0101B-W32 right-click context menus: targets open menus whose actions reuse the existing slots;
destructive items confirm through _ask_destructive; disabled without an open frame. Offscreen, fake services."""
import pytest
from dataclasses import replace
from PySide6.QtCore import QPoint
from PySide6.QtGui import QContextMenuEvent
from PySide6.QtWidgets import QApplication

from app.contracts.params import GainParams
from app.tests.wp_ui.fakes import services
from app.wp_ui import context_menus as CM
from app.wp_ui import window as W
from app.wp_ui.canvas import ZoomControl
from app.wp_ui.controls import AMOUNT_KEYS, DETAIL_KEYS, FADE_KEYS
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
    w._context_menu_filter.close_open()
    w.close()


def _menu(window, target):
    return window._context_menu_filter.targets[target](window)


def _items(menu):
    return [a for a in menu.actions() if not a.isSeparator()]


def _find(menu, text):
    hits = [a for a in _items(menu) if a.text() == text]
    assert len(hits) == 1, (text, [a.text() for a in _items(menu)])
    return hits[0]


def _all_targets(window):
    return list(window._context_menu_filter.targets)


def test_every_target_has_menu_with_tooltips(window):
    targets = _all_targets(window)
    assert window.inset_view in targets and window.full_view in targets and window.navigator in targets
    assert window.bokeh_slider.parentWidget() in targets
    for key, sl in window.sliders.items():
        assert sl.parentWidget() in targets, key
    for sec in window.sections.values():
        assert sec.head in targets
    assert window.sections["Mask"].body in targets
    for target in targets:
        menu = _menu(window, target)
        items = _items(menu)
        assert items, target
        for a in items:
            assert a.toolTip(), (target, a.text())


def test_reset_this_control_resets_exactly_one_key(window, monkeypatch):
    monkeypatch.setattr(W, "_ask_destructive", lambda *a, **k: True)
    defaults = GainParams()
    window._set_params(replace(window.params, overall_amount=defaults.overall_amount + 0.3,
                               face_amount=defaults.face_amount + 0.3))
    row = window.sliders["overall_amount"].parentWidget()
    _find(_menu(window, row), "Reset this control").trigger()
    assert window.params.overall_amount == defaults.overall_amount
    assert window.params.face_amount == pytest.approx(defaults.face_amount + 0.3)


def test_section_reset_and_default_items_pass_section_keys(window, monkeypatch):
    monkeypatch.setattr(W, "_ask_destructive", lambda *a, **k: True)
    calls = []
    monkeypatch.setattr(window, "_save_default_keys", lambda keys: calls.append(("save", tuple(keys))))
    monkeypatch.setattr(window, "_reset_to_default_keys", lambda keys: calls.append(("back", tuple(keys))))
    monkeypatch.setattr(window, "_reset_keys", lambda keys: calls.append(("reset", tuple(keys))))
    row = window.sliders["detail_sigma_px"].parentWidget()
    menu = _menu(window, row)
    _find(menu, "Save as my default (Detail)").trigger()
    _find(menu, "Reset to my default (Detail)").trigger()
    _find(menu, "Reset Detail").trigger()
    assert calls == [("save", DETAIL_KEYS), ("back", DETAIL_KEYS), ("reset", DETAIL_KEYS)]


def test_destructive_items_do_nothing_when_declined(window, monkeypatch):
    monkeypatch.setattr(W, "_ask_destructive", lambda *a, **k: False)
    calls = []
    monkeypatch.setattr(window, "_reset_keys", lambda keys: calls.append(tuple(keys)))
    monkeypatch.setattr(window, "_save_default_keys", lambda keys: calls.append(("save",) + tuple(keys)))
    row = window.sliders["overall_amount"].parentWidget()
    _find(_menu(window, row), "Reset this control").trigger()
    _find(_menu(window, row), "Save as my default (Amount)").trigger()
    sec = window.sections["Fades"].head
    _find(_menu(window, sec), "Reset Fades").trigger()
    assert calls == []


def test_destructive_items_confirm_through_ask_destructive(window, monkeypatch):
    asked = []
    monkeypatch.setattr(W, "_ask_destructive", lambda parent, title, text: asked.append(text) or False)
    row = window.sliders["overall_amount"].parentWidget()
    _find(_menu(window, row), "Reset this control").trigger()
    _find(_menu(window, row), "Reset to my default (Amount)").trigger()
    assert len(asked) == 2


def test_section_header_expand_and_collapse(window):
    sec = window.sections["Detail"]
    _find(_menu(window, sec.head), "Collapse all").trigger()
    assert all(not s.head.isChecked() for s in window.sections.values())
    _find(_menu(window, sec.head), "Expand all").trigger()
    assert all(s.head.isChecked() for s in window.sections.values())


def test_zoom_items_use_preset_path(window, monkeypatch):
    seen = []
    monkeypatch.setattr(window, "_zoom_requested", lambda view, other, pct: seen.append((view, pct)))
    window.frame = object()  # zoom items need an open frame
    menu = _menu(window, window.inset_view)
    for pct in ZoomControl.PRESETS:
        _find(menu, f"Zoom {pct} %").trigger()
    assert seen == [(window.inset_view, p) for p in ZoomControl.PRESETS]
    window.frame = None


def test_items_disabled_without_frame(window):
    assert window.frame is None
    for target in (window.inset_view, window.full_view):
        for a in _items(_menu(window, target)):
            if a.text().startswith("Zoom") or a.text() in ("Preview full", "Export…", "Hide overlay", "Show overlay"):
                assert not a.isEnabled(), a.text()
                assert "frame" in a.toolTip().lower()
    assert not _find(_menu(window, window.full_view), "Preview full").isEnabled()


def test_menus_never_raise_without_frame(window, monkeypatch):
    monkeypatch.setattr(W, "_ask_destructive", lambda *a, **k: False)  # never open a real modal box in tests
    monkeypatch.setattr(W, "_ask_reset", lambda *a, **k: False)  # same for the mask-tools reset dialog
    for target in _all_targets(window):
        menu = _menu(window, target)
        for a in _items(menu):
            if a.isEnabled():
                a.trigger()
        assert _items(menu)


def test_navigator_toggle_reuses_show_check(window):
    before = window.show_checks["navigator"].isChecked()
    _find(_menu(window, window.navigator), "Hide navigator" if before else "Show navigator").trigger()
    assert window.show_checks["navigator"].isChecked() is (not before)
    window.show_checks["navigator"].setChecked(before)


def test_mask_brush_mode_sets_combo(window):
    menu = _menu(window, window.sections["Mask"].body)
    _find(menu, "Brush target: Gray").trigger()
    assert window.brush_mode_combo.currentText() == "Gray"
    _find(menu, "Brush target: White").trigger()
    assert window.brush_mode_combo.currentText() == "White"


def test_edit_mask_item_mirrors_checkbox(window):
    window.frame = object()
    menu = _menu(window, window.inset_view)
    item = _find(menu, "Edit mask")
    assert item.isCheckable() and item.isChecked() is window.brush_edit.isChecked()
    item.trigger()
    assert window.brush_edit.isChecked() is True
    window.brush_edit.setChecked(False)
    window.frame = None


def test_context_event_on_target_is_consumed(window):
    ev = QContextMenuEvent(QContextMenuEvent.Reason.Mouse, QPoint(10, 10))
    assert QApplication.sendEvent(window.navigator, ev) is True
    window._context_menu_filter.close_open()


def test_zoom_to_value_focuses_zoom_readout_and_typed_value_uses_zoom_path(window, app, monkeypatch):
    """W32-V: custom zoom item reuses ZoomControl (focus + typed value), no duplicate zoom logic."""
    from app.tests.wp_ui.fakes import FakeArrays
    window.set_frame(FakeArrays((1200, 1600)), 'x.rw2', 'x_dir'); app.processEvents()
    for view, zoom in ((window.inset_view, window.inset_zoom), (window.full_view, window.full_zoom)):
        item = _find(_menu(window, view), 'Zoom to value…')
        assert item.isEnabled() and item.toolTip()
        got = []
        monkeypatch.setattr(zoom, 'requested', type('S', (), {'emit': lambda self, v: got.append(v)})())
        item.trigger(); app.processEvents()
        assert zoom.edit.hasFocus() or zoom.edit.selectedText() == zoom.edit.text()
        zoom.edit.setText('150 %'); zoom._typed()
        assert got == [150.0]
        monkeypatch.undo()


def test_zoom_to_value_disabled_without_frame(window):
    for view in (window.inset_view, window.full_view):
        item = _find(_menu(window, view), 'Zoom to value…')
        assert not item.isEnabled() and item.toolTip() == CM.NO_FRAME_TIP


def test_mask_menu_has_reset_mask_tools_calling_existing_slot(window, monkeypatch):
    item = _find(_menu(window, window.sections['Mask'].body), 'Reset mask editing tools…')
    assert item.toolTip()
    called = []
    monkeypatch.setattr(window, 'reset_mask_tools', lambda: called.append(1))
    _menu(window, window.sections['Mask'].body)   # rebuild so the item binds the patched slot
    _find(_menu(window, window.sections['Mask'].body), 'Reset mask editing tools…').trigger()
    assert called == [1]


def test_reset_mask_tools_dialog_defaults_to_cancel_on_return(window, app):
    """Return must never confirm the reset: press Return in the real dialog, settings stay."""
    from PySide6.QtCore import QTimer, Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QMessageBox
    window.overlay_opacity.setValue(70); window.brush_size.setValue(222)
    seen = {}
    def press_return():
        box = next(w for w in app.topLevelWidgets() if isinstance(w, QMessageBox) and w.isVisible())
        try:
            seen['default'] = box.defaultButton().text()
            QTest.keyClick(box, Qt.Key.Key_Return)
        finally:
            box.reject()   # never leave a modal box open
    QTimer.singleShot(150, press_return)
    _find(_menu(window, window.sections['Mask'].body), 'Reset mask editing tools…').trigger()
    assert seen['default'] == W.M.RESET_CANCEL_TEXT
    assert window.overlay_opacity.value() == 70 and window.brush_size.value() == 222


def test_reset_mask_tools_item_does_not_raise_without_frame(window, monkeypatch):
    monkeypatch.setattr(W, '_ask_reset', lambda *a, **k: True)
    _find(_menu(window, window.sections['Mask'].body), 'Reset mask editing tools…').trigger()
    assert window.overlay_opacity.value() == 35
