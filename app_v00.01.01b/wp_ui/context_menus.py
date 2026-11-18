"""V0101B-W32 right-click context menus (DECISIONS.md S10).

One event filter on the target widgets. Menu actions only call existing slots, actions and checkboxes;
nothing new happens here. Destructive items (reset, save/reset to my default) confirm through
window._ask_destructive first. Items that do not apply are disabled with a tooltip that says why.
"""
from __future__ import annotations

from PySide6.QtCore import QEvent, QObject
from PySide6.QtWidgets import QMenu

from app.wp_ui.controls import AMOUNT_KEYS, BOKEH_KEY, DETAIL_KEYS, FADE_KEYS
from app.wp_ui.canvas import ZoomControl

NO_FRAME_TIP = 'Needs an open frame.'
SECTION_KEYS = {'Amount': AMOUNT_KEYS, 'Detail': DETAIL_KEYS, 'Fades': FADE_KEYS}


def _confirm(window, title, text):
    from app.wp_ui import window as W  # lazy: window.py imports this module
    return W._ask_destructive(window, title, text)


def _action(menu, text, tip, slot, enabled=True, checkable=False, checked=False):
    a = menu.addAction(text)
    a.setToolTip(tip)
    a.setEnabled(enabled)
    if checkable:
        a.setCheckable(True)
        a.setChecked(checked)
        a.toggled.connect(lambda on, s=slot: s(on))
    else:
        a.triggered.connect(lambda _=False, s=slot: s())
    return a


def _destructive(window, menu, text, tip, action, title):
    """Destructive item: asks first; declined = nothing happens."""
    def run():
        if _confirm(window, title, f'{text}?'):
            action()
    return _action(menu, text, tip, run)


def _section_of(key):
    for name, keys in SECTION_KEYS.items():
        if key in keys:
            return name
    return None


def _zoom_to_value(zoom_control):
    """Custom zoom: focus the zoom readout so the user types a percent; Enter goes through the existing ZoomControl path."""
    zoom_control.edit.setFocus()
    zoom_control.edit.selectAll()


def _canvas_menu(view, other, is_full):
    def build(window):
        menu = QMenu(window)
        has_frame = window.frame is not None
        tip_frame = NO_FRAME_TIP if not has_frame else None
        for pct in ZoomControl.PRESETS:
            _action(menu, f'Zoom {pct} %', tip_frame or f'Zoom to {pct} % (same as the zoom presets).',
                    lambda pct=pct: window._zoom_requested(view, other, pct), enabled=has_frame)
        _action(menu, 'Zoom to value…', tip_frame or 'Type a zoom percent in the zoom box (same as clicking the percent readout).',
                lambda: _zoom_to_value(window.full_zoom if is_full else window.inset_zoom), enabled=has_frame)
        menu.addSeparator()
        overlay_on = not window.overlay_hide.isChecked()
        _action(menu, 'Hide overlay' if overlay_on else 'Show overlay',
                tip_frame or 'Hide or show the mask overlay (same as the Hide overlay box).',
                lambda: window.overlay_hide.setChecked(overlay_on), enabled=has_frame)
        if not is_full:
            _action(menu, 'Edit mask', tip_frame or 'Turn brush editing on or off (same as the Edit mask box).',
                    lambda on: window.brush_edit.setChecked(on), enabled=has_frame,
                    checkable=True, checked=window.brush_edit.isChecked())
        else:
            _action(menu, 'Preview full', tip_frame or 'Render the full frame preview.',
                    lambda: window.preview_full(), enabled=has_frame)
            _action(menu, 'Export…', tip_frame or 'Export the current result (same as Export).',
                    lambda: window.export_current(), enabled=has_frame)
        return menu
    return build


def _navigator_menu(window):
    menu = QMenu(window)
    shown = window.show_checks['navigator'].isChecked()
    _action(menu, 'Hide navigator' if shown else 'Show navigator',
            'Show or hide the navigator (same as the Show navigator box).',
            lambda: window.show_checks['navigator'].setChecked(not shown))
    return menu


def _slider_menu(key):
    def build(window):
        menu = QMenu(window)
        has_frame = window.frame is not None
        keys = (BOKEH_KEY,) if key == BOKEH_KEY else (key,)
        section = _section_of(key)
        _destructive(window, menu, 'Reset this control', 'Reset only this control to its default. Asks first.',
                     lambda: window._reset_keys(list(keys)), 'Reset control')
        if section:
            sec_keys = SECTION_KEYS[section]
            _destructive(window, menu, f'Reset {section}', f'Reset the {section} controls to their defaults. Asks first.',
                         lambda: window._reset_keys(list(sec_keys)), 'Reset section')
            _destructive(window, menu, f'Save as my default ({section})',
                         f'Store the current {section} values as the default for new frames. Asks first.',
                         lambda: window._save_default_keys(list(sec_keys)), 'Save default')
            _destructive(window, menu, f'Reset to my default ({section})',
                         f'Reset the {section} controls on this frame to your saved default. Asks first.',
                         lambda: window._reset_to_default_keys(list(sec_keys)), 'Reset to default')
        return menu
    return build


def _section_menu(title):
    def build(window):
        menu = QMenu(window)
        _action(menu, 'Expand all', 'Open every section.',
                lambda: [s.head.setChecked(True) for s in window.sections.values()])
        _action(menu, 'Collapse all', 'Close every section.',
                lambda: [s.head.setChecked(False) for s in window.sections.values()])
        if title in SECTION_KEYS:
            sec_keys = SECTION_KEYS[title]
            _destructive(window, menu, f'Reset {title}', f'Reset the {title} controls to their defaults. Asks first.',
                         lambda: window._reset_keys(list(sec_keys)), 'Reset section')
        return menu
    return build


def _mask_menu(window):
    menu = QMenu(window)
    combo = window.brush_mode_combo
    for i in range(combo.count()):
        name = combo.itemText(i)
        a = menu.addAction(f'Brush target: {name}')
        a.setToolTip(f'Set the brush target to {name} (same as the Brush target box).')
        a.setCheckable(True)
        a.setChecked(combo.currentIndex() == i)
        a.triggered.connect(lambda _=False, i=i: combo.setCurrentIndex(i))
    menu.addSeparator()
    # Own confirmation dialog (Cancel is the default and escape button), so no extra _confirm here.
    _action(menu, 'Reset mask editing tools…', 'Put the overlay and brush settings back to their defaults. Asks first; the mask is not touched.',
            window.reset_mask_tools)
    return menu


class _ContextMenuFilter(QObject):
    """Event filter: maps each target widget to a builder that returns its QMenu."""
    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.targets = {}
        self._open = None

    def add(self, widget, builder):
        self.targets[widget] = builder
        widget.installEventFilter(self)

    def eventFilter(self, obj, event):
        if event.type() != QEvent.Type.ContextMenu or obj not in self.targets:
            return False
        menu = self.targets[obj](self.window)
        self.close_open()
        self._open = menu
        menu.popup(event.globalPos())
        return True

    def close_open(self):
        """Close the last popped menu and free it (the window owns it, so this runs before the window closes)."""
        if self._open is not None:
            self._open.close()
            self._open.deleteLater()
            self._open = None


def install_context_menus(window):
    flt = _ContextMenuFilter(window)
    flt.add(window.inset_view, _canvas_menu(window.inset_view, window.full_view, is_full=False))
    flt.add(window.full_view, _canvas_menu(window.full_view, window.inset_view, is_full=True))
    flt.add(window.navigator, _navigator_menu)
    for key, sl in window.sliders.items():
        flt.add(sl.parentWidget(), _slider_menu(key))
    flt.add(window.bokeh_slider.parentWidget(), _slider_menu(BOKEH_KEY))
    for title, sec in window.sections.items():
        flt.add(sec.head, _section_menu(title))
    flt.add(window.sections['Mask'].body, _mask_menu)
    window._context_menu_filter = flt
    return flt
