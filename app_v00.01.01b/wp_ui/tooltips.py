"""V0101B-W10: tooltips for every control. Table-driven text; `apply_tooltips(window)` runs once at the end of MainWindow.__init__.

Lookup order per widget: identity (attribute of MainWindow) -> visible text (buttons, checks, menu actions) -> section title.
Slider texts are generated from SLIDER_RANGES and GainParams / ExtParams defaults so they cannot drift from the code.
Existing tooltips set elsewhere are kept unless the table has an entry for that widget (FORCE_ATTRS / table entries win).
"""
from __future__ import annotations

from PySide6.QtGui import QAction
from PySide6.QtWidgets import QAbstractButton, QComboBox, QDoubleSpinBox, QSlider
from PySide6.QtWidgets import QWidgetAction

COVERED_WIDGETS = (QAbstractButton, QSlider, QComboBox, QDoubleSpinBox)

from app.contracts.params import EXT_SLIDER_RANGES, ExtParams, GainParams, SLIDER_RANGES

# Gain sliders: what it does, and where it applies (spec 6 / captions in window.py).
SLIDER_LABELS = {
    'overall_amount': 'Overall amount',
    'face_amount': 'Face amount',
    'detail_sigma_px': 'Detail scale',
    'gain_cap': 'Gain cap',
    'highlight_fade_start': 'Highlight start',
    'highlight_fade_end': 'Highlight end',
    'shadow_fade_start': 'Shadow start',
    'shadow_fade_end': 'Shadow end',
}
SLIDER_WHAT = {
    'overall_amount': ('How strong the correction is. Up = stronger, 0 = no correction (the original RAW).', 'whole frame'),
    'face_amount': ('How strong the correction is on faces. Up = stronger. It follows the face mask: more where the mask is white, none where it is black.', 'where the mask is white'),
    'detail_sigma_px': ('Size in px of the Gaussian blur that splits fine detail from the broad correction. Up = coarser detail is corrected, down = only fine detail. 0 = detail path off.', 'whole frame'),
    'gain_cap': ('Largest brightening or darkening the correction may apply. Up = stronger corrections allowed, down = gentler and safer.', 'whole frame'),
    'highlight_fade_start': ('Where bright areas start to be protected: from this brightness up the correction fades out. Must stay below Highlight end. Down = protects more.', 'whole frame'),
    'highlight_fade_end': ('Brightness at which the correction is completely off in bright areas. Up = protects less.', 'whole frame'),
    'shadow_fade_start': ('Where dark areas start to be protected: from this brightness down the correction fades out. Must stay below Shadow end. Up = protects more.', 'whole frame'),
    'shadow_fade_end': ('Brightness at which the correction reaches full strength in dark areas. Down = protects less.', 'whole frame'),
}
BOKEH_WHAT = ('Protects out-of-focus areas outside the face mask from the detail gain. 0 = off (v1 result), 1 = full protection.',
              'outside the face mask')
BOKEH_TIP_NOTE = 'Changing it re-renders the inset and full frame.'
SPLIT_TIP = '{view} before/after divider: drag or click to move it. Double-click to reset to the middle.'
SHOW_BOKEH_TIP = 'Red tint of the bokeh map on the inset and full frame. View only; saved per frame; off by default.'
OVERLAY_OPACITY_TIP = 'Opacity of the mask overlay colour, 0..100 % (default 35 %). Changes the overlay only, not the mask.'

FORCE_ATTRS = {'brush_edit', 'brush_mode_combo', 'brush_size', 'brush_feather', 'brush_opacity', 'gray_value',
               'overlay_opacity', 'overlay_colour', 'overlay_hide', 'mask_view_check', 'inset_slider', 'full_slider',
               'show_bokeh_check', 'bokeh_slider', 'link_pan_check', 'inset_side_combo', 'reset_mask_button'}

ATTR_TIPS = {
    'brush_edit': 'Turn brush editing on or off. Off = pan and view only, no mask changes.',
    'brush_mode_combo': ('Brush target. White = 1.0, Black = 0.0, Gray = the Gray value below, '
                         'Restore = blend back toward the auto mask (eraser default).'),
    'brush_size': 'Brush diameter in px (1..1000). Used by brush strokes only.',
    'brush_feather': 'Edge softness of the brush in px (0..1000). 0 = hard edge.',
    'brush_opacity': 'Strength of each stroke, 0..1. 1 = full target value.',
    'gray_value': 'Target value for Gray mode, 0..1 (default 0.50). Other modes ignore it.',
    'overlay_opacity': OVERLAY_OPACITY_TIP,
    'overlay_colour': 'Choose the colour of the mask overlay (display only).',
    'overlay_hide': 'Hide the mask overlay on the inset and full frame. The mask still applies.',
    'mask_view_check': 'Show the mask as black and white instead of the image. Session only; not saved.',
    'reset_mask_button': 'Reset the overlay and brush settings to defaults. The mask and saved defaults are not changed.',
    'link_pan_check': 'When on, pan and zoom move the inset and the full frame together.',
    'inset_side_combo': 'Inset area: side in px of the square source area shown in the inset (clamped to the image).',
    'show_bokeh_check': SHOW_BOKEH_TIP,
    'bokeh_slider': None,  # generated below
    'inset_slider': None,
    'full_slider': None,
}

BUTTON_TIPS = {
    'Open RAW': 'Open a RAW file and its frame folder. Same as File > Open RAW.',
    'Process new frame': 'Run the models on the open frame and build its cache. Needs the dependencies (see the chip).',
    'Preview full': 'Render the whole frame at full resolution in the full-frame view.',
    'Export': 'Write the corrected frame to a file with the current settings.',
    'Cancel': 'Stop the running job (processing, render or export).',
    'Undo': 'Undo the last change (Ctrl+Z).',
    'Redo': 'Redo the last undone change (Ctrl+Y).',
    'Check for updates': 'Check the dependency manifest for updates. Only checks; nothing is downloaded.',
    'Details': 'Show which dependencies are missing or out of date.',
    'Download selected': 'Download the selected missing dependencies after a confirmation.',
    'Download all': 'Download all missing dependencies after a confirmation.',
    'Reset mask editing tools': 'Reset the overlay and brush settings to defaults. The mask is not changed.',
    'Overlay colour': 'Choose the colour of the mask overlay (display only).',
    'Clear cache': 'Delete the cached model outputs of the open frame.',
    'Clear all': 'Delete all registered model outputs. Asks for confirmation first.',
    'Open processing data folder': 'Open the folder with the processed data (model outputs, mask, settings) of this frame.',
    'Open app data folder': 'Open the folder with app settings and preferences.',
    'Open install folder': 'Open the folder where DBLR is installed.',
    'Save as my default': 'Save this section\'s current values as the default for new frames.',
    'Reset to my default': 'Reset this section to your saved default. The saved default is not changed.',
    'Reset amounts': 'Reset Overall and Face amounts and Protect bokeh to the app defaults.',
    'Reset detail': 'Reset Detail scale and Gain cap to the app defaults.',
    'Reset fades': 'Reset the four fade values to the app defaults.',
    'Dependencies OK': 'All dependencies are present. Click for details (Check for updates is next to it).',
    'Dependencies missing': 'Some dependencies are missing. Click for details and download options.',
}
ACTION_TIPS = {
    'Open RAW…': 'Open a RAW file and its frame folder.',
    'Save state': 'Save the settings and mask as a new state file in its states folder (Ctrl+S). Never overwrites a file.',
    'Save state as...': 'Save the settings and mask as a state file in a folder and name you choose (Ctrl+Shift+S).',
    'Load state...': 'Load a saved state into the open frame (Ctrl+Shift+O). Saves the current state as a backup first. With no frame open, opens the RAW the state was saved for.',
    'Exit': 'Close DBLR (Ctrl+Q). Asks first if work would be lost or cut short.',
    'Reset preferences...': 'Restore all saved preferences to the app defaults. Asks first.',
    'Open app data folder': 'Open the folder with app settings and preferences.',
    'Open install folder': 'Open the folder where DBLR is installed.',
}
SECTION_TIPS = {
    'AMOUNT': 'Amount section: overall and face strength, Protect bokeh and the amount resets.',
    'DETAIL': 'Detail section: detail scale and gain cap. Applies to the whole frame.',
    'FADES': 'Fades section: highlight and shadow fades. Applies to the whole frame.',
    'MASK': 'Mask section: faces, brush editing, overlay and history of the mask.',
    'FILES': 'Files section: cache and folder maintenance.',
    'FRAME': 'Frame section: name, camera and state of the open frame.',
    'HISTORY': 'History section: recent changes to the settings and mask; restore or snapshot.',
}
ZOOM_TIP = 'Zoom the inset and full frame to {pct} %.'
# Qt-internal widgets (dock title bars, toolbar overflow) found by object name.
OBJECT_TIPS = {
    'qt_dockwidget_closebutton': 'Close this panel.',
    'qt_dockwidget_floatbutton': 'Float this panel as a separate window (or dock it back).',
    'qt_toolbar_ext_button': 'Show the toolbar buttons that do not fit in the window.',
    'qt_menubar_ext_button': 'Show the menu items that do not fit in the window.',
}


def _decimals(step: float) -> int:
    return 0 if step >= 1 else (3 if step < .01 else 2)


def slider_tip(key: str, lo: float, hi: float, step: float, default: float, what: str, area: str) -> str:
    d = _decimals(step)
    return f'{what} Area: {area}. Default {default:.{d}f}, range {lo:.{d}f}..{hi:.{d}f}. Double-click to reset.'


def gain_slider_tips() -> dict[str, str]:
    defaults = GainParams()
    out = {}
    for key, (lo, hi, step) in SLIDER_RANGES.items():
        what, area = SLIDER_WHAT[key]
        out[key] = slider_tip(key, lo, hi, step, getattr(defaults, key), f'{SLIDER_LABELS[key]}: {what}', area)
    return out


def bokeh_slider_tip() -> str:
    lo, hi, step = EXT_SLIDER_RANGES['bokeh_protect']
    default = ExtParams().bokeh_protect
    what, area = BOKEH_WHAT
    return slider_tip('bokeh_protect', lo, hi, step, default, f'Protect bokeh: {what}', area)


def split_tip(view: str) -> str:
    return SPLIT_TIP.format(view=view) + ' Range 0..100 %, default 50 %.'


def tip_for(window, widget) -> str | None:
    """Return the table tooltip for `widget`, or None when the table has no entry for it."""
    gain_tips = gain_slider_tips()
    for key, sl in getattr(window, 'sliders', {}).items():
        if widget is sl:
            return gain_tips[key]
    checks = getattr(window, 'show_checks', {})
    for name, chk in checks.items():
        if widget is chk:
            return f'Show the {"full frame" if name == "full" else name} view.'
    for attr, tip in ATTR_TIPS.items():
        if tip is not None and getattr(window, attr, None) is widget:
            return tip
    if getattr(window, 'bokeh_slider', None) is widget:
        return bokeh_slider_tip()
    if getattr(window, 'inset_slider', None) is widget:
        return split_tip('Inset')
    if getattr(window, 'full_slider', None) is widget:
        return split_tip('Full-frame')
    if getattr(window, 'overlay_opacity', None) is widget:
        return OVERLAY_OPACITY_TIP
    if getattr(window, 'undo_action', None) is widget:
        return BUTTON_TIPS['Undo']
    if getattr(window, 'redo_action', None) is widget:
        return BUTTON_TIPS['Redo']
    if isinstance(widget, QAction):
        if isinstance(widget, QWidgetAction):
            inner = widget.defaultWidget()
            return tip_for(window, inner) if inner is not None else None
        if widget.isSeparator():
            return None
        return ACTION_TIPS.get(widget.text().replace('&', ''))
    name = widget.objectName()
    if name in OBJECT_TIPS:
        return OBJECT_TIPS[name]
    if isinstance(widget, QAbstractButton):
        text = widget.text()
        if text in BUTTON_TIPS:
            return BUTTON_TIPS[text]
        if text.startswith('Dependencies OK'):
            return BUTTON_TIPS['Dependencies OK']
        if text.startswith('Dependencies missing'):
            return BUTTON_TIPS['Dependencies missing']
        if text.upper() in SECTION_TIPS:
            return SECTION_TIPS[text.upper()]
        if text.endswith(' %') and text[:-2].isdigit():
            return ZOOM_TIP.format(pct=text[:-2])
        return None
    if isinstance(widget, (QComboBox, QSlider, QDoubleSpinBox)):
        return None
    return None


def _widgets(window):
    """Controls the rule covers: buttons, sliders, combos, spin boxes and actions under the window."""
    found = []
    for cls in (QAbstractButton, QSlider, QComboBox, QDoubleSpinBox, QAction):
        found.extend(window.findChildren(cls))
    return found


def apply_tooltips(window) -> list[str]:
    """Set the table tooltips on `window`'s controls. Returns the names of covered controls still without a tooltip."""
    for widget in _widgets(window):
        if isinstance(widget, QWidgetAction):
            continue  # synced from its wrapped control below
        tip = tip_for(window, widget)
        if tip is None:
            continue
        unset = isinstance(widget, QAction) and widget.toolTip() in (widget.text(), widget.text().replace('&', '').rstrip('.…'))  # QAction.toolTip() falls back to its text without ellipsis
        if widget.toolTip() and not unset and not _is_forced(window, widget):
            continue
        widget.setToolTip(tip)
    # defaultWidget() creates the toolbar widget and Qt syncs the action's enabled state onto it
    # (cancel_button turned on at startup), so snapshot enabled states and restore them afterwards.
    enabled_before = {w: w.isEnabled() for w in _widgets(window) if isinstance(w, COVERED_WIDGETS)}
    for action in window.findChildren(QWidgetAction):  # toolbar entries mirror the tip of the control they wrap
        inner = action.defaultWidget()
        if isinstance(inner, COVERED_WIDGETS) and inner.toolTip():
            action.setToolTip(inner.toolTip())
    for w, was in enabled_before.items():
        if w.isEnabled() != was:
            w.setEnabled(was)
    return missing_tooltips(window)


def _is_forced(window, widget) -> bool:
    return any(getattr(window, a, None) is widget for a in FORCE_ATTRS) or any(
        sl is widget for sl in getattr(window, 'sliders', {}).values())


def _is_shortcut_action(widget) -> bool:
    owner = widget.parent()
    return any(getattr(owner, a, None) is widget for a in ('undo_action', 'redo_action'))


def _in_scope(widget) -> bool:
    """Covered control: button, slider, combo, spin box, a non-separator action, or a toolbar entry wrapping one of those."""
    if isinstance(widget, QAction):
        if widget.isSeparator():
            return False
        if isinstance(widget, QWidgetAction):
            return isinstance(widget.defaultWidget(), COVERED_WIDGETS)
        # unlabelled, unnamed actions are Qt-internal placeholders (e.g. menu overflow); the two shortcut actions are named below
        return bool(widget.text()) or _is_shortcut_action(widget)
    return isinstance(widget, COVERED_WIDGETS)


def missing_tooltips(window, allow=()) -> list[str]:
    """Names of in-scope controls under `window` with no tooltip. `allow` lists widgets exempt as pure labels."""
    out = []
    for w in _widgets(window):
        if not _in_scope(w) or w.toolTip() or w in allow:
            continue
        text = w.text() if callable(getattr(w, 'text', None)) else ''
        parent = w.parent()
        out.append(f'{type(w).__name__}:{text!r}:{w.objectName()}:parent={type(parent).__name__}')
    return out


# --- W34 Faces panel texts (merged from V0101B-W34; faces_panel.py imports FACE_TIPS from here) ---
FACE_TIPS = {
    "readout": "Faces the detector found in this frame. Masked = faces currently in the auto mask.",
    "row": "Face {n}: check to include it in the mask. Score {score:.2f}. Uncheck to remove this face (undoable).",
    "row_small": "Face {n}: smaller than the 10 % rule, so it starts OFF. Check to include it (undoable).",
    "add": "Click the inset, then click the face to add it. Esc cancels. Adds one undoable step.",
    "detect": "Find faces again with the sliders below. Asks: keep your brush edits, or replace the mask. Takes about 1.5 s per extra face.",
    "detect_disabled": "Detect faces needs the saved processing data (misc.npy). Process the frame again first.",
    "min_score": "Minimum detector score, 0.10 to 0.90, default 0.30. Applies on the next Detect faces (not live).",
    "min_size": "Smallest face to keep, as a percent of the largest face, 0 to 50 %, default 10 %. Applies on the next Detect faces.",
    "max_faces": "Most faces to keep, 1 to 8, default 8. Applies on the next Detect faces.",
    "reset": "Reset the three detection sliders to their defaults. Does not change the mask.",
    "add_hint": "Click the inset to add a face. Esc cancels.",
}

COMPARE_TIPS = {
    "combo": "Compare the inset's before side with a saved state: Original (unprocessed), a history step or a snapshot. A saved state adds one extra render; Original adds none.",
    "hold": "Hold to show the compare image over the whole inset. Or hold the backslash key while this window has focus.",
}
