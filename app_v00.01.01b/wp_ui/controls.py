"""V0101B-W09 slider controls: click-to-jump tracks and double-click reset on a slider or its name label (notes 13, 34)."""
from __future__ import annotations

from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtWidgets import QProxyStyle, QStyle

# Keys reset by each section's reset button (note 33). Defaults come from GainParams.
AMOUNT_KEYS = ('overall_amount', 'face_amount', 'bokeh_protect')  # W33: bokeh_protect is ExtParams (not GainParams); window.py routes it
BOKEH_KEY = 'bokeh_protect'
DETAIL_KEYS = ('detail_sigma_px', 'gain_cap')
FADE_KEYS = ('highlight_fade_start', 'highlight_fade_end', 'shadow_fade_start', 'shadow_fade_end')

_JUMP_STYLE = None


class _JumpStyle(QProxyStyle):
    """Left click on a slider track sets the value at the click position instead of stepping by one page."""

    def styleHint(self, hint, option=None, widget=None, returnData=None):
        code = getattr(hint, 'value', hint)  # PySide may pass the hint as an int; compare by value
        if code == QStyle.StyleHint.SH_Slider_AbsoluteSetButtons.value:
            return int(Qt.MouseButton.LeftButton.value)
        if code == QStyle.StyleHint.SH_Slider_PageSetButtons.value:
            return 0
        return super().styleHint(hint, option, widget, returnData)


def install_click_jump(slider):
    """Make left click on the track jump straight to that point. Drag still works (plain QSlider handling)."""
    global _JUMP_STYLE
    if _JUMP_STYLE is None:
        _JUMP_STYLE = _JumpStyle()
    slider.setStyle(_JUMP_STYLE)
    return slider


class DoubleClickReset(QObject):
    """Double-click on `source` (the slider itself or its name label) resets `slider` to `default` (slider units).

    Only the one control changes; the slider's valueChanged path handles params, render and save.
    """

    def __init__(self, source, slider, default):
        super().__init__(source)
        self.source = source
        self.slider = slider
        self.default = default
        source.installEventFilter(self)

    def eventFilter(self, obj, event):
        if obj is self.source and int(event.type()) == int(QEvent.Type.MouseButtonDblClick) and self.slider.isEnabled():
            self.slider.setValue(self.default)
            return True
        return False
