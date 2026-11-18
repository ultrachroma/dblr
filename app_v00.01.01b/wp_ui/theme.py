"""DeBlur design tokens, palette and QSS. Design owner: Claude (see docs/DESIGN.md).

Every chrome colour is a neutral gray (R=G=B). Only WARN and DANGER carry hue and only
appear when a warning or failure exists.
"""
from __future__ import annotations

import os

from PySide6.QtGui import QColor, QFont, QFontDatabase, QPalette
from PySide6.QtWidgets import QApplication

TOKENS = {
    # Neutral ramp (R=G=B). Sources: USER Claude/Codex windows (111111 191919 1f1f1f 252525 2a2a2a 2f2f2f 3e3e3e 626262 fcfcfc)
    # and live Lightroom Classic (image area 262626, panel headers 282828-2b2b2b, frame 000000-0c0c0c). Final ramp sits between them.
    'frame': '#111111', 'canvas': '#1f1f1f', 'panel': '#262626', 'panel_header': '#2b2b2b',
    'control': '#3e3e3e', 'control_hover': '#474747', 'control_pressed': '#525252',
    'border': '#333333', 'border_strong': '#4d4d4d',
    'text': '#e4e4e4', 'text_secondary': '#a0a0a0', 'text_disabled': '#626262',
    'accent': '#e4e4e4', 'accent_hover': '#fcfcfc', 'on_accent': '#111111', 'focus': '#a0a0a0',
    'warn': '#d9a441', 'danger': '#e0645c',
    # Section header states (v00.01.01b, V0101B-W11). Open = darker bar, closed = brighter bar. Never pure white.
    'section_open': '#181818', 'section_open_hover': '#222222', 'section_open_text': '#e4e4e4',
    'section_closed': '#e4e4e4', 'section_closed_hover': '#fcfcfc', 'section_closed_text': '#1f1f1f',
}
TOKENS['window'] = TOKENS['frame']
T = TOKENS
FONT_FAMILY = 'Segoe UI'
SPACING = (2, 4, 8, 12, 16)
CONTROL_H = 22


def _luminance(hex_colour: str) -> float:
    c = QColor(hex_colour)
    def lin(v):
        v /= 255
        return v / 12.92 if v <= .03928 else ((v + .055) / 1.055) ** 2.4
    return .2126 * lin(c.red()) + .7152 * lin(c.green()) + .0722 * lin(c.blue())


def contrast(fg: str, bg: str) -> float:
    a, b = sorted((_luminance(fg), _luminance(bg)), reverse=True)
    return (a + .05) / (b + .05)


def load_font() -> QFont:
    """Segoe UI, loaded from the Windows font folder when Qt does not know the family."""
    if FONT_FAMILY not in QFontDatabase.families():
        fonts = os.path.join(os.environ.get('WINDIR', r'C:\Windows'), 'Fonts')
        for name in ('segoeui.ttf', 'segoeuib.ttf', 'segoeuil.ttf', 'segoeuisl.ttf'):
            path = os.path.join(fonts, name)
            if os.path.exists(path):
                QFontDatabase.addApplicationFont(path)
    family = FONT_FAMILY if FONT_FAMILY in QFontDatabase.families() else 'Arial'
    font = QFont(family)
    font.setPointSizeF(9)
    return font


def palette() -> QPalette:
    p = QPalette()
    R = QPalette.ColorRole
    G = QPalette.ColorGroup
    for role, key in ((R.Window, 'window'), (R.WindowText, 'text'), (R.Base, 'control'), (R.AlternateBase, 'panel'),
                      (R.ToolTipBase, 'control'), (R.ToolTipText, 'text'), (R.Text, 'text'), (R.Button, 'control'),
                      (R.ButtonText, 'text'), (R.BrightText, 'accent_hover'), (R.Highlight, 'accent'),
                      (R.HighlightedText, 'on_accent'), (R.PlaceholderText, 'text_secondary'),
                      (R.Link, 'accent_hover'), (R.Light, 'control_hover'), (R.Midlight, 'control'),
                      (R.Mid, 'border'), (R.Dark, 'canvas'), (R.Shadow, 'canvas')):
        p.setColor(role, QColor(T[key]))
    for role in (R.WindowText, R.Text, R.ButtonText):
        p.setColor(G.Disabled, role, QColor(T['text_disabled']))
    return p


def qss(tick: str = '') -> str:
    t = dict(T)
    t['h'] = CONTROL_H
    t['tick'] = _qss_url(tick) if tick else 'none'
    return '''
* { outline: 0; }
QWidget { background: %(window)s; color: %(text)s; selection-background-color: %(accent)s; selection-color: %(on_accent)s; }
QMainWindow, QMainWindow::separator { background: %(window)s; }
QToolTip { background: %(control)s; color: %(text)s; border: 1px solid %(border_strong)s; padding: 2px 4px; }
QWidget[role="plain"] { background: transparent; }
QLabel { background: transparent; }
QLabel[role="heading"] { color: %(text_secondary)s; font-size: 8pt; font-weight: 600; letter-spacing: 0.8px; }
QLabel[role="value"] { color: %(text)s; }
QLabel[role="muted"] { color: %(text_secondary)s; }
QLabel[role="warn"] { color: %(warn)s; }
QFrame[role="column"] { background: %(panel)s; border: 0; }
QFrame[role="pane"] { background: %(canvas)s; border: 1px solid %(border)s; }
QFrame[role="titlebar"] { background: %(panel_header)s; border: 0; border-bottom: 1px solid %(border)s; }
QFrame[role="titlebar"] QLabel { background: transparent; }
QFrame[role="footer"] { background: %(panel_header)s; border: 0; border-top: 1px solid %(border)s; }
QFrame[role="footer"] QLabel { background: transparent; color: %(text_secondary)s; font-size: 8pt; }
QFrame[role="sectionbody"] { background: %(panel)s; border: 0; border-bottom: 1px solid %(border)s; }
QFrame[role="sectionbody"] QLabel, QFrame[role="sectionbody"] QCheckBox, QFrame[role="column"] QCheckBox { background: transparent; }
QToolButton[role="sectionhead"] { border: 0; border-bottom: 1px solid %(border)s; border-top: 1px solid %(border)s;
    text-align: left; padding: 0 8px; min-height: 26px; font-size: 8pt; font-weight: 600; letter-spacing: 0.8px; }
QToolButton[role="sectionhead"][open="true"] { background: %(section_open)s; color: %(section_open_text)s; }
QToolButton[role="sectionhead"][open="true"]:hover { background: %(section_open_hover)s; color: %(section_open_text)s; }
QToolButton[role="sectionhead"][open="false"] { background: %(section_closed)s; color: %(section_closed_text)s; }
QToolButton[role="sectionhead"][open="false"]:hover { background: %(section_closed_hover)s; color: %(section_closed_text)s; }
QToolBar { background: %(window)s; border: 0; border-bottom: 1px solid %(border)s; spacing: 6px; padding: 4px 8px; }
QToolBar QCheckBox, QToolBar QLabel { background: transparent; }
QToolBar::separator { background: %(border)s; width: 1px; margin: 4px 6px; }
QStatusBar { background: %(window)s; color: %(text_secondary)s; border-top: 1px solid %(border)s; font-size: 8.5pt; }
QStatusBar::item { border: 0; }
QStatusBar QLabel { background: transparent; color: %(text_secondary)s; }
QStatusBar QLabel[role="warn"] { color: %(warn)s; }
QMenuBar { background: %(window)s; color: %(text)s; border-bottom: 1px solid %(border)s; }
QMenuBar::item { background: transparent; padding: 4px 10px; }
QMenuBar::item:selected { background: %(control_hover)s; }
QMenu { background: %(panel_header)s; color: %(text)s; border: 1px solid %(border_strong)s; padding: 4px 0; }
QMenu::item { padding: 4px 24px; background: transparent; }
QMenu::item:selected { background: %(control_hover)s; }
QPushButton { background: %(control)s; color: %(text)s; border: 1px solid %(border)s; border-radius: 3px; padding: 0 10px; min-height: %(h)dpx; }
QPushButton:hover { background: %(control_hover)s; border-color: %(border_strong)s; }
QPushButton:pressed { background: %(control_pressed)s; }
QPushButton:focus { border: 1px solid %(focus)s; }
QPushButton:disabled { color: %(text_disabled)s; background: %(panel_header)s; border-color: %(border)s; }
QPushButton[primary="true"]:enabled { background: %(accent)s; color: %(on_accent)s; border-color: %(accent)s; font-weight: 600; }
QPushButton[primary="true"]:enabled:hover { background: %(accent_hover)s; }
QPushButton[primary="true"]:disabled { color: %(text_disabled)s; background: %(panel_header)s; }
QPushButton[badge="true"] { background: %(control)s; color: %(warn)s; border-color: %(warn)s; padding: 0 8px; min-height: 18px; }
QCheckBox { spacing: 6px; color: %(text)s; min-height: %(h)dpx; }
QCheckBox:disabled { color: %(text_disabled)s; }
QCheckBox::indicator { width: 14px; height: 14px; border: 1px solid %(border_strong)s; border-radius: 2px; background: %(control)s; }
QCheckBox::indicator:hover { border-color: %(text_secondary)s; }
QCheckBox::indicator:checked { background: %(accent)s; border-color: %(accent)s; image: %(tick)s; }
QCheckBox::indicator:disabled { background: %(panel_header)s; border-color: %(border)s; }
QCheckBox:focus { color: %(accent_hover)s; }
QComboBox, QDoubleSpinBox, QSpinBox, QLineEdit { background: %(control)s; color: %(text)s; border: 1px solid %(border)s; border-radius: 3px; padding: 0 6px; min-height: %(h)dpx; }
QComboBox:hover, QDoubleSpinBox:hover { border-color: %(border_strong)s; }
QComboBox:focus, QDoubleSpinBox:focus, QLineEdit:focus { border-color: %(focus)s; }
QComboBox:disabled, QDoubleSpinBox:disabled { color: %(text_disabled)s; background: %(panel_header)s; }
QComboBox::drop-down { border: 0; width: 18px; background: transparent; }
QComboBox QAbstractItemView { background: %(panel_header)s; color: %(text)s; border: 1px solid %(border_strong)s; selection-background-color: %(control_hover)s; selection-color: %(text)s; outline: 0; }
QDoubleSpinBox::up-button, QDoubleSpinBox::down-button { width: 14px; border: 0; background: transparent; }
QSlider { background: transparent; border: 0; min-height: 18px; }
QSlider::groove:horizontal { margin: 0; }
QSlider::groove:horizontal { height: 2px; background: %(border_strong)s; border: 0; border-radius: 1px; }
QSlider::sub-page:horizontal { height: 2px; background: %(border_strong)s; border: 0; border-radius: 1px; }
QSlider::add-page:horizontal { height: 2px; background: %(border_strong)s; border: 0; border-radius: 1px; }
QSlider::handle:horizontal { width: 10px; height: 10px; margin: -4px 0; border-radius: 5px; background: %(accent)s; border: 0; }
QSlider::handle:horizontal:hover { background: %(accent_hover)s; }
QSlider::handle:horizontal:pressed { background: %(accent_hover)s; }
QSlider::handle:horizontal:disabled { background: %(text_disabled)s; }
QProgressBar { background: %(control)s; border: 0; border-radius: 1px; max-height: 4px; min-height: 4px; text-align: center; color: transparent; }
QProgressBar::chunk { background: %(accent)s; border-radius: 1px; }
QListWidget { background: %(canvas)s; color: %(text)s; border: 1px solid %(border)s; }
QListWidget::item { padding: 2px 4px; }
QListWidget::item:selected { background: %(control_hover)s; color: %(text)s; }
QScrollArea { background: %(panel)s; border: 0; }
QScrollArea > QWidget > QWidget { background: %(panel)s; }
QScrollBar:vertical { background: transparent; width: 10px; margin: 0; }
QScrollBar::handle:vertical { background: %(border_strong)s; border-radius: 4px; min-height: 24px; margin: 1px 2px; }
QScrollBar::handle:vertical:hover { background: %(text_disabled)s; }
QScrollBar::add-line, QScrollBar::sub-line { height: 0; width: 0; }
QScrollBar::add-page, QScrollBar::sub-page { background: transparent; }
QSplitter::handle { background: %(window)s; }
QSplitter::handle:horizontal { width: 4px; }
QSplitter::handle:vertical { height: 4px; }
QSplitter::handle:hover { background: %(border_strong)s; }
QMessageBox, QDialog { background: %(panel)s; }
''' % t


def apply_theme(app: QApplication | None = None):
    """Fusion + neutral palette + QSS, app-wide. Idempotent."""
    app = app or QApplication.instance()
    if app is None:
        return
    app.setStyle('Fusion')
    app.setFont(load_font())
    app.setPalette(palette())
    app.setStyleSheet(qss(_tick_path()))


def _tick_path() -> str:
    """Write a small neutral tick glyph (dark on accent) into the per-user app data dir and return its QSS url path.

    The file is regenerated on every call, never trusted from a previous run, and lives outside the shared temp root.
    """
    from PySide6.QtCore import Qt, QPointF, QStandardPaths
    from PySide6.QtGui import QImage, QPainter, QPen
    base = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppDataLocation)
    ui_dir = os.path.join(base, 'deblur', 'ui')
    os.makedirs(ui_dir, exist_ok=True)
    path = os.path.join(ui_dir, 'tick.png')
    img = QImage(14, 14, QImage.Format.Format_ARGB32); img.fill(0)
    p = QPainter(img); p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setPen(QPen(QColor(T['on_accent']), 1.8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
    p.drawPolyline([QPointF(3.5, 7.5), QPointF(6, 10), QPointF(10.5, 4)])
    p.end()
    if not img.save(path):
        raise OSError(f'cannot write UI glyph to {path}')
    return path.replace('\\', '/')


def _qss_url(path: str) -> str:
    """Quoted QSS url() value; escapes backslashes and double quotes in the path."""
    escaped = path.replace('\\', '\\\\').replace('"', '\\"')
    return f'url("{escaped}")'
