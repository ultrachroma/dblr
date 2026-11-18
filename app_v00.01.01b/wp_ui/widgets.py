"""Small reusable widgets: Section, Pane, footer, plain-role helper, ResetOnDoubleClick (moved verbatim from window.py)."""
from __future__ import annotations

from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QSizePolicy, QToolButton, QVBoxLayout, QWidget

from app.wp_ui.controls import install_click_jump


class ResetOnDoubleClick(QObject):
    """Lightroom behaviour: double-click on a slider track resets it to its default."""
    def __init__(self,slider,default):
        super().__init__(slider); self.slider=slider; self.default=default; slider.installEventFilter(self)
    def eventFilter(self,obj,event):
        if obj is self.slider and event.type()==QEvent.Type.MouseButtonDblClick and self.slider.isEnabled():
            self.slider.setValue(self.default); return True
        return False

class Section(QWidget):
    """Collapsible panel section with a small-caps heading (Lightroom right-column style)."""
    def __init__(self,title,body,expanded=True,parent=None):
        super().__init__(parent); lay=QVBoxLayout(self); lay.setContentsMargins(0,0,0,0); lay.setSpacing(0)
        self.setProperty('role','plain'); self.head=QToolButton(); self.head.setProperty('role','sectionhead'); self.head.setText(title.upper()); self.head.setCheckable(True); self.head.setChecked(expanded)
        self.head.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon); self.head.setSizePolicy(QSizePolicy.Policy.Expanding,QSizePolicy.Policy.Fixed); self.head.setCursor(Qt.CursorShape.PointingHandCursor)
        self.body=QFrame(); self.body.setProperty('role','sectionbody'); bl=QVBoxLayout(self.body); bl.setContentsMargins(8,8,8,8); bl.setSpacing(4); bl.addWidget(body)
        self._title=title
        self.head.toggled.connect(self._toggled); lay.addWidget(self.head); lay.addWidget(self.body); self._toggled(expanded)
    def _toggled(self,open_):
        # No arrows: state is shown by header colour (open = darker bar, closed = brighter bar), see theme.qss.
        self.head.setProperty('open', 'true' if open_ else 'false')
        self.head.style().unpolish(self.head); self.head.style().polish(self.head)
        self.head.setAccessibleName(f"{self._title}, {'expanded' if open_ else 'collapsed'}")
        self.body.setVisible(open_)

class Pane(QFrame):
    """Titled viewport container: 24 px title bar, canvas body, optional footer."""
    def __init__(self,title,body,footer=None,parent=None):
        super().__init__(parent); self.setProperty('role','pane'); lay=QVBoxLayout(self); lay.setContentsMargins(0,0,0,0); lay.setSpacing(0)
        bar=QFrame(); bar.setProperty('role','titlebar'); bar.setFixedHeight(24); bl=QHBoxLayout(bar); bl.setContentsMargins(8,0,8,0)
        self.title=QLabel(title.upper()); self.title.setProperty('role','heading'); bl.addWidget(self.title); bl.addStretch(1)
        lay.addWidget(bar); lay.addWidget(body,1)
        if footer is not None: lay.addWidget(footer)

def _plain(w):
    w.setProperty('role','plain'); return w

def _footer(slider):
    install_click_jump(slider)  # W07: click on the before/after track jumps to the click position
    f=QFrame(); f.setProperty('role','footer'); f.setFixedHeight(26); l=QHBoxLayout(f); l.setContentsMargins(8,0,8,0); l.setSpacing(8)
    l.addWidget(QLabel('BEFORE')); l.addWidget(slider,1); l.addWidget(QLabel('AFTER')); return f
