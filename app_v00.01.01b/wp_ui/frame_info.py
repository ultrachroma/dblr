"""V0101B-W13: keep the Frame area exactly as tall as its content (wrapped warning/error text must never be cut off)."""
from __future__ import annotations

from PySide6.QtCore import QEvent, QObject, QTimer


class FitHeight(QObject):
    """Sets a QScrollArea's fixed height to the height its widget needs at the current width.

    A wrapped QLabel inside a QScrollArea reports a sizeHint that ignores height-for-width, so the area stays one
    line short and the text is clipped. Re-fit on resize and on every layout change of the content.
    """

    def __init__(self, scroll):
        super().__init__(scroll)
        self.scroll = scroll
        self._pending = False
        scroll.installEventFilter(self)
        scroll.widget().installEventFilter(self)
        scroll.viewport().installEventFilter(self)

    def eventFilter(self, obj, event):
        if event.type() in (QEvent.Type.Resize, QEvent.Type.LayoutRequest) and not self._pending:
            self._pending = True
            QTimer.singleShot(0, self.refit)
        return False

    def refit(self):
        self._pending = False
        inner = self.scroll.widget()
        lay = inner.layout()
        width = self.scroll.viewport().width()
        if lay is None or width <= 0:
            return
        need = lay.totalHeightForWidth(width) if lay.hasHeightForWidth() else lay.sizeHint().height()
        need = max(need, lay.minimumSize().height()) + 2 * self.scroll.frameWidth()
        if self.scroll.height() != need:
            self.scroll.setFixedHeight(need)
