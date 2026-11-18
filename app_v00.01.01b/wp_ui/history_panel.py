"""V0101B-W35 History panel (S9, note 38): list of param states, click = restore, Snapshot button.

View only: the window owns the ParamHistory (wp_history.param_history) and passes its entries in.
Never touches the mask.
"""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QLabel, QListWidget, QListWidgetItem, QPushButton, QVBoxLayout, QWidget

EMPTY_TEXT = "No changes yet"
SNAPSHOT_BUTTON_TEXT = "Snapshot..."
SNAPSHOT_BUTTON_TIP = "Keep a named copy of the current settings. Snapshots are never removed."
SNAPSHOT_MARK = "[Snapshot] "
ROW_TIP = "{utc}. Click to restore these settings (adds a 'Restored' step)."
LIST_MAX_HEIGHT = 160


class HistoryPanel(QWidget):
    restore_requested = Signal(int)   # index into ParamHistory.entries (oldest = 0)
    snapshot_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self); lay.setContentsMargins(0, 0, 0, 0); lay.setSpacing(4)
        self.empty = QLabel(EMPTY_TEXT); self.empty.setProperty('role', 'muted')
        self.list = QListWidget(); self.list.setMaximumHeight(LIST_MAX_HEIGHT)
        self.list.itemClicked.connect(self._clicked)
        self.snapshot_button = QPushButton(SNAPSHOT_BUTTON_TEXT); self.snapshot_button.setToolTip(SNAPSHOT_BUTTON_TIP)
        self.snapshot_button.clicked.connect(lambda _=False: self.snapshot_requested.emit())
        lay.addWidget(self.empty); lay.addWidget(self.list); lay.addWidget(self.snapshot_button)
        self.set_entries([])

    def set_entries(self, entries):
        """Show entries newest first. Empty list shows the empty-state text instead of the list."""
        self.list.clear()
        for index in range(len(entries) - 1, -1, -1):
            e = entries[index]
            item = QListWidgetItem((SNAPSHOT_MARK + e.label) if e.snapshot is not None else e.label)
            item.setData(Qt.ItemDataRole.UserRole, index)
            item.setToolTip(ROW_TIP.format(utc=e.utc))
            self.list.addItem(item)
        has = bool(entries)
        self.empty.setVisible(not has); self.list.setVisible(has)

    def _clicked(self, item):
        self.restore_requested.emit(int(item.data(Qt.ItemDataRole.UserRole)))
