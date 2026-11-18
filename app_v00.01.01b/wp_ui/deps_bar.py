"""Dependencies banner (V0101B-W12, notes 22 and 7).

Strip below the top button row. Shown only while at least one dependency is missing or changed.
Download buttons call the window's existing confirm-then-redownload slots; this widget never downloads.
"""
from __future__ import annotations

from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QListWidget, QPushButton, QVBoxLayout

from app.wp_ui import messages as M


class DepsBanner(QFrame):
    def __init__(self, dependency_list: QListWidget, download_selected: QPushButton, download_all: QPushButton, parent=None):
        super().__init__(parent)
        self.setProperty('role', 'footer')
        lay = QVBoxLayout(self); lay.setContentsMargins(8, 4, 8, 4); lay.setSpacing(4)
        row = QHBoxLayout(); row.setSpacing(6)
        self.summary = QLabel(''); self.summary.setProperty('role', 'warn'); self.summary.setWordWrap(True)
        self.details_button = QPushButton(M.DEPS_DETAILS_TEXT); self.details_button.clicked.connect(self.toggle_details)
        self.download_selected = download_selected
        self.download_all = download_all
        row.addWidget(self.summary, 1); row.addWidget(self.details_button); row.addWidget(download_selected); row.addWidget(download_all)
        self.list = dependency_list
        self.list.setVisible(False)
        lay.addLayout(row); lay.addWidget(self.list)
        self.setVisible(False)

    def set_problems(self, count: int, attempted: bool) -> None:
        self.setVisible(count > 0)
        self.summary.setText(M.DEPS_BANNER_TEXT.format(n=count))
        self.download_all.setText(M.DEPS_RETRY_TEXT if attempted else M.DEPS_DOWNLOAD_ALL_TEXT)

    def toggle_details(self) -> None:
        self.list.setVisible(self.list.isHidden())
