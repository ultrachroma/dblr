"""DeBlur desktop application entry point: python -m app.wp_integration.main."""
import logging
import sys

from PySide6.QtCore import Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QApplication, QMessageBox

from app.wp_integration.services import build_services
from app.wp_integration.single_instance import SingleInstance
from app.version import APP_TITLE
from app.wp_ui.window import MainWindow


class DeBlurWindow(MainWindow):
    """Exit (File > Exit, Ctrl+Q, window X) is handled by MainWindow.request_exit (W18)."""


def bring_to_front(window):
    """Restore a minimised window and raise/activate it (Windows may only flash the taskbar)."""
    window.setWindowState((window.windowState() & ~Qt.WindowMinimized) | Qt.WindowActive)
    window.show()
    window.raise_()
    window.activateWindow()


HEADLESS_PLATFORMS = ("offscreen", "minimal")


def configure_app_name(app):
    """Display name only; organization/application names keep the settings path. Equals the window title so
    Qt's Windows title suffix (" - <display name>") is not appended (W55)."""
    app.setApplicationDisplayName(APP_TITLE)


def already_open_notice():
    """Tell the user the running window was raised. Headless or offscreen runs have nobody to answer a
    modal dialog, so they log and return instead of blocking (W51)."""
    if QGuiApplication.platformName() in HEADLESS_PLATFORMS:
        logging.getLogger("deblur").info("DeBlur is already open; headless run, not showing a dialog")
        return
    QMessageBox.information(None, "DBLR", "DBLR is already open. The open window was brought to the front.")


def main(argv=None, instance_key=None):
    """instance_key: test seam for the single-instance name. Production calls main() with the default key."""
    app = QApplication(sys.argv if argv is None else argv)
    configure_app_name(app)
    guard = SingleInstance(instance_key)
    if not guard.acquire():
        already_open_notice()
        return 0
    try:
        window = DeBlurWindow(build_services())
        guard.raise_requested.connect(lambda: bring_to_front(window))
        window.show()
        return app.exec()
    finally:
        guard.release()


if __name__ == "__main__":
    raise SystemExit(main())
