"""Single-instance guard (note 39): a second launch raises the running window instead of opening another.

Mechanism: a QLocalServer named per user and per app version. A launch first probes that name with a
QLocalSocket. If a server answers, the launch sends "raise" and reports that it is not the primary instance.
If nothing answers, any leftover endpoint from a crashed instance is removed and this process listens.

Key choice: the key includes APP_VERSION, so v00.01.01b and other DeBlur builds never block each other.
The v1 app (`app\\`) has no guard and cannot be changed in this unit, so v1 and v00.01.01b can still run together.
"""
from __future__ import annotations

import getpass
import re

from PySide6.QtCore import QObject, Signal
from PySide6.QtNetwork import QLocalServer, QLocalSocket

from app.version import APP_VERSION

RAISE_MESSAGE = b"raise\n"
MAX_MESSAGE_BYTES = 64
PROBE_TIMEOUT_MS = 500


def _safe(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", text) or "user"


def default_key(user: str | None = None) -> str:
    """Return the per-user, per-version server name, e.g. 'DeBlur-00.01.01b-Cx'."""
    if user is None:
        try:
            user = getpass.getuser()
        except Exception:  # no login name available (rare; keeps launch working)
            user = "user"
    return f"DeBlur-{APP_VERSION}-{_safe(user)}"


class SingleInstance(QObject):
    """Acquire the primary-instance role or hand a raise request to the running instance."""

    raise_requested = Signal()

    def __init__(self, key: str | None = None, parent=None):
        super().__init__(parent)
        self.key = key or default_key()
        self._server: QLocalServer | None = None
        self.listening = False

    def acquire(self, timeout_ms: int = PROBE_TIMEOUT_MS) -> bool:
        """True when this process is the primary instance. False when another instance was raised."""
        probe = QLocalSocket(self)
        probe.connectToServer(self.key)
        if probe.waitForConnected(timeout_ms):
            probe.write(RAISE_MESSAGE)
            probe.flush()
            probe.waitForBytesWritten(timeout_ms)
            probe.disconnectFromServer()
            probe.close()
            return False
        probe.abort()
        # Nothing answered: remove a stale endpoint left by a crashed instance, then listen.
        QLocalServer.removeServer(self.key)
        server = QLocalServer(self)
        # Restrict the endpoint to the current user where the OS supports it (POSIX; Windows ignores this).
        server.setSocketOptions(QLocalServer.UserAccessOption)
        server.newConnection.connect(self._on_new_connection)
        # Fail open: if listening fails for any reason, the app still launches (no guard, no block).
        self.listening = server.listen(self.key)
        self._server = server
        return True

    def release(self) -> None:
        """Stop listening (called on app exit). Safe to call more than once."""
        if self._server is not None:
            self._server.close()
            self._server = None
        for sock in self.findChildren(QLocalSocket):
            sock.abort()
            sock.deleteLater()
        self.listening = False

    def _on_new_connection(self) -> None:
        if self._server is None:
            return
        while self._server.hasPendingConnections():
            sock = self._server.nextPendingConnection()
            sock.setParent(self)  # owned here so release() can abort it; never a dangling Python-only object
            sock.readyRead.connect(lambda s=sock: self._on_ready_read(s))
            sock.disconnected.connect(sock.deleteLater)
            if sock.bytesAvailable():
                self._on_ready_read(sock)

    def _on_ready_read(self, sock: QLocalSocket) -> None:
        data = bytes(sock.read(MAX_MESSAGE_BYTES))  # cap input: only b"raise" is meaningful
        if RAISE_MESSAGE.strip() in data:
            self.raise_requested.emit()
        sock.disconnectFromServer()
