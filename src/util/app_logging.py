"""Bounded application log history and a Qt-safe delivery bridge."""
import logging
from collections import deque
from threading import RLock

from PySide6.QtCore import QObject, Signal


class _LogSignals(QObject):
    message = Signal(str)


class LogBuffer(logging.Handler):
    def __init__(self, capacity=2000):
        super().__init__(logging.INFO)
        self.history = deque(maxlen=capacity)
        self.signals = _LogSignals()
        self._history_lock = RLock()
        self.setFormatter(logging.Formatter('%(asctime)s  %(levelname)-7s  %(name)s: %(message)s', '%H:%M:%S'))

    def emit(self, record):
        try:
            message = self.format(record)
            with self._history_lock:
                self.history.append(message)
                self.signals.message.emit(message)
        except Exception:
            self.handleError(record)

    def subscribe(self, receiver):
        """Connect and return existing history without losing concurrent records."""
        with self._history_lock:
            self.signals.message.connect(receiver)
            return list(self.history)


def _install():
    root = logging.getLogger()
    for handler in root.handlers:
        if isinstance(handler, LogBuffer):
            return handler
    handler = LogBuffer()
    root.addHandler(handler)
    if root.level > logging.INFO:
        root.setLevel(logging.INFO)
    return handler


log_buffer = _install()
