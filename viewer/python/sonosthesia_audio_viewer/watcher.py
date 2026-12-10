"""Reload on change.

`Reloader` holds the rules and uses no Qt, so they can be tested with a
clock of the test's own: after a change wait a little, then try to open
the file, and keep trying until the reader accepts it or time runs out.
The pipeline writes a file in place and its header last, so a file that is
still being written is refused by the reader. `Watcher` connects the rules
to the file system and to a timer.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Callable, Optional

from . import document

SETTLE = 0.3        # seconds between a change and the first try
RETRY = 0.25        # between tries
GIVE_UP = 10.0      # after the change

XAS_ONLY, EVERYTHING = "xas", "everything"


def what_to_reload(old: Optional[document.XasData], new: document.XasData) -> str:
    """Only the XAS side when the file was made from the same audio."""
    if old is None:
        return EVERYTHING
    before, after = old.source.get("sha256"), new.source.get("sha256")
    return XAS_ONLY if before and before == after else EVERYTHING


def stamp(path) -> Optional[tuple]:
    try:
        st = Path(path).stat()
        return st.st_mtime_ns, st.st_size
    except OSError:
        return None


class Reloader:
    """`changed()` when the file may have been rewritten, then `poll()`
    until it returns something other than WAIT."""
    WAIT, IDLE = "wait", "idle"

    def __init__(self, path, load: Callable = document.load_xas,
                 clock: Callable[[], float] = time.monotonic):
        self.path = Path(path)
        self.load = load
        self.clock = clock
        self.seen = stamp(self.path)
        self._next = None
        self._deadline = None
        self.error = ""

    @property
    def pending(self) -> bool:
        return self._next is not None

    def changed(self) -> bool:
        """Note a change. Returns whether the file is in fact different
        from the one last loaded."""
        now = stamp(self.path)
        if now == self.seen:
            return False
        self.seen = now
        self._next = self.clock() + SETTLE
        self._deadline = self.clock() + GIVE_UP
        return True

    def poll(self):
        """IDLE when nothing is pending, WAIT when it is too early or the
        file is not finished, the loaded XasData when the reader accepts
        it, or None when time has run out (`error` says why)."""
        if not self.pending:
            return self.IDLE
        now = self.clock()
        if now < self._next:
            return self.WAIT
        try:
            data = self.load(self.path)
        except (ValueError, OSError, KeyError) as exc:
            self.error = str(exc)
            if now >= self._deadline:
                self._next = self._deadline = None
                return None
            self._next = now + RETRY
            return self.WAIT
        self.seen = stamp(self.path)
        self._next = self._deadline = None
        self.error = ""
        return data


def make_watcher(path, parent=None):
    """A Qt object that watches `path` and emits `reloaded(XasData)` or
    `failed(str)`. Imported here so the rules above need no Qt."""
    from PySide6 import QtCore

    class Watcher(QtCore.QObject):
        reloaded = QtCore.Signal(object)
        failed = QtCore.Signal(str)

        def __init__(self, path, parent=None):
            super().__init__(parent)
            self.reloader = Reloader(path)
            self.files = QtCore.QFileSystemWatcher(self)
            # the folder: a rewritten file can drop out of a watch on the file itself
            self.files.addPath(str(Path(path).parent))
            self.files.addPath(str(path))
            self.files.directoryChanged.connect(self.check)
            self.files.fileChanged.connect(self.check)
            self.timer = QtCore.QTimer(self)
            self.timer.setInterval(100)
            self.timer.timeout.connect(self.poll)
            # not every platform reports a file rewritten in place
            self.backstop = QtCore.QTimer(self)
            self.backstop.setInterval(1000)
            self.backstop.timeout.connect(self.check)
            self.backstop.start()

        def check(self, *_):
            path = str(self.reloader.path)
            if path not in self.files.files() and self.reloader.path.exists():
                self.files.addPath(path)
            if self.reloader.changed() and not self.timer.isActive():
                self.timer.start()

        def poll(self):
            result = self.reloader.poll()
            if result == Reloader.WAIT:
                return
            self.timer.stop()
            if result is None:
                self.failed.emit(self.reloader.error)
            elif result != Reloader.IDLE:
                self.reloaded.emit(result)

        def stop(self):
            self.timer.stop()
            self.backstop.stop()
            for watched in self.files.files() + self.files.directories():
                self.files.removePath(watched)

    return Watcher(path, parent)
