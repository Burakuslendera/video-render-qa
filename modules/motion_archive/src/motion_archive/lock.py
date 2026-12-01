"""Writer lock: an OS file lock (``msvcrt.locking`` on Windows, ``flock`` elsewhere) on ``archive/.lock``.

The OS drops the lock when its holder dies, so a killed writer never leaves a stale lock behind. The lock
file itself is never deleted. Waiting is polled; a timeout raises ``LockTimeout`` (exit 75).
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

from .errors import LockTimeout

DEFAULT_WAIT_S = 60.0


_HELD: dict[str, int] = {}      # lock files this process holds right now (a library caller must hold it to write)


def _norm(path) -> str:
    return os.path.normcase(os.path.abspath(path))


class WriterLock:
    @staticmethod
    def is_held(path) -> bool:
        return _HELD.get(_norm(path), 0) > 0

    def __init__(self, path: Path, wait_s: float = DEFAULT_WAIT_S):
        self.path = Path(path)
        self.wait_s = wait_s
        self._fd: int | None = None

    def _try(self) -> bool:
        fd = self._fd
        assert fd is not None
        try:
            if sys.platform == "win32":
                import msvcrt
                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except OSError:
            return False

    def acquire(self) -> "WriterLock":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o644)
        end = time.monotonic() + self.wait_s
        while not self._try():
            if time.monotonic() >= end:
                os.close(self._fd)
                self._fd = None
                raise LockTimeout(f"archive writer lock not acquired within {self.wait_s:g} s")
            time.sleep(0.05)
        _HELD[_norm(self.path)] = _HELD.get(_norm(self.path), 0) + 1
        return self

    def release(self) -> None:
        if self._fd is None:
            return
        try:
            if sys.platform == "win32":
                import msvcrt
                os.lseek(self._fd, 0, os.SEEK_SET)
                msvcrt.locking(self._fd, msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(self._fd, fcntl.LOCK_UN)
        except OSError:
            pass
        os.close(self._fd)
        self._fd = None
        k = _norm(self.path)
        _HELD[k] = _HELD.get(k, 1) - 1
        if _HELD[k] <= 0:
            _HELD.pop(k, None)

    def __enter__(self):
        return self.acquire()

    def __exit__(self, *exc):
        self.release()
