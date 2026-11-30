"""Atomic file writes: temp name in the same directory, flush, fsync, rename.

A reader sees either the old file or the complete new one, never half of it. A process that is killed in the
middle leaves only a temp file named ``<stem>.<12 hex>.partial<suffix>``; it never has the final name, and
``sweep_partials`` removes such leftovers at the next start.
"""
from __future__ import annotations

import os
import re
import time
import uuid
from pathlib import Path
from typing import Callable

TOKEN_LEN = 12


def new_token() -> str:
    return uuid.uuid4().hex[:TOKEN_LEN]


def partial_path(final: str | Path, token: str | None = None) -> Path:
    """Temp name next to ``final`` that keeps its extension (tools often pick the format from it)."""
    p = Path(final)
    return p.with_name(f"{p.stem}.{token or new_token()}.partial{p.suffix}")


def _partial_re(final: Path) -> re.Pattern:
    return re.compile(rf"^{re.escape(final.stem)}\.[0-9a-f]{{{TOKEN_LEN}}}\.partial{re.escape(final.suffix)}$")


def sweep_partials(final: str | Path) -> list[Path]:
    """Remove leftover temp files of ``final`` (from a run that was killed). Returns what was removed."""
    p = Path(final)
    rx = _partial_re(p)
    gone: list[Path] = []
    try:
        names = os.listdir(p.parent)
    except OSError:
        return gone
    for n in names:
        if rx.match(n):
            f = p.parent / n
            try:
                f.unlink()
                gone.append(f)
            except OSError:
                pass
    return gone


def fsync_path(path: str | Path) -> None:
    """Flush a finished file to disk (best effort on platforms that refuse to open it for writing)."""
    try:
        fd = os.open(path, os.O_RDWR)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def replace_file(src: str | Path, dst: str | Path) -> None:
    """``os.replace`` that waits a moment when a reader holds the destination open (Windows)."""
    for i in range(30):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if i == 29:
                raise
            time.sleep(0.02 * (i + 1))


def write_atomic(path: str | Path, writer: Callable, *, binary: bool = False) -> None:
    """Call ``writer(file)`` on a temp file, fsync it and rename it to ``path``. Any error removes the temp
    file and leaves ``path`` as it was."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = partial_path(p)
    try:
        if binary:
            f = open(tmp, "wb")
        else:
            f = open(tmp, "w", encoding="utf-8", newline="\n")
        with f:
            writer(f)
            f.flush()
            os.fsync(f.fileno())
        replace_file(tmp, p)
    finally:
        try:
            tmp.unlink()
        except FileNotFoundError:
            pass


def write_text_atomic(path: str | Path, text: str) -> None:
    write_atomic(path, lambda f: f.write(text))
