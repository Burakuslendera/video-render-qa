"""Content-addressed object store: ``objects/sha256/aa/bb/<sha256>.<ext>``.

* Writes are atomic: ``.<hex>.<rand>.partial`` -> fsync -> re-hash -> ``os.replace``.
* An existing object with the same hash is left alone; the same name with other bytes is an AR03 failure.
* Text objects are linted before they are written (LFS content is invisible to leak-guard).
* A crash can leave ``*.partial`` files or an object no catalog line refers to; only ``*.partial`` is
  ever removed, and only by a process that holds the writer lock.
"""
from __future__ import annotations

import os
import re
import secrets
from dataclasses import dataclass
from pathlib import Path

from .errors import GateFailure, IOFailure
from .ids import HEX64_RE, SHA_REF_RE, sha256_bytes
from .lint import Rules, lint_text_object, require_clean

POINTER_PREFIX = b"version https://git-lfs"
EXT_RE = re.compile(r"[a-z0-9]{1,8}")


def crash_point(name: str) -> None:
    """Test hook: ``MOTION_ARCHIVE_TEST_CRASH_AT=<name>`` ends the process abruptly at that point."""
    if os.environ.get("MOTION_ARCHIVE_TEST_CRASH_AT") == name:
        os._exit(137)


def is_pointer(data: bytes) -> bool:
    return len(data) < 1024 and data.startswith(POINTER_PREFIX)


def pointer_size(data: bytes) -> int | None:
    m = re.search(rb"^size (\d+)$", data, re.M)
    return int(m.group(1)) if m else None


def replace_with_retry(src: Path, dst: Path, *, tries: int | None = None, step_s: float | None = None) -> None:
    """``os.replace`` that retries PermissionError (Windows: a reader holds the target open)."""
    import time
    tries = REPLACE_TRIES if tries is None else tries
    step_s = REPLACE_STEP_S if step_s is None else step_s
    for i in range(tries):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if i == tries - 1:
                raise IOFailure("replace failed: the target stays open in another process") from None
            time.sleep(step_s * (i + 1))


REPLACE_TRIES = 10
REPLACE_STEP_S = 0.1


@dataclass
class Store:
    root: Path              # .../objects/sha256
    rules: Rules | None = None

    def path_for(self, hexd: str, ext: str) -> Path:
        return self.root / hexd[0:2] / hexd[2:4] / f"{hexd}.{ext}"

    def find(self, hexd: str) -> Path | None:
        d = self.root / hexd[0:2] / hexd[2:4]
        if not d.is_dir():
            return None
        for p in sorted(d.iterdir()):
            if p.name.startswith(hexd + ".") and not p.name.endswith(".partial"):
                return p
        return None

    def find_ref(self, ref: str) -> Path | None:
        if not SHA_REF_RE.fullmatch(ref):
            return None
        return self.find(ref[7:])

    def all_objects(self):
        if not self.root.is_dir():
            return
        for p in sorted(self.root.rglob("*")):
            if p.is_file() and not p.name.endswith(".partial"):
                yield p

    def clean_partials(self) -> int:
        n = 0
        if self.root.is_dir():
            for p in self.root.rglob("*.partial"):
                try:
                    p.unlink()
                    n += 1
                except OSError:
                    pass
        return n

    def lint(self, data: bytes, ext: str, label: str) -> list:
        if self.rules is None:
            return []
        return lint_text_object(self.rules, data, ext, label)

    def put(self, data: bytes, ext: str, *, label: str = "object", lint: bool = True) -> str:
        """Write ``data``; returns ``sha256:<hex>``. Lint runs first for text extensions."""
        if not EXT_RE.fullmatch(ext):
            raise GateFailure("bad object extension")
        if lint:
            require_clean(self.lint(data, ext, label))
        hexd = sha256_bytes(data)
        dst = self.path_for(hexd, ext)
        existing = self.find(hexd)
        if existing is not None:
            if sha256_bytes(existing.read_bytes()) != hexd and not is_pointer(existing.read_bytes()):
                raise GateFailure("AR03: an object with this name exists with different content")
            return "sha256:" + hexd
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.parent / f".{hexd}.{secrets.token_hex(4)}.partial"
        with open(tmp, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        if sha256_bytes(tmp.read_bytes()) != hexd:
            tmp.unlink(missing_ok=True)
            raise IOFailure("object changed while being written")
        os.replace(tmp, dst)
        crash_point("after_object")
        return "sha256:" + hexd
