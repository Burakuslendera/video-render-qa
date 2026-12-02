"""AR13: how much of the LFS storage quota the archive objects use.

``verify`` computes the same number inline (a test pins the two against each other). The pipeline ``archive`` stage
and ``sync`` call this module before they add or push anything, so a nearly full quota is seen before the write.
Bandwidth cannot be measured locally and is never reported as a pass (AR41).
"""
from __future__ import annotations

from dataclasses import dataclass

from .archive import Archive
from .store import is_pointer, pointer_size

WARN_AT = 0.5
FAIL_AT = 0.9


@dataclass(frozen=True)
class Share:
    total_bytes: int
    quota_bytes: int
    share: float
    status: str            # PASS | WARN | FAIL

    def detail(self) -> dict:
        return {"bytes": self.total_bytes, "quota_bytes": self.quota_bytes}


def status_of(share: float) -> str:
    return "FAIL" if share >= FAIL_AT else ("WARN" if share >= WARN_AT else "PASS")


def measure(arc: Archive) -> Share:
    """Sum the object sizes; an LFS pointer counts with the size it declares (a partial clone is still measured)."""
    total = 0
    for p in arc.store.all_objects():
        sz = p.stat().st_size
        if sz < 1024:
            data = p.read_bytes()
            if is_pointer(data):
                sz = pointer_size(data) or sz
        total += sz
    quota = float(arc.cfg.lfs_quota_gib) * (1 << 30)
    share = total / quota if quota else 1.0
    return Share(total, int(quota), share, status_of(share))
