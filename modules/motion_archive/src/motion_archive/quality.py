"""Gate verdicts, ``classify`` (the one place that decides ``stable``) and ``quality``."""
from __future__ import annotations

from typing import Any, Mapping, Sequence

PASS, FAIL, WARN, SKIP, NOTM, INFO = "PASS", "FAIL", "WARN", "SKIP", "NOTM", "INFO"
_RANK = {PASS: 0, WARN: 1, NOTM: 2, FAIL: 3}


def measured_verdict(status: str, detail_verdict: Any = None) -> str:
    """The verdict a gate really measured. A producer that reports WARN while its detail says FAIL
    (report-only mode) counts as FAIL: the worse of the two wins; NOTM and SKIP stay as they are."""
    if status in (NOTM, SKIP, INFO):
        return status
    if status not in _RANK:
        return NOTM                             # an unknown status is not a measurement
    worst = status
    dv = detail_verdict.upper() if isinstance(detail_verdict, str) else None
    if dv in _RANK and _RANK[dv] > _RANK[worst]:
        worst = dv
    return worst


def classify(summaries: Mapping[str, Mapping[str, Any]], applies: Sequence[str],
             child_groups: Sequence[str] = ()) -> tuple[str, str]:
    """``("stable" | "excluded", reason)``. Stable needs at least one measured PASS or WARN among the
    gates that apply, no FAIL and no NOTM (a gate that applies but has no summary is NOTM), and for a
    take every child group stable. An empty list or only SKIP is never stable."""
    if not applies:
        return "excluded", "no gates configured"
    seen_ok = False
    for gid in applies:
        s = summaries.get(gid)
        v = NOTM if s is None else s.get("verdict")
        if v not in (PASS, WARN, SKIP, INFO):    # FAIL, NOTM and anything unrecognised: not stable
            v = NOTM if v != FAIL else FAIL
        if v in (FAIL, NOTM):
            return "excluded", f"gate {gid} is {v}"
        if v in (PASS, WARN):
            seen_ok = True
    if not seen_ok:
        return "excluded", "no gates measured"
    for g in child_groups:
        if g != "stable":
            return "excluded", "a child is not stable"
    return "stable", "ok"


def compute_quality(provenance: Mapping[str, Any], gates: Mapping[str, Mapping[str, Any]],
                    required: Sequence[str]) -> str:
    """``final`` only when: engine and producer trees are clean, ``required`` is not empty, every required
    gate's measured verdict is PASS or WARN, and mujoco, numpy, python and backend.kind are filled in."""
    if not required:
        return "preliminary"
    repos = provenance.get("repos", {})
    for name in ("engine", "producer"):
        r = repos.get(name) or {}
        if r.get("dirty") is not False:        # dirty, or not recorded
            return "preliminary"
    tools = provenance.get("tools", {})
    for t in ("mujoco", "numpy", "python"):
        if not tools.get(t):
            return "preliminary"
    if not (provenance.get("backend") or {}).get("kind"):
        return "preliminary"
    for gid in required:
        s = gates.get(gid)
        if s is not None and not s.get("doc"):
            s = None                            # a summary without its gate document is not a measurement
        if s is None or s.get("verdict") not in (PASS, WARN) or s.get("status") not in (PASS, WARN):
            return "preliminary"
    return "final"
