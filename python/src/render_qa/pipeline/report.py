"""The result table: Markdown for people, JSON for tools, and a ``gate-result/1`` document for the exit code."""
from __future__ import annotations

import json
from pathlib import Path

from .. import __version__, gates
from . import atomic
from .mask import mask
from .runner import RunResult

TABLE_SCHEMA = "pipeline-table/1"


def _ascii(s: str) -> str:
    return s.encode("ascii", "backslashreplace").decode("ascii")


def _cell(s: object) -> str:
    return _ascii(str(s)).replace("|", "/").replace("\n", " ")


def _mask_gates(g: dict | None) -> dict | None:
    if g is None:
        return None
    return {**g, "worst": [mask(x) for x in g.get("worst", [])], "lessons": mask(g.get("lessons", ""))}


def table_dict(res: RunResult) -> dict:
    label, why = res.label()
    stages = []
    for r in res.stages:
        stages.append({"stage": r.name, "status": r.status, "recorded_status": r.underlying,
                       "duration_s": round(r.duration_s, 3), "exit_code": r.exit_code, "detail": mask(r.detail),
                       "notes": [mask(n) for n in r.notes], "gates": _mask_gates(r.gates), "log": r.log, "digest": r.digest,
                       "cacheable": r.cacheable, "preliminary": r.preliminary, "drift": list(r.drift)})
    return {"schema": TABLE_SCHEMA, "tool": "pipeline-run", "tool_version": __version__, "pipeline": res.manifest.name,
            "manifest_sha256": res.manifest.sha256, "selection": res.selection, "started": res.started,
            "duration_s": round(res.duration_s, 3), "overall": res.overall(), "exit_code": res.exit_code(),
            "label": label, "label_reasons": why, "interrupted": res.interrupted, "stages": stages}


def markdown(res: RunResult) -> str:
    d = table_dict(res)
    lines = [f"# pipeline-run: {_cell(d['pipeline'])}", "",
             f"Result: **{d['overall']}** ({d['label']}), exit code {d['exit_code']}, selection: {d['selection']}, "
             f"{d['duration_s']:.2f} s, started {d['started']}"]
    if d["label_reasons"]:
        lines.append("")
        lines.append("Not final: " + "; ".join(_cell(x) for x in d["label_reasons"]))
    lines += ["", "| # | stage | status | time (s) | gates | lessons | log | notes |",
              "|---|---|---|---|---|---|---|---|"]
    for i, r in enumerate(d["stages"], 1):
        g = r["gates"] or {}
        counts = ", ".join(f"{n} {k}" for k, n in sorted((g.get("counts") or {}).items()))
        gtxt = (counts + ("; " + "; ".join(g["worst"]) if g.get("worst") else "")) if g else ""
        status = r["status"] + (f" ({r['recorded_status']})" if r["status"] == "CACHE" and r["recorded_status"] else "")
        if r["drift"]:
            status += " (drift: " + ", ".join(mask(n) for n in r["drift"][:8]) + (", ..." if len(r["drift"]) > 8 else "") + ")"
        if r["preliminary"] and r["status"] not in ("SKIP", "BLOCKED"):
            status += " [preliminary]"
        notes = "; ".join([x for x in [r["detail"], *r["notes"]] if x])
        if r["status"] not in ("SKIP", "BLOCKED", "WOULD-CACHE", "WOULD-RUN") and not r["cacheable"]:
            notes = "NOT CACHEABLE: " + notes
        lines.append(f"| {i} | {_cell(r['stage'])} | {_cell(status)} | {r['duration_s']:.2f} | {_cell(gtxt)} | "
                     f"{_cell(g.get('lessons', ''))} | {_cell(r['log'] or '')} | {_cell(notes)} |")
    return "\n".join(lines) + "\n"


def write_files(res: RunResult, sdir: Path) -> None:
    d = table_dict(res)
    atomic.write_text_atomic(sdir / "table.md", markdown(res))
    atomic.write_text_atomic(sdir / "table.json", json.dumps(d, indent=2, ensure_ascii=True, allow_nan=False) + "\n")
    gates.write(sdir / "gate-result.json", res.gate_doc())
