"""Gate runner: configured gate commands, run in parallel on the CPU, and ``classify``.

A gate is a command in the configuration: ``[import.gates.<NAME>] cmd = [...]``. It must write a
``gate-result/1`` document. The rows of that document are the gate ids the rest of the configuration talks
about (``[import.applies]`` lists row ids per candidate kind). The engine knows no gate name.

* A row id that is configured for the kind is run; its summary uses the MEASURED verdict (a producer that
  reports WARN over a detail verdict of FAIL counts as FAIL).
* A configured gate that the kind does not list is ``SKIP`` and never enters the stable decision.
* A listed gate that cannot produce a result (missing tool, timeout, unreadable or non-gate-result output,
  missing row) is ``NOTM``. NOTM keeps a candidate out of the stable group.
* ``classify`` (``quality.classify``) is the only place that decides ``stable``.
"""
from __future__ import annotations

import os
import shlex
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from render_qa import gates as rq_gates

from . import ids, quality
from .addcmd import _json_bytes, _summary_value, sanitize_gate_doc
from .config import Config
from .errors import ConfigError
from .quality import classify, measured_verdict

__all__ = ["GateCommand", "GateConfig", "GateRun", "run_gates", "run_gates_detailed", "classify"]

DEFAULT_TIMEOUT_S = 600
_CMD_KEYS = {"cmd", "timeout_s", "provides"}
_ID_RE = rq_gates.ID_RE


@dataclass(frozen=True)
class GateCommand:
    name: str
    cmd: tuple
    timeout_s: int
    provides: tuple          # row ids this command is responsible for (default: the name)


@dataclass
class GateConfig:
    commands: dict
    applies: dict            # kind -> [row id]
    workers: int = 0

    @classmethod
    def from_config(cls, cfg: Config) -> "GateConfig":
        """Parse ``[import.gates]`` and ``[import.applies]``. Unknown keys, a bad command, or an applicable row id
        that no command provides are configuration errors (exit 2): no silent "all stable", no silent "all NOTM"."""
        sec = dict(cfg.section("import").get("gates", {}))
        workers = sec.pop("workers", 0)
        if isinstance(workers, bool) or not isinstance(workers, int) or workers < 0:
            raise ConfigError("import.gates.workers must be a non-negative integer")
        cmds: dict[str, GateCommand] = {}
        for name, spec in sec.items():
            if not isinstance(spec, dict):
                raise ConfigError(f"import.gates.{name} must be a table")
            for k in spec:
                if k not in _CMD_KEYS:
                    raise ConfigError(f"import.gates.{name}: unknown key {k}")
            c = spec.get("cmd")
            if not (isinstance(c, list) and c and all(isinstance(x, str) for x in c)):
                raise ConfigError(f"import.gates.{name}.cmd must be a non-empty list of strings")
            to = spec.get("timeout_s", DEFAULT_TIMEOUT_S)
            if isinstance(to, bool) or not isinstance(to, int) or to < 1:
                raise ConfigError(f"import.gates.{name}.timeout_s must be a positive integer")
            prov = spec.get("provides", [name])
            if not (isinstance(prov, list) and prov and all(isinstance(x, str) and _ID_RE.fullmatch(x) for x in prov)):
                raise ConfigError(f"import.gates.{name}.provides must list gate ids like C35")
            cmds[name] = GateCommand(name, tuple(c), to, tuple(prov))
        applies: dict[str, list[str]] = {}
        for kind, lst in cfg.section("import").get("applies", {}).items():
            applies[kind] = list(lst)
        gc = cls(cmds, applies, workers)
        provided = {p for c in cmds.values() for p in c.provides}
        for kind, lst in applies.items():
            for gid in lst:
                if gid not in provided:
                    raise ConfigError(f"import.applies.{kind} lists a gate id that no import.gates command provides")
        return gc

    def applies_for(self, kind: str) -> list[str]:
        if kind not in self.applies:
            raise ConfigError(f"import.applies has no entry for kind {kind!r}")
        return list(self.applies[kind])

    def all_ids(self) -> list[str]:
        return sorted({p for c in self.commands.values() for p in c.provides})

    def worker_count(self, requested: int | None = None) -> int:
        n = self.workers if requested is None else requested
        return max(1, (os.cpu_count() or 2) - 1) if n == 0 else n


@dataclass
class GateRun:
    """Everything one item produced: summaries by row id, the sanitized gate documents (bytes by sha256 hex) and
    one-line reasons for NOTM rows (never user text)."""
    summaries: dict = field(default_factory=dict)
    docs: dict = field(default_factory=dict)          # command name -> sha256 hex of the sanitized document
    doc_bytes: dict = field(default_factory=dict)     # sha256 hex -> bytes
    notes: dict = field(default_factory=dict)         # row id -> reason


def _expand(arg: str, l1: Path, out: Path, model: Path | None) -> str:
    return (arg.replace("{python}", sys.executable).replace("{l1}", str(l1)).replace("{out}", str(out))
            .replace("{model}", str(model) if model is not None else ""))


def _notm(gid: str, tool: str, why: str, run: GateRun) -> None:
    run.summaries[gid] = {"status": "NOTM", "verdict": "NOTM", "value": None, "threshold": None, "tool": tool,
                          "tool_version": "unknown", "doc": None}
    run.notes[gid] = why


def _summarise(row: Mapping[str, Any], doc: Mapping[str, Any], ref: str) -> dict:
    det = row.get("detail") or {}
    return {"status": row["status"],
            "verdict": measured_verdict(row["status"], det.get("verdict") if isinstance(det, dict) else None),
            "value": _summary_value(row.get("value")), "threshold": row.get("threshold"),
            "tool": doc["tool"], "tool_version": doc["tool_version"], "doc": ref}


def _run_command(cmd: GateCommand, l1: Path, model: Path | None, base: Path, tmp: Path) -> tuple[dict | None, str]:
    out = tmp / f"{cmd.name}.{os.getpid()}.{ids.new_nonce()}.json"
    argv = [_expand(a, l1, out, model) for a in cmd.cmd]
    try:
        p = subprocess.run(argv, capture_output=True, text=True, encoding="utf-8", errors="replace",
                           timeout=cmd.timeout_s, cwd=str(base))
    except FileNotFoundError:
        return None, "the gate tool was not found"
    except subprocess.TimeoutExpired:
        return None, "the gate command timed out"
    except OSError:
        return None, "the gate command could not be started"
    try:
        text = out.read_text(encoding="utf-8-sig") if out.exists() else p.stdout
        doc = rq_gates.loads(text)
    except (OSError, rq_gates.GateError, ValueError):
        return None, f"the gate command (exit {p.returncode}) wrote no valid gate-result/1 document"
    finally:
        out.unlink(missing_ok=True)
    return doc, "ok"


def run_gates_detailed(items: Mapping[Path, Path | None] | Sequence[Path], kind: str, cfg: GateConfig, workers: int,
                       *, rules_archive=None, base: Path | None = None, work: Path | None = None) -> dict:
    """Run the gates of ``kind`` on every item in parallel. ``items`` is a list of L1 (or take) files, or a mapping
    ``file -> model file`` for the ``{model}`` placeholder. ``rules_archive`` (an ``Archive``) sanitizes gate documents
    with the repository lint exactly like ``add`` does; without it the document is stored as produced."""
    model_of = dict(items) if isinstance(items, Mapping) else {Path(p): None for p in items}
    applies = cfg.applies_for(kind)
    base = Path(base or Path.cwd())
    results: dict[Path, GateRun] = {p: GateRun() for p in model_of}
    configured = cfg.all_ids()
    for p, run in results.items():
        for gid in configured:
            if gid not in applies:
                run.summaries[gid] = {"status": "SKIP", "verdict": "SKIP", "value": None, "threshold": None,
                                      "tool": "motion-archive", "tool_version": "n/a", "doc": None}
    need = [c for c in cfg.commands.values() if any(g in applies for g in c.provides)]
    with tempfile.TemporaryDirectory(prefix="ma-gates-", dir=str(work) if work else None) as td:
        tmp = Path(td)
        jobs = [(p, c) for p in model_of for c in need]

        def one(job):
            p, c = job
            return p, c, _run_command(c, Path(p), model_of[p], base, tmp)

        with ThreadPoolExecutor(max_workers=cfg.worker_count(workers)) as ex:
            outcomes = list(ex.map(one, jobs))
    for p, c, (doc, why) in outcomes:
        run = results[p]
        wanted = [g for g in c.provides if g in applies]
        if doc is None:
            for g in wanted:
                _notm(g, c.name, why, run)
            continue
        clean = sanitize_gate_doc(rules_archive, doc) if rules_archive is not None else doc
        body = _json_bytes(clean)
        hexd = ids.sha256_bytes(body)
        run.docs[c.name] = hexd
        run.doc_bytes[hexd] = body
        rows = {g["id"]: g for g in doc["gates"]}
        for g in wanted:
            if g in rows:
                run.summaries[g] = _summarise(rows[g], doc, "sha256:" + hexd)
            else:
                _notm(g, c.name, "the gate document has no row for this gate id", run)
    return results


def run_gates(items, kind: str, cfg: GateConfig, workers: int, **kw) -> dict:
    """``{item: {gate id: summary}}`` (contract signature of the gate runner)."""
    return {p: r.summaries for p, r in run_gates_detailed(items, kind, cfg, workers, **kw).items()}


def classify_item(summaries: Mapping[str, Mapping[str, Any]], kind: str, cfg: GateConfig,
                  child_groups: Sequence[str] = ()) -> tuple[str, str]:
    return classify(summaries, cfg.applies_for(kind), child_groups)
