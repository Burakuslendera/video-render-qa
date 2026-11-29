"""The pipeline runner: cache decision, execution, state.

For every stage, in dependency order:

1. Build the stage's provenance record (``provenance.collect``) from its declared inputs, the verbatim command,
   the allow-listed environment, the tools and the git state. Its ``digest`` is the cache key.
2. The stage is CACHE (skipped) when ``.pipeline/state.json`` has a good entry with the same digest, the stage
   ``run.json`` is valid with the same digest, and the declared outputs on disk still hash to the recorded
   values. Anything else runs the stage. A stage that is not cacheable (see ``keying``) always runs.
3. A run writes the outputs under temp names and renames them only after the command and its gate file passed;
   then ``run.json`` and ``state.json`` are written atomically. FAIL or NOTM stops every later stage.

A stage never gets a better status than the evidence: exit code 0 without its declared gate file is NOTM, a
gate document that is FAIL or NOTM overrides exit code 0, and an exit code other than 0 is never PASS.
"""
from __future__ import annotations

import contextlib
import datetime as _dt
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping

from .. import __version__, gates, provenance
from ..gpu_lock import _exit_on_termination_signals, _try_lock_fd, _unlock_fd, gpu_lock
from ..proctree import run_tracked
from . import atomic, keying
from .manifest import Manifest, Stage, norm_path

STATE_SCHEMA = "pipeline-state/1"
STATE_DIR = ".pipeline"
GOOD = ("PASS", "WARN")


class UsageProblem(Exception):
    """The request cannot be carried out as given (exit code 2)."""


class IoProblem(Exception):
    """A file or tool the run needs is missing or unreadable (exit code 3)."""


@dataclass
class Options:
    work: Path | None = None            # state directory root (default: the manifest directory)
    resume: bool = False
    from_stage: str | None = None
    only: str | None = None
    no_cache: bool = False
    dry_run: bool = False
    lock_wait_s: float = 30.0           # seconds between attempts while the GPU lock is busy
    lock_max_wait_s: float = 3600.0
    gpu_lock_path: Path | None = None


@dataclass
class StageResult:
    name: str
    status: str                         # PASS WARN FAIL NOTM CACHE BLOCKED SKIP (WOULD-CACHE / WOULD-RUN in a dry run)
    underlying: str | None = None       # for CACHE: the recorded PASS or WARN
    duration_s: float = 0.0
    detail: str = ""
    notes: list[str] = field(default_factory=list)
    gates: dict | None = None           # summary of the stage's gate document
    log: str | None = None
    digest: str | None = None
    cacheable: bool = True
    preliminary: bool = False
    exit_code: int | None = None

    @property
    def effective(self) -> str:
        """Status as a gate status: CACHE counts as what was recorded, BLOCKED as not measured."""
        if self.status == "CACHE":
            return self.underlying or "PASS"
        return {"BLOCKED": "NOTM"}.get(self.status, self.status)


@dataclass
class RunResult:
    manifest: Manifest
    stages: list[StageResult]
    started: str
    duration_s: float
    interrupted: bool = False
    selection: str = "all"
    dry_run: bool = False

    def gate_doc(self) -> dict:
        rows = []
        for i, r in enumerate(self.stages, 1):
            st = r.effective if r.effective in gates.STATUSES else gates.NOTM
            rows.append(gates.make_gate(f"PL{i:02d}", r.name, st, round(r.duration_s, 3), None,
                                        (r.gates or {}).get("lessons") or None,
                                        {"status": r.status, "cached": r.status == "CACHE", "detail": r.detail}))
        inputs = {"manifest": self.manifest.sha256} if self.manifest.sha256 else {}
        return gates.make_result("pipeline-run", __version__, rows, inputs)

    def overall(self) -> str:
        return gates.overall(self.gate_doc())

    def exit_code(self) -> int:
        return gates.exit_code(self.gate_doc())

    def label(self) -> tuple[str, list[str]]:
        """``final`` only when every stage ran or was cached with PASS and no tree was dirty."""
        why: list[str] = []
        ov = self.overall()
        if ov == gates.FAIL:
            return "failed", ["a stage failed"]
        if ov == gates.NOTM or self.interrupted:
            return "incomplete", ["a stage was not measured or the run was interrupted"]
        if any(r.status == "SKIP" for r in self.stages):
            why.append("stages were skipped by --from/--only")
        if any(r.effective == "WARN" for r in self.stages):
            why.append("a stage has warnings")
        if any(r.preliminary for r in self.stages):
            why.append("uncommitted changes in a repository (dirty tree)")
        if why:
            return ("partial" if any(r.status == "SKIP" for r in self.stages) else "preliminary"), why
        return "final", []


# ---------------------------------------------------------------- state

class State:
    def __init__(self, path: Path):
        self.path = path
        self.data: dict[str, Any] = {"schema": STATE_SCHEMA, "stages": {}}
        self.problem: str | None = None
        if path.exists():
            try:
                d = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(d, dict) and d.get("schema") == STATE_SCHEMA and isinstance(d.get("stages"), dict):
                    self.data = d
                else:
                    self.problem = "state.json has an unknown shape; ignored (nothing is cached)"
            except (OSError, ValueError) as e:
                self.problem = f"state.json unreadable ({e}); ignored (nothing is cached)"

    def entry(self, name: str) -> dict | None:
        e = self.data["stages"].get(name)
        return e if isinstance(e, dict) else None

    def set(self, name: str, entry: dict) -> None:
        self.data["stages"][name] = entry
        self.save()

    def save(self) -> None:
        atomic.write_text_atomic(self.path, json.dumps(self.data, indent=2, sort_keys=True, ensure_ascii=True) + "\n")


@contextlib.contextmanager
def _pipeline_mutex(path: Path):
    """Only one pipeline-run per work directory (OS file lock; the OS drops it when the process dies)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        if not _try_lock_fd(fd):
            raise IoProblem(f"another pipeline-run is active in this work directory ({path.parent})")
        try:
            yield
        finally:
            _unlock_fd(fd)
    finally:
        os.close(fd)


def _now() -> str:
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


def summarize_gates(doc: Mapping) -> dict:
    counts: dict[str, int] = {}
    worst: list[str] = []
    lessons: list[str] = []
    for g in doc.get("gates", []):
        counts[g["status"]] = counts.get(g["status"], 0) + 1
        if g.get("lesson"):
            for x in str(g["lesson"]).split(","):
                if x.strip() and x.strip() not in lessons:
                    lessons.append(x.strip())
        if g["status"] in (gates.FAIL, gates.NOTM, gates.WARN) and len(worst) < 3:
            v = g.get("value")
            worst.append(f"{g['id']} {g['status']}" + (f" value={v}" if v is not None else "")
                         + (f" ({g['threshold']})" if g.get("threshold") else ""))
    return {"overall": gates.overall(doc), "counts": counts, "worst": worst, "lessons": ", ".join(lessons)}


class Runner:
    def __init__(self, manifest: Manifest, opts: Options, log: Callable[[str], None] | None = None):
        self.m = manifest
        self.o = opts
        self.say = log or (lambda s: print(s, file=sys.stderr, flush=True))
        self.work = Path(os.path.realpath(opts.work)) if opts.work else manifest.base
        self.sdir = self.work / STATE_DIR
        self.state = State(self.sdir / "state.json")
        self._tools: tuple[dict, dict] | None = None
        self.roots = [r for r in (provenance.git_root(manifest.repo),
                                  provenance.git_root(manifest.studio_repo) if manifest.studio_repo else None) if r]
        self.exclude: list[Path] = [self.sdir, *[p for s in manifest.stages for p in s.outputs.values()]]

    # ------------------------------------------------------------ selection and preflight

    def _closure(self, names: set[str]) -> set[str]:
        out: set[str] = set()
        stack = list(names)
        while stack:
            n = stack.pop()
            for d in self.m.stage(n).deps:
                if d not in out:
                    out.add(d)
                    stack.append(d)
        return out

    def select(self) -> tuple[set[str], str]:
        names = [s.name for s in self.m.stages]
        for opt, v in (("--from", self.o.from_stage), ("--only", self.o.only)):
            if v is not None and v not in names:
                raise UsageProblem(f"{opt}: no stage named {v!r} (stages: {', '.join(names)})")
        if self.o.only:
            return {self.o.only}, f"only {self.o.only}"
        if self.o.from_stage:
            i = names.index(self.o.from_stage)
            return set(names[i:]), f"from {self.o.from_stage}"
        return set(names), "all"

    def preflight(self, selected: set[str]) -> None:
        problems: list[str] = []
        outputs = [(s.name, nm, p) for s in self.m.stages for nm, p in s.outputs.items()]
        for root in self.roots:
            rels = {id(p): provenance._rel_posix(root, p) for _, _, p in outputs}
            specs = [f":(literal){r}" for r in rels.values() if r is not None]
            if not specs:
                continue
            listed = provenance._git(["ls-files", "-z", "--", *specs], root) or b""
            names = [n for n in listed.decode("utf-8", "surrogateescape").split(chr(0)) if n]
            for sname, nm, p in outputs:
                r = rels[id(p)]
                if r is not None and any(n == r or n.startswith(r + "/") for n in names):
                    raise UsageProblem(f"stage {sname}: output {nm!r} is a tracked file; excluding it from the "
                                       f"source-tree hash would hide a real source change")
        for s in self.m.stages:
            if s.name not in selected:
                continue
            for nm, p in s.inputs.items():
                if norm_path(p) in self.m.producers:
                    continue
                if p.is_dir():
                    problems.append(f"stage {s.name}: input {nm!r} is a directory (declare files)")
                elif not p.is_file():
                    problems.append(f"stage {s.name}: input {nm!r} does not exist ({p.name}) and no stage produces it")
        if problems:
            raise IoProblem("; ".join(problems))

    # ------------------------------------------------------------ keys

    def tools(self) -> tuple[dict, dict]:
        if self._tools is None:
            tools, notes, errors = provenance.tool_versions(self.m.blender, self.m.ffmpeg, self.m.python)
            if errors:
                raise IoProblem("; ".join(sorted(set(errors.values()))))
            self._tools = (tools, notes)
        return self._tools

    def _file_names(self, kind: str, files: Mapping[str, Path]) -> dict[str, Path]:
        return {f"{kind}.{k}": v for k, v in files.items()}

    def evaluate(self, stage: Stage) -> tuple[dict, list[str]]:
        """Provenance record (key) of the stage now, and the reasons it is not cacheable."""
        missing = [nm for nm, p in stage.inputs.items() if not p.is_file()]
        if missing:
            raise FileNotFoundError("input not available: " + ", ".join(missing))
        tools, notes = self.tools()
        with contextlib.chdir(self.m.base):
            argv = keying.expand(stage, outputs=stage.outputs)
            declared = {norm_path(p) for p in (*stage.inputs.values(), *stage.outputs.values())}
            implicit, reasons = keying.analyze(stage, argv, base=self.m.base, declared=declared, roots=self.roots,
                                               hash_undeclared=stage.hash_undeclared)
            env = keying.child_env(stage)
            slice_ = keying.env_slice(env, keying.allow_patterns(self.m.env_allow, stage))
            repos = {"engine": provenance.git_state(self.m.repo, self.exclude)}
            if self.m.studio_repo:
                repos["studio"] = provenance.git_state(self.m.studio_repo, self.exclude)
            running = {"tools": tools, "tool_notes": notes, "tool_errors": {}, "repos": repos,
                       "locks": provenance.discover_locks(provenance.git_root(self.m.repo), None)}
            rec = provenance.collect(self._file_names("in", stage.inputs), command=argv, repo=self.m.repo,
                                     studio_repo=self.m.studio_repo, exclude=self.exclude, verbatim_command=True,
                                     env=slice_, implicit=implicit, running=running)
        if not rec["cacheable"]:
            reasons = [*reasons, "not inside a git repository with a readable source tree: results are never cached"]
        return rec, reasons

    def _run_json(self, stage: Stage) -> Path:
        return self.sdir / "stages" / stage.name / "run.json"

    def _outputs_now(self, stage: Stage) -> dict[str, str] | None:
        try:
            return provenance.hash_files(self._file_names("out", stage.outputs))
        except (OSError, provenance.ProvenanceError):
            return None

    def _good_entry(self, stage: Stage) -> tuple[dict | None, dict | None]:
        """(state entry, record) of a stage whose last result was PASS or WARN with a valid record."""
        e = self.state.entry(stage.name)
        if not e or e.get("status") not in GOOD or e.get("definition") != stage.definition(self.m.base):
            return None, None
        try:
            return e, provenance.read(self._run_json(stage))
        except (OSError, ValueError):
            return None, None

    def is_cached(self, stage: Stage, rec: Mapping) -> tuple[bool, str]:
        e, prev = self._good_entry(stage)
        if e is None or prev is None:
            return False, "no good result recorded"
        if e.get("digest") != rec["digest"] or prev.get("digest") != rec["digest"]:
            return False, "key changed (inputs, command, environment, tools or source tree)"
        now = self._outputs_now(stage)
        if now is None or now != (prev.get("outputs") or {}):
            return False, "outputs on disk differ from the record"
        return True, ""

    def is_good_without_key(self, stage: Stage) -> bool:
        """For --resume/--from/--only: the recorded result is good, and its inputs and outputs still hash equal."""
        e, prev = self._good_entry(stage)
        if e is None or prev is None:
            return False
        try:
            if provenance.hash_files(self._file_names("in", stage.inputs)) != prev.get("inputs"):
                return False
        except (OSError, provenance.ProvenanceError):
            return False
        now = self._outputs_now(stage)
        return now is not None and now == (prev.get("outputs") or {})

    # ------------------------------------------------------------ running

    def _gate_of(self, stage: Stage, path: Path) -> tuple[dict | None, str | None]:
        try:
            return gates.read(path), None
        except FileNotFoundError:
            return None, f"gate file {stage.gate!r} was not written"
        except (gates.GateError, OSError, ValueError) as e:
            return None, f"gate file {stage.gate!r} is not a valid gate-result/1 document: {str(e)[:200]}"

    def _execute(self, stage: Stage, rec: dict, log_path: Path) -> StageResult:
        res = StageResult(stage.name, "NOTM", digest=rec["digest"], log=log_path.relative_to(self.work).as_posix())
        finals = dict(stage.outputs)
        token = atomic.new_token()
        temps = {nm: (atomic.partial_path(p, token) if stage.atomic else p) for nm, p in finals.items()}
        for p in finals.values():
            p.parent.mkdir(parents=True, exist_ok=True)
            atomic.sweep_partials(p)
        if not stage.atomic:
            for p in finals.values():   # the command writes the final path itself: no old content may survive it
                p.unlink(missing_ok=True)
            res.notes.append("non-atomic outputs: the command writes the final paths itself")
        self.state.set(stage.name, {"status": "RUNNING", "digest": rec["digest"], "started": _now(),
                                    "definition": stage.definition(self.m.base)})
        argv = keying.expand(stage, outputs=temps)
        env = keying.child_env(stage)
        t0 = time.monotonic()
        rc: int | None = None
        problem: str | None = None
        try:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(log_path, "wb") as logf:
                try:
                    if stage.lock == "gpu":
                        with gpu_lock(f"pipeline-run:{stage.name}", wait_s=self.o.lock_wait_s,
                                      max_s=self.o.lock_max_wait_s, lock=self.o.gpu_lock_path) as lk:
                            rc = run_tracked(argv, cwd=str(self.m.base), stdout=logf, lock=lk, env=env,
                                             timeout_s=stage.timeout_s)
                    else:
                        rc = run_tracked(argv, cwd=str(self.m.base), stdout=logf, env=env, timeout_s=stage.timeout_s)
                except SystemExit as e:
                    if not isinstance(e.code, str):
                        raise                           # a termination signal: the caller cleans up
                    problem = e.code                    # the GPU lock was not acquired in time
                except subprocess.TimeoutExpired:
                    problem = f"timed out after {stage.timeout_s:g} s (the process tree was ended)"
                except OSError as e:
                    problem = f"could not start {stage.command[0]!r}: {e}"
            res.duration_s = time.monotonic() - t0
            res.exit_code = rc
            status, detail, gdoc = self._judge(stage, rc, problem, temps)
            res.status, res.detail = status, detail
            if gdoc is not None:
                res.gates = summarize_gates(gdoc)
            if status in GOOD:
                self._publish(stage, temps, rec, res)
            else:
                self._discard(stage, temps, status)
        except BaseException:
            self._discard(stage, temps, "NOTM")
            raise
        return res

    def _judge(self, stage: Stage, rc: int | None, problem: str | None,
               temps: Mapping[str, Path]) -> tuple[str, str, dict | None]:
        gdoc, gproblem = (None, None)
        if stage.gate and problem is None:
            gdoc, gproblem = self._gate_of(stage, temps[stage.gate])
        if problem is not None:
            return "NOTM", problem, gdoc
        gstat = gates.overall(gdoc) if gdoc is not None else None
        if rc != 0:
            if rc == 1 or gstat == gates.FAIL:
                return "FAIL", f"exit code {rc}" + (f"; gate {gstat}" if gstat else ""), gdoc
            return "NOTM", f"tool error: exit code {rc}", gdoc
        if stage.gate:
            if gdoc is None:
                return "NOTM", gproblem or "gate file missing", None
            if gstat == gates.FAIL:
                return "FAIL", "gate FAIL", gdoc
            if gstat == gates.NOTM:
                return "NOTM", "gate NOTM (a gate was not measured)", gdoc
        absent = [nm for nm, p in temps.items() if not p.is_file()]
        if absent:
            return "NOTM", "declared output not written: " + ", ".join(absent), gdoc
        return (gstat if gstat in GOOD else "PASS"), "", gdoc

    def _publish(self, stage: Stage, temps: Mapping[str, Path], rec: dict, res: StageResult) -> None:
        """Rename the finished temp files to their final names, then record the result (run.json, state.json)."""
        try:
            for nm, tmp in temps.items():
                final = stage.outputs[nm]
                atomic.fsync_path(tmp)
                if tmp != final:
                    atomic.replace_file(tmp, final)
            out = dict(rec)
            out["outputs"] = provenance.hash_files(self._file_names("out", stage.outputs))
            rj = self._run_json(stage)
            rj.parent.mkdir(parents=True, exist_ok=True)
            provenance.write(rj, out)
        except (OSError, provenance.ProvenanceError) as e:
            res.status, res.detail = "NOTM", f"could not publish the outputs: {e}"
            self._discard(stage, temps, "NOTM")
            return
        self.state.set(stage.name, {"status": res.status, "digest": rec["digest"], "finished": _now(),
                                    "definition": stage.definition(self.m.base), "duration_s": round(res.duration_s, 3)})

    def _discard(self, stage: Stage, temps: Mapping[str, Path], status: str) -> None:
        """A stage that did not pass leaves nothing under its final names, and no temp file."""
        if stage.gate and temps[stage.gate].is_file():   # keep the gate document for the person reading the table
            try:
                keep = self.sdir / "stages" / stage.name / "gate.json"
                keep.parent.mkdir(parents=True, exist_ok=True)
                atomic.write_atomic(keep, lambda f: f.write(temps[stage.gate].read_bytes()), binary=True)
            except OSError:
                pass
        for nm, tmp in temps.items():
            tmp.unlink(missing_ok=True)
            stage.outputs[nm].unlink(missing_ok=True)
        e = self.state.entry(stage.name)
        if e is not None and e.get("status") in ("RUNNING", *GOOD):
            self.state.set(stage.name, {**e, "status": status, "finished": _now()})

    # ------------------------------------------------------------ the loop

    def run(self) -> RunResult:
        if self.o.resume and (self.o.no_cache or self.o.only or self.o.from_stage):
            raise UsageProblem("--resume cannot be combined with --no-cache, --from or --only")
        if self.o.only and self.o.from_stage:
            raise UsageProblem("--only cannot be combined with --from")
        selected, selection = self.select()
        self.preflight(selected)
        for s in self.m.stages:
            for p in s.outputs.values():
                atomic.sweep_partials(p)
        if not self.o.dry_run:
            self.sdir.mkdir(parents=True, exist_ok=True)
            for f in ("state.json", "table.md", "table.json", "gate-result.json"):
                atomic.sweep_partials(self.sdir / f)
        started, t0 = _now(), time.monotonic()
        results: list[StageResult] = []
        interrupted = False
        mutex = contextlib.nullcontext() if self.o.dry_run else _pipeline_mutex(self.sdir / "pipeline.lock")
        with mutex, _exit_on_termination_signals():
            if self.state.problem:
                self.say(f"[pipeline] {self.state.problem}")
            try:
                self._loop(selected, results)
            except BaseException:
                interrupted = True
                done = {r.name for r in results}
                for s in self.m.stages:
                    if s.name not in done:
                        results.append(StageResult(s.name, "BLOCKED", detail="run interrupted"))
                self._finish(RunResult(self.m, results, started, time.monotonic() - t0, True, selection))
                raise
        res = RunResult(self.m, results, started, time.monotonic() - t0, interrupted, selection, self.o.dry_run)
        self._finish(res)
        return res

    def _finish(self, res: RunResult) -> None:
        if res.dry_run:
            return
        from . import report
        try:
            report.write_files(res, self.sdir)
        except OSError as e:
            self.say(f"[pipeline] could not write the table files: {e}")

    def _prior_good_count(self) -> int:
        """--resume: how many leading stages already have a good result (trusted without recomputing keys)."""
        n = 0
        for s in self.m.stages:
            if not self.is_good_without_key(s):
                break
            n += 1
        return n

    def _loop(self, selected: set[str], results: list[StageResult]) -> None:
        stages = self.m.stages
        trusted = self._prior_good_count() if self.o.resume else 0
        if selected != {s.name for s in stages}:
            need = self._closure(selected) - selected
            for n in sorted(need):
                if not self.is_good_without_key(self.m.stage(n)):
                    raise UsageProblem(f"stage {n!r} has no good result that this run depends on; run it first "
                                       f"(or run without --from/--only)")
        blocked_by: str | None = None
        would_run: set[str] = set()
        for idx, stage in enumerate(stages):
            if stage.name not in selected:
                results.append(StageResult(stage.name, "SKIP", detail="not selected"))
                continue
            if blocked_by:
                results.append(StageResult(stage.name, "BLOCKED", detail=f"stage {blocked_by} did not pass"))
                continue
            if idx < trusted:
                results.append(self._resumed(stage))
                continue
            r = self._one(stage, would_run)
            results.append(r)
            if r.effective in (gates.FAIL, gates.NOTM) and not self.o.dry_run:
                blocked_by = stage.name

    def _resumed(self, stage: Stage) -> StageResult:
        e, prev = self._good_entry(stage)
        r = StageResult(stage.name, "CACHE", underlying=(e or {}).get("status", "PASS"), detail="resumed",
                        digest=(prev or {}).get("digest"))
        r.notes.append("resumed: recorded result trusted (inputs and outputs re-hashed, key not recomputed)")
        r.preliminary = any(x.get("dirty") is not False for x in ((prev or {}).get("repos") or {}).values())
        r.gates = self._gate_summary(stage)
        return r

    def _gate_summary(self, stage: Stage) -> dict | None:
        if not stage.gate:
            return None
        doc, _ = self._gate_of(stage, stage.outputs[stage.gate])
        return summarize_gates(doc) if doc is not None else None

    def _one(self, stage: Stage, would_run: set[str]) -> StageResult:
        try:
            rec, reasons = self.evaluate(stage)
        except FileNotFoundError as e:
            return StageResult(stage.name, "WOULD-RUN" if self.o.dry_run and would_run else "NOTM", detail=str(e))
        except (OSError, provenance.ProvenanceError) as e:
            return StageResult(stage.name, "NOTM", detail=f"cannot compute the cache key: {e}")
        preliminary = any(r.get("dirty") is not False for r in rec["repos"].values())
        notes = list(reasons)
        if preliminary:
            notes.append("preliminary: uncommitted changes in a repository")
        cacheable = rec["cacheable"] and not reasons
        upstream_runs = any(d in would_run for d in stage.deps)
        hit, why = (False, "no-cache requested") if self.o.no_cache else self.is_cached(stage, rec)
        if hit and cacheable and not upstream_runs:
            e, _ = self._good_entry(stage)
            r = StageResult(stage.name, "WOULD-CACHE" if self.o.dry_run else "CACHE",
                            underlying=(e or {}).get("status", "PASS"), notes=notes, digest=rec["digest"],
                            cacheable=cacheable, preliminary=preliminary)
            r.gates = self._gate_summary(stage)
            return r
        if reasons:
            why = "not cacheable"
        if self.o.dry_run:
            would_run.add(stage.name)
            return StageResult(stage.name, "WOULD-RUN", detail=why, notes=notes, digest=rec["digest"],
                               cacheable=cacheable, preliminary=preliminary)
        self.say(f"[pipeline] {stage.name}: run ({why})")
        r = self._execute(stage, rec, self.sdir / "logs" / f"{stage.name}.log")
        r.notes = [*notes, *r.notes]
        r.cacheable, r.preliminary = cacheable, preliminary
        self.say(f"[pipeline] {stage.name}: {r.status} in {r.duration_s:.2f} s" + (f" ({r.detail})" if r.detail else ""))
        return r
