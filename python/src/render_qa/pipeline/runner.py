"""The pipeline runner: cache decision, execution, state.

For every stage, in dependency order:

1. Build the stage's provenance record (``provenance.collect``) from its declared inputs, the verbatim command,
   the environment, the tools, the program that really runs and the git state. Its ``digest`` is the cache key.
2. The stage is CACHE (skipped) when ``.pipeline/state.json`` has a good entry with the same digest, the stage
   ``run.json`` is valid with the same digest, and the declared outputs on disk still hash to the recorded
   values. Anything else runs the stage. A stage that is not cacheable (see ``keying``) always runs.
3. A run writes the outputs under temp names and renames them only after the command and its gate file passed;
   then ``run.json`` and ``state.json`` are written atomically. FAIL or NOTM stops every later stage.

A stage never gets a better status than the evidence: exit code 0 without its declared gate file is NOTM, a
gate document that is FAIL or NOTM overrides exit code 0, and an exit code other than 0 is never PASS. A file
that is not the pipeline's own temp file is never deleted: a stale output is moved to ``.pipeline/stale/``.
"""
from __future__ import annotations

import contextlib
import datetime as _dt
import hashlib
import json
import os
import secrets
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping

from .. import __version__, config, gates, provenance
from ..gpu_lock import (HELD_ENV, LockSetupError, _exit_on_termination_signals, _try_lock_fd, _unlock_fd, gpu_lock,
                        held_by_ancestor)
from ..proctree import run_tracked
from . import atomic, keying
from .manifest import Manifest, Stage, norm_path
from .mask import mask

STATE_SCHEMA = "pipeline-state/1"
STATE_DIR = ".pipeline"
GOOD = ("PASS", "WARN")
TRACEBACK = b"Traceback (most recent call last)"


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
    cache: bool = False                 # opt in to reusing results: best-effort, never final
    strict_cache: bool = False          # a cache hit whose observed (not keyed) inputs drifted runs again
    dry_run: bool = False
    lock_wait_s: float = 30.0           # seconds between attempts while the GPU lock is busy
    lock_max_wait_s: float = 3600.0
    gpu_lock_path: Path | None = None


@dataclass
class StageResult:
    name: str
    status: str                         # PASS WARN FAIL NOTM CACHE BLOCKED SKIP (WOULD-CACHE/RUN/NOTM in a dry run)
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
    dirty: bool = False                 # uncommitted changes in a repository at the time
    drift: list[str] = field(default_factory=list)   # observed inputs that changed since the cached run (names only)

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

    def _stage_rows(self) -> list[dict]:
        rows = []
        for i, r in enumerate(self.stages, 1):
            st = r.effective if r.effective in gates.STATUSES else gates.NOTM
            detail = r.detail
            lessons = mask((r.gates or {}).get("lessons") or "") or None
            if r.status in ("CACHE", "WOULD-CACHE") or r.drift:
                # reused or drifted: an outside consumer must not read this as a final PASS
                if st == gates.PASS:
                    st = gates.WARN
                detail = (f"preliminary: cache hit {r.name}" if r.status in ("CACHE", "WOULD-CACHE") else
                          f"preliminary: stage {r.name}") + (f"; drift {', '.join(r.drift)}" if r.drift else "")
                lessons = lessons or mask(detail)
            rows.append(gates.make_gate(f"PL{i:02d}", r.name, st, round(r.duration_s, 3), None, lessons,
                                        {"status": r.status, "cached": r.status == "CACHE", "detail": mask(detail)}))
        return rows

    def _doc(self, rows: list[dict]) -> dict:
        inputs = {"manifest": self.manifest.sha256} if self.manifest.sha256 else {}
        return gates.make_result("pipeline-run", __version__, rows, inputs)

    def run_row(self, label: str, why: list[str]) -> dict | None:
        """The run-level row: any label other than ``final`` is a WARN in the gate document, with the reasons,
        so that whoever reads gate-result/1 (an outer pipeline, CI) cannot take a preliminary or partial run for
        a final PASS. ``failed`` already has a FAIL row. ``incomplete`` has a NOTM row from a stage, except when the
        run was interrupted after every stage had a result: then the run itself gets a NOTM row (a run that was
        cut short is never a PASS or an exit 0)."""
        if label in ("final", "failed"):
            return None
        if label == "incomplete":
            if any(g["status"] in (gates.NOTM, gates.FAIL) for g in self._stage_rows()):
                return None
            detail = "incomplete: " + "; ".join(why)
            return gates.make_gate(f"PL{len(self.stages) + 1:02d}", "run", gates.NOTM, None, None, mask(detail),
                                   {"status": label, "cached": False, "detail": mask(detail)})
        detail = f"{label}: " + "; ".join(why)
        return gates.make_gate(f"PL{len(self.stages) + 1:02d}", "run", gates.WARN, None, None, mask(detail),
                               {"status": label, "cached": False, "detail": mask(detail)})

    def gate_doc(self) -> dict:
        rows = self._stage_rows()
        label, why = self.label()
        extra = self.run_row(label, why)
        if extra is not None:
            rows.append(extra)
        return self._doc(rows)

    def overall(self) -> str:
        return gates.overall(self.gate_doc())

    def assert_gate(self) -> None:
        """Invariant checked before the files are written: the gate verdict is PASS only if the label is final and
        every stage was executed in this run. A violation is an internal error (exit 4)."""
        if gates.overall(self.gate_doc()) != gates.PASS:
            return
        label, why = self.label()
        not_run = [r.name for r in self.stages if r.status not in ("PASS", "WARN", "FAIL", "NOTM")]
        if label != "final" or not_run:
            raise AssertionError(f"gate-result says PASS but the run is {label!r} ({'; '.join(why)}); "
                                 f"stages not executed: {not_run}")

    def exit_code(self) -> int:
        return gates.exit_code(self.gate_doc())

    def label(self) -> tuple[str, list[str]]:
        """``final`` only when every stage ran or was cached with PASS and no tree was dirty."""
        why: list[str] = []
        ov = gates.overall(self._doc(self._stage_rows()))      # the stage rows only: the run row derives from this
        if ov == gates.FAIL:
            return "failed", ["a stage failed"]
        if ov == gates.NOTM or self.interrupted:
            return "incomplete", ["a stage was not measured or the run was interrupted"]
        skipped = [r.name for r in self.stages if r.status == "SKIP"]
        if skipped:
            why.append("stages not run in this invocation (--from/--only): " + ", ".join(skipped))
        if any(r.effective == "WARN" for r in self.stages):
            why.append("a stage has warnings")
        if any(r.drift for r in self.stages):
            why.append("inputs outside the key changed since a cached result (drift: "
                       + ", ".join(sorted({n for r in self.stages for n in r.drift})[:12]) + ")")
        hits = [r.name for r in self.stages if r.status in ("CACHE", "WOULD-CACHE")]
        if hits:
            why.append("cache hit (best-effort reuse, not proof): " + ", ".join(hits))
        if any(r.dirty for r in self.stages):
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
def _file_locks(paths: list[Path], what: str):
    """Hold OS file locks (dropped by the OS when the process dies) on every path, or raise IoProblem."""
    fds: list[int] = []
    try:
        for p in paths:
            p.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(p, os.O_RDWR | os.O_CREAT, 0o644)
            if not _try_lock_fd(fd):
                os.close(fd)
                raise IoProblem(f"another pipeline-run is active on the same {what}")
            fds.append(fd)
        yield
    finally:
        for fd in fds:
            try:
                _unlock_fd(fd)
            finally:
                os.close(fd)


LOCK_FILE_MAX_AGE_S = 30 * 86400


def _prune_lock_files(ldir: Path) -> None:
    """Move lock files that nobody has touched for 30 days (and that nobody holds) to ``_eski/``; nothing is
    deleted. A lock file that is held is never touched."""
    try:
        files = [f for f in ldir.glob("*.lock") if time.time() - f.stat().st_mtime > LOCK_FILE_MAX_AGE_S]
    except OSError:
        return
    for f in files:
        try:
            fd = os.open(f, os.O_RDWR)
        except OSError:
            continue
        try:
            free = _try_lock_fd(fd)
            if free:
                _unlock_fd(fd)
        finally:
            os.close(fd)                    # an open file cannot be moved on Windows
        if free:
            try:
                (ldir / "_eski").mkdir(exist_ok=True)
                shutil.move(str(f), str(ldir / "_eski" / f"{f.name}.{atomic.new_token()}"))
            except OSError:
                pass                        # taken by a run in the meantime: leave it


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
            nf = (g.get("detail") or {}).get("nonfinite")     # a non-finite measurement is value null + detail.nonfinite
            tokens = ",".join(str(t) if k == "value" else f"{k}={t}" for k, t in nf.items()) if isinstance(nf, dict) and nf else None
            shown = f" value={v}" if v is not None else (f" value={tokens}" if tokens else "")
            if v is not None and tokens:
                shown += f" nonfinite {tokens}"
            worst.append(f"{g['id']} {g['status']}" + shown
                         + (f" ({g['threshold']})" if g.get("threshold") else ""))
    return {"overall": gates.overall(doc), "counts": counts, "worst": worst, "lessons": ", ".join(lessons)}


class Runner:
    def __init__(self, manifest: Manifest, opts: Options, log: Callable[[str], None] | None = None):
        self.m = manifest
        self.o = opts
        self.say = log or (lambda s: print(mask(s), file=sys.stderr, flush=True))
        self.work = Path(os.path.realpath(opts.work)) if opts.work else manifest.base
        self.sdir = self.work / STATE_DIR
        self.state = State(self.sdir / "state.json")
        self._tools: tuple[dict, dict] | None = None
        self._dists: dict[str, str] = {}
        self._exe: dict[str, str | None] = {}
        self._obs: dict[str, dict[str, str]] = {}
        self._versions: dict[str, str] | None = None
        self._versions_dirty = False
        self._salt_v: str | None = None
        self._up_drift: dict[str, list[str]] = {}
        self._cov: dict[str, dict[str, str]] = {}
        self._fresh: dict[tuple, str | None] = {}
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
        for sname, nm, p in outputs:      # nothing outside the manifest or work directory is ever written or moved
            if not any(provenance._rel_posix(r, p) is not None for r in (self.m.base, self.work)):
                raise UsageProblem(f"stage {sname}: output {nm!r} is outside the manifest and work directories; "
                                   f"refusing to manage a file there")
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

    def _tool_versions(self) -> dict[str, str]:
        """``--version`` hashes by file sha256 (a tool is asked once per content), kept in the work directory."""
        if self._versions is None:
            try:
                self._versions = json.loads((self.sdir / "tool_versions.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                self._versions = {}
            self._versions_dirty = False
        return self._versions

    def _save_versions(self, before: int) -> None:
        if self._versions is not None and len(self._versions) != before and not self.o.dry_run:
            try:
                atomic.write_atomic(self.sdir / "tool_versions.json", lambda f: f.write(
                    json.dumps(self._versions, indent=1, sort_keys=True)), binary=False)
            except OSError:
                pass

    def _salt(self) -> str:
        """Per work directory random salt for the observed hashes (so a low-entropy value cannot be looked up)."""
        if self._salt_v is None:
            f = self.sdir / "observed.salt"
            try:
                self._salt_v = f.read_text(encoding="utf-8").strip()
            except OSError:
                self._salt_v = ""
            if not self._salt_v and not self.o.dry_run:
                self._salt_v = secrets.token_hex(16)
                try:
                    atomic.write_atomic(f, lambda fh: fh.write(self._salt_v), binary=False)
                except OSError:
                    pass
        return self._salt_v or ""

    def evaluate(self, stage: Stage) -> tuple[dict, list[str]]:
        """Provenance record (key) of the stage now, and the reasons it is not cacheable."""
        missing = [nm for nm, p in stage.inputs.items() if not p.is_file()]
        if missing:
            raise FileNotFoundError("input not available: " + ", ".join(missing))
        tools, notes = self.tools()
        with contextlib.chdir(self.m.base):
            env = keying.child_env(stage)
            exe = keying.resolve_program(stage.command[0], env, self.m.base)
            self._exe[stage.name] = exe
            argv = keying.expand(stage, outputs=stage.outputs)
            declared = {norm_path(p) for p in (*stage.inputs.values(), *stage.outputs.values())}
            versions = self._tool_versions()
            nver = len(versions)
            implicit, reasons, cov = keying.analyze(stage, argv, exe=exe, env=env, base=self.m.base, declared=declared,
                                                    roots=self.roots, hash_undeclared=stage.hash_undeclared,
                                                    dist_cache=self._dists, tools=keying.merged(self.m.tools, stage.tools),
                                                    versions=versions, allow_run=not self.o.dry_run)
            self._save_versions(nver)
            ignore = keying.merged(self.m.env_ignore, stage.env_ignore)
            slice_ = keying.env_slice(env, keying.merged(self.m.env_allow, stage.env_allow), ignore, tuple(stage.env))
            obs = keying.observed_env(env, list(slice_), ignore, self._salt())
            self._obs[stage.name] = obs
            self._cov[stage.name] = cov
            repos = {"engine": provenance.git_state(self.m.repo, self.exclude)}
            if self.m.studio_repo:
                repos["studio"] = provenance.git_state(self.m.studio_repo, self.exclude)
            running = {"tools": tools, "tool_notes": notes, "tool_errors": {}, "repos": repos,
                       "locks": provenance.discover_locks(provenance.git_root(self.m.repo), None)}
            rec = provenance.collect(self._file_names("in", stage.inputs), command=argv, repo=self.m.repo,
                                     studio_repo=self.m.studio_repo, exclude=self.exclude, verbatim_command=True,
                                     env=slice_, implicit=implicit, running=running)
        cov.update(keying.record_evidence(rec, stage, argv, slice_, obs))     # read from what collect hashed
        if not rec["cacheable"]:
            reasons = [*reasons, "not inside a git repository with a readable source tree: results are never cached"]
        with contextlib.chdir(self.m.base):             # relative tokens are judged from the stage directory
            expect = keying.expectations(stage, argv, exe, env, self.m.base, list(slice_), ignore,
                                         keying.merged(self.m.tools, stage.tools), len(rec["repos"]))
            bound = {"implicit": implicit, "rec": rec, "slice": slice_, "exe": exe, "roots": self.roots,
                     "inputs": self._file_names("in", stage.inputs), "tools": keying.merged(self.m.tools, stage.tools),
                     "tokens": keying.path_tokens(argv), "argv": argv, "root": self.m.base,
                     "fresh_pydists": lambda: self._fresh_dist(exe, env)}
        expect["tool_versions"] = bool(tools)
        keying.assert_coverage(cov, reasons, expect, bound)   # marks must match the work done and the key: every path
        return rec, reasons

    def _fresh_dist(self, exe: str | None, env: Mapping[str, str]) -> str | None:
        """The installed-packages hash of ``exe`` asked once more (once per interpreter and run), so that the
        key made by the probe is recomputed, not trusted."""
        if exe is None:
            return None
        ck = (exe, env.get("PYTHONUSERBASE", ""), env.get("PYTHONNOUSERSITE", ""), env.get("PYTHONHOME", ""))
        if ck not in self._fresh:
            self._fresh[ck] = keying.fresh_dist_hash(exe, env)
        return self._fresh[ck]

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
            return False, "key changed (inputs, command, environment, program, packages or source tree)"
        now = self._outputs_now(stage)
        if now is None or now != (prev.get("outputs") or {}):
            return False, "outputs on disk differ from the record"
        return True, ""

    # ------------------------------------------------------------ running

    def _gate_of(self, stage: Stage, path: Path) -> tuple[dict | None, str | None]:
        try:
            return gates.read(path), None
        except FileNotFoundError:
            return None, f"gate file {stage.gate!r} was not written"
        except (gates.GateError, OSError, ValueError) as e:
            return None, f"gate file {stage.gate!r} is not a valid gate-result/1 document: {str(e)[:200]}"

    def _quarantine(self, stage: Stage, path: Path) -> None:
        """Move a file that is about to be replaced or is no longer valid aside; nothing is deleted."""
        if not path.exists():
            return
        dest = self.sdir / "stale" / stage.name
        dest.mkdir(parents=True, exist_ok=True)
        shutil.move(str(path), str(dest / f"{path.name}.{atomic.new_token()}"))

    def _execute(self, stage: Stage, rec: dict, log_path: Path) -> StageResult:
        res = StageResult(stage.name, "NOTM", digest=rec["digest"], log=log_path.relative_to(self.work).as_posix())
        finals = dict(stage.outputs)
        token = atomic.new_token()
        temps = {nm: (atomic.partial_path(p, token) if stage.atomic else p) for nm, p in finals.items()}
        old = self.sdir / "stale" / stage.name           # leftovers of an earlier failed run: moved, never deleted
        if old.exists():
            aside = self.sdir / "_eski" / f"{stage.name}-{atomic.new_token()}"
            aside.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(old), str(aside))
        for p in finals.values():
            p.parent.mkdir(parents=True, exist_ok=True)
            atomic.sweep_partials(p)
        if not stage.atomic:
            for p in finals.values():   # the command writes the final path itself: no old content may survive it
                self._quarantine(stage, p)
            res.notes.append("non-atomic outputs: the command writes the final paths itself")
        self.state.set(stage.name, {"status": "RUNNING", "digest": rec["digest"], "started": _now(),
                                    "definition": stage.definition(self.m.base)})
        argv = keying.expand(stage, outputs=temps)
        exe = self._exe.get(stage.name)
        if exe:
            argv[0] = exe                      # run exactly the file that was measured
        env = keying.child_env(stage)
        t0 = time.monotonic()
        rc: int | None = None
        problem: str | None = None
        try:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(log_path, "wb") as logf:
                try:
                    if stage.lock == "gpu" and held_by_ancestor(self.o.gpu_lock_path):
                        # a wrapper above pipeline-run (studio gpu_lock_run.py, gpu-run) already holds this very
                        # lock for us: do not wait for our own ancestor
                        self.say(f"[pipeline] {stage.name}: the GPU lock is held by a parent process; not taking it again")
                        rc = run_tracked(argv, cwd=str(self.m.base), stdout=logf, env=env, timeout_s=stage.timeout_s)
                    elif stage.lock == "gpu":
                        nonce = secrets.token_hex(6)
                        # opt-in lock: held only when --gpu-lock DIR, RENDER_QA_GPU_LOCK or paths.gpu_lock is set;
                        # otherwise lk is None and the stage runs unlocked (still a tracked tree, same exit codes)
                        with gpu_lock(f"pipeline-run:{stage.name} [{nonce}]", wait_s=self.o.lock_wait_s,
                                      max_s=self.o.lock_max_wait_s, lock=self.o.gpu_lock_path) as lk:
                            if lk is not None:
                                env[HELD_ENV] = f"{os.path.abspath(lk.path)}|{nonce}"   # the stage must not wait for us
                                env["RENDER_QA_GPU_LOCK"] = os.path.abspath(lk.path)    # same folder for nested tools
                            else:
                                res.notes.append("GPU lock: not opted in, the stage ran unlocked (other jobs may "
                                                 "have shared the GPU)")
                            rc = run_tracked(argv, cwd=str(self.m.base), stdout=logf, lock=lk, env=env,
                                             timeout_s=stage.timeout_s)
                    else:
                        rc = run_tracked(argv, cwd=str(self.m.base), stdout=logf, env=env, timeout_s=stage.timeout_s)
                except LockSetupError as e:
                    problem = f"GPU lock could not be set up (stage not run): {e.message}"   # NOTM, never a pass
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
            status, detail, gdoc = self._judge(stage, rc, problem, temps, log_path)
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

    @staticmethod
    def _crashed(log_path: Path) -> bool:
        try:
            with open(log_path, "rb") as f:
                f.seek(0, os.SEEK_END)
                f.seek(max(0, f.tell() - 16384))
                return TRACEBACK in f.read()
        except OSError:
            return False

    def _judge(self, stage: Stage, rc: int | None, problem: str | None, temps: Mapping[str, Path],
               log_path: Path) -> tuple[str, str, dict | None]:
        gdoc, gproblem = (None, None)
        if stage.gate and problem is None:
            gdoc, gproblem = self._gate_of(stage, temps[stage.gate])
        if problem is not None:
            return "NOTM", problem, gdoc
        gstat = gates.overall(gdoc) if gdoc is not None else None
        if rc != 0:
            if gstat == gates.FAIL:
                return "FAIL", f"exit code {rc}; gate FAIL", gdoc
            if stage.gate and gdoc is None:
                return "NOTM", f"exit code {rc} without a valid gate document ({gproblem})", None
            if self._crashed(log_path):
                return "NOTM", f"crashed with exit code {rc} (traceback in the log); not a measured FAIL", gdoc
            if rc == 1:
                return "FAIL", "exit code 1" + (f"; gate {gstat}" if gstat else ""), gdoc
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
            obs = self._obs.get(stage.name)
            if obs is not None:                 # the observed (not keyed) inputs of this run, next to run.json
                atomic.write_atomic(rj.with_name("observed.json"), lambda f: f.write(
                    json.dumps({"schema": "pipeline-observed/1", "env": obs}, indent=1, sort_keys=True)), binary=False)
        except (OSError, provenance.ProvenanceError) as e:
            res.status, res.detail = "NOTM", f"could not publish the outputs: {e}"
            self._discard(stage, temps, "NOTM")
            return
        self.state.set(stage.name, {"status": res.status, "digest": rec["digest"], "finished": _now(),
                                    "definition": stage.definition(self.m.base), "duration_s": round(res.duration_s, 3)})

    def _discard(self, stage: Stage, temps: Mapping[str, Path], status: str) -> None:
        """A stage that did not pass leaves nothing under its final names. Its own temp files are deleted;
        an older output that is now stale is moved to ``.pipeline/stale/``, never deleted."""
        if stage.gate and temps[stage.gate].is_file():   # keep the gate document for the person reading the table
            try:
                keep = self.sdir / "stages" / stage.name / "gate.json"
                keep.parent.mkdir(parents=True, exist_ok=True)
                atomic.write_atomic(keep, lambda f: f.write(temps[stage.gate].read_bytes()), binary=True)
            except OSError:
                pass
        for nm, tmp in temps.items():
            final = stage.outputs[nm]
            if tmp != final:
                tmp.unlink(missing_ok=True)              # our own .partial file
            try:
                self._quarantine(stage, final)
            except OSError:
                pass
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
        started, t0 = _now(), time.monotonic()
        results: list[StageResult] = []
        interrupted = False
        with contextlib.ExitStack() as locks, _exit_on_termination_signals():
            if not self.o.dry_run:
                # output-path locks are not the GPU lock: they always live in the per-user state dir, whatever the
                # GPU lock setting is, so two pipeline-runs never write the same files (one with the GPU lock
                # opted in and one without must still exclude each other)
                ldir = config.state_dir() / "pipeline-locks"
                _prune_lock_files(ldir)
                keys = {hashlib.sha256(norm_path(p).encode("utf-8", "surrogateescape")).hexdigest()[:32]
                        for p in (self.m.path, *[q for s in self.m.stages for q in s.outputs.values()])}
                locks.enter_context(_file_locks([self.sdir / "pipeline.lock"], "work directory"))
                locks.enter_context(_file_locks([ldir / f"{k}.lock" for k in sorted(keys)],
                                                "manifest or output files"))
                # only now: with the locks held no other run can own a temp file under these names
                self.sdir.mkdir(parents=True, exist_ok=True)
                for s in self.m.stages:
                    for p in s.outputs.values():
                        atomic.sweep_partials(p)
                for f in ("state.json", "table.md", "table.json", "gate-result.json"):
                    atomic.sweep_partials(self.sdir / f)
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
                cut = RunResult(self.m, results, started, time.monotonic() - t0, True, selection, self.o.dry_run)
                if not self.o.dry_run:
                    cut.assert_gate()        # the same invariant as a normal end: a cut-short run is never a PASS
                self._finish(cut)
                raise
        res = RunResult(self.m, results, started, time.monotonic() - t0, interrupted, selection, self.o.dry_run)
        if not self.o.dry_run:
            res.assert_gate()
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

    def _verify_upstream(self, selected: set[str]) -> dict[str, bool]:
        """--from / --only: every stage a selected stage depends on must still be cached under its CURRENT key.
        A stale or unverifiable upstream stage is a usage error, never a silent reuse of old files."""
        need = self._closure(selected) - selected
        prelim: dict[str, bool] = {}
        for s in self.m.stages:
            if s.name not in need:
                continue
            try:
                rec, reasons = self.evaluate(s)
            except FileNotFoundError as e:
                raise UsageProblem(f"stale upstream: stage {s.name!r}: {e}; run it first") from None
            except (OSError, provenance.ProvenanceError) as e:
                raise UsageProblem(f"stale upstream: stage {s.name!r}: cannot compute its key ({e})") from None
            if reasons:
                raise UsageProblem(f"stale upstream: stage {s.name!r} is not cacheable ({reasons[0]}), so its "
                                   f"recorded result cannot be verified; run it first (or run without --from/--only)")
            hit, why = self.is_cached(s, rec)
            if not hit:
                raise UsageProblem(f"stale upstream: stage {s.name!r}: {why}; run it first "
                                   f"(or run without --from/--only)")
            prelim[s.name] = any(r.get("dirty") is not False for r in rec["repos"].values())
            self._up_drift[s.name] = self._drift(s)
        return prelim

    def _loop(self, selected: set[str], results: list[StageResult]) -> None:
        stages = self.m.stages
        prelim = self._verify_upstream(selected) if selected != {s.name for s in stages} else {}
        blocked_by: str | None = None
        would_run: set[str] = set()
        for stage in stages:
            if stage.name not in selected:
                r = StageResult(stage.name, "SKIP", detail="not selected")
                r.dirty = prelim.get(stage.name, False)
                r.drift = self._up_drift.get(stage.name, [])
                r.preliminary = r.dirty or bool(r.drift) or stage.name in prelim   # reused, not run in this run
                results.append(r)
                continue
            if blocked_by:
                results.append(StageResult(stage.name, "BLOCKED", detail=f"stage {blocked_by} did not pass"))
                continue
            r = self._one(stage, would_run)
            results.append(r)
            if r.effective in (gates.FAIL, gates.NOTM) and not self.o.dry_run:
                blocked_by = stage.name

    def _drift(self, stage: Stage) -> list[str]:
        """Names of observed (not keyed) inputs that differ from the run that produced the cached result."""
        try:
            then = json.loads((self._run_json(stage).with_name("observed.json")).read_text(encoding="utf-8"))["env"]
        except (OSError, ValueError, KeyError, TypeError):
            return ["(observation record missing)"]
        return keying.drift(then, self._obs.get(stage.name, {}))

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
        if self.o.no_cache:
            hit, why = False, "no-cache requested"
        elif not (self.o.cache or self.o.resume):
            hit, why = False, "cache is off (default); --cache or --resume reuses results"
        else:
            hit, why = self.is_cached(stage, rec)
        drifted: list[str] = []
        if hit and cacheable and not upstream_runs:
            drifted = self._drift(stage)
            if drifted and self.o.strict_cache:
                hit, why = False, "drift (--strict-cache): " + ", ".join(drifted[:12])
        if hit and cacheable and not upstream_runs:
            e, _ = self._good_entry(stage)
            r = StageResult(stage.name, "WOULD-CACHE" if self.o.dry_run else "CACHE",
                            underlying=(e or {}).get("status", "PASS"), notes=notes, digest=rec["digest"],
                            cacheable=cacheable, preliminary=True, dirty=preliminary, drift=drifted)
            r.notes.append("cache hit: reused result, best-effort and not proof; the run cannot be final")
            if drifted:
                r.notes.append("drift: " + ", ".join(drifted[:12]) + " changed outside the key")
            r.gates = self._gate_summary(stage)
            return r
        if reasons:
            why = "not cacheable"
        if self.o.dry_run:
            would_run.add(stage.name)
            if self._exe.get(stage.name) is None:
                return StageResult(stage.name, "WOULD-NOTM", detail=f"program {stage.command[0]!r} not found",
                                   notes=notes, digest=rec["digest"], cacheable=cacheable, preliminary=preliminary,
                                   dirty=preliminary)
            return StageResult(stage.name, "WOULD-RUN", detail=why, notes=notes, digest=rec["digest"],
                               cacheable=cacheable, preliminary=preliminary, dirty=preliminary)
        self.say(f"[pipeline] {stage.name}: run ({why})")
        r = self._execute(stage, rec, self.sdir / "logs" / f"{stage.name}.log")
        r.notes = [*notes, *r.notes]
        r.cacheable, r.preliminary, r.dirty = cacheable, preliminary, preliminary
        self.say(f"[pipeline] {stage.name}: {r.status} in {r.duration_s:.2f} s" + (f" ({r.detail})" if r.detail else ""))
        return r
