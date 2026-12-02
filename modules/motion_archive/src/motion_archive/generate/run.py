"""``generate``: the engine side of a human request to make more candidates, and ``--replay``.

The request is a ``choice`` event with ``answer = generate`` that carries a valid human confirmation (decided and
written elsewhere; this package never writes a ``choice`` or a ``select``). Without an effective request nothing is
called and nothing is written. One request starts one sweep. The result is a shortlist; the person picks.

What is written: the passing representatives enter the archive as ``variant`` (contract 4.7), the ``sweep/1``
recipe enters the object store, and one ``generate`` event records what was shown. All candidates of the sweep stay
in the git-ignored ``archive/.pending/<sweep>/`` folder until a person has decided.
"""
from __future__ import annotations

import importlib
import importlib.util
import json
import platform
import re
import shutil
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .. import catalog
from ..addcmd import AddRequest, add_motion
from ..archive import Archive
from ..config import _SCHEMA as _CONFIG_SCHEMA
from ..errors import ArchiveError, ConfigError, GateFailure, IOFailure, LockTimeout, UsageError
from ..gates_runner import GateConfig
from ..ids import HEX64_RE, motion_id, sha256_bytes
from ..l1 import load_l1
from ..lock import WriterLock
from . import grid as gridmod
from .api import SlotSpec, validate_axes, validate_generator
from .sweep import DIVERSITY_MODES, SweepResult, doc_bytes, engine_state, generator_file_sha256, run_sweep

BUILTIN_PREFIX = "motion_archive.generate."
MODULE_SPEC = re.compile(r"[A-Za-z_][A-Za-z0-9_.]*:[A-Za-z_][A-Za-z0-9_]*")
CONTEXT_KEYS = tuple(k for k in _CONFIG_SCHEMA["context"] if k != "character_profiles")   # the configured vocabulary keys
SLOT_FILE_KEYS = {"context", "base", "hints"}


# ---------------------------------------------------------------- generators from the configuration

def load_plugin_generator(spec: str, base: Path) -> Any:
    """``relative/path.py:ClassName`` (relative to the configuration file) or ``motion_archive.generate.<mod>:Class``
    for a generator that ships with the engine."""
    mod_part, sep, cls = spec.partition(":")
    if not sep or not cls:
        raise ConfigError("a generator entry must look like relative/path.py:ClassName")
    if MODULE_SPEC.fullmatch(spec) and not mod_part.endswith(".py"):
        if not mod_part.startswith(BUILTIN_PREFIX):
            raise ConfigError("a module generator must live under motion_archive.generate")
        try:
            mod = importlib.import_module(mod_part)
        except Exception as e:
            raise ConfigError(f"generator module failed to import ({type(e).__name__})") from None
    else:
        if Path(mod_part).is_absolute() or ".." in Path(mod_part).parts:
            raise UsageError("a generator path must be relative to the configuration file (no absolute path, no ..)")
        p = (base / mod_part).resolve()
        if not p.is_file():
            raise ConfigError("a generator file does not exist")
        s = importlib.util.spec_from_file_location("motion_archive_generator_" + re.sub(r"\W", "_", mod_part), p)
        mod = importlib.util.module_from_spec(s)
        sys.modules[s.name] = mod                            # lets the engine find the file again (file_sha256)
        try:
            s.loader.exec_module(mod)
        except Exception as e:
            sys.modules.pop(s.name, None)
            raise ConfigError(f"generator {mod_part} failed to import ({type(e).__name__})") from None
    obj = getattr(mod, cls, None)
    if obj is None:
        raise ConfigError("a generator class was not found in its file")
    inst = obj()
    validate_generator(inst)
    return inst


def resolve_generator(cfg, name: str | None = None) -> Any:
    sec = cfg.section("generate")
    plugins = list(sec.get("plugins", []))
    if not plugins:
        raise IOFailure("no generator configured")
    gens = [load_plugin_generator(s, cfg.base) for s in plugins]
    if len({g.name for g in gens}) != len(gens):
        raise ConfigError("two configured generators have the same name")
    want = name or sec.get("default") or ""
    if not want:
        if len(gens) == 1:
            return gens[0]
        raise UsageError("several generators are configured: set [generate] default or pass --generator NAME")
    for g in gens:
        if g.name == want:
            return g
    raise UsageError("unknown generator name")


# ---------------------------------------------------------------- the human request

def find_event(fold: catalog.Fold, ref: str) -> dict | None:
    if HEX64_RE.fullmatch(ref):
        return fold.events.get(ref)
    if len(ref) >= 8:
        hits = [e for i, e in fold.events.items() if i.startswith(ref)]
        if len(hits) == 1:
            return hits[0]
        if len(hits) > 1:
            raise UsageError("the event reference is ambiguous")
    return None


def started_generation(fold: catalog.Fold, choice_id: str) -> dict | None:
    """The effective ``generate`` event that already used this request, if any."""
    for g in fold.effective_events("generate"):
        if g["choice"] == choice_id:
            return g
    return None


def check_request(arc: Archive, fold: catalog.Fold, ref: str, *, allow_started: bool = False) -> dict:
    """The effective ``choice`` event with ``answer = generate`` that this run may act on, else an error that is
    raised before any generator is touched. One request starts one sweep: a request that already has a ``generate``
    event is refused (``allow_started`` only lets the caller finish the writes of that same sweep)."""
    ev = find_event(fold, ref)
    if ev is None or ev["event"] != "choice":
        raise GateFailure("no recorded human request: the reference is not a choice event")
    if ev["event_id"] not in fold.effective:
        raise GateFailure("no recorded human request: the choice is not effective (no valid confirmation, or retracted)")
    if ev["answer"] != "generate":
        raise GateFailure("no recorded human request: the person's answer was not generate")
    if not allow_started and started_generation(fold, ev["event_id"]) is not None:
        raise GateFailure("this request already started a generation; the person must ask again")
    top = arc.cfg.section("workflow").get("max_per_round", 5)
    if ev["n"] > top:
        raise UsageError("the request asks for more candidates than [workflow] max_per_round allows")
    return ev


def default_slot(arc: Archive, fold: catalog.Fold, choice: dict) -> SlotSpec:
    ctx: dict = {}
    cands = [e for e in fold.effective_events("candidates") if (e["video"], e["slot"]) == (choice["video"], choice["slot"])]
    if cands:
        ctx = dict(cands[-1]["context"])
    return SlotSpec(video=choice["video"], slot=choice["slot"], context=ctx, base=[], hints={})


def load_slot_file(path: Path, choice: dict) -> SlotSpec:
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise UsageError("the slot file cannot be read as JSON") from None
    if not isinstance(doc, dict) or not set(doc) <= SLOT_FILE_KEYS:
        raise UsageError("the slot file may only contain: " + ", ".join(sorted(SLOT_FILE_KEYS)))
    return SlotSpec(video=choice["video"], slot=choice["slot"], context=dict(doc.get("context", {})),
                    base=list(doc.get("base", [])), hints=dict(doc.get("hints", {})))


def check_slot(arc: Archive, fold: catalog.Fold, slot: SlotSpec) -> None:
    for k, v in slot.context.items():
        if k not in CONTEXT_KEYS or not isinstance(v, str):
            raise UsageError("a slot context key must be one of: " + ", ".join(CONTEXT_KEYS))
        if v not in arc.cfg.context_vocab(k):
            raise UsageError(f"the slot context value for {k} is not in the configured vocabulary")
    for b in slot.base:
        if b not in fold.entries:
            raise UsageError("a base id of the slot is not in the archive")
    slot.sha256()                                              # refuses floats


# ---------------------------------------------------------------- generate

@dataclass
class GenerateResult:
    event: dict
    sweep: SweepResult | None          # None when only the unfinished writes of an earlier sweep were completed
    sweep_sha256: str
    shown: list
    kept: list
    pending: Path
    notes: list = field(default_factory=list)
    resumed: int = 0                   # entries added by a completion run (no new sweep)


def pending_dir(arc: Archive, sweep_sha: str) -> Path:
    return arc.cfg.archive_dir / ".pending" / sweep_sha[:12]


def clear_pending(arc: Archive, sweep_sha: str) -> bool:
    """Remove the candidates of one sweep after the person has decided. Only a folder directly inside
    ``archive/.pending`` can be removed."""
    d = pending_dir(arc, sweep_sha)
    root = (arc.cfg.archive_dir / ".pending").resolve()
    if d.is_dir() and d.resolve().parent == root:
        shutil.rmtree(d)
        return True
    return False


def _provenance(gen: Any, engine: dict, backend: str) -> dict:
    eng = {"commit": engine.get("commit"), "dirty": engine.get("dirty"), "tree_hash": None,
           "reason": engine.get("reason") or "tree hash not recorded"}
    try:
        import numpy
        np_v = numpy.__version__
    except Exception:
        np_v = None
    return {"source": "explicit",
            "repos": {"engine": eng,
                      "producer": {"commit": None, "dirty": None, "tree_hash": None,
                                   "reason": f"generator {gen.name} reports no repository"}},
            "tools": {"python": platform.python_version(), "numpy": np_v, "mujoco": None},
            "tool_notes": {"mujoco": f"generator {gen.name} did not report a simulator version"},
            "backend": {"kind": backend, "device": None, "reason": "device not reported by the generator"},
            "threads": {"omp": None, "mujoco": None, "warp_streams": None, "reason": "not recorded"},
            "platform": {"os": platform.system() or "unknown", "machine": platform.machine() or "unknown"},
            "run_digest": None, "source_paths": []}


MANIFEST = "accept.json"


def _rel(pend: Path, v: Any) -> str | None:
    if v is None:
        return None
    p = Path(v)
    return p.relative_to(pend).as_posix() if p.is_relative_to(pend) else str(p)


def _abs(pend: Path, v: str | None) -> Path | None:
    if v is None:
        return None
    p = Path(v)
    return p if p.is_absolute() else pend / p


def _stage(gen: Any, slot: SlotSpec, res: SweepResult, sweep_sha: str, pend: Path, engine: dict, backend: str) -> dict:
    """Write what the shortlisted, passing candidates need next to their clips and name every ``add`` in
    ``accept.json``. Nothing enters the archive here, and the entry ids are already known (a motion id is the clip
    digest), so the ``generate`` event can name them before the ``add`` events exist."""
    items = []
    for ri in res.shortlist:
        r = res.rows[ri]
        g = r.gen
        d = pend / f"cand-{r.i}"
        d.mkdir(parents=True, exist_ok=True)
        l0 = d / "l0.json"
        l0.write_text(json.dumps(g.l0, sort_keys=True), encoding="utf-8")
        gate_files = []
        for name, hexd in sorted(r.gate_run.docs.items()):
            gp = d / f"gate-{name}.json"
            gp.write_bytes(r.gate_run.doc_bytes[hexd])
            gate_files.append(gp)
        prov = None
        if g.run_json is None:
            prov = d / "provenance.json"
            prov.write_text(json.dumps(_provenance(gen, engine, backend), sort_keys=True), encoding="utf-8")
        items.append({
            "entry": motion_id(r.motion_digest), "l1": _rel(pend, g.l1), "model": _rel(pend, g.model),
            "l0": _rel(pend, l0), "gates": [_rel(pend, x) for x in gate_files],
            "run_json": _rel(pend, g.run_json), "provenance": _rel(pend, prov), "backend": backend,
            # without a base the entry has no parent link to the recipe: the title carries it
            "title": f"{gen.name} sweep {sweep_sha[:12]} params {r.params_sha256[:12]}",
            "tags": ["generated"],
            "parents": [f"{b}:sweep:{r.params_sha256}" for b in slot.base]})
    manifest = {"schema": "sweep-accept/1", "sweep_sha256": sweep_sha, "items": items}
    (pend / MANIFEST).write_text(json.dumps(manifest, sort_keys=True, indent=1), encoding="ascii")
    return manifest


def _apply(arc: Archive, pend: Path, manifest: dict) -> list:
    """Add each manifest item that is not in the archive yet, as ``variant`` (contract 4.7; not a choice: a person
    still picks). An ``add`` of the same clip is idempotent, so a run that stopped half way is finished by running
    this again."""
    have = arc.fold().entries
    done = []
    for it in manifest["items"]:
        if it["entry"] not in have:
            req = AddRequest(l1=_abs(pend, it["l1"]), model=_abs(pend, it["model"]), l0=_abs(pend, it["l0"]),
                             gates=[_abs(pend, x) for x in it["gates"]], group="variant", title=it["title"],
                             tags=list(it["tags"]), parents=list(it["parents"]))
            if it["run_json"] is not None:
                req.run_json, req.backend = _abs(pend, it["run_json"]), it["backend"]
            else:
                req.provenance = _abs(pend, it["provenance"])
            got = add_motion(arc, req).entry_id
            if got != it["entry"]:
                raise ArchiveError("internal: an added entry id differs from the announced one")
            done.append(got)
    return done


def _finish_started(arc: Archive, fold: catalog.Fold, started: dict) -> GenerateResult:
    """The request already has a ``generate`` event. Finish its missing ``add`` events when the staged candidates are
    still there; never start another sweep."""
    sha = started["sweep_sha256"]
    pend = pending_dir(arc, sha)
    missing = [k for k in started["kept"] if k not in fold.entries]
    if not missing:
        raise GateFailure("this request already started a generation; the person must ask again")
    mf = pend / MANIFEST
    if not mf.is_file():
        raise GateFailure("this request started a generation that was cut off and its staged candidates are gone; "
                          "no new sweep is started: the person must ask again")
    manifest = json.loads(mf.read_text(encoding="ascii"))
    done = _apply(arc, pend, manifest)
    return GenerateResult(event=started, sweep=None, sweep_sha256=sha, shown=list(started["shown"]),
                          kept=list(started["kept"]), pending=pend, resumed=len(done),
                          notes=[f"finished {len(done)} unfinished add(s) of the earlier sweep; no new sweep was run"])


def generate(arc: Archive, choice_ref: str, *, generator: str | None = None, sweep_size: int | None = None,
             seed: int | None = None, slot: SlotSpec | None = None, gate_workers: int | None = None,
             lock_factory: Callable | None = None, engine: dict | None = None, clock=None,
             diversity: str | None = None) -> GenerateResult:
    cfg = arc.cfg
    gate_cfg = GateConfig.from_config(cfg)
    fold = arc.fold()
    choice = check_request(arc, fold, choice_ref, allow_started=True)   # before any generator exists
    started = started_generation(fold, choice["event_id"])
    if started is not None and all(k in fold.entries for k in started["kept"]):
        raise GateFailure("this request already started a generation; the person must ask again")
    root = cfg.archive_dir / ".pending"
    root.mkdir(parents=True, exist_ok=True)
    claim = WriterLock(root / f"request-{choice['event_id'][:16]}.lock", 0)
    try:
        claim.acquire()
    except LockTimeout:
        raise GateFailure("this request is already being generated by another process") from None
    try:
        fold = arc.fold()                                               # another process may have finished meanwhile
        choice = check_request(arc, fold, choice_ref, allow_started=True)
        started = started_generation(fold, choice["event_id"])
        if started is not None:
            return _finish_started(arc, fold, started)
        return _generate_once(arc, fold, choice, gate_cfg, root, generator, sweep_size, seed, slot, gate_workers,
                              lock_factory, engine, clock, diversity)
    finally:
        claim.release()


def _generate_once(arc, fold, choice, gate_cfg, root, generator, sweep_size, seed, slot, gate_workers,
                   lock_factory, engine, clock, diversity) -> GenerateResult:
    cfg = arc.cfg
    gen = resolve_generator(cfg, generator)
    sec = cfg.section("generate")
    k = sweep_size if sweep_size is not None else sec.get("sweep_size", 64)
    div = diversity or sec.get("diversity", "farthest")
    if div not in DIVERSITY_MODES:
        raise ConfigError("generate.diversity must be 'farthest' or 'kmedoids'")
    workers = gate_workers if gate_workers is not None else sec.get("gate_workers", 0)
    if seed is None:
        seed = int(choice["event_id"][:8], 16) % gridmod.SEED_MAX      # derived from the request, recorded in sweep/1
    slot = slot or default_slot(arc, fold, choice)
    check_slot(arc, fold, slot)
    engine = engine if engine is not None else engine_state()
    work = Path(tempfile.mkdtemp(prefix="run-", dir=str(root)))
    kw = {"clock": clock} if clock is not None else {}
    try:
        res = run_sweep(gen, slot, gate_cfg, n=choice["n"], k=k, seed=seed, diversity=div, workers=workers,
                        work_dir=work, base=cfg.base, lock_factory=lock_factory,
                        engine=engine, **kw)
    except BaseException:
        shutil.rmtree(work, ignore_errors=True)
        raise
    body = doc_bytes(res.doc)
    sweep_sha = sha256_bytes(body)
    pend = pending_dir(arc, sweep_sha)
    if pend.exists():
        shutil.rmtree(pend)
    work.rename(pend)
    for r in res.rows:                                                  # paths moved with the folder
        if r.gen is not None:
            for attr in ("l1", "model", "run_json"):
                v = getattr(r.gen, attr, None)
                if v is not None and Path(v).is_relative_to(work):
                    setattr(r.gen, attr, pend / Path(v).relative_to(work))
    manifest = _stage(gen, slot, res, sweep_sha, pend, engine, res.doc["backend"]) if res.shortlist \
        else {"items": []}
    shown = [it["entry"] for it in manifest["items"]]
    # One acceptance: under one writer lock re-check the request, store the recipe and write the ``generate`` event
    # (it names the entries that follow); then add them (each ``add`` takes the lock itself). The per-request claim
    # held by the caller keeps a second process out. A stop after the event is finished by running generate again.
    with arc.lock():
        if started_generation(arc.fold(), choice["event_id"]) is not None:
            raise GateFailure("this request already started a generation; the person must ask again")
        arc.store.put(body, "json", label="sweep")
        ev = arc.append("generate", {"video": choice["video"], "slot": choice["slot"], "choice": choice["event_id"],
                                     "generator": gen.name, "sweep_sha256": sweep_sha, "shown": shown, "kept": shown})
    _apply(arc, pend, manifest)
    return GenerateResult(event=ev, sweep=res, sweep_sha256=sweep_sha, shown=shown, kept=list(shown), pending=pend)


# ---------------------------------------------------------------- replay

@dataclass
class ReplayResult:
    status: str                    # "reproduced" | "not-reproducible"
    message: str
    expected: str
    got: str


def replay(arc: Archive, sweep_sha: str, index: int, *, slot: SlotSpec, generator: str | None = None,
           lock_factory: Callable | None = None) -> ReplayResult:
    """Run one recorded combination again and compare its motion digest with the recipe. Writes nothing."""
    from .sweep import default_lock, _expect_batch
    if not HEX64_RE.fullmatch(sweep_sha or ""):
        raise UsageError("the sweep reference must be 64 hex characters")
    p = arc.store.find(sweep_sha)
    if p is None:
        raise GateFailure("the sweep recipe is not in the archive")
    doc = json.loads(Path(p).read_bytes())
    if doc.get("schema") != "sweep/1":
        raise UsageError("the object is not a sweep/1 recipe")
    if not (isinstance(index, int) and not isinstance(index, bool) and 0 <= index < len(doc["rows"])):
        raise UsageError("the index is outside the recipe")
    gen = resolve_generator(arc.cfg, generator or doc["generator"]["name"])
    if gen.name != doc["generator"]["name"]:
        raise UsageError("the generator is not the one that made the recipe")
    changed = []                                   # the same name, but not the same code
    if getattr(gen, "version", None) != doc["generator"].get("version"):
        changed.append("version")
    if generator_file_sha256(gen) != doc["generator"].get("file_sha256"):
        changed.append("file hash")
    if slot.sha256() != doc["slot_sha256"]:
        raise UsageError("the slot does not match the recorded recipe (pass the same slot file)")
    axes = validate_axes(gen.axes(slot))
    if [{"name": a.name, "values": list(a.values)} for a in axes] != doc["axes"]:
        raise UsageError("the generator axes differ from the recipe")
    params, _total = gridmod.build_grid(axes, doc["k_requested"], doc["seed"])
    row = doc["rows"][index]
    if len(params) != doc["k"] or gridmod.params_sha256(params[index].values, params[index].seed) != row["params_sha256"]:
        raise UsageError("the recipe grid cannot be rebuilt (the sampling or the axes changed)")
    if row.get("motion_digest") is None:
        raise GateFailure("the recorded run produced no clip: there is nothing to compare")
    with tempfile.TemporaryDirectory(prefix="replay-", dir=str(arc.cfg.archive_dir)) as td:
        with (lock_factory or default_lock)(f"motion-archive replay {gen.name}", gen.needs_gpu):
            res = _expect_batch(gen.run_batch([params[index]], Path(td)), [params[index]])
        g = res[0]
        if g.l1 is None:
            raise GateFailure("the generator produced no clip when the combination was run again")
        got = load_l1(g.l1).digest
    exp = row["motion_digest"]
    if got == exp:
        return ReplayResult("reproduced", "reproduced", exp, got)
    if changed:
        return ReplayResult("not-reproducible", "WARN: the digest differs and the generator changed since the recipe "
                            "(" + ", ".join(changed) + "): the code is the likely reason", exp, got)
    return ReplayResult("not-reproducible", "WARN: not bit-reproducible (the digest differs; a GPU may sum in another order)",
                        exp, got)
