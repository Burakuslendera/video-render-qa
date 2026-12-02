"""One sweep: build the grid, run it in batches under one lock, gate on the CPU, filter, shortlist, ``sweep/1``.

Rules that hold here and nowhere else may override them:

* the generator is only ever called through ``run_batch`` (no per-item call), at most ``ceil(k / max_batch)`` times;
* a combination the generator did not return, or returned twice, is an internal error (exit 4, AR35);
* a candidate stays only when ``classify`` says stable: at least one measured PASS or WARN, no FAIL, no NOTM; a
  candidate with nothing measured is ``SKIP`` and does not stay (AR37, invariant I1);
* the shortlist ranks and shortens. It never chooses: no decision event is written from this package;
* too few passing candidates are reported (``shortfall``). The list is never filled up with failed, unmeasured or
  repeated candidates; whether to generate more is the person's call.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from render_qa import gates as rq_gates

from .. import __version__, reuse
from ..errors import ArchiveError, ConfigError, UsageError
from ..gates_runner import GateConfig, classify_item, run_gates_detailed
from ..ids import canonical_json, sha256_bytes
from ..l1 import L1Invalid, load_l1
from . import diversity as dv
from .api import Generated, ParamSet, SlotSpec, check_compute_s, validate_axes, validate_generator
from .grid import build_grid, params_sha256

SCHEMA = "sweep/1"
KIND = "motion"
DIVERSITY_MODES = ("farthest", "kmedoids")
PASSING = ("PASS", "WARN")


class SweepCoverageError(ArchiveError):
    """AR35: ``run_batch`` returned a missing, repeated or unknown combination (an internal error, exit 4)."""
    code = 4


class SweepInvariantError(ArchiveError):
    """AR36 / AR37 broke inside the engine itself (exit 4)."""
    code = 4


@dataclass
class Row:
    i: int
    params: ParamSet
    params_sha256: str
    verdict: str = "NOTM"
    reason: str = ""
    gates: dict = field(default_factory=dict)          # gate id -> measured verdict
    descriptors: dict = field(default_factory=dict)    # name -> repr string
    desc_num: dict = field(default_factory=dict)       # name -> float (not stored)
    niche_cell: list | None = None
    rank: int | None = None
    compute_s: str = "0.0"
    motion_digest: str | None = None
    gen: Generated | None = None
    gate_run: Any = None

    @property
    def passed(self) -> bool:
        return self.verdict in PASSING

    def doc(self) -> dict:
        return {"i": self.i, "params_sha256": self.params_sha256, "verdict": self.verdict, "reason": self.reason,
                "gates": dict(self.gates), "descriptors": dict(self.descriptors), "niche_cell": self.niche_cell,
                "rank": self.rank, "compute_s": self.compute_s, "motion_digest": self.motion_digest}


@dataclass
class SweepResult:
    doc: dict
    rows: list
    shortlist: list                  # row indices in presentation order (rank 1 first)
    wanted: int
    passed: int
    elites: int
    shortfall: int
    batches: int
    expected_batches: int
    message: str
    gate_doc: dict
    grid: list = field(default_factory=list)


def engine_state() -> dict:
    """``{commit, dirty}`` of the engine checkout, or nulls with a reason when git cannot say."""
    import subprocess
    here = Path(__file__).resolve().parent
    try:
        c = subprocess.run(["git", "-C", str(here), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=30)
        s = subprocess.run(["git", "-C", str(here), "status", "--porcelain", "--", str(here.parent)],
                           capture_output=True, text=True, timeout=30)
        if c.returncode == 0 and s.returncode == 0:
            return {"commit": c.stdout.strip(), "dirty": bool(s.stdout.strip())}
    except (OSError, subprocess.SubprocessError):
        pass
    return {"commit": None, "dirty": None, "reason": "git did not report the engine state"}


def generator_file_sha256(gen: Any) -> str | None:
    import sys
    mod = sys.modules.get(type(gen).__module__)
    f = getattr(mod, "__file__", None)
    try:
        return sha256_bytes(Path(f).read_bytes()) if f else None
    except OSError:
        return None


def backend_of(gen: Any) -> str:
    """``cpu`` for a CPU generator; a GPU generator declares ``backend`` (``warp`` or ``mjx``): no guessing."""
    b = getattr(gen, "backend", None)
    if b is None:
        if gen.needs_gpu:
            raise UsageError("a generator with needs_gpu = true must declare backend = 'warp' or 'mjx'")
        return "cpu"
    if b not in ("cpu", "warp", "mjx") or (gen.needs_gpu and b == "cpu"):
        raise UsageError("generator.backend must be cpu, warp or mjx (and not cpu for a GPU generator)")
    return b


def default_lock(owner: str, needs_gpu: bool):
    from render_qa.gpu_lock import gpu_lock
    return gpu_lock(owner, enabled=needs_gpu)


def _row_verdict(summaries: dict, applies: list, cls: str, why: str) -> tuple:
    vs = [summaries.get(g, {}).get("verdict", "NOTM") for g in applies]
    if "FAIL" in vs:
        return "FAIL", why
    if cls == "stable":
        return ("WARN" if "WARN" in vs else "PASS"), "ok"
    if "NOTM" in vs or any(v not in ("PASS", "WARN", "SKIP", "INFO") for v in vs):
        return "NOTM", why
    return "SKIP", why                       # nothing measured: "no gates measured" (I1)


def _expect_batch(res: Any, params: list) -> list:
    want = [p.index for p in params]
    if not isinstance(res, (list, tuple)) or not all(isinstance(g, Generated) for g in res):
        raise SweepCoverageError("AR35: run_batch must return a list of Generated")
    got = [g.index for g in res]
    if sorted(got) != sorted(want) or len(set(got)) != len(got):
        missing = sorted(set(want) - set(got))
        extra = sorted(set(got) - set(want))
        raise SweepCoverageError(f"AR35: run_batch returned a different set of indices "
                                 f"(missing {len(missing)}, unknown or repeated {len(got) - len(set(got)) + len(extra)})")
    return sorted(res, key=lambda g: g.index)


def run_sweep(gen: Any, slot: SlotSpec, gate_cfg: GateConfig, *, n: int, k: int, seed: int, diversity: str,
              workers: int, work_dir: Path, base: Path,
              lock_factory: Callable | None = None, clock: Callable[[], float] = time.monotonic,
              engine: dict | None = None) -> SweepResult:
    """Run one sweep. ``n`` is the number of representatives wanted (the human request). Nothing is written to any
    archive here; ``work_dir`` receives the candidate clips."""
    validate_generator(gen)
    backend = backend_of(gen)
    if diversity not in DIVERSITY_MODES:
        raise ConfigError("generate.diversity must be 'farthest' or 'kmedoids'")
    if not (isinstance(n, int) and not isinstance(n, bool) and n >= 1):
        raise UsageError("the number of representatives must be an integer >= 1")
    applies = gate_cfg.applies_for(KIND)
    if not applies:
        raise ConfigError("no gate applies to motions (import.applies.motion is empty): nothing could be measured, "
                          "so nothing could ever pass")
    axes = validate_axes(gen.axes(slot))
    params, total = build_grid(axes, k, seed)
    k_eff = len(params)
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    rows = [Row(i=p.index, params=p, params_sha256=params_sha256(p.values, p.seed)) for p in params]
    expected_batches = math.ceil(k_eff / gen.max_batch)
    batches = 0
    not_run = 0
    t0 = clock()
    lock = (lock_factory or default_lock)(f"motion-archive generate {gen.name}", gen.needs_gpu)
    try:
        with lock:
            for b in range(expected_batches):
                chunk = params[b * gen.max_batch:(b + 1) * gen.max_batch]
                if clock() - t0 > gen.budget_s:
                    not_run += len(chunk)
                    for p in chunk:
                        rows[p.index].verdict, rows[p.index].reason = "NOTM", "the generator budget was exceeded"
                    continue
                batches += 1
                res = _expect_batch(gen.run_batch(list(chunk), work_dir / f"batch-{b}"), chunk)
                for g in res:
                    r = rows[g.index]
                    r.gen = g
                    r.compute_s = check_compute_s(g.compute_s)
        if len(rows) != k_eff:
            raise SweepCoverageError("AR35: the recipe row count differs from k")
    except SweepCoverageError as e:
        e.gate_doc = sweep_gates(rows, [], batches, expected_batches, k_eff, needs_gpu=gen.needs_gpu,
                                 returned=sum(1 for r in rows if r.gen is not None), not_run=not_run,
                                 coverage_error=str(e))
        raise
    returned = sum(1 for r in rows if r.gen is not None)

    # ---- which clips can be measured at all
    todo: dict = {}
    for r in rows:
        if r.verdict == "NOTM" and r.reason:
            continue                                        # budget
        g = r.gen
        if g is None or g.l1 is None:
            r.verdict, r.reason = "NOTM", "the run produced no clip"
            continue
        try:
            info = load_l1(g.l1)
        except (L1Invalid, OSError):
            r.verdict, r.reason = "NOTM", "the clip is not a valid motion-l1/1 file"
            continue
        if g.model is None or not Path(g.model).is_file():
            r.verdict, r.reason = "NOTM", "the generator gave no model file for the clip"
            continue
        r.motion_digest = info.digest
        todo[Path(g.l1)] = Path(g.model)

    # ---- gates on the CPU, then the filter (classify is the only place that decides)
    runs = run_gates_detailed(todo, KIND, gate_cfg, workers, base=base, work=work_dir) if todo else {}
    for r in rows:
        if r.gen is None or r.gen.l1 is None or Path(r.gen.l1) not in runs:
            continue
        gr = runs[Path(r.gen.l1)]
        r.gate_run = gr
        cls, why = classify_item(gr.summaries, KIND, gate_cfg)
        r.verdict, r.reason = _row_verdict(gr.summaries, applies, cls, why)
        r.gates = {gid: gr.summaries[gid]["verdict"] for gid in sorted(gr.summaries)}

    # ---- descriptors (passing candidates only) and the shortlist
    keep = [r for r in rows if r.passed]
    for r in keep:
        try:
            nums = dict(reuse.compute_descriptors_numeric(load_l1(r.gen.l1)))
        except (UsageError, L1Invalid, OSError):
            r.verdict, r.reason = "NOTM", "descriptors could not be computed"
            continue
        extra = gen.descriptors(Path(r.gen.l1))
        if not isinstance(extra, dict):
            raise UsageError("generator.descriptors must return a dict")
        for name, v in extra.items():
            if not (isinstance(name, str) and name and isinstance(v, (int, float)) and not isinstance(v, bool)):
                raise UsageError("generator.descriptors must map names to numbers")
            nums[name] = float(v)
        if not all(math.isfinite(v) for v in nums.values()):
            r.verdict, r.reason = "NOTM", "a descriptor is not finite"
            continue
        r.desc_num = nums
        r.descriptors = {name: repr(float(v)) for name, v in sorted(nums.items())}
    keep = [r for r in rows if r.passed]
    shortlist: list = []
    stats: dict = {}
    dropped: list = []
    n_elites = 0
    if keep:
        raw = [r.desc_num for r in keep]
        cells = dv.niche_cells(raw, list(gen.niche))
        for r, c in zip(keep, cells):
            r.niche_cell = [c[0], c[1]]
        score = _scores(gen, keep)
        norm = dv.normalise(raw)
        stats, dropped = norm.stats, norm.dropped
        el = dv.elites(cells, score)
        n_elites = len(el)
        if diversity == "farthest":
            picked = dv.farthest_point(norm.matrix, el, score, n)
        else:
            med = dv.pam(norm.matrix, el, n)
            picked = sorted(med, key=lambda i: (-score[i], i))
        shortlist = [keep[i].i for i in picked]
        for rank, ri in enumerate(shortlist, 1):
            rows[ri].rank = rank

    passed = len(keep)
    shortfall = max(0, n - len(shortlist))
    message = _message(n, passed, n_elites, len(shortlist), k_eff, len(rows))
    doc = _doc(gen, slot, axes, seed, k_eff, k, total, n, backend, stats, dropped, diversity, rows,
               engine if engine is not None else engine_state())
    gdoc = sweep_gates(rows, shortlist, batches, expected_batches, k_eff, needs_gpu=gen.needs_gpu,
                       returned=returned, not_run=not_run)
    for g in gdoc["gates"]:
        if g["id"] in ("AR36", "AR37") and g["status"] == "FAIL":
            raise SweepInvariantError(f"{g['id']} failed inside the engine: {g['name']}")
    return SweepResult(doc=doc, rows=rows, shortlist=shortlist, wanted=n, passed=passed, elites=n_elites,
                       shortfall=shortfall, batches=batches, expected_batches=expected_batches, message=message,
                       gate_doc=gdoc, grid=params)


def _scores(gen: Any, keep: list) -> list:
    """Higher is better. The generator's ``quality`` when it answers for every passing candidate, else the engine
    default: fewer WARN gates. Ties are broken by the smaller combination index where the score is used."""
    vals = [gen.quality(Path(r.gen.l1), dict(r.gate_run.summaries)) for r in keep]
    if all(v is not None for v in vals):
        out = []
        for v in vals:
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                raise UsageError("generator.quality must return a finite number or None")
            out.append(float(v))
        return out
    return [-float(sum(1 for x in r.gates.values() if x == "WARN")) for r in keep]


def _message(n: int, passed: int, elites: int, shown: int, k: int, total_rows: int) -> str:
    if passed == 0:
        return f"none of the {total_rows} combinations passed the gates; nothing to show. The person decides what next."
    if shown < n and passed < n:
        return (f"only {passed} of {total_rows} combinations passed the gates; {n} were requested. "
                f"The {shown} that passed are listed and nothing was added to reach {n}: the person decides "
                f"whether to generate more.")
    if shown < n:
        return (f"{passed} combinations passed, but they fall into only {elites} niche cells; {n} were requested, "
                f"{shown} are listed and nothing was added to reach {n}: the person decides.")
    return f"{shown} representatives shortlisted from {passed} passing combinations (of {total_rows}). The person chooses."


def _doc(gen, slot, axes, seed, k_eff, k_req, total, n, backend, stats, dropped, diversity, rows, engine) -> dict:
    return {
        "schema": SCHEMA,
        "generator": {"name": gen.name, "version": gen.version, "file_sha256": generator_file_sha256(gen)},
        "engine": dict(engine),
        "slot_sha256": slot.sha256(),
        "axes": [{"name": a.name, "values": list(a.values)} for a in axes],
        "seed": seed, "k": k_eff, "k_requested": k_req, "grid_size": total, "wanted": n,
        "max_batch": gen.max_batch, "backend": backend,
        "normalisation": {name: {"median": repr(m), "iqr": repr(q)} for name, (m, q) in sorted(stats.items())},
        "dropped_dims": [{"name": a, "reason": b} for a, b in dropped],
        "niche": [{"name": a, "bins": b} for a, b in gen.niche],
        "diversity": diversity,
        "rows": [r.doc() for r in rows],
    }


def doc_bytes(doc: dict) -> bytes:
    return canonical_json(doc)


def sweep_gates(rows: list, shortlist: list, batches: int, expected_batches: int, k: int, *,
                needs_gpu: bool = True, returned: int | None = None, not_run: int = 0,
                coverage_error: str | None = None) -> dict:
    """AR35 (the recipe covers its batch), AR36 (batched calls only), AR37 (shortlisted candidates passed).

    Nothing is PASS for work that did not happen: no combination returned, or a batch skipped for the budget, is
    NOTM (AR35); a sweep that made no GPU call has no AR36 to judge (SKIP, or NOTM when a GPU generator made no
    call at all); an empty shortlist has no representative to check (NOTM). A coverage error is FAIL."""
    mk = rq_gates.make_gate
    got = len(rows) if returned is None else returned
    covered = len(rows) == k and [r.i for r in rows] == list(range(k))
    d35 = {"rows": len(rows), "k": k, "returned": got, "not_run": not_run}
    if coverage_error is not None or not covered:
        if coverage_error is not None:
            d35["error"] = coverage_error
        ar35 = mk("AR35", "sweep covers its batch", "FAIL", len(rows), f"== {k}", None, d35)
    elif got == 0 or not_run > 0:
        ar35 = mk("AR35", "sweep covers its batch", "NOTM", got, f"== {k}", None, d35)
    else:
        ar35 = mk("AR35", "sweep covers its batch", "PASS", len(rows), f"== {k}", None, d35)
    d36 = {"batches": batches, "needs_gpu": needs_gpu}
    if not needs_gpu:
        ar36 = mk("AR36", "no per-item GPU calls", "SKIP", batches, f"<= {expected_batches}", None,
                  dict(d36, note="no GPU work"))
    elif batches == 0:
        ar36 = mk("AR36", "no per-item GPU calls", "NOTM", 0, f"<= {expected_batches}", None, d36)
    else:
        ar36 = mk("AR36", "no per-item GPU calls", "PASS" if batches <= expected_batches else "FAIL", batches,
                  f"<= {expected_batches}", None, d36)
    bad = [i for i in shortlist if rows[i].verdict not in PASSING]
    d37 = {"shortlisted": len(shortlist)}
    if not shortlist:
        ar37 = mk("AR37", "representatives passed gates", "NOTM", 0, "== 0", None,
                  dict(d37, note="no representative was shown, so none was checked"))
    else:
        ar37 = mk("AR37", "representatives passed gates", "PASS" if not bad else "FAIL", len(bad), "== 0", None, d37)
    return rq_gates.make_result("motion-archive generate", __version__, [ar35, ar36, ar37], {})
