"""One-shot combination sweep, gate filter and diversity selection (motion-archive AKIS section 4.3 - 4.5).

1. :func:`grid`: the axis product; above ``k`` combinations a deterministic subsample (the index list shuffled with
   a fixed seed, first ``k``; the seed is written to the recipe).
2. :func:`run_sweep`: ``run_batch`` in chunks of ``max_batch`` (every index exactly once, else an internal error),
   the gate document of every candidate, and the filter: only an overall PASS / WARN survives (NOTM never passes).
3. Descriptors of the survivors, normalised ``(x - median) / IQR`` (a dimension with IQR = 0 is dropped and
   recorded).
4. :func:`niche_elites`: MAP-Elites style cells (Mouret and Clune 2015) over the generator's two niche descriptors,
   the best-quality survivor per cell. This is the elite-per-cell part only, not the iterative mutation loop.
5. :func:`gonzalez`: farthest-point order of the elites (Gonzalez 1985), starting from the best quality, ties to
   the smaller index; the first ``n_show`` are the representatives. When there are no more survivors than
   ``n_show``, every survivor is shown (AKIS 4.5), niche or not; when there are more survivors but fewer niche
   cells than ``n_show``, the order continues over the other survivors. The selection is always reported:
   requested, survivors, shown and the shortfall, so the owner can use them, generate more or stop.
6. The rest is kept only as the ``sweep/1`` recipe (no arrays).
"""
from __future__ import annotations

import hashlib
import itertools
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from .generate import ParamSet, canon, params_sha256, sha256_text
from .measure import overall

SWEEP_SCHEMA = "sweep/1"


def grid(axes, k: int = 64, seed: int = 0) -> list[ParamSet]:
    if k < 1:
        raise ValueError("k must be >= 1")
    names = [a.name for a in axes]
    combos = list(itertools.product(*[a.values for a in axes]))
    order = np.arange(len(combos))
    if len(combos) > k:
        order = np.random.default_rng(seed).permutation(len(combos))[:k]
    return [ParamSet(index=i, values=dict(zip(names, combos[j])), seed=seed) for i, j in enumerate(order)]


def _quality(row) -> tuple:
    """Sort key, smaller is better: generator quality (higher better) if any, else fewer WARN, then smaller C35."""
    q = row.get("quality")
    c35 = row.get("c35")
    return (-(q if q is not None else -np.inf), row.get("warns", 0), c35 if c35 is not None else np.inf, row["i"])


def niche_elites(rows, niche, raw) -> dict:
    """``{cell: row index}``: per cell of the two niche descriptors (equal-width bins over the survivors' range)
    the best-quality row."""
    cells = {}
    if len(niche) != 2:
        raise ValueError("niche must name two descriptors")
    edges = []
    for name, nb in niche:
        v = np.array([raw[r["i"]].get(name, np.nan) for r in rows], float)
        lo, hi = (np.nanmin(v), np.nanmax(v)) if np.isfinite(v).any() else (0.0, 0.0)
        edges.append((name, int(nb), lo, hi))
    for r in rows:
        cell = []
        for name, nb, lo, hi in edges:
            x = raw[r["i"]].get(name, np.nan)
            if not np.isfinite(x):
                cell = None
                break
            cell.append(0 if hi <= lo else min(nb - 1, int((x - lo) / (hi - lo) * nb)))
        if cell is None:
            continue
        cell = tuple(cell)
        r["niche_cell"] = list(cell)
        if cell not in cells or _quality(r) < _quality(rows_by_i(rows)[cells[cell]]):
            cells[cell] = r["i"]
    return cells


def rows_by_i(rows):
    return {r["i"]: r for r in rows}


def gonzalez(Z: dict, elites: list[int], key, n: int) -> list[int]:
    """Farthest-point order of ``elites`` in the normalised space ``Z[i]`` (arrays), first the best by ``key``."""
    if not elites:
        return []
    left = sorted(elites)
    first = min(left, key=key)
    order = [first]
    left.remove(first)
    while left and len(order) < n:
        dist = [_dist(Z, i, order) for i in left]
        best = max(range(len(left)), key=lambda t: (dist[t], -left[t]))
        order.append(left.pop(best))
    return order


def _dist(Z, i, order):
    """Distance of ``i`` to the chosen set; an unknown (non-finite) distance counts as farthest."""
    d = min(float(np.linalg.norm(Z[i] - Z[j])) for j in order)
    return d if np.isfinite(d) else np.inf


def _engine_rev(path: Path):
    """Commit and dirty flag of the git checkout holding ``path``; ``"unknown"`` when git cannot tell (never a
    guessed clean state)."""
    try:
        root = Path(path).resolve().parent
        c = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, timeout=10)
        d = subprocess.run(["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return {"commit": None, "dirty": "unknown"}
    if c.returncode != 0 or d.returncode != 0 or not c.stdout.strip():
        return {"commit": None, "dirty": "unknown"}
    return {"commit": c.stdout.strip(), "dirty": bool(d.stdout.strip())}


_STATUSES = ("PASS", "FAIL", "WARN", "SKIP", "NOTM", "INFO")


def _no_dup(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"duplicate key {k!r}")
        out[k] = v
    return out


def _read_gate_doc(path):
    """A candidate's gates.json as a document, or None when it is not strict JSON (NaN token, duplicate key, bad bytes,
    nesting) or not a gate list. The file is external input: None means NOTM, never PASS."""
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=_no_dup,
                         parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
    except (OSError, ValueError, RecursionError):
        return None
    if not isinstance(doc, dict) or not isinstance(doc.get("gates"), list):
        return None
    if not all(isinstance(x, dict) and isinstance(x.get("id"), str) for x in doc["gates"]):
        return None
    return doc


def _judge(doc) -> str:
    """The verdict of an external gate document, failing closed: any status outside the six exact English words
    (``maybe``, a legacy word, ``fail``, `` FAIL``) is NOTM, as in ``render_qa.gates.overall``; a FAIL still wins."""
    if doc is None:
        return "NOTM"
    st = [x.get("status") for x in doc["gates"]]
    if "FAIL" in st:
        return "FAIL"
    if any(not isinstance(s, str) or s not in _STATUSES for s in st):
        return "NOTM"
    return overall(doc)


def run_sweep(gen, slot, out_dir, *, k: int = 64, seed: int = 0, n_show: int = 5, params=None) -> dict:
    """Sweep, filter and select. Returns ``{"recipe": sweep/1 dict, "shown": [i], "survivors": [i], "l1": {i: path}}``."""
    out_dir = Path(out_dir)
    explicit = params is not None
    params = grid(gen.axes(slot), k, seed) if params is None else list(params)
    if n_show < 1:
        raise ValueError("n_show must be >= 1")
    gens = {}
    for b in range(0, len(params), gen.max_batch):
        chunk = params[b:b + gen.max_batch]
        res = gen.run_batch(chunk, out_dir)
        if sorted(g.index for g in res) != sorted(p.index for p in chunk):
            raise AssertionError("sweep accounting: run_batch did not return every index exactly once")
        gens.update({g.index: g for g in res})
    rows, raw = [], {}
    for p in params:
        g = gens[p.index]
        doc = None
        if g.l1 is not None and (Path(g.l1).parent / "gates.json").exists():
            doc = _read_gate_doc(Path(g.l1).parent / "gates.json")
        verdict = _judge(doc)
        gates = {x["id"]: x.get("status") for x in doc["gates"]} if doc else {}
        c35 = next((x.get("value") for x in doc["gates"] if x["id"] == "C35"), None) if doc else None
        row = {"i": p.index, "params_sha256": params_sha256(p), "verdict": verdict, "gates": gates,
               "descriptors": {}, "niche_cell": None, "rank": None, "compute_s": g.compute_s,
               "warns": sum(1 for s in gates.values() if s == "WARN"),
               "c35": c35 if isinstance(c35, (int, float)) else None, "quality": None}
        if verdict in ("PASS", "WARN"):
            raw[p.index] = gen.descriptors(Path(g.l1))
            row["quality"] = gen.quality(Path(g.l1), gates)
            row["descriptors"] = {kk: repr(float(v)) for kk, v in raw[p.index].items()}
        rows.append(row)
    surv = [r for r in rows if r["verdict"] in ("PASS", "WARN")]
    if len(rows) != len(params) or any(r["verdict"] not in ("PASS", "WARN", "FAIL", "NOTM") for r in rows):
        raise AssertionError("sweep accounting: every candidate must be PASS / WARN / FAIL / NOTM")
    names = sorted({kk for i in raw for kk in raw[i]})
    norm, dropped, Z = {}, [], {}
    if surv:
        M = np.array([[raw[r["i"]].get(nm, np.nan) for nm in names] for r in surv], float)
        keep = []
        for j, nm in enumerate(names):
            med = float(np.nanmedian(M[:, j]))
            iqr = float(np.subtract(*np.nanpercentile(M[:, j], [75, 25])))
            if not np.isfinite(iqr) or iqr <= 0:
                dropped.append(nm)
                continue
            norm[nm] = {"median": repr(med), "iqr": repr(iqr)}
            keep.append(j)
        for t, r in enumerate(surv):
            Z[r["i"]] = np.array([(M[t, j] - float(norm[names[j]]["median"])) / float(norm[names[j]]["iqr"]) for j in keep])
    cells = niche_elites(surv, gen.niche, raw) if surv else {}
    byi = rows_by_i(rows)
    key = lambda i: _quality(byi[i])                # noqa: E731
    # the niche elites first (farthest-point order), then the order continues over the other survivors until
    # n_show; so with no more survivors than n_show every survivor is shown (AKIS 4.5), niche or not
    order = gonzalez(Z, list(cells.values()), key, n_show)
    rest = sorted(r["i"] for r in surv if r["i"] not in order)
    while len(order) < n_show and rest:
        best = max(range(len(rest)), key=lambda t: (_dist(Z, rest[t], order), -rest[t]))
        order.append(rest.pop(best))
    if len(order) != min(n_show, len(surv)):
        raise AssertionError("sweep accounting: shown must be min(n_show, survivors)")
    selection = {"n_requested": n_show, "n_survivors": len(surv), "n_shown": len(order),
                 "shortfall": n_show - len(order)}
    for rank, i in enumerate(order):
        byi[i]["rank"] = rank
    gfile = Path(sys.modules[type(gen).__module__].__file__)
    val = lambda v: v if isinstance(v, int) else str(v)                 # noqa: E731
    recipe = {
        "schema": SWEEP_SCHEMA,
        "generator": {"name": gen.name, "version": gen.version,
                      "file_sha256": hashlib.sha256(gfile.read_bytes()).hexdigest(), "rev": _engine_rev(gfile)},
        "engine": _engine_rev(Path(__file__)),
        "slot_sha256": sha256_text(canon(slot.__dict__ if slot is not None else {})),
        "params_source": "explicit" if explicit else "grid",
        # the grid (axes, seed) is what the params came from only when no explicit params were given
        "axes": None if explicit else [{"name": a.name, "values": [val(v) for v in a.values]} for a in gen.axes(slot)],
        "seed": None if explicit else seed,
        "params": [{"i": p.index, "values": {kk: val(v) for kk, v in p.values.items()}, "seed": val(p.seed)}
                   for p in params] if explicit else None,
        "k": len(params), "max_batch": gen.max_batch, "selection": selection,
        "backend": "cpu-numpy" if not gen.needs_gpu else "gpu",
        "normalisation": norm, "dropped_dims": dropped,
        "niche": [[n_, int(b_)] for n_, b_ in gen.niche], "diversity": "gonzalez",
        "rows": [{kk: r[kk] for kk in ("i", "params_sha256", "verdict", "gates", "descriptors", "niche_cell", "rank",
                                         "compute_s")} for r in rows],
    }
    return {"recipe": recipe, "shown": order, "survivors": [r["i"] for r in surv], "selection": selection,
            "l1": {i: (str(gens[i].l1) if gens[i].l1 else None) for i in gens}}
