"""``delivery/1``: which archived records an approved delivery really used, and how strong the proof is.

A delivery document lists the records a finished output (a video) used and the links between records
(video -> take -> recording -> reference). Every use and link carries an evidence class:

* ``sha256``  two files have the same hash (the engine re-hashes the file named by the reference)
* ``content`` array comparison, whole rows, all rows (``evidence-content/1``; the engine re-runs it when it can)
* ``frames``  pre-encode frames equal the decoded delivery frames, at least 8 of them (``evidence-frames/1``)
* ``similar`` any tolerant match: weak, never promoted
* ``path``    only a path claim: weak, never promoted

AR32 grades the whole thing: PASS when every link is strong, WARN when the weak ones are listed in a confirmed
``plan-approve.weak_ok``, FAIL otherwise. A manual delivery counts only under a confirmed ``plan-approve`` that
lists it; a derived one only while the ``select`` decisions it derives from are effective.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import mmap
import re
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from render_qa import gates as rq_gates

from . import catalog, ids
from .archive import Archive
from .errors import GateFailure, IOFailure, UsageError
from .lint import require_clean

SCHEMA = "delivery/1"
CLASSES = ("sha256", "content", "frames", "similar", "path")
STRONG = ("sha256", "content", "frames")
KINDS = ("take", "motion", "reference", "plan")
MIN_FRAMES = 8                                     # S15
NOTE_MAX = 200


# ---------------------------------------------------------------- reference identity

def path_hash(rel: str) -> str:
    return ids.sha256_bytes(rel.replace("\\", "/").encode("utf-8"))


def ref_id(root: str, path_sha: str) -> str:
    """Stable id of a legacy source (root name + path hash). It carries no path text, so events and documents that
    name it pass lint whatever the real path looks like."""
    return "r_" + ids.sha256_bytes(f"{root}\0{path_sha}".encode("utf-8"))[:16]


def ref_key(ref: Mapping[str, Any]) -> str:
    ph = ref.get("path_sha256") or (path_hash(ref["path"]) if ref.get("path") else None)
    if not ph:
        raise UsageError("a reference needs a path or a path_sha256")
    return ref_id(ref["root"], ph)


# ---------------------------------------------------------------- evidence documents

def compare_content(a: np.ndarray, b: np.ndarray, offset: int) -> dict:
    """Is every row of ``a`` bit-equal to the row ``offset`` later in ``b``? Returns the counts of the document."""
    a, b = np.asarray(a), np.asarray(b)
    total = int(a.shape[0])
    if a.ndim != b.ndim or (a.ndim > 1 and a.shape[1:] != b.shape[1:]) or a.dtype != b.dtype \
            or offset < 0 or offset + total > b.shape[0]:
        return {"rows_compared": 0, "rows_total": total, "equal": False}
    seg = np.ascontiguousarray(b[offset:offset + total])
    eq = np.ascontiguousarray(a).tobytes() == seg.tobytes()
    return {"rows_compared": total, "rows_total": total, "equal": bool(eq)}


def build_content_evidence(a_ref: str, a_array: str, a: np.ndarray, b_ref: str, b_array: str, b: np.ndarray,
                           offset: int) -> dict:
    c = compare_content(a, b, offset)
    return {"schema": "evidence-content/1", "a": {"ref": a_ref, "array": a_array},
            "b": {"ref": b_ref, "array": b_array}, "offset": int(offset), "full_rows": True, **c}


def validate_content_doc(doc: Any) -> None:
    """Partial comparisons are refused (exit 2): strong evidence needs whole rows and all rows."""
    if not isinstance(doc, Mapping) or doc.get("schema") != "evidence-content/1":
        raise UsageError("evidence document is not evidence-content/1")
    for k in ("a", "b"):
        v = doc.get(k)
        if not (isinstance(v, Mapping) and isinstance(v.get("ref"), str) and isinstance(v.get("array"), str)):
            raise UsageError("evidence-content/1 needs a and b as {ref, array}")
    ints = [doc.get(k) for k in ("offset", "rows_compared", "rows_total")]
    if any(isinstance(x, bool) or not isinstance(x, int) or x < 0 for x in ints):
        raise UsageError("evidence-content/1 offset and row counts must be non-negative integers")
    if doc.get("full_rows") is not True:
        raise UsageError("evidence-content/1: a partial row comparison is not evidence (full_rows must be true)")
    if doc["rows_compared"] != doc["rows_total"] or doc["rows_total"] < 1:
        raise UsageError("evidence-content/1: a partial range comparison is not evidence (all rows are needed)")
    if not isinstance(doc.get("equal"), bool):
        raise UsageError("evidence-content/1: equal must be a boolean")


def validate_frames_doc(doc: Any) -> None:
    if not isinstance(doc, Mapping) or doc.get("schema") != "evidence-frames/1":
        raise UsageError("evidence document is not evidence-frames/1")
    for k in ("renderer", "decoder"):
        v = doc.get(k)
        if not (isinstance(v, Mapping) and isinstance(v.get("name"), str) and isinstance(v.get("version"), str)):
            raise UsageError(f"evidence-frames/1 needs {k} as {{name, version}}")
    fr = doc.get("frames")
    if not isinstance(fr, list) or len(fr) < MIN_FRAMES:
        raise UsageError(f"evidence-frames/1 needs at least {MIN_FRAMES} frames")
    for f in fr:
        if not (isinstance(f, Mapping) and isinstance(f.get("index"), int) and not isinstance(f.get("index"), bool)
                and all(isinstance(f.get(k), str) and ids.HEX64_RE.fullmatch(f[k])
                        for k in ("prerender_sha256", "delivered_decoded_sha256"))):
            raise UsageError("evidence-frames/1: every frame needs an index and two sha256 values")
    if len({f["index"] for f in fr}) != len(fr):
        raise UsageError("evidence-frames/1: frame indexes must be distinct")
    if doc.get("match") not in ("exact", "similar"):
        raise UsageError("evidence-frames/1: match must be exact or similar")
    if doc["match"] == "similar" and not (isinstance(doc.get("metric"), str) and "threshold" in doc):
        raise UsageError("evidence-frames/1: a similar match needs metric and threshold")


def frames_doc_exact(doc: Mapping[str, Any]) -> bool:
    return doc.get("match") == "exact" and all(f["prerender_sha256"] == f["delivered_decoded_sha256"]
                                               for f in doc["frames"])


# ---------------------------------------------------------------- normalising a manifest

def _read_manifest(path: Path) -> dict:
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except OSError:
        raise IOFailure("cannot read the delivery manifest") from None
    except json.JSONDecodeError:
        raise UsageError("the delivery manifest is not valid JSON") from None
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA:
        raise UsageError("the delivery manifest must be a delivery/1 document")
    return doc


def _check_ref(ref: Any, what: str) -> None:
    if not (isinstance(ref, Mapping) and isinstance(ref.get("root"), str) and ref["root"]
            and isinstance(ref.get("sha256"), str) and ids.HEX64_RE.fullmatch(ref["sha256"])
            and (isinstance(ref.get("path"), str) or ids.HEX64_RE.fullmatch(str(ref.get("path_sha256", ""))))):
        raise UsageError(f"{what}: a reference needs root, sha256 and a path or path_sha256")


def _norm_ref(arc: Archive, ref: Mapping[str, Any]) -> dict:
    """Store form of a reference: the path text only when lint accepts it, always the path hash."""
    out: dict[str, Any] = {"root": ref["root"], "sha256": ref["sha256"]}
    if ref.get("path"):
        rel = ref["path"].replace("\\", "/")
        out["path_sha256"] = path_hash(rel)
        if not arc.rules.check_text(rel, "delivery path", virtual_path=f"{arc.rules.archive_root}/objects/x.json"):
            out["path"] = rel
    else:
        out["path_sha256"] = ref["path_sha256"]
    return out


def _resolve(arc: Archive, ref: Mapping[str, Any]) -> Path | None:
    if not ref.get("path"):
        return None
    base = arc.cfg.named_root(ref["root"])                  # undefined or empty variable: exit 2
    p = base / ref["path"]
    return p if p.is_file() else None


def _file_matches(arc: Archive, ref: Mapping[str, Any]) -> tuple[Path, str] | None:
    """The real file of a reference and its real hash, only when that hash equals the declared one."""
    p = _resolve(arc, ref)
    if p is None:
        return None
    real = ids.sha256_file(p)
    return (p, real) if real == ref["sha256"] else None


_HEX64_TOKEN = re.compile(rb"(?<![0-9A-Fa-f])[0-9a-f]{64}(?![0-9A-Fa-f])")


def embedded_hashes(path: Path) -> set[str]:
    """Every complete 64-hex lowercase token a file carries: its raw bytes, and (for an ``.npz``) the text members
    that a compressed archive hides from a raw scan. Used to find the hash of one end of a link in the other end."""
    out: set[str] = set()
    if path.stat().st_size == 0:
        return out
    with open(path, "rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        out.update(m.group().decode("ascii") for m in _HEX64_TOKEN.finditer(mm))
    if path.suffix == ".npz":
        try:
            with np.load(path, allow_pickle=False) as z:
                for k in z.files:
                    a = z[k]
                    if a.dtype.kind in "US" and a.size <= 4096:
                        for t in np.asarray(a).ravel().tolist():
                            raw = t.encode("ascii", "ignore") if isinstance(t, str) else bytes(t)
                            out.update(m.group().decode("ascii") for m in _HEX64_TOKEN.finditer(raw))
        except Exception:                                   # an unreadable archive adds nothing beyond the raw scan
            pass
    return out


def _sha_proven(arc: Archive, via: str, refs: Sequence[Mapping[str, Any]], output_sha256: str) -> bool:
    """Is the ``sha256`` claim of a use or link measured on the real files?

    use   the real file is the delivered output: its hash equals the declared one AND ``output_sha256``.
    link  both real files match their declared hashes, and either they are byte-equal copies or the hash of the
          ``to`` file appears (a complete 64-hex token) inside the ``from`` file."""
    found = [_file_matches(arc, r) for r in refs]
    if any(f is None for f in found):
        return False
    if via == "use":
        return found[0][1] == output_sha256
    (fp, fh), (_tp, th) = found
    return fh == th or th in embedded_hashes(fp)


def _load_array(arc: Archive, side: Mapping[str, Any], by_key: Mapping[str, Mapping]) -> np.ndarray | None:
    ref = by_key.get(side["ref"])
    p = _resolve(arc, ref) if ref else None
    if p is None:
        return None
    try:
        with np.load(p, allow_pickle=False) as z:
            return z[side["array"]] if side["array"] in z.files else None
    except Exception:                                       # unreadable array file: cannot be re-measured
        return None


def _grade_evidence(arc: Archive, ev: Mapping[str, Any], base_dir: Path, refs: Sequence[Mapping[str, Any]],
                    by_key: Mapping[str, Mapping], *, via: str, output_sha256: str) -> tuple[dict, dict | None]:
    """Effective evidence of one use or link, and the evidence document to store (if any). ``via`` is ``use`` or
    ``link``; a claim the engine cannot measure on the real files falls to ``path`` (weak)."""
    if not isinstance(ev, Mapping) or ev.get("class") not in CLASSES:
        raise UsageError("evidence.class must be one of " + ", ".join(CLASSES))
    claimed = ev["class"]
    doc = None
    if ev.get("doc_path"):
        try:
            doc = json.loads((base_dir / ev["doc_path"]).read_text(encoding="utf-8-sig"))
        except OSError:
            raise IOFailure("cannot read an evidence document") from None
        except json.JSONDecodeError:
            raise UsageError("an evidence document is not valid JSON") from None
    if claimed == "content":
        if doc is None:
            raise UsageError("content evidence needs an evidence-content/1 document (doc_path)")
        validate_content_doc(doc)
        if via != "link":
            raise UsageError("content evidence compares the two ends of a link; it cannot be used on a use")
        ends = {ref_key(r) for r in refs}
        if len(ends) != 2 or {doc["a"]["ref"], doc["b"]["ref"]} != ends:
            raise UsageError("evidence-content/1 must compare exactly the two ends of the link it is attached to")
        arrays = [_load_array(arc, doc[k], by_key) for k in ("a", "b")]
        good = False
        if doc["equal"] and all(_file_matches(arc, r) is not None for r in refs) and all(a is not None for a in arrays):
            again = compare_content(arrays[0], arrays[1], doc["offset"])
            good = again["equal"] and again["rows_total"] == doc["rows_total"]
        eff = "content" if good else "path"
    elif claimed == "frames":
        if doc is None:
            raise UsageError("frames evidence needs an evidence-frames/1 document (doc_path)")
        validate_frames_doc(doc)
        eff = "frames"                                       # AR32 fails it when match is similar or hashes differ
    elif claimed == "sha256":
        eff = "sha256" if _sha_proven(arc, via, refs, output_sha256) else "path"
    else:
        eff = claimed
    out: dict[str, Any] = {"class": eff, "doc": None}
    if eff != claimed:
        out["claimed"] = claimed
    return out, doc


@dataclass
class DeliveryDoc:
    doc: dict
    sha: str                 # hex of the stored object
    evidence_docs: dict = field(default_factory=dict)      # "sha256:<hex>" -> evidence document (before it is stored)


def normalise_delivery(arc: Archive, manifest: Path, *, store: bool = True) -> DeliveryDoc:
    """Read a manifest, measure every evidence, and (unless ``store`` is false) write the delivery document and its
    evidence documents as objects. The returned document is exactly what is stored."""
    m = _read_manifest(manifest)
    base_dir = Path(manifest).resolve().parent
    name = m.get("name")
    if not (isinstance(name, str) and ids.ALIAS_RE.fullmatch(name)):
        raise UsageError("delivery name must be ASCII [a-z0-9._-]")
    if not (isinstance(m.get("output_sha256"), str) and ids.HEX64_RE.fullmatch(m["output_sha256"])):
        raise UsageError("output_sha256 must be 64 hex characters")
    ap = m.get("approved")
    if not (isinstance(ap, Mapping) and ap.get("by") == "owner" and isinstance(ap.get("at"), str)
            and isinstance(ap.get("note", ""), str) and len(ap.get("note", "")) <= NOTE_MAX):
        raise UsageError("approved must be {by: owner, at: timestamp, note: short English text}")
    uses_in, links_in = m.get("uses", []), m.get("links", [])
    if not isinstance(uses_in, list) or not isinstance(links_in, list) or not (uses_in or links_in):
        raise UsageError("a delivery needs uses (and optionally links)")
    by_key: dict[str, dict] = {}
    for u in uses_in:
        _check_ref(u.get("ref") if isinstance(u, Mapping) else None, "use")
        if u.get("kind") not in KINDS:
            raise UsageError("use.kind must be one of " + ", ".join(KINDS))
        by_key[ref_key(u["ref"])] = u["ref"]
    for lk in links_in:
        for side in ("from", "to"):
            _check_ref(lk.get(side) if isinstance(lk, Mapping) else None, "link")
            by_key[ref_key(lk[side])] = lk[side]
        if ref_key(lk["from"]) == ref_key(lk["to"]):
            raise UsageError("a link needs two different references")
    evidence_docs: list[dict] = []

    def one(ev, refs, via):
        e, d = _grade_evidence(arc, ev, base_dir, refs, by_key, via=via, output_sha256=m["output_sha256"])
        if d is not None:
            evidence_docs.append(d)
            e["_doc"] = d
        return e

    uses, links = [], []
    for u in uses_in:
        uses.append({"ref": _norm_ref(arc, u["ref"]), "kind": u["kind"], "evidence": one(u["evidence"], [u["ref"]], "use")})
    for lk in links_in:
        links.append({"from": _norm_ref(arc, lk["from"]), "to": _norm_ref(arc, lk["to"]),
                      "evidence": one(lk["evidence"], [lk["from"], lk["to"]], "link")})
    # evidence documents become objects; the delivery names them by hash
    cache: dict[str, dict] = {}
    for item in [*uses, *links]:
        d = item["evidence"].pop("_doc", None)
        if d is not None:
            ref = "sha256:" + ids.sha256_bytes(_json_bytes(d))
            if store:
                ref = arc.store.put(_json_bytes(d), "json", label="evidence document")
            item["evidence"]["doc"] = ref
            cache[ref] = d
    doc = {"schema": SCHEMA, "name": name, "output_sha256": m["output_sha256"],
           "output_kind": m.get("output_kind", "video"),
           "approved": {"by": "owner", "at": ap["at"], "note": ap.get("note", "")},
           "uses": uses, "links": links}
    body = _json_bytes(doc)
    if store:
        sha = arc.store.put(body, "json", label="delivery document")[7:]
    else:
        require_clean(arc.store.lint(body, "json", "delivery document"))
        sha = ids.sha256_bytes(body)
    return DeliveryDoc(doc, sha, cache)


def _json_bytes(doc: Any) -> bytes:
    return (json.dumps(doc, sort_keys=True, indent=2, ensure_ascii=True, allow_nan=False) + "\n").encode("ascii")


def add_delivery_event(arc: Archive, d: DeliveryDoc, *, origin: str = "manual", lock_wait: float = 60.0,
                       locked: bool = False) -> dict:
    """Record a delivery. ``locked`` is true when the caller already holds the writer lock."""
    with (contextlib.nullcontext() if locked else arc.lock(lock_wait)):
        if not locked:
            arc.clean_partials()
        ref = "sha256:" + d.sha
        for e in arc.fold().effective_events("delivery"):
            if e["doc"] == ref and e["origin"] == origin:
                return e                                       # idempotent: the same document is not recorded twice
        return arc.append("delivery", {"doc": ref, "name": d.doc["name"], "output_sha256": d.doc["output_sha256"],
                                       "origin": origin})


# ---------------------------------------------------------------- grading (AR32)

def _load_doc(arc: Archive, ref: str) -> dict | None:
    p = arc.store.find_ref(ref)
    if p is None:
        return None
    try:
        return json.loads(p.read_bytes())
    except (OSError, ValueError):
        return None


def grade(arc: Archive, ev: Mapping[str, Any], cache: Mapping[str, dict] | None = None) -> str:
    """``strong``, ``weak``, ``invalid`` (declared strong but the document contradicts it) or ``notm``."""
    cls = ev["class"]
    if cls in ("similar", "path"):
        return "weak"
    if cls in ("sha256",):
        return "strong"
    d = None
    if ev.get("doc"):
        d = (cache or {}).get(ev["doc"]) or _load_doc(arc, ev["doc"])
    if d is None:
        return "notm"
    if cls == "content":
        return "strong" if d.get("equal") is True and d.get("full_rows") is True else "invalid"
    if cls == "frames":
        try:
            validate_frames_doc(d)
        except UsageError:
            return "invalid"
        return "strong" if frames_doc_exact(d) else "invalid"
    return "invalid"


@dataclass
class Edge:
    to: str                 # ref id
    cls: str
    grade: str
    via: str                # "use" or "link"


def edges(arc: Archive, doc: Mapping[str, Any], cache: Mapping[str, dict] | None = None) -> list[tuple[str | None, Edge]]:
    """``(from_ref_id or None for the output, Edge)`` for every use and link."""
    out: list[tuple[str | None, Edge]] = []
    for u in doc["uses"]:
        out.append((None, Edge(ref_key(u["ref"]), u["evidence"]["class"], grade(arc, u["evidence"], cache), "use")))
    for lk in doc["links"]:
        out.append((ref_key(lk["from"]), Edge(ref_key(lk["to"]), lk["evidence"]["class"],
                                              grade(arc, lk["evidence"], cache), "link")))
    return out


def chains(arc: Archive, docs: Sequence[Mapping[str, Any]], cache: Mapping[str, dict] | None = None) -> dict[str, list[Edge]]:
    """For every reference reachable from an output: the edges of the shortest chain that reaches it."""
    adj: dict[str | None, list[Edge]] = {}
    for d in docs:
        for src, e in edges(arc, d, cache):
            adj.setdefault(src, []).append(e)
    best: dict[str, list[Edge]] = {}
    q: deque[tuple[str, list[Edge]]] = deque()
    for e in adj.get(None, []):
        if e.to not in best:
            best[e.to] = [e]
            q.append((e.to, best[e.to]))
    while q:
        node, path = q.popleft()
        for e in adj.get(node, []):
            if e.to not in best:
                best[e.to] = path + [e]
                q.append((e.to, best[e.to]))
    return best


def weak_edges(chain: Sequence[Edge]) -> list[Edge]:
    """Weak links: the owner may approve each one with ``weak_ok``."""
    return [e for e in chain if e.grade == "weak"]


def bad_edges(chain: Sequence[Edge]) -> list[Edge]:
    """Links that can never be approved: ``invalid`` (a document contradicts the claim) or ``notm`` (not measured)."""
    return [e for e in chain if e.grade in ("invalid", "notm")]


def ar32(arc: Archive, docs: Sequence[Mapping[str, Any]], weak_ok: set[str],
         cache: Mapping[str, dict] | None = None) -> dict:
    """AR32 over a set of effective delivery documents."""
    if not docs:
        return rq_gates.make_gate("AR32", "delivery evidence grade", "SKIP", None, None, None,
                                  {"message": "no effective delivery"})
    strong = weak_ok_n = bad = invalid = notm = 0
    unapproved: list[str] = []
    for d in docs:
        for _src, e in edges(arc, d, cache):
            if e.grade == "strong":
                strong += 1
            elif e.grade == "invalid":
                invalid += 1
            elif e.grade == "notm":
                notm += 1
            elif e.to in weak_ok:
                weak_ok_n += 1
            else:
                bad += 1
                unapproved.append(e.to)
    detail = {"strong": strong, "weak_approved": weak_ok_n, "weak_unapproved": bad, "invalid": invalid,
              "not_measured": notm, "unapproved": sorted(set(unapproved))[:10]}
    if invalid or bad:
        st = "FAIL"
    elif notm:
        st = "NOTM"
    elif weak_ok_n:
        st = "WARN"
    else:
        st = "PASS"
    return rq_gates.make_gate("AR32", "delivery evidence grade", st, bad + invalid, "== 0", None, detail)


# ---------------------------------------------------------------- which deliveries count

def _plan_doc(arc: Archive, plan_hex: str) -> dict | None:
    return _load_doc(arc, "sha256:" + plan_hex)


def effective_deliveries(arc: Archive, f: catalog.Fold) -> tuple[list[dict], set[str]]:
    """Delivery documents that count, and the union of the ``weak_ok`` lists of the confirmed ``plan-approve``
    events that cover them. A manual delivery needs a confirmed ``plan-approve`` whose plan lists it; a derived one
    needs every ``select`` it derives from to be effective."""
    approvals = f.effective_events("plan-approve")
    listed: set[str] = set()
    weak_ok: set[str] = set()
    for a in approvals:
        p = _plan_doc(arc, a["plan_sha256"])
        if p is None:
            continue
        listed.update(p.get("deliveries", []))
        weak_ok.update(a["weak_ok"])
    docs: list[dict] = []
    for e in f.effective_events("delivery"):
        hexd = ids.ref_hex(e["doc"])
        d = _load_doc(arc, e["doc"])
        if d is None:
            continue
        if e["origin"] == "manual":
            if hexd not in listed:
                continue
        else:
            src = d.get("derived_from", [])
            if not src or not all(s in f.effective for s in src):
                continue
        docs.append(d)
    return docs, weak_ok


def derive_delivery(arc: Archive, video: str, *, lock_wait: float = 60.0) -> DeliveryDoc:
    """A delivery of a new video comes only from its confirmed ``select`` decisions and its ``render`` inputs."""
    f = arc.fold()
    sels = [e for e in f.effective_events("select") if e["video"] == video]
    renders = [e for e in f.effective_events("render") if e["video"] == video]
    if not sels:
        raise GateFailure("no confirmed human choice for this video")
    if not renders:
        raise GateFailure("no render event for this video")
    rnd = renders[-1]
    latest: dict[str, dict] = {}
    for e in sels:                                           # newest decision per slot wins
        latest[e["slot"]] = e
    inputs: dict[str, set[str]] = {}
    for i in rnd["inputs"]:
        inputs.setdefault(i["id"], set()).add(i["sha256"])
    uses = []
    for slot in sorted(latest):
        chosen = latest[slot]["chosen"]
        st = f.entries.get(chosen)
        if st is None:
            raise GateFailure("a chosen entry is not in the catalog")
        l1 = st.latest["entry"]["layers"].get("L1") or st.latest["entry"]["layers"].get("L1take")
        l1_sha = ids.ref_hex(l1["object"])
        # a render that only DECLARED its inputs (no "opened" basis) is not proof that the chosen bytes were read
        ok = l1_sha in inputs.get(chosen, set()) and rnd.get("inputs_basis") == "opened"
        uses.append({"ref": {"root": "archive", "path_sha256": ids.sha256_bytes(chosen.encode()), "sha256": l1_sha},
                     "kind": "motion", "evidence": {"class": "sha256" if ok else "path", "doc": None}})
    doc = {"schema": SCHEMA, "name": video if ids.ALIAS_RE.fullmatch(video) else "video-" + ids.sha256_bytes(video.encode())[:12],
           "output_sha256": rnd["output_sha256"], "output_kind": "video",
           "approved": {"by": "owner", "at": rnd["created_utc"], "note": "derived from confirmed decisions"},
           "uses": uses, "links": [], "derived_from": sorted(e["event_id"] for e in latest.values())}
    body = _json_bytes(doc)
    sha = arc.store.put(body, "json", label="delivery document")[7:]
    return DeliveryDoc(doc, sha)
