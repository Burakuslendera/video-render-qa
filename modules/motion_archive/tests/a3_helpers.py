"""Shared synthetic fixtures for the A3 tests: a legacy physanim-clip tree, a fake gate command, an archive config."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

import synth
from conftest import Env, make_env

GATE_SCRIPT = '''\
import json, os, sys, time
import numpy as np
l1, out, gid = sys.argv[1], sys.argv[2], sys.argv[3]
mode = sys.argv[4] if len(sys.argv) > 4 else "data"
if mode == "GARBAGE":
    open(out, "w", encoding="utf-8").write("not json")
    sys.exit(0)
if mode == "NEEDFILE" and not os.path.exists(sys.argv[5]):
    sys.exit(3)
if mode == "SLEEP":
    time.sleep(30)
with np.load(l1, allow_pickle=False) as z:
    a = z["qpos"] if "qpos" in z.files else z["root_pos"]
    x = float(np.abs(a[:, 0]).max())
if x > 5.0:
    st, det = "FAIL", {"verdict": "FAIL"}
elif x > 2.0:
    st, det = "WARN", {"verdict": "WARN"}
else:
    st, det = "PASS", {"verdict": "PASS"}
val = round(x, 3)
if mode == "SKIP":
    st, det, val = "SKIP", {}, None
if mode == "WARNFAIL":
    st, det = "WARN", {"verdict": "FAIL"}
if mode == "FIXEDPASS":
    st, det = "PASS", {"verdict": "PASS"}
rid = "T99" if mode == "OTHERROW" else gid
doc = {"schema": "gate-result/1", "tool": "toy-gate", "tool_version": "1.0", "inputs": {},
       "gates": [{"id": rid, "name": "toy gate", "status": st, "value": val, "threshold": "<= 5",
                  "lesson": None, "detail": det}]}
open(out, "w", encoding="utf-8").write(json.dumps(doc))
'''


def write_clip(root: Path, stem: str, *, n: int = 30, fps: int = 30, bad: bool = False, kind: str = "clip",
               joints=("hip", "knee"), model_tag: str = "a", sub: str = "", note: str = "toy",
               extra_meta=None) -> Path:
    d = root / sub if sub else root
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(abs(hash(stem)) % 1000)
    t = np.arange(n) / fps
    pos = np.cumsum(rng.normal(0, 0.01, (n, 3)), axis=0)
    if bad:
        pos[:, 0] += 9.0
    quat = np.tile([1.0, 0.0, 0.0, 0.0], (n, 1))
    arrs = {"fps": np.float64(fps), "t": t, "root_pos": pos, "root_quat": quat}
    for j in joints:
        arrs["q_" + j] = np.sin(np.linspace(0, 2, n)) * 0.3
    np.savez(d / f"{stem}.npz", **arrs)
    meta = {"format": "physanim-clip", "rev": 1, "joints": list(joints), "note": note, "n_joints": len(joints)}
    meta.update(extra_meta or {})
    if kind == "reference":
        meta["type"] = "reference"
    (d / f"{stem}.json").write_text(json.dumps(meta), encoding="utf-8")
    (d / f"{stem}.model.xml").write_bytes(synth.model_xml(model_tag).encode("ascii"))
    return d / f"{stem}.npz"


class A3Env:
    def __init__(self, env: Env, legacy: Path, zips: Path, monkeypatch):
        self.env, self.legacy, self.zips, self.mp = env, legacy, zips, monkeypatch

    def plan(self, *extra, adapter="physanim-clip"):
        return self.env.run("import-legacy", "plan", "--adapter", adapter, "--root", "legacy", *extra)

    def approve(self, sha, *extra, typed=None):
        from conftest import FakeTTY
        from motion_archive import human
        wo = [extra[i + 1] for i, x in enumerate(extra) if x == "--weak-ok"]
        dr = [extra[i + 1] for i, x in enumerate(extra) if x == "--drop"]
        want = human.expected_typed({"event": "plan-approve", "plan_sha256": sha, "weak_ok": wo, "drop": dr})
        return self.env.run("import-legacy", "approve", "--plan", sha, *extra,
                            stdin=FakeTTY((typed or want) + "\n"), stdout=FakeTTY())

    def apply(self, sha, *extra):
        return self.env.run("import-legacy", "apply", "--plan", sha, *extra)

    def full(self, *plan_extra, approve_extra=(), adapter="physanim-clip"):
        r = self.plan(*plan_extra, adapter=adapter)
        assert r.code == 0, r
        sha = self.plan_sha(r)
        a = self.approve(sha, *approve_extra)
        assert a.code == 0, a
        return sha, self.apply(sha)

    def plan_doc(self, sha) -> dict:
        import json
        from conftest import open_archive
        p = open_archive(self.env).store.find(sha)
        return json.loads(p.read_bytes())

    def delivery(self, name, uses=(), links=(), output=None):
        import json
        doc = {"schema": "delivery/1", "name": name, "output_sha256": output or "ab" * 32,
               "approved": {"by": "owner", "at": "2026-12-01T10:00:00Z", "note": "toy delivery"},
               "uses": list(uses), "links": list(links)}
        p = self.env.work / f"{name}.delivery.json"
        p.write_text(json.dumps(doc), encoding="utf-8")
        return p

    def chain(self, name, rels, *, bad=(), cls="sha256") -> dict:
        """A delivery whose output file is a stand-in video in the legacy root. The video names the hash of every
        clip in ``rels`` (so the engine can find it there) and each clip is linked from the video. ``bad`` maps a
        clip to a wrong declared hash. Returns the keyword arguments of ``delivery``."""
        from motion_archive import ids
        NL = chr(10)
        video = self.legacy / f"{name}.video.txt"
        video.write_text(NL.join(ids.sha256_file(self.legacy / r) for r in rels) + NL, encoding="ascii")
        vrel = video.name
        links = []
        for r in rels:
            ref = self.ref(r)
            if r in dict(bad):
                ref["sha256"] = dict(bad)[r]
            links.append({"from": self.ref(vrel), "to": ref, "evidence": {"class": cls}})
        return {"uses": [self.use(vrel, kind="plan")], "links": links, "output": ids.sha256_file(video)}

    def ref(self, rel):
        from motion_archive import ids
        return {"root": "legacy", "path": rel, "sha256": ids.sha256_file(self.legacy / rel)}

    def use(self, rel, cls="sha256", kind="motion", doc_path=None, sha=None):
        r = self.ref(rel)
        if sha:
            r["sha256"] = sha
        ev = {"class": cls}
        if doc_path:
            ev["doc_path"] = doc_path
        return {"ref": r, "kind": kind, "evidence": ev}

    def plan_sha(self, r) -> str:
        for ln in r.out.splitlines():
            if ln.startswith("plan "):
                return ln.split()[1]
        raise AssertionError(r)


DEFAULT_GATES = {"T01": ["data"], "T02": ["SKIP"]}

PLUGIN = '''\
import os
from motion_archive.adapters import Candidate
from motion_archive.adapters.physanim_clip import PhysanimClipAdapter


class Adp(PhysanimClipAdapter):
    name = "toy-mut"

    def scan(self, root):
        out = super().scan(root)
        if os.environ.get("A3_MODE") in ("take", "take_badchild", "take_nofile", "take_nomotion", "multi_take"):
            return [Candidate(c.rel_path, "take") for c in out]
        return out

    def load(self, c):
        rec = super().load(c)
        mode = os.environ.get("A3_MODE", "")
        (km,) = rec.key_map.values()
        if mode in ("take", "take_badchild", "multi_take"):
            rec.take_file = self._root / c.rel_path
            if mode == "take_badchild":
                rec.motions[0].arrays["qpos"][:, 0] += 9.0
        if mode == "multi_take":
            import copy
            second = copy.deepcopy(rec.motions[0])
            second.arrays["qpos"][:, 8] += 0.1
            rec.motions[0].label, second.label = "left", "right"
            rec.motions.append(second)
        if mode == "take_nomotion":
            rec.take_file = self._root / c.rel_path
            rec.motions = []
        if mode == "two_parts":
            import copy
            rec.motions.append(copy.deepcopy(rec.motions[0]))
        if mode == "touch":
            (self._root / "touched.bin").write_bytes(os.urandom(8))
        if mode == "nomodel":
            rec.model_xml = None
        if mode == "badl0":
            rec.l0 = {"seed": 1}
        if mode == "outside":
            from pathlib import Path
            rec.originals = rec.originals + [Path(__file__)]
        if os.environ.get("A3_DRIFT"):
            rec.motions[0].arrays["qpos"][:, 8] += 0.001
        if mode == "dropkey":
            km.targets.pop("/note")
        elif mode == "badvalue":
            km.new_doc["note"] = "translated"
            rec.value_map = {"/note": {"toy": "wrong"}}
        elif mode == "goodvalue":
            km.new_doc["note"] = "translated"
            rec.value_map = {"/note": {"toy": "translated"}}
        elif mode == "badreason":
            km.targets["/note"] = {"dropped": "because", "recompute": None}
        elif mode.startswith("recompute"):
            km.new_doc.pop("n_joints")
            rc = {"tool": "count", "from": ["/joints"]} if mode != "recompute_none" else None
            km.targets["/n_joints"] = {"dropped": "derived_recomputable", "recompute": rc}
        return rec
'''


def make_a3(tmp_path, monkeypatch, *, applies=("T01",), gates=None, timeouts=None, extra_cfg: str = "",
            plugin: bool = False, applies_by_kind=None) -> A3Env:
    legacy = tmp_path / "legacy"
    zips = tmp_path / "zips"
    legacy.mkdir()
    zips.mkdir()
    script = tmp_path / "gate.py"
    script.write_text(GATE_SCRIPT, encoding="utf-8")
    monkeypatch.setenv("A3_LEGACY", str(legacy))
    monkeypatch.setenv("A3_ZIPS", str(zips))
    lst = json.dumps(list(applies))
    abk = applies_by_kind or {"motion": list(applies), "reference": list(applies), "take": list(applies)}
    lines = ["", "[roots]", 'legacy = { env = "A3_LEGACY" }', "", "[import]",
             'originals_zip_root = { env = "A3_ZIPS" }']
    if plugin:
        lines.append('adapters = ["adp.py:Adp"]')
    for gid, extra in (DEFAULT_GATES if gates is None else gates).items():
        extra_args = ", ".join(json.dumps(x) for x in extra)
        to = (timeouts or {}).get(gid)
        lines += ["", f"[import.gates.{gid}]",
                  f'cmd = ["{{python}}", "{script.as_posix()}", "{{l1}}", "{{out}}", "{gid}", {extra_args}]']
        if to:
            lines.append(f"timeout_s = {to}")
    lines += ["", "[import.applies]"]
    for k, v in abk.items():
        lines.append(f"{k} = {json.dumps(v)}")
    cfg = "\n".join(lines) + "\n" + extra_cfg
    env = make_env(tmp_path, "repo", cfg)
    if plugin:
        (env.base / "adp.py").write_text(PLUGIN, encoding="utf-8")
    return A3Env(env, legacy, zips, monkeypatch)
