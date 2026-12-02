"""Shared synthetic fixtures for the A3 tests: a legacy physanim-clip tree, a fake gate command, an archive config."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

import synth
from conftest import Env, make_env

GATE_SCRIPT = '''\
import json, sys
import numpy as np
l1, out, gid = sys.argv[1], sys.argv[2], sys.argv[3]
with np.load(l1, allow_pickle=False) as z:
    x = float(np.abs(z["qpos"][:, 0]).max())
if x > 5.0:
    st, det = "FAIL", {"verdict": "FAIL"}
elif x > 2.0:
    st, det = "WARN", {"verdict": "WARN"}
else:
    st, det = "PASS", {"verdict": "PASS"}
doc = {"schema": "gate-result/1", "tool": "toy-gate", "tool_version": "1.0", "inputs": {},
       "gates": [{"id": gid, "name": "toy gate", "status": st, "value": round(x, 3), "threshold": "<= 5",
                  "lesson": None, "detail": det}]}
open(out, "w", encoding="utf-8").write(json.dumps(doc))
'''


def write_clip(root: Path, stem: str, *, n: int = 30, fps: int = 30, bad: bool = False, kind: str = "clip",
               joints=("hip", "knee"), model_tag: str = "a", sub: str = "") -> Path:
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
    meta = {"format": "physanim-clip", "rev": 1, "joints": list(joints), "note": "toy"}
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

    def plan_sha(self, r) -> str:
        for ln in r.out.splitlines():
            if ln.startswith("plan "):
                return ln.split()[1]
        raise AssertionError(r)


def make_a3(tmp_path, monkeypatch, *, applies=("T01",), extra_cfg: str = "") -> A3Env:
    legacy = tmp_path / "legacy"
    zips = tmp_path / "zips"
    legacy.mkdir()
    zips.mkdir()
    script = tmp_path / "gate.py"
    script.write_text(GATE_SCRIPT, encoding="utf-8")
    monkeypatch.setenv("A3_LEGACY", str(legacy))
    monkeypatch.setenv("A3_ZIPS", str(zips))
    lst = json.dumps(list(applies))
    cfg = f'''
[roots]
legacy = {{ env = "A3_LEGACY" }}

[import]
originals_zip_root = {{ env = "A3_ZIPS" }}

[import.gates.T01]
cmd = ["{{python}}", "{script.as_posix()}", "{{l1}}", "{{out}}", "T01"]

[import.applies]
motion = {lst}
reference = {lst}
take = {lst}
''' + extra_cfg
    env = make_env(tmp_path, "repo", cfg)
    return A3Env(env, legacy, zips, monkeypatch)
