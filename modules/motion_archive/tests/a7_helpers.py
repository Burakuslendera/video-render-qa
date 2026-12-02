"""Fixtures for the A7 tests: a configured archive with the toy generator, a fake gate command, a recorded request."""
from __future__ import annotations

import json
from pathlib import Path

from conftest import TERMINAL, make_env, open_archive

GATE_SCRIPT = '''\
import ast, json, struct, sys, zipfile
l1, out, gid, mode = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
with zipfile.ZipFile(l1) as z:
    raw = z.read("qpos.npy")
hl = struct.unpack("<H", raw[8:10])[0]
hdr = ast.literal_eval(raw[10:10 + hl].decode("latin1"))
rows, cols = hdr["shape"]
vals = struct.unpack("<%dd" % (rows * cols), raw[10 + hl:10 + hl + 8 * rows * cols])
h = max(abs(vals[r * cols + c]) for r in range(rows) for c in range(7, cols))
if mode == "SKIP":
    st, det, val = "SKIP", {}, None
elif mode == "PASSALL":
    st, det, val = "PASS", {"verdict": "PASS"}, round(h, 4)
else:
    if h > 0.2:
        st, det = "FAIL", {"verdict": "FAIL"}
    elif h > 0.15:
        st, det = "WARN", {"verdict": "WARN"}
    else:
        st, det = "PASS", {"verdict": "PASS"}
    val = round(h, 4)
doc = {"schema": "gate-result/1", "tool": "toy-gate", "tool_version": "1.0", "inputs": {},
       "gates": [{"id": gid, "name": "toy gate", "status": st, "value": val, "threshold": "<= 0.2",
                  "lesson": None, "detail": det}]}
open(out, "w", encoding="utf-8").write(json.dumps(doc))
'''

GEN_PLUGIN = '''\
from motion_archive.generate.toy import ToyGenerator
from motion_archive.generate.api import Generated


class Flaky(ToyGenerator):
    """Toy generator with switchable faults, driven by the FAULT file next to this plugin."""
    name = "flaky"

    def _fault(self):
        import pathlib
        p = pathlib.Path(__file__).with_name("fault.txt")
        return p.read_text().strip() if p.exists() else ""

    def run_batch(self, params, out_dir):
        res = super().run_batch(params, out_dir)
        f = self._fault()
        if f == "drop":
            return res[:-1]
        if f == "dup":
            return res + [res[0]]
        if f == "unknown":
            res[0].index = 10 ** 6
            return res
        if f == "nofile":
            res[0].l1 = out_dir / "nope.npz"
        if f == "none":
            res[1].l1 = None
        if f == "badcompute":
            res[0].compute_s = 1.5
        if f == "nomodel":
            res[0].model = None
        return res
'''


class A7Env:
    def __init__(self, env, script: Path):
        self.env, self.script = env, script

    def open(self):
        return open_archive(self.env)

    def request(self, n: int = 2, *, video="vid", slot="slot1", answer="generate", conf=None):
        """A recorded human request: an empty candidates listing, then a confirmed ``choice`` (terminal mode)."""
        arc = self.open()
        with arc.lock():
            cand = arc.append("candidates", {"video": video, "slot": slot, "context": {}, "listed": [],
                                             "ranking_rule": "none"})
            typed = "0" if answer == "stop" else str(n)
            ch = arc.append("choice", {"video": video, "slot": slot,
                                       "basis": {"kind": "candidates", "event_id": cand["event_id"]},
                                       "answer": answer, "n": 0 if answer == "stop" else n,
                                       "confirmation": conf or TERMINAL(typed)})
        return ch["event_id"]

    def events(self, kind=None):
        return [e for e in self.env.events() if kind is None or e["event"] == kind]


def make_a7(tmp_path, *, gates=None, applies=("T01",), plugins=('motion_archive.generate.toy:ToyGenerator',),
            gen_extra: str = "", flaky: bool = False, name="repo") -> A7Env:
    script = tmp_path / "gate7.py"
    script.write_text(GATE_SCRIPT, encoding="utf-8")
    gates = {"T01": "HINGE"} if gates is None else gates
    lines = ["", "[import]"]
    for gid, mode in gates.items():
        lines += ["", f"[import.gates.{gid}]",
                  f'cmd = ["{{python}}", "{script.as_posix()}", "{{l1}}", "{{out}}", "{gid}", "{mode}"]']
    lines += ["", "[import.applies]", f"motion = {json.dumps(list(applies))}",
              f"reference = {json.dumps(list(applies))}", f"take = {json.dumps(list(applies))}", ""]
    pl = list(plugins)
    if flaky:
        pl = ["flaky_gen.py:Flaky"]
    lines += ["[generate]", f"plugins = {json.dumps(pl)}", "gate_workers = 2", "sweep_size = 16", gen_extra, ""]
    env = make_env(tmp_path, name, "\n".join(lines))
    if flaky:
        (env.base / "flaky_gen.py").write_text(GEN_PLUGIN, encoding="utf-8")
    return A7Env(env, script)
