"""Synthetic data for the A4 export tests: the toy biped of the physanim tests as an archive entry.

Everything is generated at run time. MuJoCo (through physanim) is needed to dump the rig and to verify; the
helpers import it lazily so a missing MuJoCo skips the module instead of breaking collection.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
for p in (REPO / "modules" / "physanim" / "src", REPO / "modules" / "physanim" / "tests"):
    if str(p) not in sys.path:
        sys.path.append(str(p))

import synth  # noqa: E402

FLOOR = 8                       # contact column names the toy motion carries


def toy():
    """(xml text, MjModel, layout)."""
    import toy_model
    from physanim.model import layout, load_model
    xml = toy_model.xml()
    m = load_model(xml)
    return xml, m, layout(m)


def toy_qpos(n_ticks: int, *, knee_over: float = 0.0, amp: float = 1.0) -> np.ndarray:
    """A smooth, in-range motion of the toy biped at 600 Hz. ``knee_over`` adds that many radians to the right
    knee from the middle of the clip on (the range of the knee is 0 to 2.5)."""
    xml, m, lay = toy()
    t = np.arange(n_ticks) / 600.0
    Q = np.tile(np.array(m.qpos0, float), (n_ticks, 1))
    a = lay.qposadr
    Q[:, a["shoulder"]] = amp * 1.2 * np.sin(2.0 * t)
    Q[:, a["spine"]] = 0.3 * amp * np.sin(4 * t)
    Q[:, a["hip_pitch_r"]] = 0.5 * amp * np.sin(5 * t)
    Q[:, a["knee_r"]] = 0.9 * amp * (0.5 + 0.5 * np.sin(3 * t))
    Q[:, a["ankle_l"]] = -0.3 * amp * t
    if knee_over:
        Q[n_ticks // 2:, a["knee_r"]] = 2.5 + knee_over
    Q[:, 0] = 0.4 * t
    yaw = 1.0 * t
    Q[:, 3], Q[:, 4], Q[:, 6] = np.cos(yaw / 2), 0.05 * np.sin(yaw), np.sin(yaw / 2)
    Q[:, 3:7] /= np.linalg.norm(Q[:, 3:7], axis=1, keepdims=True)
    return Q


def make_files(env, tag: str, *, n_ticks: int = 361, rig: bool = True, events: list | None = None,
               knee_over: float = 0.0, amp: float = 1.0, contacts: bool = True) -> Path:
    """Write the files ``add`` needs under ``env.work/<tag>`` and return the folder."""
    from motion_archive.l1 import write_l1
    from physanim.model import dump_rig
    xml, m, lay = toy()
    d = env.work / tag
    d.mkdir(exist_ok=True)
    (d / "model.xml").write_bytes(xml.encode("ascii"))
    msha = synth.sha(xml.encode("ascii"))
    Q = toy_qpos(n_ticks, knee_over=knee_over, amp=amp)
    kw = {}
    if contacts:
        flags = np.zeros((n_ticks, 2), bool)
        flags[: n_ticks // 2, 0] = True
        flags[n_ticks // 2:, 1] = True
        kw = {"contact_flags": flags, "contact_names": np.array(["foot_l", "foot_r"], dtype="<U32")}
    write_l1(d / "clip.npz", t_tick=np.arange(n_ticks, dtype=np.int64), qpos=Q, qvel=np.zeros((n_ticks, Q.shape[1] - 1)),
             model_sha256=msha, joint_names=list(lay.hinges), synthetic=True, **kw)
    synth.write_json(d / "l0.json", synth.l0_doc(msha, tag))
    synth.write_json(d / "prov.json", synth.provenance())
    if rig:
        (d / "rig.json").write_text(json.dumps(dump_rig(m)), encoding="utf-8")
    if events is not None:
        (d / "events.json").write_text(json.dumps(events), encoding="utf-8")
    return d


def add_args(d: Path, *, rig: bool = True, events: bool = False) -> list:
    a = ["add", "--l1", d / "clip.npz", "--model", d / "model.xml", "--l0", d / "l0.json",
         "--provenance", d / "prov.json"]
    if rig:
        a += ["--rig", d / "rig.json"]
    if events:
        a += ["--events", d / "events.json"]
    return a


def add_entry(env, tag: str, **kw) -> str:
    """Add one toy motion and return its entry id."""
    rig = kw.pop("rig", True)
    events = kw.get("events")
    d = make_files(env, tag, rig=rig, **kw)
    r = env.run(*add_args(d, rig=rig, events=events is not None))
    assert r.code == 0, r
    return r.out.split()[-1]


EVENTS = [{"kind": "foot_touchdown", "t_tick": 100, "fields": {}}, {"kind": "takeoff", "t_tick": 300, "fields": {}}]
