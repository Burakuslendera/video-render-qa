"""The toy generator: a synthetic chain of hinges on a free root. CPU only, deterministic, no model of any real
motion. It exists so that the sweep, the gate filter and the diversity shortlist have something to run on in tests
and in a fresh archive. Axes: ``amp`` (repr strings of decimals) x ``freq`` (integers) x ``seed`` (integers).
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np

from ..errors import UsageError
from ..ids import sha256_bytes
from ..l1 import load_l1, write_l1
from .api import Axis, Generated, SlotSpec

MODEL_XML = ('<mujoco model="toy_chain"><worldbody><body name="root"><freejoint/><geom size="0.1"/>'
             '<body name="b1"><joint name="j0" type="hinge"/><geom size="0.05"/></body></body></worldbody></mujoco>\n')
JOINTS = ("j0", "j1", "j2")
STRIDE = 10                       # ticks between samples (600 Hz grid)
HINT_KEYS = {"amp", "freq", "seed"}


class ToyGenerator:
    name = "toy"
    version = "1"
    needs_gpu = False
    max_batch = 16
    budget_s = 600
    niche = [("peak_height", 4), ("duration", 4)]

    def __init__(self):
        self.calls = 0                                  # run_batch calls (tests read it)

    def axes(self, slot: SlotSpec) -> list:
        unknown = set(slot.hints) - HINT_KEYS
        if unknown:
            raise UsageError("toy hints may only contain: " + ", ".join(sorted(HINT_KEYS)))
        amp = slot.hints.get("amp", ["0.25", "0.5", "0.75", "1.0"])
        freq = slot.hints.get("freq", [1, 2, 3, 4])
        seed = slot.hints.get("seed", [0, 1, 2, 3])
        return [Axis("amp", list(amp)), Axis("freq", list(freq)), Axis("seed", list(seed))]

    def _clip(self, path: Path, model_sha: str, values: dict, seed: int) -> None:
        seed = int(values["seed"]) if "seed" in values else seed        # the axis value drives the jitter: the same on every sweep seed
        amp = float(values["amp"])
        freq = int(values["freq"])
        n = 12 + 4 * freq
        s = np.arange(n) * STRIDE / 600.0
        rng = np.random.default_rng(seed)
        jitter = 0.8 + 0.4 * rng.random()                 # the per-combination seed changes the swing and the drift
        phase = rng.random(len(JOINTS)) * 0.5
        qpos = np.zeros((n, 7 + len(JOINTS)))
        qpos[:, 0] = 0.2 * amp * jitter * s
        qpos[:, 2] = 1.0 + 0.1 * amp * np.sin(2 * math.pi * freq * s)
        qpos[:, 3] = 1.0
        for j in range(len(JOINTS)):
            qpos[:, 7 + j] = 0.3 * amp * jitter * np.sin(2 * math.pi * freq * s + phase[j])
        qvel = np.zeros((n, 6 + len(JOINTS)))
        qvel[:, 0:3] = np.gradient(qpos[:, 0:3], s, axis=0)
        qvel[:, 6:] = np.gradient(qpos[:, 7:], s, axis=0)
        write_l1(path, t_tick=np.arange(n, dtype=np.int64) * STRIDE, qpos=qpos, qvel=qvel.astype(np.float32),
                 model_sha256=model_sha, joint_names=list(JOINTS), synthetic=True)

    def run_batch(self, params: list, out_dir: Path) -> list:
        self.calls += 1
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        model = out_dir / "model.xml"
        model.write_bytes(MODEL_XML.encode("ascii"))
        msha = sha256_bytes(MODEL_XML.encode("ascii"))
        out = []
        for p in params:
            t0 = time.perf_counter()
            clip = out_dir / f"clip_{p.index}.npz"
            self._clip(clip, msha, p.values, p.seed)
            l0 = {"model_sha256": msha, "seed": {"entropy": p.seed, "match": 0, "spawn_key": [p.index]},
                  "controller": {"name": "toy-chain", "params": {k: str(v) for k, v in sorted(p.values.items())}},
                  "sim": {"dt_ticks": STRIDE, "substeps": 1, "integrator": "analytic", "solver_iterations": 0},
                  "synthetic": True}
            out.append(Generated(index=p.index, l1=clip, l0=l0, run_json=None, parents=[],
                                 compute_s=repr(round(time.perf_counter() - t0, 6)), model=model))
        return out

    def descriptors(self, l1: Path) -> dict:
        info = load_l1(l1)
        return {"peak_height": float(info.qpos[:, 2].max()), "duration": float(info.duration_s)}

    def quality(self, l1: Path, gates: dict):
        return None
