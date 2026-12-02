"""Synthetic test data only: tiny clips, models and provenance records generated at run time."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


def model_xml(tag: str = "a") -> str:
    return f'<mujoco model="toy_{tag}"><worldbody><body name="root"><freejoint/><geom size="0.1"/></body></worldbody></mujoco>\n'


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def make_l1(path: Path, model_sha: str, seed: int = 0, n: int = 24, nj: int = 3, **over) -> Path:
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=np.int64) * 5
    q = np.zeros((n, 7 + nj))
    q[:, 0:3] = np.cumsum(rng.normal(0, 0.01, (n, 3)), axis=0)
    ang = np.cumsum(rng.normal(0, 0.01, (n, 3)), axis=0)
    quat = np.concatenate([np.ones((n, 1)), ang * 0.5], axis=1)
    q[:, 3:7] = quat / np.linalg.norm(quat, axis=1, keepdims=True)
    q[:, 7:] = np.sin(np.linspace(0, 3, n))[:, None] * (1 + rng.random(nj))[None, :]
    v = rng.normal(0, 1, (n, q.shape[1] - 1)).astype(np.float32)
    hdr = {"format": "motion-l1", "rev": 1, "rate_hz": 600, "joint_names": [f"j{i}" for i in range(nj)],
           "root": "free", "model_sha256": model_sha, "synthetic": True}
    arrays = {"t_tick": t, "qpos": q, "qvel": v}
    arrays.update(over.pop("arrays", {}))
    hdr.update(over.pop("header", {}))
    arrays["header_json"] = np.frombuffer(json.dumps(hdr, sort_keys=True).encode("ascii"), dtype=np.uint8)
    np.savez(path, **arrays)
    return path


def l0_doc(model_sha: str, tag: str = "a") -> dict:
    return {"model_sha256": model_sha, "seed": {"entropy": 7, "match": 0, "spawn_key": [0]},
            "controller": {"name": f"toy-{tag}", "params": {"amp": 0.25}},
            "sim": {"dt_ticks": 1, "substeps": 1, "integrator": "euler", "solver_iterations": 10},
            "synthetic": True}


def provenance(dirty: bool = False, **over) -> dict:
    p = {"source": "explicit",
         "repos": {"engine": {"commit": "a" * 40, "dirty": dirty, "tree_hash": "b" * 64},
                   "producer": {"commit": "c" * 40, "dirty": dirty, "tree_hash": "d" * 64}},
         "tools": {"mujoco": "4.0.1", "numpy": "2.5.5", "python": "3.13.18"},
         "backend": {"kind": "cpu", "device": None, "reason": "cpu run"},
         "threads": {"omp": 1, "mujoco": 1, "warp_streams": 0},
         "platform": {"os": "Windows", "machine": "AMD64"}, "run_digest": None, "source_paths": []}
    p.update(over)
    return p


def gate_doc(gates: list[tuple], tool: str = "toy-check") -> dict:
    """gates: (id, status, value, detail)"""
    return {"schema": "gate-result/1", "tool": tool, "tool_version": "1.0", "inputs": {},
            "gates": [{"id": i, "name": f"gate {i}", "status": s, "value": v, "threshold": "<= 1", "lesson": None,
                       "detail": d} for i, s, v, d in gates]}


def write_json(path: Path, doc) -> Path:
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path
