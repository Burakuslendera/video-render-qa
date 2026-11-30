"""A toy jump for the flight-solver tests: the toy biped (``toy_model``) with bent legs stands, takes off, flies
60 samples on a non-ballistic hump of the root and lands. Feet are planted in stance (root and legs fixed)."""
from __future__ import annotations

import numpy as np

import toy_model
from helpers import grounded, pose_table

N = 420
A, B = 180, 239            # flight samples (60)


def jump(m, hump: float = 0.04, shape: str = "sin2"):
    """``shape="sin2"``: the hump leaves and meets the stance with zero velocity (not a parabola, about 8 g peak
    deviation, but no impulse). ``shape="sin"``: the hump starts with a velocity step, a one-sample impulse of
    about 77 BW at take-off and landing that no support can give (an implausible input). ``shape="sin4"``: no
    velocity or acceleration step at the flag edges (the input's edge force is about 1 BW)."""
    Q = pose_table(m, N, hip_pitch_r=-0.3, hip_pitch_l=-0.3, knee_r=0.6, knee_l=0.6, ankle_r=-0.3, ankle_l=-0.3)
    Q = grounded(m, Q)
    k = np.arange(A, B + 1)
    u = np.sin(np.pi * (k - A + 1) / (B - A + 2))
    powers = {"sin": 1, "sin2": 2, "sin4": 4}
    if shape not in powers:
        raise ValueError(shape)
    Q[k, 2] += hump * u ** powers[shape]
    flags = np.ones((N, 2), bool)
    flags[A:B + 1] = False
    return np.ascontiguousarray(Q), flags


def feet():
    from physanim.flight import FootSpec
    return (FootSpec("foot_r", "foot_r", ("sole_r",)), FootSpec("foot_l", "foot_l", ("sole_l",)))


def reference(m, Q, flags):
    from physanim.flight.kin import fd_vel_acc
    from physanim.reference import Reference600, events_from_contact
    v = np.zeros((len(Q), m.nv))
    a = np.zeros((len(Q), m.nv))
    vi, ai = fd_vel_acc(Q, 1 / 600)
    v[1:-1], a[1:-1] = vi, ai
    names = ("foot_r", "foot_l")
    meta = {"source": "test", "joint_names": [m.joint(j).name for j in range(1, m.njnt)],
            "model_profile": {"legs": "toy", "ranges": "toy"}, "model_digest": None, "clip_sha256": None,
            "spline": "none", "pad_s": {"pre": 0.0, "post": 0.0}, "sim_time_of_clip_zero_s": 0.0,
            "clamp_velocity_rule": "source", "time_grid_max_dev_s": 0.0}
    return Reference600(t0=0.0, q=Q, qvel=np.ascontiguousarray(v), contact_flags=np.ascontiguousarray(flags),
                        contact_names=names, qacc=np.ascontiguousarray(a), events=events_from_contact(flags, names, 0.0),
                        meta=meta)


__all__ = ["A", "B", "N", "feet", "jump", "reference", "toy_model"]
