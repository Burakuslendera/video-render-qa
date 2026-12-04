"""Synthetic straight-walk trajectories for the WK gate tests (package F4h). No MuJoCo, no Blender, no files.

A periodic two-leg gait with PER-LEG parameters (step length, stance duration, knee amplitude, hip amplitude).
Foot 0 is the right foot, foot 1 the left. The right foot touches down at t = 0 (mod T); the left foot at
t = tL, chosen so both double supports are equal: tL = (stance_R - stance_L + T) / 2. A negative double
support is a flight phase (used to build the rejected case).
"""
from __future__ import annotations

import math

import numpy as np

EPS = 1e-9


def smooth(s):
    s = min(max(s, 0.0), 1.0)
    return 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5


def walk(fps=30.0, n_strides=4, T=1.2, step=(0.62, 0.62), stance=(0.72, 0.72), knee=(0.6, 0.6), hip=(0.35, 0.35),
         clearance=0.08, start_phase=0.0):
    """Returns dict(pos (n,2,3), flags (n,2) bool, hinges (n,4) [kneeR, kneeL, hipR, hipL], root_pos, root_yaw, T, tL).

    step = (step_R, step_L): distance the foot lands ahead of the other foot; stride length S = sum."""
    sR, sL = step
    S = sR + sL
    tL = 0.5 * (stance[0] - stance[1] + T)
    n = int(round(n_strides * T * fps)) + 1
    t = np.arange(n) / fps + start_phase
    pos = np.zeros((n, 2, 3)); flags = np.zeros((n, 2), bool); hinges = np.zeros((n, 4))
    off = (0.0, tL); foot0 = (0.0, sL); lat = (-0.1, 0.1)
    for f in range(2):
        for i, ti in enumerate(t):
            u = (ti - off[f]) / T
            k = math.floor(u + EPS)
            tau = (u - k) * T
            x0 = foot0[f] + k * S
            if tau < stance[f] - EPS:
                x, z, fl = x0, 0.0, True
                kn = 0.08 * math.sin(math.pi * tau / stance[f])
            else:
                s = (tau - stance[f]) / (T - stance[f])
                x = x0 + S * smooth(s); z = clearance * math.sin(math.pi * s) ** 2; fl = False
                kn = 0.08 + (knee[f] - 0.08) * math.sin(math.pi * s) ** 2
            pos[i, f] = (x, lat[f], z); flags[i, f] = fl
            hinges[i, f] = kn
            hinges[i, 2 + f] = hip[f] * math.cos(2 * math.pi * u)
    root = np.zeros((n, 3))
    root[:, 0] = S * t / T + 0.2
    root[:, 2] = 0.9 - 0.02 * np.cos(4 * math.pi * t / T)
    return dict(pos=pos, flags=flags, hinges=hinges, root_pos=root, root_yaw=np.zeros(n), T=T, tL=tL, fps=fps,
                stride_frames=int(round(T * fps)))


def asymmetric(**kw):
    """One leg (left) with a shorter step, a longer stance and a limited knee angle."""
    p = dict(step=(0.72, 0.42), stance=(0.70, 0.78), knee=(0.65, 0.28), hip=(0.38, 0.22))
    p.update(kw)
    return walk(**p)


def inject_slide(w, mm, mode="creep", feet=(0, 1), only_run=None):
    """Return a copy of ``w`` whose stance runs slide by ``mm`` along x: creep = linear over the run, jump =
    one step at the middle of the run. Only complete runs (not cut by the clip edge) are touched. ``only_run`` =
    index of the single run (per foot) to touch, else all."""
    from physanim.walk_gates import stance_runs
    out = dict(w); pos = w["pos"].copy(); d = mm / 1000.0
    for f in feet:
        for r, (s, e) in enumerate(stance_runs(w["flags"][:, f])):
            if only_run is not None and r != only_run:
                continue
            m = e - s
            if m < 2 or s == 0 or e == len(w["flags"]):      # whole interior runs only (an edge stub is not a stance)
                continue
            if mode == "creep":
                pos[s:e, f, 0] += d * np.arange(m) / (m - 1)
            else:
                pos[s + m // 2:e, f, 0] += d
    out["pos"] = pos
    return out
