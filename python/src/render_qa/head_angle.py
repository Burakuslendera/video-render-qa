"""head-angle-error: angle error of crowd head tracking.

A head dump (schema `head_dump/1`, see docs/IMPORT_NOTES.md) gives, for each sampled frame, every spectator's
head position and world-space look direction. Ideal direction = normalize(ball(scene_time - delay) - head).
The ball position is linearly interpolated from a trajectory JSON (without one, the dump's `ball` is used,
without delay).

Trajectory reader: a trajectory file may contain several (t, position) lists, e.g. the dense ball samples and
a handful of event records (extra events, contacts, markers). It never guesses:
  - --trajectory-path a/b/c selects one list explicitly (together with --shot it is an error);
  - --shot KEY restricts the search to the subtree under KEY; a missing or ambiguous KEY is an error;
  - lists under event-like keys (IGNORED_KEYS plus config head_angle.ignored_keys) are never used; of the remaining lists, one under a `samples`-like key wins,
    else the only one; several equally good candidates are an error (pass --shot or --trajectory-path);
  - the chosen list must have at least MIN_SAMPLES samples.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .pathscrub import safe_name

import numpy as np

from . import config
from .common import (RESULT_FAIL, RESULT_PASS, add_common_args, envelope, machine_record, read_input_json,
                     utf8_stdout, write_json)
from .config import guard as _config_guard

POSITION_KEYS = ("position", "pos", "p", "x")
SAMPLE_KEYS = {"samples", "trajectory", "ball", "path"}
IGNORED_KEYS = {"events", "contacts", "markers", "keyframes"}
MIN_SAMPLES = 10  # threshold-source: S (provisional, agent-set 2026-12-06, pending owner label; minimum trajectory samples to distinguish dense path from sparse events)
DEFAULT_ANGLE_THRESHOLD_DEG = 5.0  # threshold-source: S (provisional, agent-set 2026-12-06, pending owner label; default crowd head tracking angle error limit in degrees)


def _sample_list(o) -> tuple[np.ndarray, np.ndarray] | None:
    if isinstance(o, list) and o and isinstance(o[0], dict) and "t" in o[0]:
        key = next((k for k in POSITION_KEYS if k in o[0]), None)
        if key is None:
            return None
        if key == "x":
            if not all(k in o[0] for k in ("y", "z")):
                return None
            p = np.array([[d["x"], d["y"], d["z"]] for d in o], float)
        else:
            p = np.array([d[key] for d in o], float)
        return np.array([d["t"] for d in o], float), p
    if isinstance(o, dict) and isinstance(o.get("t"), list):
        key = next((k for k in POSITION_KEYS if isinstance(o.get(k), list)), None)
        if key == "x" and isinstance(o.get("y"), list) and isinstance(o.get("z"), list):
            p = np.stack([o["x"], o["y"], o["z"]], axis=1).astype(float)
        elif key and key != "x":
            p = np.array(o[key], float)
        else:
            return None
        return np.array(o["t"], float), p
    return None


def trajectory_candidates(doc) -> list[tuple[list[str], np.ndarray, np.ndarray]]:
    """Every (path, t, position) list found anywhere in the document."""
    out = []

    def walk(o, path):
        r = _sample_list(o)
        if r is not None:
            if r[1].ndim == 2 and r[1].shape[1] == 3 and len(r[0]) == len(r[1]):
                out.append((path, r[0], r[1]))
            return
        if isinstance(o, dict):
            for k, v in o.items():
                walk(v, path + [str(k)])

    walk(doc, [])
    return out


def _find_subtrees(doc, key: str) -> list[tuple[object, list[str]]]:
    """Every value stored under `key` anywhere in the document, with its path."""
    out = []

    def walk(o, path):
        if isinstance(o, dict):
            for k, v in o.items():
                if k == key:
                    out.append((v, path + [k]))
                walk(v, path + [str(k)])
        elif isinstance(o, list):
            for i, v in enumerate(o):
                walk(v, path + [str(i)])

    walk(doc, [])
    return out


def _fail(msg: str, cands) -> None:
    found = ", ".join(f"{'/'.join(c[0]) or '(root)'} ({len(c[1])} samples)" for c in cands) or "none"
    raise SystemExit(f"{msg}. (t, position) lists found: {found}. Use --trajectory-path to pick one.")


def ignored_keys() -> set[str]:
    extra = config.get("head_angle", "ignored_keys", None, []) or []
    return IGNORED_KEYS | {str(k) for k in extra}


def choose_trajectory(doc, shot: str | None = None, path: str | None = None):
    """Returns (t, position, path_string, report). Raises SystemExit if nothing usable is found."""
    ignored = ignored_keys()
    root, prefix = doc, []
    all_cands = trajectory_candidates(doc)
    if path and shot:
        raise SystemExit("--shot and --trajectory-path cannot be combined: the path already selects the list")
    if path:
        node = doc
        for k in [p for p in path.split("/") if p]:
            if not isinstance(node, dict) or k not in node:
                raise SystemExit(f"--trajectory-path: key '{k}' not found")
            node = node[k]
        r = _sample_list(node)
        if r is None:
            raise SystemExit(f"--trajectory-path {path} does not hold (t, position) samples")
        t, p = r
        cands = [([p_ for p_ in path.split("/") if p_], t, p)]
    else:
        if shot:
            hits = _find_subtrees(doc, shot)
            if not hits:
                raise SystemExit(f"--shot {shot!r} not found in the trajectory file")
            if len(hits) > 1:
                raise SystemExit(f"--shot {shot!r} is ambiguous: " + ", ".join("/".join(h[1]) for h in hits))
            root, prefix = hits[0][0], hits[0][1]
        cands = [(prefix + c[0], c[1], c[2]) for c in trajectory_candidates(root)]
    usable = [c for c in cands if path or not set(c[0]) & ignored]
    if not usable:
        _fail("no ball sample list found (lists under event-like keys are never used as the trajectory)", all_cands)
    preferred = [c for c in usable if c[0] and c[0][-1] in SAMPLE_KEYS]
    pool = preferred or usable
    if len(pool) > 1:
        _fail("several candidate sample lists" + ("" if shot else "; pass --shot"), pool)
    best = pool[0]
    if len(best[1]) < MIN_SAMPLES:
        _fail(f"the chosen list {'/'.join(best[0])} has only {len(best[1])} samples (< {MIN_SAMPLES})", all_cands)
    t, p = best[1], best[2]
    order = np.argsort(t)
    others = [c for c in all_cands if "/".join(c[0]) != "/".join(best[0])]
    report = {"chosen": "/".join(best[0]), "samples": int(len(t)),
              "ignored": [{"path": "/".join(c[0]), "samples": int(len(c[1]))} for c in others]}
    return t[order], p[order], "/".join(best[0]), report


def read_trajectory(path: str, shot: str | None = None, trajectory_path: str | None = None):
    return choose_trajectory(read_input_json(path), shot, trajectory_path)


def ball_position(t_samples, p_samples, t):
    t = np.asarray(t, float)
    outside = (t < t_samples[0]) | (t > t_samples[-1])
    out = np.stack([np.interp(t, t_samples, p_samples[:, i]) for i in range(3)], axis=-1)
    return out, outside


def quaternion_forward(q, forward=(0.0, 0.0, 1.0)):
    q = np.asarray(q, float)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    v = np.asarray(forward, float)
    # v' = v + 2w(u x v) + 2 u x (u x v)
    u = np.stack([x, y, z], -1)
    c1 = np.cross(u, v)
    return v + 2 * w[..., None] * c1 + 2 * np.cross(u, c1)


def unit(v):
    v = np.asarray(v, float)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.where(n == 0, 1, n)


def angle(a, b):
    return np.degrees(np.arccos(np.clip(np.sum(unit(a) * unit(b), -1), -1, 1)))


def parse_frame(k: dict, forward) -> dict:
    """Two forms: spectators=[{id, head, dir|quaternion, delay_s}] or columnar id/head/dir/delay_s arrays."""
    if "spectators" in k:
        s = k["spectators"]
        ids = [x.get("id", i) for i, x in enumerate(s)]
        head = np.array([x["head"] for x in s], float)
        if "dir" in s[0]:
            direction = np.array([x["dir"] for x in s], float)
        else:
            direction = quaternion_forward(np.array([x["quaternion"] for x in s], float), forward)
        delay = np.array([x.get("delay_s", 0.0) for x in s], float)
    else:
        head = np.array(k["head"], float)
        ids = k.get("id", list(range(len(head))))
        direction = (np.array(k["dir"], float) if "dir" in k
                     else quaternion_forward(np.array(k["quaternion"], float), forward))
        g = k.get("delay_s", 0.0)
        delay = np.array(g, float) if isinstance(g, list) else np.full(len(head), float(g))
    return {"id": list(ids), "head": head, "dir": direction, "delay": delay}


def stats(x: np.ndarray, thr: float) -> dict:
    return {"mean": round(float(x.mean()), 3), "p95": round(float(np.percentile(x, 95)), 3),
            "max": round(float(x.max()), 3), "above_threshold_ratio": round(float((x > thr).mean()), 5),
            "above_threshold_count": int((x > thr).sum()), "n": int(x.size)}


def _scene_time(k: dict) -> float:
    for key in ("scene_time", "sceneTime", "t"):
        if key in k:
            return float(k[key])
    raise SystemExit(f"frame {k.get('frame', '?')}: no scene_time / sceneTime / t field")


@_config_guard
def main(argv=None):
    utf8_stdout()
    ap = argparse.ArgumentParser(
        prog="head-angle-error",
        description="Angle error between crowd head directions and the ideal direction to the ball "
                    "(delayed ideal direction). Dump schema: head_dump/1.")
    ap.add_argument("--dump", required=True, help="head dump JSON")
    ap.add_argument("--trajectory", help="ball trajectory JSON (without it: the dump's ball, no delay)")
    ap.add_argument("--shot", help="key of the shot inside the trajectory file (searched anywhere)")
    ap.add_argument("--trajectory-path", help="explicit slash-separated key path to the samples, e.g. shots/a/samples")
    ap.add_argument("--threshold", type=float, default=DEFAULT_ANGLE_THRESHOLD_DEG, help="degrees")
    ap.add_argument("--criterion", choices=["max", "p95"], default="max", help="statistic used for PASS")
    ap.add_argument("--fit-delay", action="store_true",
                    help="scan the best-fitting delay per spectator over 0..1 s (5 ms steps), for diagnosis")
    add_common_args(ap)
    a = ap.parse_args(argv)

    d = read_input_json(a.dump)
    forward = d.get("forward_axis_local", [0, 0, 1])
    frames = d["frames"]
    traj = None
    traj_report = None
    if a.trajectory:
        t_o, p_o, _, traj_report = read_trajectory(a.trajectory, a.shot, a.trajectory_path)
        traj = (t_o, p_o)
    err_delayed, err_instant, frame_summary, bad = [], [], [], []
    ball_consistency = []
    outside_count = 0
    for k in frames:
        K = parse_frame(k, forward)
        ts = _scene_time(k)
        if traj is not None:
            ball_d, outside = ball_position(*traj, ts - K["delay"])
            ball_i, _ = ball_position(*traj, np.array([ts]))
            ball_i = np.repeat(ball_i, len(K["head"]), 0)
            outside_count += int(outside.sum())
            if "ball" in k:
                ball_consistency.append(float(np.linalg.norm(np.array(k["ball"], float) - ball_i[0])))
        else:
            if "ball" not in k:
                raise SystemExit("no trajectory given and the dump has no ball position")
            ball_i = np.repeat(np.array([k["ball"]], float), len(K["head"]), 0)
            ball_d = ball_i
        e_d = angle(K["dir"], ball_d - K["head"])
        e_i = angle(K["dir"], ball_i - K["head"])
        err_delayed.append(e_d)
        err_instant.append(e_i)
        frame_summary.append({"frame": k.get("frame"), "scene_time": ts, "n": len(e_d),
                              "delayed": stats(e_d, a.threshold), "instant": stats(e_i, a.threshold)})
        for i in np.nonzero(e_d > a.threshold)[0]:
            bad.append({"frame": k.get("frame"), "id": K["id"][i], "error_deg": round(float(e_d[i]), 2),
                        "delay_s": float(K["delay"][i])})
    G = np.concatenate(err_delayed)
    I = np.concatenate(err_instant)
    data = {"dump": safe_name(a.dump), "trajectory": safe_name(a.trajectory) if a.trajectory else None,
            "frame_count": len(frames),
            "delayed": stats(G, a.threshold), "instant": stats(I, a.threshold), "frames": frame_summary,
            "worst_first50": sorted(bad, key=lambda r: -r["error_deg"])[:50],
            "spectator_ids_above_threshold": sorted({r["id"] for r in bad},
                                                    key=lambda v: (type(v).__name__, v))[:200],
            "samples_outside_trajectory": outside_count}
    if traj_report is not None:
        data["trajectory_selection"] = traj_report
        if ball_consistency:
            data["dump_ball_vs_trajectory_m_max"] = round(max(ball_consistency), 5)
    if a.fit_delay and traj is not None and len(frames) >= 3:
        table: dict = {}
        for k in frames:
            K = parse_frame(k, forward)
            ts = _scene_time(k)
            for i, sid in enumerate(K["id"]):
                table.setdefault(sid, []).append((ts, K["head"][i], K["dir"][i], K["delay"][i]))
        grid = np.arange(0, 1.0001, 0.005)
        best, reported, best_err = [], [], []
        for sid, rows in table.items():
            ts = np.array([s[0] for s in rows])
            head = np.array([s[1] for s in rows])
            direction = np.array([s[2] for s in rows])
            tt = ts[None, :] - grid[:, None]
            ball, _ = ball_position(*traj, tt)
            e = angle(direction[None, :, :], ball - head[None, :, :]).mean(axis=1)
            j = int(np.argmin(e))
            best.append(grid[j])
            best_err.append(e[j])
            reported.append(rows[0][3])
        best, reported = np.array(best), np.array(reported)
        data["delay_fit"] = {
            "spectators": len(best),
            "best_delay_mean_s": round(float(best.mean()), 4),
            "reported_delay_mean_s": round(float(reported.mean()), 4),
            "mean_abs_diff_s": round(float(np.abs(best - reported).mean()), 4),
            "error_at_best_delay_mean_deg": round(float(np.mean(best_err)), 3)}
    value = data["delayed"][a.criterion]
    ok = value < a.threshold
    z = envelope("head-angle-error", groups=a.group, result=RESULT_PASS if ok else RESULT_FAIL,
                 summary=(f"delayed ideal: mean {data['delayed']['mean']} deg, p95 {data['delayed']['p95']} deg, "
                          f"max {data['delayed']['max']} deg ({data['delayed']['above_threshold_count']} > "
                          f"{a.threshold} deg); instant: mean {data['instant']['mean']} deg, max "
                          f"{data['instant']['max']} deg [{len(frames)} frames x "
                          f"{data['delayed']['n'] // max(1, len(frames))} spectators]"),
                 criterion=f"angle error against the delayed ideal direction, {a.criterion} < {a.threshold} deg",
                 machine=machine_record(a, 0.3), data=data)
    write_json(z, a.output)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
