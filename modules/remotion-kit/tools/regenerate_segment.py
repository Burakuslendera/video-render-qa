"""regenerate_segment: the scripted real-physics chain of K3 (recorded MuJoCo simulation to a Remotion-ready segment).

One segment = one player label of a recorded simulation (`rec.npz`, 600 Hz, `qpos_<label>`) cut to a frame range:

  0 cut          rec slice (qpos + t_step only, a deterministic zip) and the model copied to <work>/src
  1 import-rec   mjbx import-rec --rec --label --model --foot-flags none --stride 1 --out <w>/clip.npz
  2 dump-rig     physanim dump-rig <model.xml> <w>/rig.json
  3 apply-clip   blender-run -- apply_clip.py <rig> <clip> <clip.blend> --scene-fps F --work <w>/plan
  4 probe        blender-run --blend <clip.blend> -- scene_probe_run.py <mjbx_blender dir> <w>/scene.json
  5 check        mjbx check <clip> --model --source --scene --checks X01,X02,X05,X06,X07 --out <w>/check.json
  6 export-gltf  mjbx-blender export-gltf --rig --plan-dir --out <w>/body.glb --expected-out <w>/fk.npz
  7 fk-json      fk.json = the arrays of fk.npz plus fk_npz_sha256 (so Node tests need no npz reader)
  8 fidelity     numpy only: the joint ranges against the raw recording (source parity of X06, IP03 clamp), and the
                 glTF body against the forward kinematics of the UNCLAMPED recording (see "Joint ranges" below)
  9 render       blender-run --blend <clip.blend> -- insert_export.py (optional, `--render`): PNG RGBA insert

Joint ranges. `mjbx-blender plan` writes every hinge at its MuJoCo range edge (gate IP03 counts it), so the glTF body
and the Blender insert show the range-clamped pose, not the recording, wherever the recording leaves a range (MuJoCo
joint limits are soft constraints). `mjbx check` X06 reports the same excursion on `clip.npz`. The chain has no option
to keep the recorded value, and the mjbx tool is not edited for it, so the clamp is recorded, not hidden:
`chain.json` holds `joint_range.source` (the excess of the raw recording), `joint_range.x06_parity` (X06 must report
exactly that excess: a violation the chain adds fails, and the tool exits 1), `joint_range.import_clamp` (IP03) and
`body_vs_recording` (the body against the unclamped recording: worst deviation, frames over 1 mm, foot capsules below
the floor, foot slip).

Every step is run with explicit arguments; a step that exits non-zero stops the chain EXCEPT step 5 (a gate that FAILs
or is NOTM is a measurement, recorded in chain.json, never edited around). `chain.json` lists each step, its exit code,
every gate with its status and the reason of a NOTM, the sha256 of every output and the tool versions. Nothing that
holds a machine path is written there (commands are path-reduced).

Usage (every tool is a command line, e.g. `--mjbx target/debug/mjbx`):
    python regenerate_segment.py --rec REC.npz --label L --model MODEL.xml --first-frame A --last-frame B --work DIR
        --mjbx EXE --mjbx-blender EXE --physanim "uv run --project modules/physanim physanim"
        [--blender-run "blender-run"] [--render --width W --height H --hide a,b] [--scene-fps 30]
Frame range: scene frames first..last at --scene-fps from a 600 Hz record: steps = frame * 600 / fps.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
KIT = HERE.parent
REPO = KIT.parent.parent
GATES = "X01,X02,X05,X06,X07"
EXCLUDED = {
    "X03": "no producer: the clip carries no model_digest (CHECK.md)",
    "X04": "agreement is always NOTM: no independent flag source (CHECK.md)",
    "X08": "needs --com; the Rust side has no mass model (CHECK.md)",
    "X09": "the 600 Hz import-rec sidecar has no scene_density against a 30 fps scene",
    "X10": "needs --axis-test / --bin / --bin-json",
}


#: X06 compares every hinge value with its range; a value outside by more than this fails (mjbx check, RANGE_TOL)
RANGE_TOL = 1e-6
#: `mjbx-blender plan` counts a clamped sample above this excess (CLAMP_COUNT_TOL, gate IP03)
CLAMP_TOL = 1e-9
#: the foot leaves (capsules of the player model); a centre lower than its radius means the capsule is in the floor
FEET = ("foot1_left", "foot1_right", "foot2_left", "foot2_right")
FLOOR_TOL = 0.001


def write_text_lf(path: Path, text: str) -> None:
    """Text with LF line ends on every platform: the repository stores LF and the provenance tables hash these bytes."""
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_npz_deterministic(path: Path, arrays: dict) -> None:
    """A .npz whose bytes depend only on the arrays (fixed zip timestamps, fixed order)."""
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for name in sorted(arrays):
            import io
            buf = io.BytesIO()
            np.lib.format.write_array(buf, np.ascontiguousarray(arrays[name]), allow_pickle=False)
            zi = zipfile.ZipInfo(name + ".npy", date_time=(1980, 1, 1, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = 0o600 << 16
            z.writestr(zi, buf.getvalue(), compresslevel=9)


def cut_rec(rec: Path, label: str, step_a: int, step_b: int, out: Path) -> dict:
    with np.load(rec) as z:
        q, t = z[f"qpos_{label}"], z["t_step"]
        i0, i1 = int(np.searchsorted(t, step_a)), int(np.searchsorted(t, step_b, side="right"))
        if t[i0] != step_a or t[i1 - 1] != step_b:
            raise SystemExit(f"cut: steps {step_a}..{step_b} are not in t_step ({t[0]}..{t[-1]})")
        write_npz_deterministic(out, {f"qpos_{label}": q[i0:i1], "t_step": t[i0:i1]})
    return {"first_step": step_a, "last_step": step_b, "samples": i1 - i0}


def reduce_cmd(argv: list[str], subs: dict[str, str]) -> str:
    s = " ".join(shlex.quote(str(a)) for a in argv)
    for k, v in sorted(subs.items(), key=lambda kv: -len(kv[0])):
        s = s.replace(k, v).replace(k.replace("\\", "/"), v)
    return s


def run(step: str, argv: list[str], log: list, subs: dict, *, stop: bool = True, env=None, cwd=None, capture=None):
    p = subprocess.run([str(a) for a in argv], capture_output=True, text=True, encoding="utf-8", errors="replace",
                       env={**os.environ, **(env or {})}, cwd=cwd)
    if capture:
        write_text_lf(Path(capture), p.stdout)
    log.append({"step": step, "command": reduce_cmd(argv, subs), "exit": p.returncode})
    print(f"[{step}] exit {p.returncode}", file=sys.stderr)
    if p.returncode != 0 and stop:
        sys.stderr.write(p.stdout[-2000:] + p.stderr[-2000:])
        raise SystemExit(f"step {step} failed (exit {p.returncode})")
    return p


def fk_to_json(fk_npz: Path, out: Path) -> None:
    with np.load(fk_npz, allow_pickle=False) as z:
        d = {k: (z[k].tolist() if z[k].dtype.kind != "U" else [str(x) for x in z[k]]) for k in z.files}
    d["fk_npz_sha256"] = sha256(fk_npz)
    write_text_lf(out, json.dumps(d, separators=(",", ":")))


def hinge_excess(values, lo: float, hi: float, tol: float) -> dict:
    """Samples of one hinge outside [lo, hi] by more than `tol`, and the worst excess (rad)."""
    v = np.asarray(values, dtype=float)
    out = np.maximum(lo - v, v - hi)
    return {"samples_out": int((out > tol).sum()), "worst_excess_rad": float(max(out.max(), 0.0))}


def source_excess(qpos, hinges: list[dict], tol: float) -> dict:
    """Per hinge of the raw recording (qpos columns, before any step of the chain): the excess over its range.

    `hinges` = [{name, qposadr, range}] (the rig description of the model, ranges from the model file)."""
    return {h["name"]: hinge_excess(qpos[:, h["qposadr"]], h["range"][0], h["range"][1], tol) for h in hinges}


X06_LINE = re.compile(r"^(\w+): (\d+) value\(s\) outside the range, worst by ([0-9.]+e-?[0-9]+) rad$")


def x06_source_parity(raw: dict, gate: dict, tol: float = RANGE_TOL) -> dict:
    """The X06 gate of `clip.npz` against the excess of the raw recording: they must be the same measurement.

    X06 counts a sample once per range source it knows (sidecar, model, scene), so each joint's X06 count is the raw count
    times one whole number (the number of range sources, equal for every joint); its worst excess is printed to 4
    significant digits and must equal the raw worst at that precision; its overall worst value must equal the raw one
    within `tol` rad. A joint X06 reports that the raw recording does not violate (or the reverse), a count that is not a
    whole multiple, or a different worst excess means the chain changed a value: `ok` is False.
    No tolerance is applied to the ranges: a violation the chain creates still fails."""
    problems: list[str] = []
    seen = {}
    for line in gate.get("failed") or []:
        m = X06_LINE.match(line)
        if not m:
            problems.append(f"X06 line not understood: {line!r}")
            continue
        seen[m.group(1)] = (int(m.group(2)), float(m.group(3)))
    out = {n: v for n, v in raw.items() if v["samples_out"] > 0}
    if set(seen) != set(out):
        problems.append(f"joints out of range differ: X06 {sorted(seen)}, raw recording {sorted(out)}")
    ratios = set()
    for n in sorted(set(seen) & set(out)):
        cnt, worst = seen[n]
        if cnt % out[n]["samples_out"] != 0:
            problems.append(f"{n}: X06 count {cnt} is not a whole multiple of the raw count {out[n]['samples_out']}")
        else:
            ratios.add(cnt // out[n]["samples_out"])
        if worst != float(f"{out[n]['worst_excess_rad']:.3e}"):
            problems.append(f"{n}: X06 worst {worst:.3e} rad, raw worst {out[n]['worst_excess_rad']:.3e} rad")
    if len(ratios) > 1:
        problems.append(f"the X06 count per raw sample differs between joints: {sorted(ratios)}")
    raw_worst = max([v["worst_excess_rad"] for v in out.values()], default=0.0)
    value = gate.get("value")
    x06_worst = float(value) if value is not None else 0.0
    if out and abs(x06_worst - raw_worst) > tol:
        problems.append(f"X06 worst value {x06_worst!r} rad differs from the raw worst {raw_worst!r} rad by more than {tol}")
    if bool(out) != (gate.get("status") == "FAIL"):
        problems.append(f"X06 status {gate.get('status')} does not match the raw recording ({len(out)} joints out of range)")
    return {"ok": not problems, "problems": problems, "range_sources": (ratios.pop() if len(ratios) == 1 else None),
            "worst_rad_raw": raw_worst, "worst_rad_x06": x06_worst, "tolerance_rad": tol}


def joint_range_report(rec_cut: Path, label: str, clip_npz: Path, rig: dict, check_gates: list[dict],
                       plan_gates: dict | None) -> dict:
    """Source excess, X06 parity, IP03 clamp: everything the chain knows about joints outside their ranges."""
    hinges = [j for j in rig["joints"] if j["type"] == "hinge"]
    with np.load(rec_cut) as z:
        q = z[f"qpos_{label}"]
    raw = source_excess(q, hinges, RANGE_TOL)
    raw_ip = source_excess(q, hinges, CLAMP_TOL)
    with np.load(clip_npz, allow_pickle=False) as z:
        diff = max(float(np.abs(np.asarray(z["q_" + h["name"]], float) - q[:, h["qposadr"]]).max()) for h in hinges)
    x06 = next((g for g in check_gates if g["id"] == "X06"), None)
    parity = x06_source_parity(raw, x06) if x06 else {"ok": False, "problems": ["X06 was not measured"]}
    ip03 = next((g for g in (plan_gates or {}).get("gates", []) if g["id"] == "IP03"), None)
    clamp = None
    if ip03:
        det = ip03.get("detail", {})
        counted = {n: v["samples_out"] for n, v in raw_ip.items() if v["samples_out"] > 0}
        clamp = {"gate": "IP03", "status": ip03["status"], "clamped_samples": det.get("clamped", {}),
                 "clamped_total": int(sum((det.get("clamped") or {}).values())),
                 "max_excess_rad": det.get("max_excess_rad", {}),
                 "equals_raw_recording": bool(det.get("clamped", {}) == counted),
                 "meaning": "every sample outside its range is written at the range edge: the glTF body and the Blender "
                            "insert show that clamped pose, not the recorded value"}
    return {"samples": int(len(q)), "range_tolerance_rad": RANGE_TOL,
            "source": {n: v for n, v in raw.items() if v["samples_out"] > 0},
            "chain_clip_vs_source_max_abs_diff_rad": diff, "x06_parity": parity, "import_clamp": clamp}


def foot_slip_of(names: list[str], pos, band_m: float = 0.03) -> dict:
    """Horizontal travel (mm per scene frame) of the four foot leaves between two consecutive frames that both have the
    leaf within `band_m` of the lowest foot height of the segment. Information, not a gate: the band is a stand-in for
    contact (the clip carries no foot flags) and the takeoff and landing frames are inside it."""
    f = np.asarray(pos)[:, [names.index(n) for n in FEET], :]
    near = f[:, :, 2] < f[:, :, 2].min() + band_m
    both = near[1:] & near[:-1]
    d = np.linalg.norm(f[1:, :, :2] - f[:-1, :, :2], axis=2) * 1000.0
    v = d[both]
    return {"band_m": band_m, "pairs": int(both.sum()), "max_mm_per_frame": float(v.max()) if v.size else None,
            "p95_mm_per_frame": float(np.percentile(v, 95)) if v.size else None}


def foot_slip_mm(fk_npz: Path, band_m: float = 0.03) -> dict:
    with np.load(fk_npz, allow_pickle=False) as z:
        return foot_slip_of([str(n) for n in z["names"]], z["pos"], band_m)


def recording_fk(clip_npz: Path, rig: dict, names: list[str], frames, fps: float):
    """Forward kinematics (Z up, metres) of the UNCLAMPED recording at the scene frames: numpy, from the rig description
    (the same product of exponentials the transfer gates DT01-DT03 use as truth, but with no range clamp)."""
    sys.path.insert(0, str(KIT.parent / "mjbx" / "blender"))
    from mjbx_blender import transfer
    with np.load(clip_npz, allow_pickle=False) as z:
        clip_fps = float(z["fps"])
        root_pos, root_quat, hinge = transfer.qpos_from_clip(z, rig, clamp=False)
    ticks = int(round(clip_fps / fps))
    idx = [int(round(f)) * ticks for f in frames]
    sel = {k: v[idx] for k, v in hinge.items()}
    return transfer.fk_truth(rig, root_pos[idx], root_quat[idx], sel, names)


def body_vs_recording(fk_npz: Path, clip_npz: Path, rig: dict) -> dict:
    """The glTF body (`fk.npz`) against the forward kinematics of the unclamped recording, and the floor and foot-slip
    figures of both."""
    with np.load(fk_npz, allow_pickle=False) as z:
        names, pos, frames, fps = [str(n) for n in z["names"]], z["pos"], z["frames"], float(z["fps"][0])
    rec = recording_fk(clip_npz, rig, names, frames, fps)
    err = np.abs(pos - rec).max(axis=2)                     # (frames, leaves) worst axis, metres
    fi, ki = np.unravel_index(int(err.argmax()), err.shape)
    radius = next(g["size"][0] for g in rig["geoms"] if g["name"] == FEET[0])
    foot = [names.index(n) for n in FEET]

    def floor_frames(p):
        return int((np.asarray(p)[:, foot, 2].min(axis=1) < radius - FLOOR_TOL).sum())

    return {"frames": int(len(frames)), "leaves": len(names), "worst_mm": float(err.max() * 1000.0),
            "worst_leaf": names[int(ki)], "worst_frame": int(frames[int(fi)]),
            "frames_over_1mm": int((err.max(axis=1) > 0.001).sum()),
            "foot_below_floor": {"capsule_radius_m": float(radius), "tolerance_m": FLOOR_TOL,
                                 "frames_body": floor_frames(pos), "frames_recording": floor_frames(rec)},
            "foot_slip_body": foot_slip_of(names, pos), "foot_slip_recording": foot_slip_of(names, rec)}


def gates_of(check_json: Path) -> list[dict]:
    d = json.loads(check_json.read_text(encoding="utf-8"))
    out = []
    for g in d["gates"]:
        det = g.get("detail", {}) or {}
        out.append({"id": g["id"], "status": g["status"], "coverage": det.get("coverage"),
                    "not_measured": det.get("not_measured"), "failed": det.get("failed"), "value": g.get("value")})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--rec", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--first-frame", type=int, required=True, help="first scene frame of the cut (record frame at --scene-fps)")
    ap.add_argument("--last-frame", type=int, required=True)
    ap.add_argument("--scene-fps", type=int, default=30)
    ap.add_argument("--work", required=True)
    ap.add_argument("--mjbx", required=True)
    ap.add_argument("--mjbx-blender", required=True)
    ap.add_argument("--physanim", required=True, help='command line of physanim, e.g. "uv run --project modules/physanim physanim"')
    ap.add_argument("--blender-run", default="blender-run")
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--width", type=int, default=240)
    ap.add_argument("--height", type=int, default=320)
    ap.add_argument("--hide", default="")
    ap.add_argument("--margin", type=float, default=0.12)
    ap.add_argument("--fit", default="front")
    x = ap.parse_args(argv)

    w = Path(x.work).resolve()
    src = w / "src"
    plan = w / "plan"
    src.mkdir(parents=True, exist_ok=True)
    scale = 600 // x.scene_fps
    step_a, step_b = x.first_frame * scale, x.last_frame * scale
    subs = {str(w): "<w>", str(REPO): "<repo>", str(Path(x.rec).resolve().parent): "<recdir>",
            str(Path(x.mjbx).resolve().parent): "<bin>"}
    log: list = []
    mbl = KIT.parent / "mjbx" / "blender" / "mjbx_blender"
    env = {"MJBX_BLENDER_BIN": str(Path(x.mjbx_blender).resolve())}

    rec_src = Path(x.rec)
    cut = cut_rec(rec_src, x.label, step_a, step_b, src / "rec.npz")
    model = src / "model.xml"
    model.write_bytes(Path(x.model).read_bytes())
    log.append({"step": "cut", "command": f"cut_rec <rec> --label {x.label} steps {step_a}..{step_b}", "exit": 0, **cut,
                "source_rec_sha256": sha256(rec_src)})

    run("import-rec", [x.mjbx, "import-rec", "--rec", src / "rec.npz", "--label", x.label, "--model", model,
                       "--foot-flags", "none", "--stride", "1", "--out", w / "clip.npz", "--overwrite"], log, subs,
        capture=w / "import_rec.json")
    run("dump-rig", [*shlex.split(x.physanim), "dump-rig", model, w / "rig.json"], log, subs)
    br = shlex.split(x.blender_run)
    run("apply-clip", [*br, "-o", w / "br_apply.json", "--quiet", "--", "--python", mbl / "apply_clip.py", "--",
                       w / "rig.json", w / "clip.npz", w / "clip.blend", "--scene-fps", x.scene_fps, "--work", plan],
        log, subs, env=env)
    run("probe", [*br, "--blend", w / "clip.blend", "-o", w / "br_probe.json", "--quiet", "--", "-P",
                  mbl.parent / "tests" / "probes" / "scene_probe_run.py", "--", mbl.parent, w / "scene.json"], log, subs)
    chk = run("check", [x.mjbx, "check", w / "clip.npz", "--model", model, "--source", src / "rec.npz", "--scene",
                        w / "scene.json", "--checks", GATES, "--out", w / "check.json", "--overwrite"], log, subs,
              stop=False)
    run("export-gltf", [x.mjbx_blender, "export-gltf", "--rig", w / "rig.json", "--plan-dir", plan, "--out",
                        w / "body.glb", "--expected-out", w / "fk.npz"], log, subs, capture=w / "gltf_check.json")
    fk_to_json(w / "fk.npz", w / "fk.json")
    log.append({"step": "fk-json", "command": "fk_to_json fk.npz fk.json", "exit": 0})
    rig = json.loads((w / "rig.json").read_text(encoding="utf-8"))
    gates = gates_of(w / "check.json") if (w / "check.json").is_file() else []
    plan_gates = json.loads((plan / "plan_gates.json").read_text(encoding="utf-8")) if (plan / "plan_gates.json").is_file() else None
    joint_range = joint_range_report(src / "rec.npz", x.label, w / "clip.npz", rig, gates, plan_gates)
    fidelity = body_vs_recording(w / "fk.npz", w / "clip.npz", rig)
    log.append({"step": "fidelity", "command": "joint_range_report + body_vs_recording (numpy)", "exit": 0})
    if x.render:
        cmd = [*br, "--blend", w / "clip.blend", "--timeout", "1800", "-o", w / "br_render.json", "--quiet", "--",
               "--python", KIT / "blender" / "insert_export.py", "--", "--out", w / "insert", "--width", x.width,
               "--height", x.height, "--fit", x.fit, "--margin", x.margin, "--emission"]
        if x.hide:
            cmd += ["--hide", x.hide]
        run("render", cmd, log, subs)

    outputs = {}
    for p in ["src/rec.npz", "src/model.xml", "clip.npz", "clip.json", "rig.json", "body.glb", "fk.npz", "fk.json",
              "check.json", "scene.json", "plan/transfer_gates.json"]:
        if (w / p).is_file():
            outputs[p] = sha256(w / p)
    if (w / "insert").is_dir():
        for p in sorted((w / "insert").iterdir()):
            outputs["insert/" + p.name] = sha256(p)
    tg = json.loads((plan / "transfer_gates.json").read_text(encoding="utf-8")) if (plan / "transfer_gates.json").is_file() else None
    doc = {"label": x.label, "scene_fps": x.scene_fps, "frames": [x.first_frame, x.last_frame], "steps": log,
           "check_gates": gates_of(w / "check.json") if (w / "check.json").is_file() else None,
           "check_exit": chk.returncode, "joint_range": joint_range, "body_vs_recording": fidelity,
           "foot_slip_fk": foot_slip_mm(w / "fk.npz"), "check_excluded": EXCLUDED, "transfer_gates": tg,
           "outputs_sha256": outputs}
    write_text_lf(w / "chain.json", json.dumps(doc, indent=1) + "\n")
    print("chain done; check exit", chk.returncode, file=sys.stderr)
    if not joint_range["x06_parity"]["ok"]:
        sys.stderr.write("X06 source parity FAILED: " + "; ".join(joint_range["x06_parity"]["problems"]) + "\n")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
