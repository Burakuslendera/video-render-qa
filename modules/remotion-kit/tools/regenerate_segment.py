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
  8 render       blender-run --blend <clip.blend> -- insert_export.py (optional, `--render`): PNG RGBA insert

Every step is run with explicit arguments; a step that exits non-zero stops the chain EXCEPT step 5 (a gate that FAILs
or is NOTM is a measurement, recorded in chain.json, never edited around). `chain.json` lists each step, its exit code,
every gate with its status and the reason of a NOTM, the sha256 of every output and the tool versions. Nothing that
holds a machine path is written there (commands are path-reduced).

Usage (every tool is a command line, e.g. `--mjbx target/debug/mjbx`):
    python regenerate_segment.py --rec REC.npz --label L --model MODEL.xml --first-step A --last-step B --work DIR
        --mjbx EXE --mjbx-blender EXE --physanim "uv run --project modules/physanim physanim"
        [--blender-run "blender-run"] [--render --width W --height H --hide a,b] [--scene-fps 30]
Frame range: scene frames first..last at --scene-fps from a 600 Hz record: steps = frame * 600 / fps.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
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
        Path(capture).write_text(p.stdout, encoding="utf-8")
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
    out.write_text(json.dumps(d, separators=(",", ":")), encoding="utf-8")


def foot_slip_mm(fk_npz: Path, band_m: float = 0.03) -> dict:
    """Horizontal travel (mm per scene frame) of the four foot leaves between two consecutive frames that both have the
    leaf within `band_m` of the lowest foot height of the segment. Information, not a gate: the band is a stand-in for
    contact (the clip carries no foot flags) and the takeoff and landing frames are inside it."""
    with np.load(fk_npz, allow_pickle=False) as z:
        names, pos = [str(n) for n in z["names"]], z["pos"]
    f = pos[:, [names.index(n) for n in ("foot1_left", "foot1_right", "foot2_left", "foot2_right")], :]
    near = f[:, :, 2] < f[:, :, 2].min() + band_m
    both = near[1:] & near[:-1]
    d = np.linalg.norm(f[1:, :, :2] - f[:-1, :, :2], axis=2) * 1000.0
    v = d[both]
    return {"band_m": band_m, "pairs": int(both.sum()), "max_mm_per_frame": float(v.max()) if v.size else None,
            "p95_mm_per_frame": float(np.percentile(v, 95)) if v.size else None}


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
           "check_exit": chk.returncode, "foot_slip_fk": foot_slip_mm(w / "fk.npz"), "check_excluded": EXCLUDED, "transfer_gates": tg, "outputs_sha256": outputs}
    (w / "chain.json").write_text(json.dumps(doc, indent=1), encoding="utf-8")
    print("chain done; check exit", chk.returncode, file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
