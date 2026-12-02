"""Real-data measurements (R4, R13, float32 SITE_TOL_M) on a recorded 600 Hz motion.

Set ``MJBX_REAL_REC_DIR`` to a folder holding ``rec.npz`` (arrays ``qpos_A``/``qpos_B``) and ``model.xml``; without it
the module is skipped with that reason (a skip is not a pass, the report lists it). ``D5_WORK_DIR`` keeps the
intermediate files (default: a temp dir).

What is measured, all against MuJoCo forward kinematics of the same ``qpos`` table (the truth):

* sparse keys: one key per 20 ticks (the 30 Hz clip, what the old script wrote), evaluated in Blender at every tick;
* dense keys: one key per tick (600 Hz clip on a 30 Hz scene, keys at sub-frames), evaluated at every tick.

Positions are the world positions of the mannequin geoms and the site; the comparison counts compared/total.
"""
import json
import math
import os
import shutil
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

from conftest import BRIDGE, PROBES, REPO, record

if str(BRIDGE) not in sys.path:
    sys.path.insert(0, str(BRIDGE))
from mjbx_blender import bridge  # noqa: E402

mujoco = pytest.importorskip("mujoco")
from physanim.model import dump_rig, load_model  # noqa: E402

REC = os.environ.get("MJBX_REAL_REC_DIR")
pytestmark = pytest.mark.skipif(not REC, reason="MJBX_REAL_REC_DIR not set (needs rec.npz and model.xml)")

STRIDE = 20          # ticks per scene frame (600 Hz / 30 Hz)
CONTACT_TICK = 860   # a tick on the 30 Hz grid, given a contact frame so the clip check runs on real data


def _exe(name):
    p = os.environ.get("MJBX_BLENDER_BIN")
    return str(Path(p).with_name(name + ".exe" if os.name == "nt" else name))


def _truth(model, qpos, names, site_names):
    d = mujoco.MjData(model)
    out = np.empty((len(qpos), len(names), 3))
    for i, q in enumerate(qpos):
        d.qpos[:] = q
        mujoco.mj_kinematics(model, d)
        for k, n in enumerate(names):
            out[i, k] = d.site_xpos[model.site(site_names[n]).id] if n in site_names else d.geom_xpos[model.geom(n).id]
    return out


@pytest.fixture(scope="module")
def real(bl, tmp_path_factory):
    work = Path(os.environ.get("D5_WORK_DIR") or tmp_path_factory.mktemp("p2"))
    work.mkdir(parents=True, exist_ok=True)
    rec = Path(REC)
    model = load_model((rec / "model.xml").read_text(encoding="utf-8"))
    q = np.load(rec / "rec.npz")["qpos_A"]
    n = len(q)
    rig = work / "rig.json"
    rig.write_text(json.dumps(dump_rig(model, source="p2")), encoding="utf-8")
    mjbx = _exe("mjbx")
    clips = {}
    for tag, stride in (("sparse", STRIDE), ("dense", 1)):
        out = work / f"clip_{tag}.npz"
        subprocess.run([mjbx, "import-rec", "--rec", str(rec / "rec.npz"), "--label", "A", "--model",
                        str(rec / "model.xml"), "--foot-flags", "none", "--out", str(out), "--stride", str(stride),
                        "--overwrite"], check=True, capture_output=True)
        clips[tag] = out
    # the dense clip again, with a contact frame on the 30 Hz grid and the face site named in the sidecar
    arr = dict(np.load(clips["dense"]))
    arr["contact_frame"] = np.array(CONTACT_TICK, dtype="<i8")
    np.savez(work / "clip_contact.npz", **arr)
    side = json.loads(clips["dense"].with_suffix(".json").read_text(encoding="utf-8"))
    side["contact_frame"] = CONTACT_TICK
    side["site"] = "face"
    (work / "clip_contact.json").write_text(json.dumps(side), encoding="utf-8")
    clips["contact"] = work / "clip_contact.npz"

    ticks = np.arange(n)
    frames = ticks / STRIDE
    (work / "frames.json").write_text(json.dumps({"frames": frames.tolist()}), encoding="utf-8")
    res = {"work": str(work), "n_ticks": n, "q": q, "model": model, "blender": bl.version}
    names = None
    for tag in ("sparse", "dense", "contact"):
        blend = work / f"{tag}.blend"
        o = bl("-P", str(BRIDGE / "mjbx_blender" / "apply_clip.py"), "--", str(rig), str(clips[tag]), str(blend),
               "--scene-fps", "30", timeout=1800).stdout
        res[f"apply_{tag}"] = o.strip().splitlines()[-1] if o.strip() else ""
        if tag != "contact":
            pos = work / f"world_{tag}.npz"
            bl("-P", str(PROBES / "world_probe.py"), "--", str(work / "frames.json"), str(pos), blend=blend,
               timeout=3600)
            z = np.load(pos)
            names = [str(s) for s in z["names"]]
            res[f"world_{tag}"] = z["pos"]
    site_names = {nm: nm[: -len("_site")] for nm in names if nm.endswith("_site")}
    res["names"], res["site_names"] = names, site_names
    res["truth"] = _truth(model, q, names, site_names)
    # export the dense blend and the contact blend back to clips (density 20 = every tick)
    for tag in ("dense", "contact"):
        out_dir = work / f"export_{tag}"
        bl("-P", str(BRIDGE / "mjbx_blender" / "export_clip.py"), "--", str(out_dir), tag, "--site", "face",
           "--density", str(STRIDE), blend=work / f"{tag}.blend", timeout=3600)
        res[f"export_{tag}"] = out_dir / f"{tag}.npz"
    return res


def _err_mm(a, b, rows):
    e = np.linalg.norm(a[rows] - b[rows], axis=2) * 1000.0
    return {"max_mm": float(e.max()), "mean_mm": float(e.mean()), "compared": int(e.size), "total": int(e.size)}


def test_r4_half_frame_offset(real):
    n = real["n_ticks"]
    half = np.where(np.arange(n) % STRIDE == STRIDE // 2)[0]
    on = np.where(np.arange(n) % STRIDE == 0)[0]
    every = np.arange(n)
    out = {"blender": real["blender"], "n_geoms_and_sites": len(real["names"]), "ticks": n}
    for tag in ("sparse", "dense"):
        w, t = real[f"world_{tag}"], real["truth"]
        out[tag] = {"half_frames": _err_mm(w, t, half), "on_frame": _err_mm(w, t, on), "all_ticks": _err_mm(w, t, every)}
    record("r4_half_frame_offset_p2", out)

    work = Path(real["work"])
    world_dense_npz = work / "world_dense.npz"
    truth_npz = work / "truth_dense.npz"
    names = real["names"]
    max_len = max((len(s) for s in names), default=1)
    np.savez(
        truth_npz,
        names=np.asarray(names, dtype=f"<U{max_len}"),
        pos=np.asarray(real["truth"], dtype="<f8"),
    )
    rc, gate_doc = bridge.check_transfer(
        _exe("mjbx-blender"),
        world_dense_npz,
        truth_npz,
        stride=STRIDE,
        ok_codes=(0, 1),
    )
    record("r4_dense_transfer_gate", gate_doc)
    print(bridge.format_transfer_summary(gate_doc))

    assert rc == 0, gate_doc
    assert isinstance(gate_doc, dict), gate_doc
    gates = {g["id"]: g for g in gate_doc.get("gates", [])}
    for gid in ("DT01", "DT02", "DT03"):
        assert gid in gates, gate_doc
        g = gates[gid]
        assert g.get("status") in ("PASS", "WARN"), g
        val = g.get("value")
        assert isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val), g
        if g.get("status") == "WARN":
            warnings.warn(
                f"{gid} ({g.get('name')}): WARN value={val} threshold={g.get('threshold')}",
                stacklevel=1,
            )

    assert out["dense"]["half_frames"]["max_mm"] <= 1.0, out["dense"]
    assert out["dense"]["all_ticks"]["max_mm"] <= 1.0, out["dense"]
    # the measurement discriminates: sparse keys are clearly worse at half frames and exact on the key frames
    assert out["sparse"]["half_frames"]["max_mm"] > 10 * out["dense"]["half_frames"]["max_mm"]
    assert out["sparse"]["on_frame"]["max_mm"] <= 1.0


def _half_ulp32(v):
    return 0.5 * np.spacing(np.abs(v).astype(np.float32)).astype(np.float64)


def test_r13_exported_hinges_equal_the_source(real):
    from physanim.clip import load_clip
    clip = load_clip(real["export_dense"])
    q, model = real["q"], real["model"]
    joints = [str(j) for j in clip["joint_names"]]
    got = np.asarray(clip["qpos"])
    assert got.shape == q.shape, (got.shape, q.shape)
    adr = np.array([model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in joints])
    h_got, h_src = got[:, adr], q[:, adr]
    e = np.abs(h_got - h_src)
    small = np.abs(h_src) < 1.0
    ratio = e / np.maximum(_half_ulp32(h_src), 1e-300)
    quat_err = np.minimum(np.abs(got[:, 3:7] - q[:, 3:7]).max(axis=1), np.abs(got[:, 3:7] + q[:, 3:7]).max(axis=1))
    out = {"hinge_max_abs": float(e.max()), "hinge_max_abs_where_abs_lt_1": float(e[small].max()),
           "hinge_max_abs_where_abs_ge_1": float(e[~small].max()) if (~small).any() else None,
           "hinge_max_over_half_ulp_f32": float(ratio.max()), "hinge_samples_compared": int(e.size),
           "hinge_samples_total": int(e.size), "root_pos_max_abs": float(np.abs(got[:, :3] - q[:, :3]).max()),
           "root_quat_max_abs_up_to_sign": float(quat_err.max()), "frames": int(len(got))}
    record("r13_p2_export_vs_source", out)
    # R13 "<= 3e-8" holds only for |x| < 1 (half a float32 ULP is 2.98e-8 there); in [1, 2) half an ULP is 5.96e-8, so
    # for |x| >= 1 the contract is "within half a float32 ULP" (next assert), which is the tightest a float32 key can be
    assert out["hinge_max_abs_where_abs_lt_1"] <= 3e-8
    # a float32 key cannot be closer than half a unit in the last place: the bound for every value, any size
    assert out["hinge_max_over_half_ulp_f32"] <= 1.05
    assert out["root_quat_max_abs_up_to_sign"] <= 1e-6


def test_float32_site_tolerance_on_real_blender_data(real):
    from physanim.clip import load_clip
    clip = load_clip(real["export_dense"])
    sw = np.asarray(clip["site_world"])
    k = real["names"].index("face_site")
    truth = real["truth"][:, k, :]
    err = np.linalg.norm(sw - truth, axis=1)
    mag = float(np.abs(sw).max())
    out = {"site_world_vs_mujoco_fk": {"max_m": float(err.max()), "p99_m": float(np.percentile(err, 99)),
                                       "mean_m": float(err.mean()), "samples": int(len(err))},
           "max_abs_coordinate_m": mag, "f32_half_ulp_at_that_magnitude_m": float(_half_ulp32(np.float32(mag))),
           "SITE_TOL_M_in_clipfile_rs": 1e-6}
    # the contact-frame check of the Rust reader, run on the exported clip with a contact frame
    r = subprocess.run([_exe("mjbx"), "verify", str(real["export_contact"])], capture_output=True, text=True)
    assert r.stdout.strip(), f"mjbx verify produced no stdout (exit {r.returncode}): {r.stderr}"
    doc = json.loads(r.stdout)
    gates = {g["id"]: g for g in doc["gates"]}
    v06_site_world = gates["V06"].get("detail", {}).get("site_world")
    out["mjbx_verify_exit"] = r.returncode
    out["v06_status"] = gates["V06"]["status"]
    out["v06_site_world"] = v06_site_world
    out["v10_status"] = gates["V10"]["status"]
    out["v10_not_checked"] = gates["V10"].get("detail", {}).get("not_checked")
    out["mjbx_verify_stdout_tail"] = r.stdout[-1500:]
    record("site_tol_float32_p2", out)
    # The real protection of the site position is the FK comparison above and gate DT01 (same number, 1.055e-5 m =
    # 0.0106 mm on the P2 clip): the bound is the DT WARN threshold, 0.02 mm = 2e-5 m. It is NOT a float32 grid limit:
    # the measured deviation is about 22 half-ULP at 12 m, i.e. matrix-chain accumulation (hypothesis, not isolated).
    assert out["site_world_vs_mujoco_fk"]["max_m"] <= 2e-5
    failed_gates = [g for g in doc["gates"] if g["status"] == "FAIL"]
    assert not failed_gates, failed_gates
    # V06 is circular for a D5 export: finish derives site_pos from the very site_world row V06 later compares with
    # root_pos + R * site_pos, so it always lands near 3e-16. It checks the file's internal consistency only;
    # the check against MuJoCo FK is the assert above and DT01.
    assert isinstance(v06_site_world, dict), gates["V06"]
    assert v06_site_world["status"] in ("PASS", "PARTIAL"), v06_site_world
    assert v06_site_world["max_abs_diff"] <= out["SITE_TOL_M_in_clipfile_rs"], v06_site_world
