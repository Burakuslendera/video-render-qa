"""The Blender bridge (D5) against a real Blender: write order, round trips, boundaries, one-source gate.

Needs RENDER_QA_BLENDER and MJBX_BLENDER_BIN (see conftest.py) and MuJoCo (toy model). Numbers go to
``$D5_MEASURE_DIR/measurements.json``.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

from conftest import BRIDGE, PROBES, REPO, record

mujoco = pytest.importorskip("mujoco")
import toy_model  # noqa: E402
from helpers import pose_table  # noqa: E402
from physanim.clip import load_clip, save_clip, validate  # noqa: E402
from physanim.model import clip_from_qpos, dump_rig, load_model  # noqa: E402
from physanim.verify import verify  # noqa: E402

WRAP = REPO / "modules" / "physanim" / "blender"


# --- R1 / issue 43: one source -----------------------------------------------------------------------------

def _py_files(*roots):
    for r in roots:
        yield from (p for p in Path(r).rglob("*.py") if "__pycache__" not in p.parts)


R1_DEF = {name: re.compile(rf"^def {name}\(", re.M) for name in ("apply_clip", "export_clip")}
R1_ALIAS = re.compile(r"^\s*(apply|export)_clip\s*=", re.M)
R1_LEGACY = re.compile(r"action\.fcurves|channelbags\[[^\]]*\]")
R1_CREATE = re.compile(r"\.fcurves\.new\(|\.fcurves\.ensure\(|\.foreach_set\(|keyframe_insert\(|"
                       r"keyframe_points\.(insert|add)\(")


def r1_hits(text):
    """What the one-source gate finds in one file: definitions, aliases, legacy API, F-curve creation."""
    return {"defs": [n for n, rx in R1_DEF.items() if rx.search(text)], "alias": bool(R1_ALIAS.search(text)),
            "legacy": bool(R1_LEGACY.search(text)), "create": bool(R1_CREATE.search(text))}


def test_the_one_source_gate_catches_the_known_bypasses():
    """The gate itself is tested: each bypass the audit found must be seen, and clean code must not be."""
    assert r1_hits("def apply_clip(a):\n  pass\n")["defs"] == ["apply_clip"]
    assert r1_hits("apply_clip = apply_clip_v2\n")["alias"]
    assert r1_hits("  export_clip = other\n")["alias"]
    for bad in ("obj.keyframe_insert('location')", "x.fcurves.ensure('a')", "k.keyframe_points.insert(1, 2)",
                "k.keyframe_points.add(3)", "bag.fcurves.new('a')", "fc.keyframe_points.foreach_set('co', v)"):
        assert r1_hits(bad)["create"], bad
    for bad in ("obj.animation_data.action.fcurves", "ly.channelbags[0]", "ly.channelbags[1]", "ly.channelbags[i]"):
        assert r1_hits(bad)["legacy"], bad
    clean = r1_hits("from mjbx_blender import apply_clip\nx = apply_clip.main()\n")
    assert clean == {"defs": [], "alias": False, "legacy": False, "create": False}


def test_one_source_of_apply_and_export_and_no_legacy_fcurves_api():
    sources = [p for p in _py_files(REPO / "modules", REPO / "python")
               if "tests" not in p.parts and "regress" not in p.parts]
    defs = {"apply_clip": [], "export_clip": []}
    legacy, direct_new, alias = [], [], []
    for p in sources:
        h = r1_hits(p.read_text(encoding="utf-8"))
        rel = str(p.relative_to(REPO))
        for name in h["defs"]:
            defs[name].append(rel)
        if h["legacy"]:
            legacy.append(rel)
        if h["create"] and p.name != "fcurves.py":
            direct_new.append(rel)
        if h["alias"]:
            alias.append(rel)
    record("r1_grep_gate", {"scanned_files": len(sources), "defs": defs, "legacy_api_hits": legacy,
                            "fcurve_creation_outside_fcurves_py": direct_new, "aliases": alias})
    assert [len(v) for v in defs.values()] == [1, 1], defs
    assert legacy == [], legacy
    assert direct_new == [], direct_new
    assert alias == [], alias


def test_wrappers_hold_no_definitions():
    for n in ("apply_clip", "export_clip", "build_rig"):
        t = (WRAP / f"{n}.py").read_text(encoding="utf-8")
        assert not re.search(r"^\s*def (?!main)", t, re.M), n
        assert "mjbx_blender" in t and len(t.splitlines()) < 30, n


# --- helpers -------------------------------------------------------------------------------------------------

def _motion(m, n=24):
    t = np.arange(n) / 30.0
    Q = pose_table(m, n, shoulder=np.linspace(-1.2, 1.4, n), spine=0.3 * np.sin(4 * t),
                   hip_pitch_r=0.5 * np.sin(5 * t), hip_roll_r=0.2 * t, knee_r=0.8 * t, ankle_l=-0.3 * t)
    Q[:, 0] = 0.4 * t
    Q[:, 2] += 0.05 * np.sin(6 * t)
    yaw = 1.5 * t
    Q[:, 3], Q[:, 4], Q[:, 6] = np.cos(yaw / 2), 0.05 * np.sin(yaw), np.sin(yaw / 2)
    Q[:, 3:7] /= np.linalg.norm(Q[:, 3:7], axis=1, keepdims=True)
    return Q


def _make(tmp_path, xml, Q, **kw):
    m = load_model(xml)
    rig = tmp_path / "rig.json"
    rig.write_text(json.dumps(dump_rig(m, source="toy")), encoding="utf-8")
    src, _ = save_clip(tmp_path / "in" / "probe.npz", clip_from_qpos(m, Q, 30.0, site="tip", **kw), {"site": "tip"})
    return m, rig, src


# --- the writer, inside Blender ------------------------------------------------------------------------------

def test_write_order_unsorted_input_and_write_time(bl, tmp_path):
    out = tmp_path / "w.json"
    bl("-P", str(PROBES / "write_probe.py"), "--", str(BRIDGE), str(out))
    r = json.loads(out.read_text(encoding="utf-8"))
    record("r3_m3_write", {"blender": bl.version, **r})
    # R3: frames 3,1,2,0 with values 30,10,20,0 -> the curve evaluates 5/15/25 between 0..3
    assert r["unsorted_eval_0.5_1.5_2.5"] == [5.0, 15.0, 25.0]
    assert r["unsorted_readback_frames"] == [0.0, 1.0, 2.0, 3.0]
    # M3: fc.update() leaves FREE handles alone and recomputes the others; co never moves
    m3 = r["m3_handle_delta_after_update"]
    assert m3["FREE"]["max_handle_delta"] == 0.0
    for ht in ("ALIGNED", "AUTO", "AUTO_CLAMPED"):
        assert m3[ht]["max_handle_delta"] > 1e-3, (ht, m3[ht])
    assert all(v["co_max_delta"] == 0.0 for v in m3.values())
    # R3: 245 curves x 5401 keys (target 2 s, an estimate [T])
    assert r["write_245_curves_x_5401_keys_seconds"] < 2.0


# --- round trips -----------------------------------------------------------------------------------------------

def test_roundtrip_ref_half_frame_start_2(bl, tmp_path, apply_script, export_script):
    """ref=0.5 hinge, frame_start=2: Blender and back reproduces the tip site within 0.01 mm."""
    xml = toy_model.xml(shoulder_joint_attrs='ref="0.5"', spine_ref=0.3)
    Q = _motion(load_model(xml))
    m, rig, src = _make(tmp_path, xml, Q, contact_frame=9)
    blend = tmp_path / "probe.blend"
    out = bl("-P", apply_script, "--", str(rig), str(src), str(blend), "--frame-start", "2").stdout
    assert "applied" in out
    out = bl("-P", export_script, "--", str(tmp_path / "out"), "probe", blend=blend).stdout
    assert "exported probe 24 frames" in out
    clip = load_clip(tmp_path / "out" / "probe.npz")
    assert validate({k: v for k, v in clip.items() if not k.startswith("_")}) == []
    assert clip["_meta"]["scene_frame_start"] == 2
    rep = verify(m, clip, keys={"qpos": Q.tolist()})
    assert rep["result"] == "PASS", rep
    record("roundtrip_ref0.5_frame_start2", {"site_world_err_max_mm": rep["site_world_err_max_mm"],
                                             "frames": len(clip["t"]), "blender": bl.version})
    assert rep["site_world_err_max_mm"] <= 0.01
    assert int(clip["contact_frame"]) == 9


def test_r6_boundary_value_is_clamped_the_same_everywhere(bl, tmp_path, apply_script, export_script):
    """Range +-2, clip value 3.5: written 2.0, shown on screen 2.0, exported 2.0."""
    xml = toy_model.xml().replace('range="-3 3"', 'range="-2 2"')
    m0 = load_model(xml)
    Q = _motion(m0)
    adr = m0.jnt_qposadr[mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_JOINT, "shoulder")]
    Q[10:14, adr] = 3.5
    m, rig, src = _make(tmp_path, xml, Q)
    blend = tmp_path / "probe.blend"
    bl("-P", apply_script, "--", str(rig), str(src), str(blend))
    sp = tmp_path / "screen.json"
    (tmp_path / "frames.json").write_text(json.dumps([10, 11, 12, 13]), encoding="utf-8")
    bl("-P", str(PROBES / "screen_probe.py"), "--", "shoulder", str(tmp_path / "frames.json"), str(sp), blend=blend)
    scr = json.loads(sp.read_text(encoding="utf-8"))
    bl("-P", export_script, "--", str(tmp_path / "out"), "probe", blend=blend)
    clip = load_clip(tmp_path / "out" / "probe.npz")
    exported = clip["q_shoulder"][10:14]
    written = [s["stored"] for s in scr]
    screen = [s["screen"] for s in scr]
    record("r6_boundary_pm2_value_3.5", {"written": written, "screen": screen, "exported": exported.tolist(),
                                         "clamped_samples": clip["_meta"].get("clamped_samples")})
    np.testing.assert_allclose(written, 2.0, atol=1e-6)
    np.testing.assert_allclose(screen, 2.0, atol=1e-5)
    np.testing.assert_allclose(exported, 2.0, atol=1e-6)


def test_scene_probe_reads_the_applied_scene(bl, tmp_path, apply_script):
    xml = toy_model.xml()
    Q = _motion(load_model(xml))
    m, rig, src = _make(tmp_path, xml, Q)
    blend = tmp_path / "probe.blend"
    bl("-P", apply_script, "--", str(rig), str(src), str(blend), "--frame-start", "5")
    out = tmp_path / "scene.json"
    bl("-P", str(PROBES / "scene_probe_run.py"), "--", str(BRIDGE), str(out), blend=blend)
    d = json.loads(out.read_text(encoding="utf-8"))
    assert d["schema"] == "mjbx-scene/1"
    record("scene_probe", {"keys": sorted(d)})
    assert d["scene"]["frame_start"] == 5 and d["scene"]["frame_end"] == 5 + 23


# --- the dense transfer measurement of every run (DT01-DT03) -------------------------------------------------

def _dt_numbers(path):
    """The DT gates of a ``transfer_gates.json``: id -> (status, value)."""
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    out = {g["id"]: (g["status"], g.get("value")) for g in d["gates"]}
    assert set(out) == {"DT01", "DT02", "DT03"}, out
    return out


def _make_hz(tmp_path, xml, Q, fps):
    m = load_model(xml)
    rig = tmp_path / "rig.json"
    rig.write_text(json.dumps(dump_rig(m, source="toy")), encoding="utf-8")
    src, _ = save_clip(tmp_path / "in" / "probe.npz", clip_from_qpos(m, Q, float(fps), site="tip"), {"site": "tip"})
    return m, rig, src


def test_the_numpy_fk_truth_equals_mujoco_fk():
    """The truth of the per-run measurement is independent of Blender and equals MuJoCo forward kinematics."""
    import mujoco as mj
    sys.path.insert(0, str(BRIDGE))
    from mjbx_blender import transfer
    xml = toy_model.xml(shoulder_joint_attrs='ref="0.5"', spine_ref=0.3)
    m = load_model(xml)
    Q = _motion(m)
    desc = dump_rig(m, source="toy")
    table, joints = transfer.object_table(desc)
    keys = sorted(table)
    hinge = {j["name"]: Q[:, j["qposadr"]] for j in desc["joints"] if j["type"] == "hinge"}
    got = transfer.fk_truth(desc, Q[:, 0:3], Q[:, 3:7], hinge, keys)
    d = mj.MjData(m)
    worst = 0.0
    for i, q in enumerate(Q):
        d.qpos[:] = q
        mj.mj_kinematics(m, d)
        for k, key in enumerate(keys):
            want = d.site_xpos[m.site(key[:-5]).id] if key.endswith("_site") else d.geom_xpos[m.geom(key).id]
            worst = max(worst, float(np.abs(got[i, k] - want).max()))
    record("numpy_fk_vs_mujoco_toy", {"max_abs_m": worst, "objects": len(keys), "ticks": len(Q)})
    assert len(keys) >= 2 and worst < 1e-9, worst


def test_every_apply_and_export_run_measures_dt_without_any_env_gate(bl, tmp_path, apply_script, export_script):
    """No MJBX_REAL_REC_DIR: a plain apply and a plain export each compute DT01-DT03 and print the numbers.

    Removing the measurement from ``apply_clip`` or ``export_clip`` turns this test red.
    """
    xml = toy_model.xml()
    Q = _motion(load_model(xml))
    m, rig, src = _make_hz(tmp_path, xml, Q, 120)          # 4 ticks per 30 fps scene frame: all three slices exist
    blend = tmp_path / "probe.blend"
    out = bl("-P", apply_script, "--", str(rig), str(src), str(blend), "--scene-fps", "30").stdout
    line = next(l for l in out.splitlines() if l.startswith("transfer "))
    assert re.search(r"DT01=(PASS|WARN)\(\d+\.\d+mm\) DT02=(PASS|WARN)\(\d+\.\d+mm\) DT03=(PASS|WARN)\(\d+\.\d+mm\)", line), line
    dt = _dt_numbers(tmp_path / "probe.blend.mjbx" / "transfer_gates.json")
    assert all(s in ("PASS", "WARN") and isinstance(v, float) and 0.0 <= v <= 1.0 for s, v in dt.values()), dt
    out = bl("-P", export_script, "--", str(tmp_path / "out"), "probe", "--density", "4", blend=blend).stdout
    line = next(l for l in out.splitlines() if l.startswith("transfer "))
    assert re.search(r"DT01=(PASS|WARN)\(\d+\.\d+mm\) DT02=(PASS|WARN)\(\d+\.\d+mm\)", line), line
    dte = _dt_numbers(tmp_path / "out" / "probe.mjbx" / "transfer_gates.json")
    assert all(s in ("PASS", "WARN") and isinstance(v, float) for s, v in dte.values()), dte
    names = sorted(p.name for p in (tmp_path / "out").iterdir() if p.is_file())
    assert names == ["probe.json", "probe.npz"], names           # the staged clip moved over, nothing else there
    record("dt_every_run_toy", {"apply": dt, "export": dte, "blender": bl.version})


def test_a_failing_dense_transfer_stops_apply_before_the_blend_is_saved(bl, tmp_path, apply_script):
    """Sparse keys (every 4th tick) on a moving clip miss the intermediate ticks by far more than 1 mm."""
    xml = toy_model.xml()
    Q = _motion(load_model(xml))
    m, rig, src = _make_hz(tmp_path, xml, Q, 120)
    blend = tmp_path / "sparse.blend"
    r = bl("-P", apply_script, "--", str(rig), str(src), str(blend), "--scene-fps", "30", "--stride", "4", check=False)
    assert r.exit_code != 0
    assert "DT01=FAIL" in r.stdout + r.stderr, (r.stdout + r.stderr)[-1500:]
    assert not blend.exists(), "a failed transfer must not leave a .blend"
    dt = _dt_numbers(tmp_path / "sparse.blend.mjbx" / "transfer_gates.json")
    assert dt["DT01"][0] == "FAIL" and dt["DT01"][1] > 1.0


# --- scene_probe emits the canonical mjbx-scene/1 shape (SCENE.md, "What D5 must emit") ---------------------

def _mjbx_exe():
    import os
    p = os.environ["MJBX_BLENDER_BIN"]
    return str(Path(p).with_name("mjbx.exe" if os.name == "nt" else "mjbx"))


def _applied_with_flags(bl, tmp_path, apply_script, export_script):
    """Toy rig with ref=0.5 on the shoulder, foot flags in the clip, applied, probed and exported."""
    # range -2..2: with the default +-3 the limit is within 0.1 rad of a half turn from ref 0.5 and X06 rightly FAILs
    xml = toy_model.xml(shoulder_joint_attrs='ref="0.5"', spine_ref=0.3).replace('range="-3 3"', 'range="-2 2"')
    m = load_model(xml)
    Q = _motion(m)
    left = (np.arange(len(Q)) % 6) < 3
    rig = tmp_path / "rig.json"
    rig.write_text(json.dumps(dump_rig(m, source="toy")), encoding="utf-8")
    src, _ = save_clip(tmp_path / "in" / "probe.npz",
                       clip_from_qpos(m, Q, 30.0, site="tip", foot_contact_left=left, foot_contact_right=~left),
                       {"site": "tip"})
    blend = tmp_path / "probe.blend"
    bl("-P", apply_script, "--", str(rig), str(src), str(blend), "--frame-start", "5")
    scene = tmp_path / "scene.json"
    bl("-P", str(PROBES / "scene_probe_run.py"), "--", str(BRIDGE), str(scene), blend=blend)
    bl("-P", export_script, "--", str(tmp_path / "out"), "probe", blend=blend)
    (tmp_path / "model.xml").write_text(xml, encoding="utf-8")
    return m, left, json.loads(scene.read_text(encoding="utf-8")), scene


def test_scene_probe_carries_qpos0_range_rad_and_flags(bl, tmp_path, apply_script, export_script):
    m, left, d, _ = _applied_with_flags(bl, tmp_path, apply_script, export_script)
    bones = {b["name"]: b for a in d["armatures"] for b in a["bones"]}
    adr = lambda n: m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)]
    assert bones["root"]["qpos0"] is None and bones["root"]["range_rad"] is None      # the free root
    assert abs(bones["shoulder"]["qpos0"] - 0.5) < 1e-12
    assert abs(bones["spine"]["qpos0"] - 0.3) < 1e-12
    lo, hi = m.jnt_range[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "shoulder")]
    assert abs(bones["shoulder"]["range_rad"][0] - lo) < 1e-6 and abs(bones["shoulder"]["range_rad"][1] - hi) < 1e-6
    fl = d["scene"]["flags"]
    n = d["scene"]["frame_end"] - d["scene"]["frame_start"] + 1
    assert n == 24 and fl["foot_contact_left"] == left.tolist() and fl["foot_contact_right"] == (~left).tolist()
    record("scene_probe_new_fields", {"qpos0": {k: b["qpos0"] for k, b in bones.items()},
                                      "range_rad_shoulder": bones["shoulder"]["range_rad"], "flags_frames": n})


def test_mjbx_check_measures_the_gates_that_the_probe_feeds(bl, tmp_path, apply_script, export_script):
    """The probe dump goes straight into ``mjbx check --scene``: X01, X04 (flags), X05, X06, X07, X09 measured."""
    import subprocess
    _, _, _, scene = _applied_with_flags(bl, tmp_path, apply_script, export_script)
    out = tmp_path / "check.json"
    r = subprocess.run([_mjbx_exe(), "check", str(tmp_path / "out" / "probe.npz"), "--scene", str(scene), "--model",
                        str(tmp_path / "model.xml"), "--checks", "X01,X04,X05,X06,X07,X09", "--out", str(out)],
                       capture_output=True, text=True)
    doc = json.loads(out.read_text(encoding="utf-8"))
    st = {g["id"]: g for g in doc["gates"]}
    record("mjbx_check_on_probe_toy", {k: v["status"] for k, v in st.items()})
    assert r.returncode == 0, (r.stderr, {k: (v["status"], v.get("detail")) for k, v in st.items()})
    assert {k: v["status"] for k, v in st.items()} == {k: "PASS" for k in ("X01", "X04", "X05", "X06", "X07", "X09")}
    cov = st["X04"]["detail"]["coverage"]
    assert cov["compared"] > 2 and cov["compared"] == cov["total"], cov      # the flags were compared, frame by frame


# --- gate id namespaces (docs/GATE_RESULT.md) ----------------------------------------------------------------

def _table_ids():
    """Every id the GATE_RESULT.md namespace table claims, id -> number of rows that claim it."""
    claimed = {}
    for line in (REPO / "docs" / "GATE_RESULT.md").read_text(encoding="utf-8").splitlines():
        m = re.match(r"\| `([A-Z]{1,3})(\d{2,3})`(?:-`([A-Z]{1,3})(\d{2,3})`)? \|", line)
        if not m:
            continue
        pre, a, pre2, b = m.group(1), int(m.group(2)), m.group(3), m.group(4)
        assert pre2 in (None, pre), line
        for i in range(a, (int(b) if b else a) + 1):
            claimed[f"{pre}{i:02d}"] = claimed.get(f"{pre}{i:02d}", 0) + 1
    return claimed


def test_every_gate_id_the_bridge_emits_is_registered_once_and_none_belongs_to_another_tool():
    src = REPO / "modules" / "mjbx" / "crates" / "mjbx-blender" / "src"
    emitted = set()
    for f in src.glob("*.rs"):
        emitted |= set(re.findall(r'(?:Gate::new|Gate::measured|build_gate|g)\(\s*"([A-Z]{1,3}\d{2,3})"', f.read_text(encoding="utf-8")))
    assert {"IP01", "SP01", "W01", "E01", "DT01"} <= emitted, emitted
    claimed = _table_ids()
    assert all(claimed.get(i) == 1 for i in emitted), {i: claimed.get(i) for i in emitted}
    # the ids that other tools own are not emitted here
    foreign = {f"S0{i}" for i in range(1, 8)} | {f"P0{i}" for i in range(1, 7)} | {f"X{i:02d}" for i in range(1, 11)}
    assert not (emitted & foreign), emitted & foreign
