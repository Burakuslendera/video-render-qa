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


# --- R1 / issue 43: one source: see test_r1_gate.py (an ast scan) ----------------------------------------------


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


def _check(tmp_path, clip, scene, checks, name):
    import subprocess
    out = tmp_path / name
    r = subprocess.run([_mjbx_exe(), "check", str(clip), "--scene", str(scene), "--model", str(tmp_path / "model.xml"),
                        "--checks", checks, "--out", str(out)], capture_output=True, text=True)
    return r, {g["id"]: g for g in json.loads(out.read_text(encoding="utf-8"))["gates"]}


def test_mjbx_check_measures_the_gates_that_the_probe_feeds(bl, tmp_path, apply_script, export_script):
    """The probe dump goes straight into ``mjbx check --scene``. On the exported clip X01, X05, X06, X07, X09 are
    measured and X04 is NOTM: the export and the probe read the same stored stance runs (B6, issue 71 item 3)."""
    _, _, _, scene = _applied_with_flags(bl, tmp_path, apply_script, export_script)
    r, st = _check(tmp_path, tmp_path / "out" / "probe.npz", scene, "X01,X04,X05,X06,X07,X09", "check.json")
    record("mjbx_check_on_probe_toy", {k: v["status"] for k, v in st.items()})
    assert {k: v["status"] for k, v in st.items()} == {**{k: "PASS" for k in ("X01", "X05", "X06", "X07", "X09")},
                                                      "X04": "NOTM"}, {k: (v["status"], v.get("detail")) for k, v in st.items()}
    assert r.returncode == 1                                    # a NOTM is never a pass
    assert "not an independent check" in json.dumps(st["X04"]["detail"]["not_measured"])
    assert st["X04"]["detail"]["flags_origin"] == "stored_runs"
    cov = st["X04"]["detail"]["coverage"]
    assert cov["compared"] == 2 and cov["total"] == 2 + 2 * 24, cov      # frame count and start measured; the 48 flags are not


def test_x04_on_the_source_clip_is_still_not_measured_while_the_flags_are_the_rigs_stored_runs(
        bl, tmp_path, apply_script, export_script):
    """Fail safe (audit round 1): the probe writes ``origin: stored_runs``, so even the original source clip (not an
    export, no exporter key) is NOT a PASS: X04 has no independent flag source reader (audit round 2), so nothing unlocks a PASS, not even ``independent`` with the hash of the given
    source may pass (``check_x04_origin.rs``). Agreeing flags are reported, as a gap, never as a measurement."""
    _, left, _, scene = _applied_with_flags(bl, tmp_path, apply_script, export_script)
    _, st = _check(tmp_path, tmp_path / "in" / "probe.npz", scene, "X04", "check_src.json")
    d = st["X04"]
    assert d["status"] == "NOTM", d
    assert "not an independent check" in json.dumps(d["detail"]["not_measured"]), d
    assert d["detail"]["flags_origin"] == "stored_runs"
    cov = d["detail"]["coverage"]
    assert cov["compared"] < cov["total"], cov
    record("x04_against_source_clip_toy", cov)


def test_x04_statement_edits_on_a_real_export_never_turn_notm_into_pass(bl, tmp_path, apply_script, export_script):
    """The auditor's round-1 probe, kept: on a real toy export (exporter probe + scene probe), editing or respelling
    the sidecar and scene statements never yields PASS (X04 has no independent flag source reader)."""
    import shutil
    _, _, scene_d, scene = _applied_with_flags(bl, tmp_path, apply_script, export_script)
    clip = tmp_path / "out" / "probe.npz"
    side = json.loads((tmp_path / "out" / "probe.json").read_text(encoding="utf-8"))
    res = {}

    def variant(name, side_edit=None, scene_edit=None):
        d = tmp_path / name
        d.mkdir()
        shutil.copy2(clip, d / "probe.npz")
        sd = json.loads(json.dumps(side))
        if side_edit:
            side_edit(sd)
        (d / "probe.json").write_text(json.dumps(sd), encoding="utf-8")
        sc = json.loads(json.dumps(scene_d))
        if scene_edit:
            scene_edit(sc)
        (d / "scene.json").write_text(json.dumps(sc), encoding="utf-8")
        _, st = _check(tmp_path, d / "probe.npz", d / "scene.json", "X04", f"{name}.check.json")
        res[name] = st["X04"]["status"]

    variant("as_exported")
    variant("sidecar_no_exporter", side_edit=lambda s: s.pop("exporter"))
    variant("sidecar_exporter_case", side_edit=lambda s: s.update(exporter="MJBX-Blender"))
    variant("sidecar_exporter_space", side_edit=lambda s: s.update(exporter="mjbx-blender "))
    variant("sidecar_exporter_list", side_edit=lambda s: s.update(exporter=["mjbx-blender"]))
    variant("sidecar_exporter_other", side_edit=lambda s: s.update(exporter="physanim"))
    variant("sidecar_no_export_keys", side_edit=lambda s: [s.pop(k, None) for k in ("exporter", "scene_frame_start",
                                                                                   "scene_density")])
    variant("scene_origin_independent_no_hash", scene_edit=lambda s: s["scene"]["flags"].update(origin="independent"))
    variant("scene_origin_independent_wrong_hash",
            scene_edit=lambda s: s["scene"]["flags"].update(origin="independent", source_sha256="0" * 64))
    variant("scene_origin_capitalised", scene_edit=lambda s: s["scene"]["flags"].update(origin="Independent"))
    variant("scene_origin_missing", scene_edit=lambda s: s["scene"]["flags"].pop("origin"))
    variant("scene_origin_null", scene_edit=lambda s: s["scene"]["flags"].update(origin=None))
    variant("scene_origin_unknown_word", scene_edit=lambda s: s["scene"]["flags"].update(origin="measured"))
    # the auditor's round-2 repro: the scene names the hash of a junk `--source`, and the checker is given that file
    import hashlib
    import subprocess
    junk = tmp_path / "junk.txt"
    junk.write_text("not a flag source", encoding="utf-8")
    d = tmp_path / "junk_source"
    d.mkdir()
    shutil.copy2(clip, d / "probe.npz")
    (d / "probe.json").write_text(json.dumps(side), encoding="utf-8")
    sc = json.loads(json.dumps(scene_d))
    sc["scene"]["flags"].update(origin="independent", source_sha256=hashlib.sha256(junk.read_bytes()).hexdigest())
    (d / "scene.json").write_text(json.dumps(sc), encoding="utf-8")
    out = d / "c.json"
    r = subprocess.run([_mjbx_exe(), "check", str(d / "probe.npz"), "--scene", str(d / "scene.json"), "--model",
                        str(tmp_path / "model.xml"), "--source", str(junk), "--checks", "X04", "--out", str(out)],
                       capture_output=True, text=True)
    res["junk_source_with_its_hash"] = {g["id"]: g["status"] for g in json.loads(out.read_text(encoding="utf-8"))["gates"]}["X04"]
    assert r.returncode == 1, r.stderr
    record("x04_statement_edits_on_a_real_export", res)
    assert set(res.values()) == {"NOTM"}, res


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


# --- round-2 audit: the export is measured against the keyed source, not against itself -----------------------

def _applied_toy(bl, tmp_path, apply_script, *, meta=None, **kw):
    xml = toy_model.xml()
    m = load_model(xml)
    Q = _motion(m)
    rig = tmp_path / "rig.json"
    rig.write_text(json.dumps(dump_rig(m, source="toy")), encoding="utf-8")
    src, _ = save_clip(tmp_path / "in" / "probe.npz", clip_from_qpos(m, Q, 30.0, site="tip", **kw),
                       {"site": "tip", **(meta or {})})
    blend = tmp_path / "probe.blend"
    bl("-P", apply_script, "--", str(rig), str(src), str(blend))
    return m, Q, rig, src, blend


def test_a_density_4_export_equals_the_source_clip_with_no_env_gate(bl, tmp_path, apply_script, export_script):
    """The exported hinges and root equal the keyed source (linear keys) at every tick, sub-frames included.

    A sub-frame lost by the exporter (``frame_set(frame)`` without ``subframe``) makes every tick between two
    frames equal the earlier frame and turns this red without ``MJBX_REAL_REC_DIR``.
    """
    m, Q, rig, src, blend = _applied_toy(bl, tmp_path, apply_script)
    bl("-P", export_script, "--", str(tmp_path / "out"), "probe", "--density", "4", blend=blend)
    clip = load_clip(tmp_path / "out" / "probe.npz")
    n = len(Q)
    ticks = np.arange((n - 1) * 4 + 1) / 4.0
    assert len(clip["t"]) == len(ticks)
    worst = {}
    for j in ("shoulder", "spine", "hip_pitch_r", "knee_r"):
        adr = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)]
        want = np.interp(ticks, np.arange(n), Q[:, adr])
        worst[j] = float(np.abs(clip["q_" + j] - want).max())
    for k in range(3):
        worst[f"root{k}"] = float(np.abs(clip["root_pos"][:, k] - np.interp(ticks, np.arange(n), Q[:, k])).max())
    record("export_density4_vs_source_toy", worst)
    assert max(worst.values()) <= 1e-5, worst
    assert float(np.abs(clip["q_shoulder"][1] - clip["q_shoulder"][0])) > 1e-3, "the toy motion must move between frames"


def test_a_mistimed_export_fails_dt_and_leaves_no_output(bl, tmp_path, apply_script):
    """The auditor's repro on the toy rig: the sub-frame is dropped at read time. The pose and the world positions
    are then consistent with each other (the old, circular check passed), but not with the keyed source."""
    m, Q, rig, src, blend = _applied_toy(bl, tmp_path, apply_script)
    out = tmp_path / "out"
    r = bl("-P", str(PROBES / "export_probe.py"), "--", str(BRIDGE), str(out), "mistimed", "4", blend=blend, check=False)
    text = r.stdout + r.stderr
    assert r.exit_code != 0 and "export_probe finished without an error" not in text, text[-2000:]
    assert "exported clip against the keyed source pose" in text and "FAIL" in text, text[-2000:]
    leftovers = sorted(p.name for p in out.iterdir() if p.is_file()) if out.exists() else []
    assert leftovers == [], leftovers          # no clip, no sidecar, and no ".stale" of a clip that was moved early
    sdoc = json.loads((out / "probe.mjbx" / "source_check" / "transfer_gates.json").read_text(encoding="utf-8"))
    dt01 = next(g for g in sdoc["gates"] if g["id"] == "DT01")
    assert dt01["status"] == "FAIL" and dt01["value"] > 1.0, dt01
    record("mistimed_export_toy", {"dt01_mm": dt01["value"]})


def test_a_failed_export_marks_the_earlier_clip_stale_and_a_failed_apply_the_earlier_blend(
        bl, tmp_path, apply_script, export_script):
    m, Q, rig, src, blend = _applied_toy(bl, tmp_path, apply_script)
    out = tmp_path / "out"
    bl("-P", export_script, "--", str(out), "probe", "--density", "4", blend=blend)
    assert (out / "probe.npz").is_file()
    r = bl("-P", str(PROBES / "export_probe.py"), "--", str(BRIDGE), str(out), "mistimed", "4", blend=blend, check=False)
    assert r.exit_code != 0
    assert not (out / "probe.npz").exists() and not (out / "probe.json").exists()
    assert (out / "probe.npz.stale").is_file() and (out / "probe.json.stale").is_file()
    # apply: a second run that fails the transfer check (sparse keys) must not leave the first .blend looking current
    assert blend.is_file()
    r = bl("-P", apply_script, "--", str(rig), str(src), str(blend), "--stride", "4", check=False)
    # the toy clip is 30 Hz, so stride 4 on a moving clip fails DT01
    assert r.exit_code != 0, (r.stdout + r.stderr)[-1500:]
    assert not blend.exists() and Path(str(blend) + ".stale").is_file()


def test_a_missing_rig_object_stops_the_export_and_names_it(bl, tmp_path, apply_script):
    m, Q, rig, src, blend = _applied_toy(bl, tmp_path, apply_script)
    r = bl("-P", str(PROBES / "export_probe.py"), "--", str(BRIDGE), str(tmp_path / "out"), "delete-geom", "1",
           blend=blend, check=False)
    text = r.stdout + r.stderr
    assert r.exit_code != 0 and "rig objects are missing from the scene" in text, text[-2000:]
    victim = next(l for l in text.splitlines() if l.startswith("deleted ")).split()[1]
    assert victim in text.split("cannot be measured: ")[-1], text[-1500:]
    assert not (tmp_path / "out" / "probe.npz").exists()


def test_every_measured_object_is_the_whole_rig(bl, tmp_path, apply_script):
    """The apply run measures every geom and site of the rig description, not a subset."""
    m, Q, rig, src, blend = _applied_toy(bl, tmp_path, apply_script)
    sys.path.insert(0, str(BRIDGE))
    from mjbx_blender import transfer
    desc = json.loads(rig.read_text(encoding="utf-8"))
    table, _ = transfer.object_table(desc)
    d = np.load(tmp_path / "probe.blend.mjbx" / "transfer_blender.npz")
    assert sorted(d["names"].tolist()) == sorted(table) and d["pos"].shape[1] == len(table) >= 3


def test_unknown_foot_flags_stay_unknown_and_the_provenance_survives_the_export(bl, tmp_path, apply_script, export_script):
    rec = "ab" * 32
    imp = {"source": "match-rec", "rec_sha256": rec, "foot_contact_flags": "none"}
    m, Q, rig, src, blend = _applied_toy(bl, tmp_path, apply_script, meta={"import": imp})
    bl("-P", export_script, "--", str(tmp_path / "out"), "probe", blend=blend)
    side = json.loads((tmp_path / "out" / "probe.json").read_text(encoding="utf-8"))
    assert side["import"] == imp and side["foot_contact_known"] is False
    fin = json.loads((tmp_path / "out" / "probe.mjbx" / "finish_gates.json").read_text(encoding="utf-8"))
    e05 = next(g for g in fin["gates"] if g["id"] == "E05")
    assert e05["status"] == "WARN" and e05["detail"]["foot_flags_known"] is False
    # the scene dump carries no flags for them either (unknown is not "no contact")
    scene = tmp_path / "scene.json"
    bl("-P", str(PROBES / "scene_probe_run.py"), "--", str(BRIDGE), str(scene), blend=blend)
    assert "flags" not in json.loads(scene.read_text(encoding="utf-8"))["scene"]


def test_scene_probe_ignores_a_muted_limit_and_gives_no_flag_outside_the_stored_span(
        bl, tmp_path, apply_script, export_script):
    _applied_with_flags(bl, tmp_path, apply_script, export_script)
    blend = tmp_path / "probe.blend"
    out = tmp_path / "muted.json"
    bl("-P", str(PROBES / "scene_probe_edit.py"), "--", str(BRIDGE), str(out), "mute", blend=blend)
    bones = {b["name"]: b for a in json.loads(out.read_text(encoding="utf-8"))["armatures"] for b in a["bones"]}
    assert bones["shoulder"]["range_rad"] is None, "a muted LIMIT_ROTATION is not the joint range"
    assert bones["spine"]["range_rad"] is not None
    out = tmp_path / "unknown.json"
    bl("-P", str(PROBES / "scene_probe_edit.py"), "--", str(BRIDGE), str(out), "unknown", blend=blend)
    assert "flags" not in json.loads(out.read_text(encoding="utf-8"))["scene"], "unknown flags are not 'no contact'"
    out = tmp_path / "span.json"
    bl("-P", str(PROBES / "scene_probe_edit.py"), "--", str(BRIDGE), str(out), "span", blend=blend)
    d = json.loads(out.read_text(encoding="utf-8"))
    f0 = d["scene"]["frame_start"]
    for side in ("foot_contact_left", "foot_contact_right"):
        got = d["scene"]["flags"][side]
        assert got == [13 <= f0 + i < 21 for i in range(len(got))], (side, got)


def _gate_ids_in(root):
    ids = set()
    for p in Path(root).rglob("*.json"):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except ValueError:
            continue
        if isinstance(d, dict) and d.get("schema") == "gate-result/1":
            ids |= {g["id"] for g in d["gates"]}
    return ids


def test_the_gate_ids_of_a_real_run_are_all_registered_even_when_built_at_run_time(
        bl, tmp_path, apply_script, export_script):
    """The static scan reads literal ids only; this one reads the ids that the tool printed in a full run."""
    _applied_with_flags(bl, tmp_path, apply_script, export_script)
    ran = _gate_ids_in(tmp_path)
    assert {"IP01", "W01", "E01", "DT01"} <= ran, ran
    claimed = _table_ids()
    assert all(claimed.get(i) == 1 for i in ran), {i: claimed.get(i) for i in ran}
    src = REPO / "modules" / "mjbx" / "crates" / "mjbx-blender" / "src"
    literal = set()
    for f in src.glob("*.rs"):
        literal |= set(re.findall(r'(?:Gate::new|Gate::measured|build_gate|g)\(\s*"([A-Z]{1,3}\d{2,3})"', f.read_text(encoding="utf-8")))
    assert ran <= literal, f"ids made at run time that no literal declares: {ran - literal}"


def test_a_nan_in_the_positions_reports_the_reason_not_a_missing_document(tmp_path):
    """check-transfer refuses non-finite data with exit 1 and no document; the error must carry its stderr."""
    import os
    exe = os.environ.get("MJBX_BLENDER_BIN")
    if not exe:
        pytest.skip("MJBX_BLENDER_BIN not set")
    sys.path.insert(0, str(BRIDGE))
    from mjbx_blender import bridge, transfer
    pos = np.zeros((5, 2, 3))
    bad = pos.copy()
    bad[2, 1, 0] = np.nan
    with pytest.raises(bridge.BridgeError) as e:
        transfer.check_positions(exe, str(tmp_path), ["a", "b"], bad, pos, 1)
    assert "non-finite" in str(e.value) or "NaN" in str(e.value), str(e.value)
