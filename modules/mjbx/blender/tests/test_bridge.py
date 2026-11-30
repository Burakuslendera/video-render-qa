"""The Blender bridge (D5) against a real Blender: write order, round trips, boundaries, one-source gate.

Needs RENDER_QA_BLENDER and MJBX_BLENDER_BIN (see conftest.py) and MuJoCo (toy model). Numbers go to
``$D5_MEASURE_DIR/measurements.json``.
"""
import json
import re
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


def test_one_source_of_apply_and_export_and_no_legacy_fcurves_api():
    sources = [p for p in _py_files(REPO / "modules", REPO / "python")
               if "tests" not in p.parts and "regress" not in p.parts]
    defs = {"apply_clip": [], "export_clip": []}
    legacy, direct_new = [], []
    for p in sources:
        t = p.read_text(encoding="utf-8")
        for name in defs:
            if re.search(rf"^def {name}\(", t, re.M):
                defs[name].append(str(p.relative_to(REPO)))
        if re.search(r"action\.fcurves|\.channelbags\[0\]", t):
            legacy.append(str(p.relative_to(REPO)))
        if re.search(r"\.fcurves\.new\(|\.foreach_set\(", t) and p.name != "fcurves.py":
            direct_new.append(str(p.relative_to(REPO)))
    record("r1_grep_gate", {"scanned_files": len(sources), "defs": defs, "legacy_api_hits": legacy,
                            "fcurve_creation_outside_fcurves_py": direct_new})
    assert [len(v) for v in defs.values()] == [1, 1], defs
    assert legacy == [], legacy
    assert direct_new == [], direct_new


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
