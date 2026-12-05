"""``--joint-range keep`` against a real Blender: the keyed pose is the recording, not the range-clamped one.

Needs RENDER_QA_BLENDER and MJBX_BLENDER_BIN (see conftest.py) and MuJoCo (toy model). The clamp case is
``test_bridge.py::test_r6_boundary_value_is_clamped_the_same_everywhere``; this is its keep counterpart.
"""
import json

import numpy as np
import pytest

from conftest import BRIDGE, PROBES, record

mujoco = pytest.importorskip("mujoco")
import toy_model  # noqa: E402
from physanim.model import load_model  # noqa: E402
from test_bridge import _make, _motion  # noqa: E402


def _apply(bl, tmp_path, apply_script, *extra, value=3.0):
    xml = toy_model.xml().replace('range="-3 3"', 'range="-2 2"')
    m0 = load_model(xml)
    Q = _motion(m0)
    adr = m0.jnt_qposadr[mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_JOINT, "shoulder")]
    Q[10:14, adr] = value  # below pi: the probe reads the pose back as a wrapped Euler angle
    _, rig, src = _make(tmp_path, xml, Q)
    blend = tmp_path / "probe.blend"
    bl("-P", apply_script, "--", str(rig), str(src), str(blend), "--work", str(tmp_path / "work"), *extra)
    sp = tmp_path / "screen.json"
    (tmp_path / "frames.json").write_text(json.dumps([10, 11, 12, 13]), encoding="utf-8")
    bl("-P", str(PROBES / "screen_probe.py"), "--", "shoulder", str(tmp_path / "frames.json"), str(sp), blend=blend)
    head = json.loads((tmp_path / "work" / "plan.json").read_text(encoding="utf-8"))
    return json.loads(sp.read_text(encoding="utf-8")), head


def _influences(bl, tmp_path):
    """``{bone: [influence or None]}`` of the scene probe of ``probe.blend``: the key is written only when not 1."""
    out = tmp_path / "scene.json"
    bl("-P", str(PROBES / "scene_probe_run.py"), "--", str(BRIDGE), str(out), blend=tmp_path / "probe.blend")
    bones = [b for a in json.loads(out.read_text(encoding="utf-8"))["armatures"] for b in a["bones"]]
    return {b["name"]: [c.get("influence") for c in b["constraints"] if c["name"] == "mujoco_range"]
            for b in bones if b["name"] != "root"}, bones


def test_keep_shows_the_recorded_value_on_screen_and_records_the_choice(bl, tmp_path, apply_script):
    """Range +-2, clip value 3.0: written 3.0, shown on screen 3.0 (the rig's range limit does not act), IP03 kept."""
    scr, head = _apply(bl, tmp_path, apply_script, "--joint-range", "keep")
    record("joint_range_keep_pm2_value_3.0", {"written": [s["stored"] for s in scr], "screen": [s["screen"] for s in scr]})
    np.testing.assert_allclose([s["stored"] for s in scr], 3.0, atol=1e-6)
    np.testing.assert_allclose([s["screen"] for s in scr], 3.0, atol=1e-5)
    assert head["props"]["joint_range"] == "keep" and head["props"]["kept_out_of_range"]["shoulder"] == 4
    gates = json.loads((tmp_path / "work" / "plan_gates.json").read_text(encoding="utf-8"))["gates"]
    ip03 = next(g for g in gates if g["id"] == "IP03")
    assert ip03["name"] == "joint range kept out-of-range" and ip03["status"] == "WARN"
    assert "kept_out_of_range" in ip03["detail"] and "clamped" not in ip03["detail"]
    # the scene probe tells a keep scene from a clamp scene: the limit is on every hinge bone but does not act
    infl, bones = _influences(bl, tmp_path)
    assert infl and all(v == [0.0] for v in infl.values()), infl
    assert all(b["range_rad"] is not None for b in bones if b["name"] != "root"), "the range is still readable"


def test_clamp_stays_the_default_and_still_clamps(bl, tmp_path, apply_script):
    scr, head = _apply(bl, tmp_path, apply_script)
    np.testing.assert_allclose([s["stored"] for s in scr], 2.0, atol=1e-6)
    np.testing.assert_allclose([s["screen"] for s in scr], 2.0, atol=1e-5)
    assert "joint_range" not in head["props"] and head["props"]["clamped_at_import"]["shoulder"] == 4


def test_clamp_scene_leaves_the_range_limit_acting(bl, tmp_path, apply_script):
    _apply(bl, tmp_path, apply_script)
    infl, _ = _influences(bl, tmp_path)
    assert infl and all(v == [None] for v in infl.values()), "influence 1 is not written: a default scene is unchanged"


@pytest.mark.parametrize("extra,message", [(("--joint-range", "Keep"), "not clamp or keep"),
                                           (("--joint-range", "none"), "not clamp or keep"),
                                           (("--joint-range", "keep", "--mode", "adaptive"), "needs mode='dense'")])
def test_a_bad_joint_range_is_refused_never_silently_clamped(bl, tmp_path, apply_script, extra, message):
    xml = toy_model.xml()
    _, rig, src = _make(tmp_path, xml, _motion(load_model(xml)))
    blend = tmp_path / "probe.blend"
    r = bl("-P", apply_script, "--", str(rig), str(src), str(blend), "--work", str(tmp_path / "work"), *extra,
           check=False)
    assert r.returncode == 1 and message in r.stderr, (r.returncode, r.stderr[-800:])
    assert not blend.exists() and not (tmp_path / "work" / "plan.json").exists(), "nothing was planned or saved"


def test_export_refuses_a_keep_scene_up_front_with_its_own_exit_code(bl, tmp_path, apply_script, export_script):
    _apply(bl, tmp_path, apply_script, "--joint-range", "keep")
    out = tmp_path / "out"
    r = bl("-P", export_script, "--", str(out), "probe", blend=tmp_path / "probe.blend", check=False)
    assert r.returncode == 5, (r.returncode, r.stderr[-800:])
    assert "does not support" in r.stderr and "'keep'" in r.stderr
    assert not (out / "probe.npz").exists()
    # the same export of a default scene works
    tmp2 = tmp_path / "default"
    tmp2.mkdir()
    _apply(bl, tmp2, apply_script)
    r = bl("-P", export_script, "--", str(tmp2 / "out"), "probe", blend=tmp2 / "probe.blend", check=False)
    assert r.returncode == 0, r.stderr[-800:]
