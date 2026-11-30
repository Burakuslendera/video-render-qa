"""MuJoCo -> Blender -> MuJoCo round trip. Optional: needs Blender 5.x.

Blender is started through ``render_qa.blender_run`` (``blender-run``), which always passes
``-b --factory-startup -noaudio --python-exit-code 1`` and applies a timeout. Set RENDER_QA_BLENDER (or the older
PHYSANIM_BLENDER) to the Blender executable, or put ``blender`` on PATH; with no Blender, or without the
render-qa package (python/ in this repository), the tests are skipped; a configured but unusable Blender fails them.

The scripts under ``blender/`` are thin wrappers around the one implementation in ``modules/mjbx/blender``
(package D5); they need the ``mjbx-blender`` executable (``MJBX_BLENDER_BIN``, ``cargo build -p mjbx-blender``).
When a Blender is configured and the executable is not, the tests fail instead of skipping.
"""
import json
import os
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")
_CONFIGURED = os.environ.get("RENDER_QA_BLENDER") or os.environ.get("PHYSANIM_BLENDER")
try:
    from render_qa import blender_run
except ImportError as e:
    if _CONFIGURED:      # a Blender was asked for: never skip the round trip silently
        pytest.fail(f"a Blender is configured but render_qa.blender_run cannot be imported ({e}); "
                    "install the dev group (it provides psutil)", pytrace=False)
    pytest.skip("render-qa package not importable", allow_module_level=True)

import toy_model  # noqa: E402
from helpers import pose_table  # noqa: E402
from physanim.clip import load_clip, save_clip, validate  # noqa: E402
from physanim.model import clip_from_qpos, dump_rig, load_model  # noqa: E402
from physanim.verify import verify  # noqa: E402

BLENDER = blender_run.resolve_blender()      # raises BlenderNotFound if a configured path is wrong: the tests fail
SCRIPTS = Path(__file__).resolve().parents[1] / "blender"
pytestmark = pytest.mark.skipif(not BLENDER, reason="Blender not found (set RENDER_QA_BLENDER)")
if BLENDER and not (os.environ.get("MJBX_BLENDER_BIN") and Path(os.environ["MJBX_BLENDER_BIN"]).is_file()):
    pytest.fail("a Blender is configured but MJBX_BLENDER_BIN does not name the mjbx-blender executable "
                "(cargo build -p mjbx-blender)", pytrace=False)


def blender(*args, blend=None):
    r = blender_run.run_blender(args, blend=blend, blender=BLENDER, timeout=300)
    assert r.exit_code == 0, f"exit {r.returncode} timed_out={r.timed_out} " + r.stdout[-2000:] + r.stderr[-2000:]
    return r.stdout


def motion(m, n=24):
    t = np.arange(n) / 30.0
    Q = pose_table(m, n, shoulder=np.linspace(-1.2, 1.4, n), spine=0.3 * np.sin(4 * t),
                   hip_pitch_r=0.5 * np.sin(5 * t), hip_roll_r=0.2 * t, knee_r=0.8 * t, ankle_l=-0.3 * t)
    Q[:, 0] = 0.4 * t
    Q[:, 2] += 0.05 * np.sin(6 * t)
    yaw = 1.5 * t
    Q[:, 3], Q[:, 4], Q[:, 6] = np.cos(yaw / 2), 0.05 * np.sin(yaw), np.sin(yaw / 2)
    Q[:, 3:7] /= np.linalg.norm(Q[:, 3:7], axis=1, keepdims=True)
    return Q


@pytest.mark.parametrize("ref", [0.0, 0.5])
def test_roundtrip(tmp_path, ref):
    """ref != 0: the shoulder rests at 0.5 rad and the spine at 0.3 rad (bone angle = q - qpos0)."""
    m = load_model(toy_model.xml(shoulder_joint_attrs=f'ref="{ref}"', spine_ref=0.6 * ref))
    rig = tmp_path / "rig.json"
    rig.write_text(json.dumps(dump_rig(m, source="toy")), encoding="utf-8")
    Q = motion(m)
    n = len(Q)
    left = np.arange(n) < 12
    src, _ = save_clip(tmp_path / "in" / "probe.npz",
                       clip_from_qpos(m, Q, 30.0, site="tip", contact_frame=9, foot_contact_left=left,
                                      foot_contact_right=~left), {"site": "tip"})
    blend = tmp_path / "probe.blend"
    out = blender("-P", str(SCRIPTS / "apply_clip.py"), "--", str(rig), str(src), str(blend))
    assert "applied" in out
    out = blender("-P", str(SCRIPTS / "export_clip.py"), "--", str(tmp_path / "out"), "probe", blend=blend)
    assert "exported probe 24 frames" in out
    clip = load_clip(tmp_path / "out" / "probe.npz")
    assert validate({k: v for k, v in clip.items() if not k.startswith("_")}) == []
    assert clip["_meta"]["site"] == "tip" and clip["_meta"]["clamped_samples"] == {}
    rep = verify(m, clip, keys={"qpos": Q.tolist()})
    assert rep["result"] == "PASS", rep
    assert rep["site_world_err_max_mm"] < 0.05       # Blender keys are float32
    np.testing.assert_array_equal(clip["foot_contact_left"], left)
    assert int(clip["contact_frame"]) == 9


def test_missing_joint_keeps_its_rest_value(tmp_path):
    m = load_model(toy_model.xml(shoulder_joint_attrs='ref="0.5"', spine_ref=0.3))
    rig = tmp_path / "rig.json"
    rig.write_text(json.dumps(dump_rig(m)), encoding="utf-8")
    Q = motion(m)
    c = clip_from_qpos(m, Q, 30.0, site="tip")
    del c["q_spine"]
    c.pop("qpos")
    c.pop("site_world")
    src, _ = save_clip(tmp_path / "in" / "probe.npz", c, {"site": "tip"})
    blend = tmp_path / "probe.blend"
    blender("-P", str(SCRIPTS / "apply_clip.py"), "--", str(rig), str(src), str(blend))
    blender("-P", str(SCRIPTS / "export_clip.py"), "--", str(tmp_path / "out"), "probe", blend=blend)
    out = load_clip(tmp_path / "out" / "probe.npz")
    np.testing.assert_allclose(out["q_spine"], 0.3, atol=1e-6)
    np.testing.assert_allclose(out["q_shoulder"], Q[:, m.joint("shoulder").qposadr[0]], atol=1e-5)


def _applied(tmp_path, n_left=12):
    """A rig .blend keyed with the 24-frame motion (frames 0..23), left foot flagged on frames < n_left,
    contact at frame 9 and a marker at frame 3."""
    m = load_model(toy_model.xml())
    rig = tmp_path / "rig.json"
    rig.write_text(json.dumps(dump_rig(m)), encoding="utf-8")
    Q = motion(m)
    n = len(Q)
    left = np.arange(n) < n_left
    keys, _ = save_clip(tmp_path / "in" / "probe.npz",
                        clip_from_qpos(m, Q, 30.0, site="tip", contact_frame=9, foot_contact_left=left,
                                       foot_contact_right=~left),
                        {"site": "tip", "markers": [{"frame": 3, "name": "k1"}]})
    blend = tmp_path / "probe.blend"
    blender("-P", str(SCRIPTS / "apply_clip.py"), "--", str(rig), str(keys), str(blend))
    return m, Q, left, blend


def _export_range(tmp_path, blend, f0, f1, *extra):
    expr = f"import bpy; s = bpy.context.scene; s.frame_start = {f0}; s.frame_end = {f1}"
    blender("--python-expr", expr, "-P", str(SCRIPTS / "export_clip.py"), "--", str(tmp_path / "out"), "probe",
            *extra, blend=blend)
    return load_clip(tmp_path / "out" / "probe.npz")


def test_export_offsets_frame_start_and_trimmed_end(tmp_path):
    m, Q, left, blend = _applied(tmp_path)
    clip = _export_range(tmp_path, blend, 2, 20)             # starts at 2, end trimmed from 23 to 20
    assert len(clip["t"]) == 19 and clip["t"][0] == 0
    np.testing.assert_array_equal(clip["foot_contact_left"], left[2:21])
    np.testing.assert_array_equal(clip["foot_contact_right"], ~left[2:21])
    assert int(clip["contact_frame"]) == 7
    assert clip["_meta"]["markers"] == [{"frame": 1, "name": "k1"}, {"frame": 7, "name": "contact"}]
    assert clip["_meta"]["foot_contact_padded"] == 0 and clip["_meta"]["scene_frame_start"] == 2
    np.testing.assert_allclose(clip["q_shoulder"], Q[2:21, m.joint("shoulder").qposadr[0]], atol=1e-5)
    rep = verify(m, clip)
    assert rep["result"] == "PASS", rep
    clip = _export_range(tmp_path, blend, 10, 20)            # contact frame 9 is before the range
    assert int(clip["contact_frame"]) == -1 and clip["_meta"]["contact_frame_outside_range"] is True
    assert np.isnan(clip["site_pos"]).all()


def test_export_pads_missing_flags(tmp_path):
    _, _, left, blend = _applied(tmp_path)
    clip = _export_range(tmp_path, blend, 0, 29)             # 6 frames past the stored flags
    assert len(clip["t"]) == 30
    np.testing.assert_array_equal(clip["foot_contact_left"][:24], left)
    assert not clip["foot_contact_left"][24:].any() and not clip["foot_contact_right"][24:].any()
    assert clip["_meta"]["foot_contact_padded"] == 6


def test_export_missing_site_fails(tmp_path):
    _, _, _, blend = _applied(tmp_path)
    r = blender_run.run_blender(["-P", str(SCRIPTS / "export_clip.py"), "--", str(tmp_path / "out"), "probe",
                                 "--site", "no_such_site"], blend=blend, blender=BLENDER, timeout=300)
    assert r.exit_code != 0 and not r.timed_out
    assert "no empty with mujoco_site = 'no_such_site'" in r.stdout + r.stderr
    assert not (tmp_path / "out" / "probe.npz").exists()
