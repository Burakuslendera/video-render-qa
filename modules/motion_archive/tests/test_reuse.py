"""Unit and contract tests for motion_archive.reuse (A2.13 and every validation/math branch)."""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import numpy as np
import pytest

from motion_archive.errors import EXIT_USAGE, UsageError
from motion_archive.ids import HEX64_RE, find_floats
from motion_archive.l1 import load_l1, write_l1
from motion_archive.reuse import (
    DEFAULT_FPS,
    RATE_HZ,
    READY_POSES,
    SCHEMA,
    compute_descriptors,
    compute_descriptors_numeric,
    compute_loop,
    compute_pose,
    compute_reuse,
    extract_contacts,
    pose_key,
    quat_angle,
    quat_rotate_vec,
    quat_yaw,
    rotate_z_inv,
    validate_reuse,
)

MODEL_SHA = "c" * 64


def _quat_from_zyx(yaw: float = 0.0, pitch: float = 0.0, roll: float = 0.0) -> np.ndarray:
    cy, sy = math.cos(0.5 * yaw), math.sin(0.5 * yaw)
    cp, sp = math.cos(0.5 * pitch), math.sin(0.5 * pitch)
    cr, sr = math.cos(0.5 * roll), math.sin(0.5 * roll)
    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    return np.array([w, x, y, z], dtype=np.float64)


def _quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = (float(c) for c in q / np.linalg.norm(q))
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _rot_z(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _make_arrays(
    *,
    n: int = 12,
    nj: int = 2,
    t_tick: np.ndarray | None = None,
    with_contacts: bool = False,
) -> dict[str, np.ndarray]:
    t = np.arange(n, dtype=np.int64) if t_tick is None else np.asarray(t_tick, dtype=np.int64)
    nq = 7 + nj
    nv = nq - 1
    qpos = np.zeros((n, nq), dtype=np.float64)
    qpos[:, 0] = np.linspace(0.0, 1.0, n)
    qpos[:, 1] = 0.0
    qpos[:, 2] = 0.85 + 0.1 * np.sin(np.linspace(0.0, math.pi, n))
    qpos[:, 3] = 1.0
    if nj > 0:
        for j in range(nj):
            qpos[:, 7 + j] = 0.2 * (j + 1)
    qvel = np.zeros((n, nv), dtype=np.float64)
    qvel[:, 0] = 1.5
    qvel[:, 1] = -0.25
    qvel[:, 2] = 0.1
    out: dict[str, np.ndarray] = {"t_tick": t, "qpos": qpos, "qvel": qvel}
    if with_contacts:
        cf = np.zeros((n, 2), dtype=np.bool_)
        cf[0:3, 0] = True
        cf[5:6, 0] = True
        cf[n - 2 : n, 1] = True
        out["contact_flags"] = cf
        out["contact_names"] = np.array(["foot_l", "foot_r"], dtype="<U32")
    return out


# ---------------------------------------------------------------- Contacts


def test_contacts_hand_computed_runs_and_gaps() -> None:
    # Include a tick gap between tick 5 and tick 8 so a contiguous-index run splits across the gap.
    t_tick = np.array([0, 1, 2, 3, 4, 5, 8, 9, 10, 11], dtype=np.int64)
    cf = np.zeros((len(t_tick), 3), dtype=np.bool_)
    # foot_l: single-tick run at tick 1, run across gap (ticks 4, 5 | 8, 9), run reaching last sample (tick 11)
    cf[[1, 4, 5, 6, 7, 9], 0] = True
    # foot_r: run at start [0, 2) and end [10, 12)
    cf[[0, 1, 8, 9], 1] = True
    # hand_l: all-False channel
    names = np.array(["foot_l", "foot_r", "hand_l"], dtype="<U32")

    contacts = extract_contacts(t_tick, cf, names)
    assert contacts == {
        "foot_l": [[1, 2], [4, 6], [8, 10], [11, 12]],
        "foot_r": [[0, 2], [10, 12]],
        "hand_l": [],
    }


def test_contacts_none_object_names_and_errors() -> None:
    t = np.arange(5, dtype=np.int64)
    assert extract_contacts(t, None, None) == {}

    # Object array of strings is accepted by extract_contacts
    cf = np.array([[True], [False], [True], [True], [False]], dtype=np.bool_)
    cn_obj = np.array(["foot_l"], dtype=object)
    assert extract_contacts(t, cf, cn_obj) == {"foot_l": [[0, 1], [2, 4]]}

    # Unpaired contacts -> UsageError (exit 2)
    for pair in ((cf, None), (None, np.array(["foot_l"], dtype="<U32"))):
        with pytest.raises(UsageError) as exc:
            extract_contacts(t, pair[0], pair[1])
        assert exc.value.code == EXIT_USAGE

    # Bad contact_flags / contact_names / t_tick
    bad_calls = [
        (t, cf.astype(np.int8), np.array(["foot_l"], dtype="<U32")),
        (t, cf[:, 0], np.array(["foot_l"], dtype="<U32")),
        (t, cf[:-1], np.array(["foot_l"], dtype="<U32")),
        (t, cf, np.array(["foot_l", "foot_r"], dtype="<U32")),
        (t, cf, np.array([123], dtype=np.int64)),
        (t, cf, np.array([123], dtype=object)),
        (t, cf, np.array([""], dtype="<U32")),
        (t, np.zeros((5, 2), dtype=np.bool_), np.array(["foot_l", "foot_l"], dtype="<U32")),
        (np.array([0, 2, 2, 3, 4], dtype=np.int64), None, None),
        (np.array([0.0, 1.0], dtype=np.float64), None, None),
        (np.array([], dtype=np.int64), None, None),
    ]
    for tt, cflags, cnames in bad_calls:
        with pytest.raises(UsageError) as exc:
            extract_contacts(tt, cflags, cnames)
        assert exc.value.code == EXIT_USAGE


# ---------------------------------------------------------------- Loop


def test_loop_periodic_antipodal_translation_rotation_hinge() -> None:
    # Exact periodic clip
    q = np.zeros((5, 9), dtype=np.float64)
    q[:, 0:3] = [1.0, -2.0, 0.9]
    q[:, 3:7] = _quat_from_zyx(yaw=0.4, pitch=-0.2, roll=0.1)
    q[:, 7:9] = [0.3, -0.5]
    q[2, 0] = 2.0  # middle frame differs, endpoints identical

    lp = compute_loop(q, 0, -1)
    assert lp["pos_err_m"] < 1e-9
    assert lp["rot_err_rad"] < 1e-9
    assert lp["loopable"] is True

    # Antipodal equivalent quaternion (-q at end)
    q_anti = q.copy()
    q_anti[-1, 3:7] = -q_anti[0, 3:7]
    lp_anti = compute_loop(q_anti, 0, 4)
    assert lp_anti["pos_err_m"] < 1e-9
    assert lp_anti["rot_err_rad"] < 1e-9
    assert lp_anti["loopable"] is True

    # Translating clip: exact 3-4-0 -> 0.5 m
    q_trans = q.copy()
    q_trans[-1, 0:3] = q_trans[0, 0:3] + np.array([0.3, 0.4, 0.0])
    lp_trans = compute_loop(q_trans, 0, -1)
    assert lp_trans["pos_err_m"] == pytest.approx(0.5, abs=1e-12)
    assert lp_trans["rot_err_rad"] < 1e-9
    assert lp_trans["loopable"] is False

    # Rotated end root by pi/3 around Z
    q_rot = q.copy()
    q_rot[0, 3:7] = _quat_from_zyx(yaw=0.0)
    q_rot[-1, 3:7] = _quat_from_zyx(yaw=math.pi / 3.0)
    lp_rot = compute_loop(q_rot, 0, -1)
    assert lp_rot["rot_err_rad"] == pytest.approx(math.pi / 3.0, abs=1e-12)
    assert lp_rot["loopable"] is False

    # 180-degree rotation
    assert quat_angle(_quat_from_zyx(yaw=0.0), _quat_from_zyx(yaw=math.pi)) == pytest.approx(math.pi, abs=1e-12)

    # Shifted hinge beyond tolerance makes loopable False even with zero pos/rot error
    q_hinge = q.copy()
    q_hinge[-1, 8] = q_hinge[0, 8] + 0.15
    lp_hinge = compute_loop(q_hinge, 0, -1, hinge_tol_rad=0.1)
    assert lp_hinge["pos_err_m"] == 0.0
    assert lp_hinge["rot_err_rad"] == 0.0
    assert lp_hinge["loopable"] is False
    assert compute_loop(q_hinge, 0, -1, hinge_tol_rad=0.2)["loopable"] is True

    # nq == 7 (no hinges) works cleanly
    lp_nq7 = compute_loop(q[:, :7], 0, -1)
    assert lp_nq7["loopable"] is True


def test_loop_invalid_arguments_raise_usage_error() -> None:
    q = np.zeros((3, 7), dtype=np.float64)
    q[:, 3] = 1.0
    for kwargs in (
        {"pos_tol_m": -0.01},
        {"rot_tol_rad": float("nan")},
        {"hinge_tol_rad": True},
    ):
        with pytest.raises(UsageError) as exc:
            compute_loop(q, 0, -1, **kwargs)
        assert exc.value.code == EXIT_USAGE

    with pytest.raises(UsageError):
        compute_loop(q, 0, 5)
    with pytest.raises(UsageError):
        compute_loop(q, True, 1)  # type: ignore[arg-type]
    with pytest.raises(UsageError):
        compute_loop(np.zeros((3, 6), dtype=np.float64), 0, 1)
    q_nan = q.copy()
    q_nan[1, 0] = np.nan
    with pytest.raises(UsageError):
        compute_loop(q_nan, 0, 1)


# ---------------------------------------------------------------- Poses & Math Helpers


def test_poses_yaw_vel_angvel_and_pose_key() -> None:
    # Yaw special values and sign invariance (q vs -q)
    for expected in (0.0, 0.5 * math.pi, -0.5 * math.pi, math.pi, 0.73, -1.25):
        q = _quat_from_zyx(yaw=expected)
        got = quat_yaw(q)
        assert -math.pi < got <= math.pi
        assert got == pytest.approx(expected, abs=1e-12)
        assert quat_yaw(-q) == pytest.approx(got, abs=1e-12)

    # -pi wraps to +pi
    assert quat_yaw(_quat_from_zyx(yaw=-math.pi)) == pytest.approx(math.pi, abs=1e-12)

    # 90 deg yaw maps world +Y velocity to local +X velocity
    t = np.array([10, 11], dtype=np.int64)
    qpos = np.zeros((2, 9), dtype=np.float64)
    qvel = np.zeros((2, 8), dtype=np.float64)

    qpos[0, 0:3] = [0.0, 0.0, 1.25]
    qpos[0, 3:7] = _quat_from_zyx(yaw=0.5 * math.pi)
    qpos[0, 7:9] = [0.5, -0.25]
    qvel[0, 0:3] = [0.0, 2.5, 0.3]  # world +Y -> local +X
    qvel[0, 3:6] = [0.0, 0.0, 1.0]

    # Sample 1: non-zero pitch, roll, AND yaw to test R_z(-yaw) @ R(q) @ w_body rigorously
    yaw1, pitch1, roll1 = 0.85, -0.35, 0.42
    q1 = _quat_from_zyx(yaw=yaw1, pitch=pitch1, roll=roll1)
    w_body1 = np.array([0.7, -1.1, 0.45], dtype=np.float64)
    v_world1 = np.array([1.2, -0.8, 0.6], dtype=np.float64)

    qpos[1, 0:3] = [0.5, -0.5, -0.0]  # -0.0 height cleaned to +0.0
    qpos[1, 3:7] = q1
    qpos[1, 7:9] = [0.1, 0.2]
    qvel[1, 0:3] = v_world1
    qvel[1, 3:6] = w_body1

    p0 = compute_pose(t, qpos, qvel, 0)
    assert p0["tick"] == 10
    assert p0["root_height_m"] == pytest.approx(1.25, abs=1e-12)
    assert p0["root_yaw_rad"] == pytest.approx(0.5 * math.pi, abs=1e-12)
    assert p0["root_vel_local"] == pytest.approx([2.5, 0.0, 0.3], abs=1e-12)
    assert HEX64_RE.fullmatch(p0["pose_key"])

    p1 = compute_pose(t, qpos, qvel, -1)
    assert p1["tick"] == 11
    assert p1["root_height_m"] == 0.0 and not math.copysign(1.0, p1["root_height_m"]) < 0
    assert p1["root_yaw_rad"] == pytest.approx(yaw1, abs=1e-12)

    expected_vel_local = _rot_z(-yaw1) @ v_world1
    expected_angvel_world = _quat_to_rotmat(q1) @ w_body1
    expected_angvel_local = _rot_z(-yaw1) @ expected_angvel_world
    assert p1["root_vel_local"] == pytest.approx(expected_vel_local.tolist(), abs=1e-12)
    assert p1["root_angvel_local"] == pytest.approx(expected_angvel_local.tolist(), abs=1e-12)

    # Confirm sign invariance on q1 vs -q1 for pose computation
    qpos_neg = qpos.copy()
    qpos_neg[1, 3:7] = -q1
    p1_neg = compute_pose(t, qpos_neg, qvel, 1)
    assert p1_neg["root_yaw_rad"] == pytest.approx(p1["root_yaw_rad"], abs=1e-12)
    assert p1_neg["root_angvel_local"] == pytest.approx(p1["root_angvel_local"], abs=1e-12)

    # Verify quat_rotate_vec and rotate_z_inv directly
    assert quat_rotate_vec(q1, w_body1) == pytest.approx(expected_angvel_world, abs=1e-12)
    assert rotate_z_inv(v_world1, yaw1) == pytest.approx(expected_vel_local, abs=1e-12)


def test_pose_key_quantization_rounding_neg_zero_and_empty() -> None:
    k_base = pose_key(np.array([0.50000, -0.25000]))
    k_tiny = pose_key(np.array([0.50001, -0.25001]))
    k_diff = pose_key(np.array([0.50200, -0.25000]))
    assert k_base == k_tiny
    assert k_diff != k_base
    assert HEX64_RE.fullmatch(k_base)

    # -0.0 == +0.0
    assert pose_key(np.array([-0.0, 0.0])) == pose_key(np.array([0.0, -0.0]))

    # nq == 7 -> empty hinge vector
    k_empty = pose_key(np.array([], dtype=np.float64))
    assert HEX64_RE.fullmatch(k_empty)

    # Invalid hinges / math helper errors
    with pytest.raises(UsageError):
        pose_key(np.zeros((2, 2)))
    with pytest.raises(UsageError):
        pose_key(np.array([0.0, np.nan]))
    with pytest.raises(UsageError):
        quat_yaw(np.zeros(4))
    with pytest.raises(UsageError):
        quat_yaw(np.ones(3))
    with pytest.raises(UsageError):
        rotate_z_inv(np.ones(3), float("inf"))
    with pytest.raises(UsageError):
        rotate_z_inv(np.ones(3), True)  # type: ignore[arg-type]
    with pytest.raises(UsageError):
        rotate_z_inv(np.ones(2), 0.0)


# ---------------------------------------------------------------- Descriptors & Windowing


def test_descriptors_hand_calculated_exact_repr_and_windowing(tmp_path: Path) -> None:
    # Build a 6-sample clip with ticks [100, 101, 102, 103, 104, 105]
    t = np.array([100, 101, 102, 103, 104, 105], dtype=np.int64)
    qpos = np.zeros((6, 9), dtype=np.float64)
    qvel = np.zeros((6, 8), dtype=np.float64)

    qpos[:, 0] = [0.0, 0.1, 0.4, 0.9, 1.2, 1.5]
    qpos[:, 1] = [0.0, 0.0, 0.0, 0.0, 0.0, 2.0]
    qpos[:, 2] = [0.8, 1.1, 1.6, 1.3, 0.9, 0.85]
    # Sample 5 has 90 deg yaw; earlier samples have 0 deg yaw
    qpos[:5, 3] = 1.0
    qpos[5, 3:7] = _quat_from_zyx(yaw=0.5 * math.pi)
    qpos[:, 7:9] = [[0.0, 0.0], [0.1, 0.2], [0.2, 0.3], [0.3, 0.4], [0.4, 0.5], [0.6, 0.8]]

    # Velocities: sample 2 has peak speed = 5.0 (3-4-0)
    qvel[2, 0:3] = [3.0, 4.0, 0.0]
    # Sample 5 has world vel [0.0, 2.0, -0.5]; at yaw=+pi/2 -> local [2.0, 0.0, -0.5]
    qvel[5, 0:3] = [0.0, 2.0, -0.5]
    # Sample 4 has world vel [1.0, -0.25, 0.0] at yaw=0 -> local [1.0, -0.25, 0.0]
    qvel[4, 0:3] = [1.0, -0.25, 0.0]

    cf = np.zeros((6, 2), dtype=np.bool_)
    cf[[0, 1, 4], 0] = True     # foot_l: [100, 102), [104, 105) -> 2 intervals
    cf[[2, 3], 1] = True        # foot_r: [102, 104) -> 1 interval
    cn = np.array(["foot_l", "foot_r"], dtype="<U32")

    p_l1 = tmp_path / "desc.npz"
    write_l1(
        p_l1,
        t_tick=t,
        qpos=qpos,
        qvel=qvel,
        contact_flags=cf,
        contact_names=cn,
        model_sha256=MODEL_SHA,
        joint_names=["j0", "j1"],
    )
    info = load_l1(p_l1)

    desc = compute_descriptors(info)
    desc_num = compute_descriptors_numeric(info)
    assert set(desc) == {
        "duration_s",
        "root_displacement_m",
        "peak_root_height_m",
        "peak_root_speed_mps",
        "contact_count",
        "end_root_height_m",
        "end_local_vx_mps",
        "end_local_vy_mps",
        "end_local_vz_mps",
        "end_hinge_norm_rad",
    }
    for k, v in desc.items():
        assert isinstance(v, str)
        assert v == repr(float(v))
        assert v != "-0.0"
        assert float(v) == desc_num[k]

    expected_disp = math.sqrt(1.5**2 + 2.0**2 + (0.85 - 0.8) ** 2)
    assert float(desc["duration_s"]) == pytest.approx(5.0 / RATE_HZ, abs=1e-12)
    assert float(desc["root_displacement_m"]) == pytest.approx(expected_disp, abs=1e-12)
    assert float(desc["peak_root_height_m"]) == pytest.approx(1.6, abs=1e-12)
    assert float(desc["peak_root_speed_mps"]) == pytest.approx(5.0, abs=1e-12)
    assert float(desc["contact_count"]) == 3.0
    assert float(desc["end_root_height_m"]) == pytest.approx(0.85, abs=1e-12)
    assert float(desc["end_local_vx_mps"]) == pytest.approx(2.0, abs=1e-12)
    assert float(desc["end_local_vy_mps"]) == pytest.approx(0.0, abs=1e-12)
    assert float(desc["end_local_vz_mps"]) == pytest.approx(-0.5, abs=1e-12)
    assert float(desc["end_hinge_norm_rad"]) == pytest.approx(1.0, abs=1e-12)

    # Windowed [101, 105) -> samples at ticks 101, 102, 103, 104
    doc_win = compute_reuse(info, in_tick=101, out_tick=105)
    assert doc_win["in_tick"] == 101
    assert doc_win["out_tick"] == 105
    assert doc_win["poses"]["start"]["tick"] == 101
    assert doc_win["poses"]["end"]["tick"] == 104
    assert doc_win["contacts"] == {"foot_l": [[101, 102], [104, 105]], "foot_r": [[102, 104]]}
    assert float(doc_win["descriptors"]["duration_s"]) == pytest.approx(3.0 / RATE_HZ, abs=1e-12)
    expected_win_disp = math.sqrt((1.2 - 0.1) ** 2 + (0.9 - 1.1) ** 2)
    assert float(doc_win["descriptors"]["root_displacement_m"]) == pytest.approx(expected_win_disp, abs=1e-12)
    assert float(doc_win["descriptors"]["end_local_vx_mps"]) == pytest.approx(1.0, abs=1e-12)
    assert float(doc_win["descriptors"]["end_local_vy_mps"]) == pytest.approx(-0.25, abs=1e-12)
    assert validate_reuse(doc_win) == []

    # nq == 7 -> end_hinge_norm_rad == "0.0"
    arr_nq7 = _make_arrays(n=4, nj=0)
    assert compute_descriptors(arr_nq7)["end_hinge_norm_rad"] == "0.0"


def test_slice_l1_error_branches() -> None:
    arrs = _make_arrays(n=6, nj=1, with_contacts=True)

    # Invalid l1 container or missing keys
    with pytest.raises(UsageError):
        compute_descriptors("not_l1")
    with pytest.raises(UsageError):
        compute_descriptors({"t_tick": arrs["t_tick"], "qpos": arrs["qpos"]})
    # Unpaired contacts
    with pytest.raises(UsageError):
        compute_descriptors({k: v for k, v in arrs.items() if k != "contact_names"})
    # Bad window bounds
    for kw in (
        {"in_tick": 3, "out_tick": 3},
        {"in_tick": 4, "out_tick": 2},
        {"in_tick": -1, "out_tick": 5},
        {"in_tick": 0, "out_tick": 7},
        {"in_tick": 2, "out_tick": 3},  # only 1 sample
        {"in_tick": True, "out_tick": 5},
    ):
        with pytest.raises(UsageError) as exc:
            compute_reuse(arrs, **kw)  # type: ignore[arg-type]
        assert exc.value.code == EXIT_USAGE


# ---------------------------------------------------------------- Ready poses, default_fps, mm_features, JSON round-trip


def test_compute_reuse_ready_poses_fps_mm_features_and_json_round_trip() -> None:
    arrs = _make_arrays(n=10, nj=2, with_contacts=True)
    all_ready = [{"label": lbl, "tick": idx} for idx, lbl in enumerate(READY_POSES)]
    assert len(all_ready) == 6

    doc = compute_reuse(
        arrs,
        ready_poses=all_ready,
        default_fps={"num": 60, "den": 1},
        mm_features={"stride_m": "0.45", "version": 1},
    )
    assert doc["schema"] == SCHEMA
    assert doc["default_fps"] == {"num": 60, "den": 1}
    assert doc["ready_poses"] == all_ready
    assert doc["mm_features"] == {"stride_m": "0.45", "version": 1}
    for v in doc["descriptors"].values():
        assert isinstance(v, str)
        assert v == repr(float(v))
        assert v != "-0.0"

    # JSON round-trip must pass validate_reuse cleanly
    round_tripped = json.loads(json.dumps(doc))
    assert validate_reuse(round_tripped) == []

    # Defaults check
    doc_default = compute_reuse(arrs)
    assert doc_default["default_fps"] == DEFAULT_FPS
    assert doc_default["ready_poses"] == []
    assert doc_default["mm_features"] is None
    assert validate_reuse(json.loads(json.dumps(doc_default))) == []


def test_compute_reuse_invalid_ready_poses_fps_mm_features() -> None:
    arrs = _make_arrays(n=6, nj=1)

    bad_ready_cases = [
        "stand_ready",
        {"label": "stand_ready", "tick": 0},
        ["not_a_dict"],
        [{"label": "stand_ready"}],
        [{"label": "stand_ready", "tick": 0, "extra": 1}],
        [{"label": "invalid_pose", "tick": 0}],
        [{"label": "stand_ready", "tick": -1}],
        [{"label": "stand_ready", "tick": 6}],   # == out_tick (half-open)
        [{"label": "stand_ready", "tick": True}],
    ]
    for rp in bad_ready_cases:
        with pytest.raises(UsageError) as exc:
            compute_reuse(arrs, ready_poses=rp)  # type: ignore[arg-type]
        assert exc.value.code == EXIT_USAGE

    bad_fps_cases = [
        "30",
        {"num": 30},
        {"num": 30, "den": 1, "extra": 2},
        {"num": 0, "den": 1},
        {"num": 30, "den": 0},
        {"num": -30, "den": 1},
        {"num": True, "den": 1},
        {"num": 30, "den": False},
    ]
    for fps in bad_fps_cases:
        with pytest.raises(UsageError) as exc:
            compute_reuse(arrs, default_fps=fps)  # type: ignore[arg-type]
        assert exc.value.code == EXIT_USAGE

    for bad_mm in ([1, 2], "bad", 42):
        with pytest.raises(UsageError) as exc:
            compute_reuse(arrs, mm_features=bad_mm)  # type: ignore[arg-type]
        assert exc.value.code == EXIT_USAGE


# ---------------------------------------------------------------- validate_reuse negative tests


def _valid_reuse_doc() -> dict:
    arrs = _make_arrays(n=10, nj=2, with_contacts=True)
    return compute_reuse(
        arrs,
        ready_poses=[{"label": "stand_ready", "tick": 0}],
        mm_features={"kind": "test"},
    )


def test_validate_reuse_non_mapping_root() -> None:
    for bad in (None, [], "reuse/1", 123):
        errs = validate_reuse(bad)
        assert errs


@pytest.mark.parametrize(
    ("name", "mutator"),
    [
        ("unknown_top_key", lambda d: d.update({"extra": 1})),
        ("missing_top_key", lambda d: d.pop("descriptors")),
        ("wrong_schema", lambda d: d.update({"schema": "reuse/2"})),
        ("in_tick_bool", lambda d: d.update({"in_tick": False})),
        ("out_tick_float", lambda d: d.update({"out_tick": 10.0})),
        ("in_eq_out", lambda d: d.update({"in_tick": 5, "out_tick": 5})),
        ("in_gt_out", lambda d: d.update({"in_tick": 8, "out_tick": 5})),
        ("poses_not_obj", lambda d: d.update({"poses": []})),
        ("poses_missing_end", lambda d: d["poses"].pop("end")),
        ("poses_extra_key", lambda d: d["poses"].update({"mid": d["poses"]["start"]})),
        ("pose_not_obj", lambda d: d["poses"].update({"start": 1})),
        ("pose_missing_key", lambda d: d["poses"]["start"].pop("pose_key")),
        ("pose_tick_bool", lambda d: d["poses"]["start"].update({"tick": False})),
        ("pose_tick_out_of_range", lambda d: d["poses"]["end"].update({"tick": 10})),
        ("pose_end_le_start", lambda d: d["poses"]["end"].update({"tick": 0})),
        ("pose_height_nan", lambda d: d["poses"]["start"].update({"root_height_m": float("nan")})),
        ("pose_height_bool", lambda d: d["poses"]["start"].update({"root_height_m": True})),
        ("pose_yaw_out_of_range", lambda d: d["poses"]["start"].update({"root_yaw_rad": 4.0})),
        ("pose_vel_wrong_len", lambda d: d["poses"]["start"].update({"root_vel_local": [0.0, 0.0]})),
        ("pose_vel_non_finite", lambda d: d["poses"]["start"].update({"root_vel_local": [0.0, float("inf"), 0.0]})),
        ("pose_angvel_not_list", lambda d: d["poses"]["end"].update({"root_angvel_local": (0.0, 0.0, 0.0)})),
        ("pose_key_short", lambda d: d["poses"]["start"].update({"pose_key": "a" * 63})),
        ("pose_key_upper", lambda d: d["poses"]["start"].update({"pose_key": "A" * 64})),
        ("contacts_not_obj", lambda d: d.update({"contacts": []})),
        ("contacts_empty_channel", lambda d: d["contacts"].update({"": [[0, 1]]})),
        ("contacts_not_list", lambda d: d["contacts"].update({"foot_l": "bad"})),
        ("contacts_bad_pair_len", lambda d: d["contacts"].update({"foot_l": [[0, 1, 2]]})),
        ("contacts_bool_bound", lambda d: d["contacts"].update({"foot_l": [[False, 2]]})),
        ("contacts_start_ge_end", lambda d: d["contacts"].update({"foot_l": [[3, 3]]})),
        ("contacts_out_of_bounds", lambda d: d["contacts"].update({"foot_l": [[0, 11]]})),
        ("contacts_overlapping", lambda d: d["contacts"].update({"foot_l": [[0, 4], [3, 6]]})),
        ("contacts_unordered", lambda d: d["contacts"].update({"foot_l": [[5, 7], [1, 3]]})),
        ("ready_poses_not_list", lambda d: d.update({"ready_poses": {}})),
        ("ready_pose_not_obj", lambda d: d.update({"ready_poses": ["stand_ready"]})),
        ("ready_pose_extra_key", lambda d: d.update({"ready_poses": [{"label": "stand_ready", "tick": 0, "x": 1}]})),
        ("ready_pose_bad_label", lambda d: d.update({"ready_poses": [{"label": "jump", "tick": 0}]})),
        ("ready_pose_tick_bool", lambda d: d.update({"ready_poses": [{"label": "stand_ready", "tick": True}]})),
        ("ready_pose_tick_oob", lambda d: d.update({"ready_poses": [{"label": "stand_ready", "tick": 10}]})),
        ("loop_not_obj", lambda d: d.update({"loop": []})),
        ("loop_missing_key", lambda d: d["loop"].pop("rot_err_rad")),
        ("loop_loopable_int", lambda d: d["loop"].update({"loopable": 1})),
        ("loop_pos_err_neg", lambda d: d["loop"].update({"pos_err_m": -0.01})),
        ("loop_pos_err_nan", lambda d: d["loop"].update({"pos_err_m": float("nan")})),
        ("loop_rot_err_gt_pi", lambda d: d["loop"].update({"rot_err_rad": 3.5})),
        ("loop_rot_err_neg", lambda d: d["loop"].update({"rot_err_rad": -0.1})),
        ("fps_not_obj", lambda d: d.update({"default_fps": [30, 1]})),
        ("fps_missing_den", lambda d: d["default_fps"].pop("den")),
        ("fps_zero_num", lambda d: d["default_fps"].update({"num": 0})),
        ("fps_bool_den", lambda d: d["default_fps"].update({"den": True})),
        ("desc_not_obj", lambda d: d.update({"descriptors": []})),
        ("desc_empty_key", lambda d: d["descriptors"].update({"": "0.0"})),
        ("desc_float_val", lambda d: d["descriptors"].update({"duration_s": 1.0})),
        ("desc_non_numeric_str", lambda d: d["descriptors"].update({"duration_s": "not_a_float"})),
        ("desc_non_repr_1_00", lambda d: d["descriptors"].update({"duration_s": "1.00"})),
        ("desc_non_repr_int_str", lambda d: d["descriptors"].update({"duration_s": "1"})),
        ("desc_nan_str", lambda d: d["descriptors"].update({"duration_s": "nan"})),
        ("desc_inf_str", lambda d: d["descriptors"].update({"duration_s": "inf"})),
        ("desc_neg_inf_str", lambda d: d["descriptors"].update({"duration_s": "-inf"})),
        ("mm_features_bad_type", lambda d: d.update({"mm_features": [1, 2, 3]})),
    ],
)
def test_validate_reuse_rejects_invalid_documents(name: str, mutator) -> None:
    doc = copy.deepcopy(_valid_reuse_doc())
    assert validate_reuse(doc) == []
    mutator(doc)
    errs = validate_reuse(doc)
    assert isinstance(errs, list) and len(errs) >= 1, f"expected errors for case {name}"


# ---------------------------------------------------------------- hashed JSON carries no floats (contract 4.2)


def test_compute_reuse_is_float_free_so_it_can_ride_in_an_annotate_event() -> None:
    doc = compute_reuse(_make_arrays(n=10, nj=2, with_contacts=True))
    assert find_floats(doc) == []
    pose = doc["poses"]["start"]
    for key in ("root_height_m", "root_yaw_rad"):
        assert pose[key] == repr(float(pose[key]))
    assert all(v == repr(float(v)) for v in pose["root_vel_local"] + pose["root_angvel_local"])
    assert doc["loop"]["pos_err_m"] == repr(float(doc["loop"]["pos_err_m"]))
    assert doc["loop"]["rot_err_rad"] == repr(float(doc["loop"]["rot_err_rad"]))
    # values are still the measured ones
    assert float(pose["root_height_m"]) == pytest.approx(0.85)
    # canonical JSON accepts it and is stable
    from motion_archive.ids import canonical_json
    assert canonical_json(doc) == canonical_json(json.loads(json.dumps(doc)))


def test_compute_reuse_rejects_float_in_mm_features_and_validate_flags_floats() -> None:
    arrs = _make_arrays(n=6, nj=1)
    with pytest.raises(UsageError):
        compute_reuse(arrs, mm_features={"stride_m": 0.45})
    with pytest.raises(UsageError):
        compute_reuse(arrs, mm_features={"nested": [{"x": 1.5}]})
    doc = compute_reuse(arrs)
    assert validate_reuse(doc) == []
    bad = copy.deepcopy(doc)
    bad["mm_features"] = {"x": 0.5}
    assert any("mm_features" in e for e in validate_reuse(bad))
    for mut in (
        lambda d: d["poses"]["start"].update({"root_height_m": 0.85}),
        lambda d: d["poses"]["start"].update({"root_yaw_rad": "0.50"}),
        lambda d: d["loop"].update({"pos_err_m": 0.0}),
        lambda d: d["loop"].update({"rot_err_rad": "nan"}),
        lambda d: d["poses"]["end"].update({"root_vel_local": [0.0, 0.0, 0.0]}),
    ):
        d = copy.deepcopy(doc)
        mut(d)
        assert validate_reuse(d), "float or non-repr decimal must be rejected"
