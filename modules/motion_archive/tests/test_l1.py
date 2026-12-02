"""Unit and contract tests for motion_archive.l1, motion_archive.l1_min, and motion_digest (A2.1-A2.5, m5)."""
from __future__ import annotations

import json
import math
import zipfile
from pathlib import Path

import numpy as np
import pytest

from motion_archive import l1, l1_min
from motion_archive.errors import EXIT_USAGE, UsageError
from motion_archive.ids import DigestError, canonical_json, motion_digest, sha256_file
from motion_archive.l1 import (
    DIGEST_REV,
    FORMAT,
    RATE_HZ,
    REV,
    L1Info,
    L1Invalid,
    digest_l1,
    fix_quaternion_hemisphere,
    load_l1,
    validate_arrays,
    validate_l1,
    write_l1,
)

MODEL_SHA_A = "a" * 64
MODEL_SHA_B = "b" * 64


def _unit_quats(n: int, yaw_start: float = 0.0, yaw_step: float = 0.05) -> np.ndarray:
    angles = yaw_start + np.arange(n, dtype=np.float64) * yaw_step
    half = 0.5 * angles
    q = np.zeros((n, 4), dtype=np.float64)
    q[:, 0] = np.cos(half)
    q[:, 3] = np.sin(half)
    return q


def _make_clip_inputs(
    *,
    n: int = 12,
    nj: int = 3,
    qvel_dtype=np.float32,
    with_optional: bool = False,
    model_sha256: str = MODEL_SHA_A,
    synthetic: bool = True,
    tick_start: int = 0,
    tick_step: int = 1,
) -> dict:
    t_tick = np.arange(tick_start, tick_start + n * tick_step, tick_step, dtype=np.int64)
    nq = 7 + nj
    nv = nq - 1
    qpos = np.zeros((n, nq), dtype=np.float64)
    qpos[:, 0] = np.linspace(0.0, 0.5, n)
    qpos[:, 1] = np.linspace(-0.2, 0.2, n)
    qpos[:, 2] = 0.9 + 0.05 * np.sin(np.linspace(0.0, math.pi, n))
    qpos[:, 3:7] = _unit_quats(n)
    if nj > 0:
        for j in range(nj):
            qpos[:, 7 + j] = 0.1 * (j + 1) * np.sin(np.linspace(0.0, 2.0, n))
    qvel = np.linspace(-0.5, 0.5, n * nv, dtype=np.float64).reshape(n, nv).astype(qvel_dtype)
    joint_names = [f"joint_{j}" for j in range(nj)]
    out: dict = {
        "t_tick": t_tick,
        "qpos": qpos,
        "qvel": qvel,
        "model_sha256": model_sha256,
        "joint_names": joint_names,
        "synthetic": synthetic,
    }
    if with_optional:
        nu = max(nj, 2)
        out["ctrl"] = np.linspace(-1.0, 1.0, n * nu, dtype=np.float64).reshape(n, nu).astype(np.float32)
        out["act_force"] = np.linspace(-5.0, 5.0, n * nu, dtype=np.float64).reshape(n, nu).astype(np.float64)
        cf = np.zeros((n, 2), dtype=np.bool_)
        cf[1:5, 0] = True
        cf[6:10, 1] = True
        out["contact_flags"] = cf
        out["contact_names"] = np.array(["foot_l", "foot_r"], dtype="<U32")
    return out


def _make_header(
    *,
    nj: int = 3,
    model_sha256: str = MODEL_SHA_A,
    synthetic: bool = True,
    rate_hz: int = RATE_HZ,
) -> dict:
    return {
        "format": FORMAT,
        "rev": REV,
        "rate_hz": rate_hz,
        "joint_names": [f"joint_{j}" for j in range(nj)],
        "root": "free",
        "model_sha256": model_sha256,
        "synthetic": synthetic,
    }


def _make_raw_npz(path: Path, arrays: dict[str, np.ndarray], header: dict | None = None, *, compressed: bool = False) -> Path:
    members = dict(arrays)
    if header is not None:
        members["header_json"] = np.frombuffer(canonical_json(header), dtype=np.uint8).copy()
    saver = np.savez_compressed if compressed else np.savez
    with open(path, "wb") as f:
        saver(f, **members)
    return path


# ---------------------------------------------------------------- A2.1: round-trip and canonical zip layout


@pytest.mark.parametrize(
    ("label", "kwargs", "filename"),
    [
        ("minimal_f32", {"nj": 3, "qvel_dtype": np.float32, "with_optional": False}, "clip.npz"),
        ("minimal_f64", {"nj": 3, "qvel_dtype": np.float64, "with_optional": False}, "clip.npz"),
        ("full_optional", {"nj": 3, "qvel_dtype": np.float32, "with_optional": True}, "full.npz"),
        ("free_only_nq7", {"nj": 0, "qvel_dtype": np.float64, "with_optional": False}, "nq7.npz"),
        ("custom_ext", {"nj": 2, "qvel_dtype": np.float32, "with_optional": True}, "clip.l1bin"),
    ],
)
def test_a2_1_round_trip_sha256_and_zip_layout(tmp_path: Path, label: str, kwargs: dict, filename: str) -> None:
    clip = _make_clip_inputs(**kwargs)
    p1 = tmp_path / f"{label}_1_{filename}"
    p2 = tmp_path / f"{label}_2_{filename}"

    info1 = write_l1(p1, **clip)
    assert p1.exists()
    if not filename.endswith(".npz"):
        assert not Path(str(p1) + ".npz").exists()

    loaded = load_l1(p1)
    assert loaded.digest == info1.digest
    assert loaded.tick_start == int(clip["t_tick"][0])
    assert loaded.tick_count == len(clip["t_tick"])
    assert loaded.nq == clip["qpos"].shape[1]
    assert loaded.nv == clip["qvel"].shape[1]
    assert loaded.qvel_dtype == ("float32" if kwargs["qvel_dtype"] is np.float32 else "float64")
    assert loaded.joint_names == clip["joint_names"]
    assert loaded.model_sha256 == clip["model_sha256"]
    assert loaded.synthetic is clip["synthetic"]
    assert loaded.rate_hz == RATE_HZ
    assert loaded.duration_s == pytest.approx((int(clip["t_tick"][-1]) - int(clip["t_tick"][0])) / 600.0)
    assert np.array_equal(loaded.t_tick, clip["t_tick"])
    assert np.array_equal(loaded.qpos, clip["qpos"])
    assert np.array_equal(loaded.qvel, clip["qvel"])
    if kwargs["with_optional"]:
        assert loaded.ctrl is not None
        assert loaded.act_force is not None
        assert loaded.contact_flags is not None
        assert loaded.contact_names is not None
    else:
        assert loaded.ctrl is None
        assert loaded.act_force is None
        assert loaded.contact_flags is None
        assert loaded.contact_names is None

    info2 = write_l1(
        p2,
        t_tick=loaded.t_tick,
        qpos=loaded.qpos,
        qvel=loaded.qvel,
        model_sha256=loaded.model_sha256,
        joint_names=loaded.joint_names,
        synthetic=loaded.synthetic,
        ctrl=loaded.ctrl,
        act_force=loaded.act_force,
        contact_flags=loaded.contact_flags,
        contact_names=loaded.contact_names,
    )
    assert info2.digest == info1.digest
    assert sha256_file(p1) == sha256_file(p2)

    with zipfile.ZipFile(p1, "r") as zf:
        infos = zf.infolist()
        names = [zi.filename for zi in infos]
        assert names == sorted(names)
        assert all(zi.compress_type == zipfile.ZIP_STORED for zi in infos)
        with np.load(p1, allow_pickle=False) as npz:
            assert npz["header_json"].tobytes() == canonical_json(loaded.header)


# ---------------------------------------------------------------- A2.2: zip order & compression invariance


def test_a2_2_order_and_compression_invariance(tmp_path: Path) -> None:
    clip = _make_clip_inputs(nj=3, with_optional=True)
    p_canon = tmp_path / "canon.npz"
    info_canon = write_l1(p_canon, **clip)

    hdr = _make_header(nj=3, model_sha256=clip["model_sha256"], synthetic=clip["synthetic"])
    members = {
        "t_tick": clip["t_tick"],
        "qpos": clip["qpos"],
        "qvel": clip["qvel"],
        "ctrl": clip["ctrl"],
        "act_force": clip["act_force"],
        "contact_flags": clip["contact_flags"],
        "contact_names": clip["contact_names"],
        "header_json": np.frombuffer(
            json.dumps(hdr, indent=2, sort_keys=False).encode("ascii"),
            dtype=np.uint8,
        ),
    }
    reversed_members = {k: members[k] for k in sorted(members, reverse=True)}
    p_comp = tmp_path / "reordered_compressed.npz"
    with open(p_comp, "wb") as f:
        np.savez_compressed(f, **reversed_members)

    with zipfile.ZipFile(p_comp, "r") as zf:
        infos = zf.infolist()
        assert [zi.filename for zi in infos] == sorted([zi.filename for zi in infos], reverse=True)
        assert all(zi.compress_type == zipfile.ZIP_DEFLATED for zi in infos)

    body_only = {k: v for k, v in members.items() if k != "header_json"}
    direct_dig = motion_digest(
        body_only,
        model_sha256=clip["model_sha256"],
        joint_names=clip["joint_names"],
        rate_hz=RATE_HZ,
    )

    assert digest_l1(p_comp) == info_canon.digest
    assert load_l1(p_comp).digest == info_canon.digest
    assert direct_dig == info_canon.digest
    assert sha256_file(p_comp) != sha256_file(p_canon)


# ---------------------------------------------------------------- A2.3 (M2): endianness, -0.0, <U32


def test_a2_3_big_endian_vs_little_endian_digest_and_load(tmp_path: Path) -> None:
    for qvel_le, qvel_be, expected_qvel_name in (
        ("<f4", ">f4", "float32"),
        ("<f8", ">f8", "float64"),
    ):
        clip = _make_clip_inputs(nj=2, qvel_dtype=np.dtype(qvel_le), with_optional=True)
        le_body = {
            "t_tick": clip["t_tick"].astype("<i8"),
            "qpos": clip["qpos"].astype("<f8"),
            "qvel": clip["qvel"].astype(qvel_le),
            "ctrl": clip["ctrl"].astype("<f4"),
            "act_force": clip["act_force"].astype("<f8"),
            "contact_flags": clip["contact_flags"],
            "contact_names": clip["contact_names"].astype("<U32"),
        }
        be_body = {
            "t_tick": clip["t_tick"].astype(">i8"),
            "qpos": clip["qpos"].astype(">f8"),
            "qvel": clip["qvel"].astype(qvel_be),
            "ctrl": clip["ctrl"].astype(">f4"),
            "act_force": clip["act_force"].astype(">f8"),
            "contact_flags": clip["contact_flags"],
            "contact_names": clip["contact_names"].astype(">U32"),
        }

        dig_le = motion_digest(le_body, model_sha256=MODEL_SHA_A, joint_names=clip["joint_names"])
        dig_be = motion_digest(be_body, model_sha256=MODEL_SHA_A, joint_names=clip["joint_names"])
        assert dig_be == dig_le

        hdr = _make_header(nj=2, model_sha256=MODEL_SHA_A, synthetic=True)
        p_be = _make_raw_npz(tmp_path / f"be_{expected_qvel_name}.npz", be_body, hdr)
        info_be = load_l1(p_be)
        assert info_be.digest == dig_le
        assert info_be.qvel_dtype == expected_qvel_name
        for arr in info_be.arrays.values():
            assert arr.dtype.byteorder != ">"

        p_le_written = tmp_path / f"le_written_{expected_qvel_name}.npz"
        p_be_written = tmp_path / f"be_written_{expected_qvel_name}.npz"
        write_l1(
            p_le_written,
            t_tick=le_body["t_tick"],
            qpos=le_body["qpos"],
            qvel=le_body["qvel"],
            ctrl=le_body["ctrl"],
            act_force=le_body["act_force"],
            contact_flags=le_body["contact_flags"],
            contact_names=le_body["contact_names"],
            model_sha256=MODEL_SHA_A,
            joint_names=clip["joint_names"],
            synthetic=True,
        )
        write_l1(
            p_be_written,
            t_tick=be_body["t_tick"],
            qpos=be_body["qpos"],
            qvel=be_body["qvel"],
            ctrl=be_body["ctrl"],
            act_force=be_body["act_force"],
            contact_flags=be_body["contact_flags"],
            contact_names=be_body["contact_names"],
            model_sha256=MODEL_SHA_A,
            joint_names=clip["joint_names"],
            synthetic=True,
        )
        assert sha256_file(p_be_written) == sha256_file(p_le_written)


def test_a2_3_negative_zero_normalization_and_float32_not_upcast(tmp_path: Path) -> None:
    clip = _make_clip_inputs(nj=2, qvel_dtype=np.float32, with_optional=True)

    qpos_pos = clip["qpos"].copy()
    qpos_pos[0, 0] = np.float64(0.0)
    qpos_neg = qpos_pos.copy()
    qpos_neg[0, 0] = np.float64(-0.0)
    assert bool(np.signbit(qpos_neg[0, 0]))
    assert not bool(np.signbit(qpos_pos[0, 0]))

    qvel_pos = clip["qvel"].copy()
    qvel_pos[0, 0] = np.float32(0.0)
    qvel_neg = qvel_pos.copy()
    qvel_neg[0, 0] = np.float32(-0.0)
    assert bool(np.signbit(qvel_neg[0, 0]))

    ctrl_pos = clip["ctrl"].copy()
    ctrl_pos[1, 0] = np.float32(0.0)
    ctrl_neg = ctrl_pos.copy()
    ctrl_neg[1, 0] = np.float32(-0.0)
    assert bool(np.signbit(ctrl_neg[1, 0]))

    body_pos = {
        "t_tick": clip["t_tick"],
        "qpos": qpos_pos,
        "qvel": qvel_pos,
        "ctrl": ctrl_pos,
    }
    body_neg = {
        "t_tick": clip["t_tick"],
        "qpos": qpos_neg,
        "qvel": qvel_neg,
        "ctrl": ctrl_neg,
    }

    dig_pos = motion_digest(body_pos, model_sha256=MODEL_SHA_A, joint_names=clip["joint_names"])
    dig_neg = motion_digest(body_neg, model_sha256=MODEL_SHA_A, joint_names=clip["joint_names"])
    assert dig_neg == dig_pos

    # float32 must not be upcast to float64 during -0.0 normalization.
    body_f64 = {
        "t_tick": clip["t_tick"],
        "qpos": qpos_pos,
        "qvel": qvel_pos.astype(np.float64),
        "ctrl": ctrl_pos.astype(np.float64),
    }
    dig_f64 = motion_digest(body_f64, model_sha256=MODEL_SHA_A, joint_names=clip["joint_names"])
    assert dig_f64 != dig_pos

    # Also verify exact-zero float32 vs float64 digests differ.
    z32 = np.array([-0.0, 0.5], dtype=np.float32)
    z64 = np.array([-0.0, 0.5], dtype=np.float64)
    d32 = motion_digest({"x": z32}, model_sha256=MODEL_SHA_A, joint_names=[])
    d64 = motion_digest({"x": z64}, model_sha256=MODEL_SHA_A, joint_names=[])
    assert d32 != d64

    p_pos = tmp_path / "pos0.npz"
    p_neg = tmp_path / "neg0.npz"
    write_l1(
        p_pos,
        t_tick=clip["t_tick"],
        qpos=qpos_pos,
        qvel=qvel_pos,
        ctrl=ctrl_pos,
        model_sha256=MODEL_SHA_A,
        joint_names=clip["joint_names"],
    )
    write_l1(
        p_neg,
        t_tick=clip["t_tick"],
        qpos=qpos_neg,
        qvel=qvel_neg,
        ctrl=ctrl_neg,
        model_sha256=MODEL_SHA_A,
        joint_names=clip["joint_names"],
    )
    assert digest_l1(p_neg) == digest_l1(p_pos) == dig_pos


@pytest.mark.parametrize("bad_dtype", ["<U6", ">U6", "<U16", "<U64", ">U64", "|S32"])
def test_a2_3_rejects_non_u32_contact_names_everywhere(tmp_path: Path, bad_dtype: str) -> None:
    clip = _make_clip_inputs(nj=2, with_optional=True)
    bad_names = np.array(["foot_l", "foot_r"], dtype=bad_dtype)

    # 1. Direct motion_digest()
    if bad_dtype != "|S32":
        with pytest.raises(DigestError) as exc_dig:
            motion_digest(
                {
                    "t_tick": clip["t_tick"],
                    "qpos": clip["qpos"],
                    "qvel": clip["qvel"],
                    "contact_flags": clip["contact_flags"],
                    "contact_names": bad_names,
                },
                model_sha256=MODEL_SHA_A,
                joint_names=clip["joint_names"],
            )
        assert exc_dig.value.code == EXIT_USAGE
        assert isinstance(exc_dig.value, UsageError)

    # 2. load_l1()
    hdr = _make_header(nj=2, model_sha256=MODEL_SHA_A)
    p_bad = _make_raw_npz(
        tmp_path / f"bad_{bad_dtype.replace('<', 'lt').replace('>', 'gt').replace('|', 'p')}.npz",
        {
            "t_tick": clip["t_tick"],
            "qpos": clip["qpos"],
            "qvel": clip["qvel"],
            "contact_flags": clip["contact_flags"],
            "contact_names": bad_names,
        },
        hdr,
    )
    with pytest.raises(L1Invalid) as exc_load:
        load_l1(p_bad)
    assert exc_load.value.code == EXIT_USAGE
    assert isinstance(exc_load.value, UsageError)

    # 3. write_l1() must reject and write NO file
    p_out = tmp_path / f"should_not_exist_{bad_dtype.replace('<', 'lt').replace('>', 'gt').replace('|', 'p')}.npz"
    with pytest.raises(L1Invalid) as exc_write:
        write_l1(
            p_out,
            t_tick=clip["t_tick"],
            qpos=clip["qpos"],
            qvel=clip["qvel"],
            contact_flags=clip["contact_flags"],
            contact_names=bad_names,
            model_sha256=MODEL_SHA_A,
            joint_names=clip["joint_names"],
        )
    assert exc_write.value.code == EXIT_USAGE
    assert not p_out.exists()


# ---------------------------------------------------------------- A2.4 (M1): header fields entering digest


def test_a2_4_semantic_header_fields_and_synthetic_invariance(tmp_path: Path) -> None:
    clip = _make_clip_inputs(nj=3, model_sha256=MODEL_SHA_A, synthetic=False)
    body = {"t_tick": clip["t_tick"], "qpos": clip["qpos"], "qvel": clip["qvel"]}

    d_base = motion_digest(body, model_sha256=MODEL_SHA_A, joint_names=["joint_0", "joint_1", "joint_2"], rate_hz=600)
    d_model = motion_digest(body, model_sha256=MODEL_SHA_B, joint_names=["joint_0", "joint_1", "joint_2"], rate_hz=600)
    d_order = motion_digest(body, model_sha256=MODEL_SHA_A, joint_names=["joint_1", "joint_0", "joint_2"], rate_hz=600)
    d_rate = motion_digest(body, model_sha256=MODEL_SHA_A, joint_names=["joint_0", "joint_1", "joint_2"], rate_hz=300)

    assert d_model != d_base
    assert d_order != d_base
    assert d_rate != d_base
    assert len({d_base, d_model, d_order, d_rate}) == 4

    # synthetic=False vs synthetic=True must NOT change motion_digest, even though file sha256 changes.
    p_false = tmp_path / "synth_false.npz"
    p_true = tmp_path / "synth_true.npz"
    info_false = write_l1(p_false, **clip)
    clip_true = dict(clip, synthetic=True)
    info_true = write_l1(p_true, **clip_true)

    assert info_false.digest == d_base
    assert info_true.digest == info_false.digest
    assert digest_l1(p_true) == digest_l1(p_false)
    assert sha256_file(p_true) != sha256_file(p_false)


# ---------------------------------------------------------------- A2.5: comprehensive validation negative tests


@pytest.mark.parametrize("member", ["qpos", "qvel", "ctrl", "act_force"])
@pytest.mark.parametrize("bad_val", [np.nan, np.inf, -np.inf])
def test_a2_5_non_finite_floats_rejected(tmp_path: Path, member: str, bad_val: float) -> None:
    clip = _make_clip_inputs(nj=2, with_optional=True)
    arr = clip[member].copy()
    arr[2, 0] = bad_val
    clip[member] = arr

    p_out = tmp_path / f"nonfinite_{member}.npz"
    with pytest.raises(L1Invalid) as exc:
        write_l1(p_out, **clip)
    assert exc.value.code == EXIT_USAGE
    assert any(member in e and "finite" in e for e in exc.value.errors)
    assert not p_out.exists()

    body = {k: clip[k] for k in ("t_tick", "qpos", "qvel", "ctrl", "act_force")}
    with pytest.raises(DigestError) as exc_dig:
        motion_digest(body, model_sha256=MODEL_SHA_A, joint_names=clip["joint_names"])
    assert exc_dig.value.code == EXIT_USAGE


@pytest.mark.parametrize(
    "bad_t",
    [
        np.array([0, 1, 1, 2], dtype=np.int64),        # duplicate
        np.array([0, 2, 1, 3], dtype=np.int64),        # decreasing
        np.array([0], dtype=np.int64),                 # n < 2
        np.array([], dtype=np.int64),                  # n == 0
        np.array([0, 1, 2, 3], dtype=np.int32),        # wrong dtype int32
        np.array([0, 1, 2, 3], dtype=np.uint64),       # wrong dtype uint64
        np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float64),  # wrong dtype float64
        np.arange(4, dtype=np.int64).reshape(4, 1),    # 2-D
    ],
)
def test_a2_5_invalid_t_tick_rejected(bad_t: np.ndarray) -> None:
    n = 4
    clip = _make_clip_inputs(n=n, nj=2)
    hdr = _make_header(nj=2)
    body = {"t_tick": bad_t, "qpos": clip["qpos"], "qvel": clip["qvel"]}
    with pytest.raises(L1Invalid) as exc:
        validate_arrays(body, hdr)
    assert exc.value.code == EXIT_USAGE
    assert any("t_tick" in e for e in exc.value.errors)


def test_a2_5_qpos_and_qvel_shape_and_dtype_errors() -> None:
    clip = _make_clip_inputs(n=6, nj=2)
    hdr = _make_header(nj=2)

    cases = [
        # nv != nq - 1 (too narrow, too wide)
        ({"qvel": clip["qvel"][:, :-1]}, "qvel"),
        ({"qvel": np.zeros((6, 9), dtype=np.float32)}, "qvel"),
        # nq < 7
        ({"qpos": np.zeros((6, 6), dtype=np.float64)}, "qpos"),
        # qpos wrong dtype
        ({"qpos": clip["qpos"].astype(np.float32)}, "qpos"),
        ({"qpos": np.zeros((6, 9), dtype=np.int64)}, "qpos"),
        # qpos wrong shape / length
        ({"qpos": clip["qpos"][:-1]}, "qpos"),
        ({"qpos": clip["qpos"].ravel()}, "qpos"),
        # qvel wrong dtype / shape / length
        ({"qvel": np.zeros((6, 8), dtype=np.int64)}, "qvel"),
        ({"qvel": clip["qvel"].astype(np.float16)}, "qvel"),
        ({"qvel": clip["qvel"][:-1]}, "qvel"),
        ({"qvel": clip["qvel"].ravel()}, "qvel"),
    ]
    for override, expected_member in cases:
        body = {"t_tick": clip["t_tick"], "qpos": clip["qpos"], "qvel": clip["qvel"]}
        body.update(override)
        with pytest.raises(L1Invalid) as exc:
            validate_arrays(body, hdr)
        assert exc.value.code == EXIT_USAGE
        assert any(expected_member in e for e in exc.value.errors), (expected_member, exc.value.errors)


@pytest.mark.parametrize("scale", [1.0 + 1e-5, 1.0 - 1e-5, 0.0])
def test_a2_5_non_unit_root_quaternion_rejected(scale: float) -> None:
    clip = _make_clip_inputs(n=6, nj=1)
    q = clip["qpos"].copy()
    q[3, 3:7] = q[3, 3:7] * scale
    hdr = _make_header(nj=1)
    with pytest.raises(L1Invalid) as exc:
        validate_arrays({"t_tick": clip["t_tick"], "qpos": q, "qvel": clip["qvel"]}, hdr)
    assert exc.value.code == EXIT_USAGE
    assert any("quaternion" in e.lower() for e in exc.value.errors)


def test_a2_5_root_quaternion_within_tolerance_accepted() -> None:
    clip = _make_clip_inputs(n=6, nj=1)
    q = clip["qpos"].copy()
    q[2, 3:7] = q[2, 3:7] * (1.0 + 5e-7)
    info = validate_arrays({"t_tick": clip["t_tick"], "qpos": q, "qvel": clip["qvel"]}, _make_header(nj=1))
    assert info.nq == 8


def test_a2_5_root_quaternion_hemisphere_flip_rejected() -> None:
    clip = _make_clip_inputs(n=8, nj=1)
    q = clip["qpos"].copy()
    q[4:, 3:7] = -q[4:, 3:7]
    hdr = _make_header(nj=1)
    with pytest.raises(L1Invalid) as exc:
        validate_arrays({"t_tick": clip["t_tick"], "qpos": q, "qvel": clip["qvel"]}, hdr)
    assert exc.value.code == EXIT_USAGE
    assert any("hemisphere" in e.lower() for e in exc.value.errors)


@pytest.mark.parametrize(
    ("mutator", "expected_substr"),
    [
        (lambda h: h.update({"rate_hz": 599}), "rate_hz"),
        (lambda h: h.update({"rate_hz": True}), "rate_hz"),
        (lambda h: h.update({"format": "motion-l2"}), "format"),
        (lambda h: h.update({"rev": 2}), "rev"),
        (lambda h: h.update({"rev": True}), "rev"),
        (lambda h: h.update({"root": "fixed"}), "root"),
        (lambda h: h.update({"model_sha256": "a" * 63}), "model_sha256"),
        (lambda h: h.update({"model_sha256": "A" * 64}), "model_sha256"),
        (lambda h: h.update({"model_sha256": "g" * 64}), "model_sha256"),
        (lambda h: h.update({"model_sha256": 123}), "model_sha256"),
        (lambda h: h.update({"synthetic": 1}), "synthetic"),
        (lambda h: h.update({"synthetic": "false"}), "synthetic"),
        (lambda h: h.pop("synthetic"), "keys"),
        (lambda h: h.update({"extra_key": 1}), "keys"),
        (lambda h: h.update({"joint_names": ["j0", "j\u00e9"]}), "joint_names"),
        (lambda h: h.update({"joint_names": ["j0", "j0"]}), "joint_names"),
        (lambda h: h.update({"joint_names": ["j0", ""]}), "joint_names"),
        (lambda h: h.update({"joint_names": ("j0", "j1")}), "joint_names"),
        (lambda h: h.update({"joint_names": ["j0"]}), "nq - 7"),
        (lambda h: h.update({"joint_names": ["j0", "j1", "j2"]}), "nq - 7"),
    ],
)
def test_a2_5_invalid_header_rejected(mutator, expected_substr: str) -> None:
    clip = _make_clip_inputs(n=6, nj=2)
    hdr = _make_header(nj=2)
    mutator(hdr)
    body = {"t_tick": clip["t_tick"], "qpos": clip["qpos"], "qvel": clip["qvel"]}
    with pytest.raises(L1Invalid) as exc:
        validate_arrays(body, hdr)
    assert exc.value.code == EXIT_USAGE
    assert any(expected_substr in e for e in exc.value.errors), exc.value.errors


def test_a2_5_optional_members_validation() -> None:
    clip = _make_clip_inputs(n=6, nj=2, with_optional=True)
    hdr = _make_header(nj=2)
    base = {"t_tick": clip["t_tick"], "qpos": clip["qpos"], "qvel": clip["qvel"]}

    # Unpaired contacts
    with pytest.raises(L1Invalid) as e1:
        validate_arrays({**base, "contact_flags": clip["contact_flags"]}, hdr)
    assert e1.value.code == EXIT_USAGE
    with pytest.raises(L1Invalid) as e2:
        validate_arrays({**base, "contact_names": clip["contact_names"]}, hdr)
    assert e2.value.code == EXIT_USAGE

    # contact_flags bad dtype / shape / length
    for bad_cf in (
        clip["contact_flags"].astype(np.uint8),
        clip["contact_flags"][:, 0],
        clip["contact_flags"][:-1],
    ):
        with pytest.raises(L1Invalid) as e_cf:
            validate_arrays({**base, "contact_flags": bad_cf, "contact_names": clip["contact_names"]}, hdr)
        assert e_cf.value.code == EXIT_USAGE
        assert any("contact_flags" in m for m in e_cf.value.errors)

    # contact_names bad shape / width mismatch / bad regex / duplicate
    for bad_cn in (
        np.array([["foot_l", "foot_r"]], dtype="<U32"),
        np.array(["foot_l"], dtype="<U32"),
        np.array(["Foot_L", "foot_r"], dtype="<U32"),
        np.array(["0foot", "foot_r"], dtype="<U32"),
        np.array(["foot-l", "foot_r"], dtype="<U32"),
        np.array(["", "foot_r"], dtype="<U32"),
        np.array(["foot_l", "foot_l"], dtype="<U32"),
    ):
        with pytest.raises(L1Invalid) as e_cn:
            validate_arrays({**base, "contact_flags": clip["contact_flags"], "contact_names": bad_cn}, hdr)
        assert e_cn.value.code == EXIT_USAGE
        assert any("contact_names" in m for m in e_cn.value.errors)

    # ctrl / act_force width mismatch and invalid dtypes/shapes
    with pytest.raises(L1Invalid) as e_nu:
        validate_arrays(
            {
                **base,
                "ctrl": np.zeros((6, 2), dtype=np.float32),
                "act_force": np.zeros((6, 3), dtype=np.float64),
            },
            hdr,
        )
    assert e_nu.value.code == EXIT_USAGE
    assert any("width" in m for m in e_nu.value.errors)

    for opt_name in ("ctrl", "act_force"):
        for bad_opt in (
            np.zeros((6, 2), dtype=np.int32),
            np.zeros((6, 2), dtype=np.float16),
            np.zeros((6,), dtype=np.float32),
            np.zeros((5, 2), dtype=np.float32),
        ):
            with pytest.raises(L1Invalid) as e_opt:
                validate_arrays({**base, opt_name: bad_opt}, hdr)
            assert e_opt.value.code == EXIT_USAGE
            assert any(opt_name in m for m in e_opt.value.errors)

    # ctrl alone and act_force alone are both valid
    info_ctrl = validate_arrays({**base, "ctrl": np.zeros((6, 2), dtype=np.float32)}, hdr)
    assert info_ctrl.ctrl is not None and info_ctrl.act_force is None
    info_af = validate_arrays({**base, "act_force": np.zeros((6, 2), dtype=np.float64)}, hdr)
    assert info_af.act_force is not None and info_af.ctrl is None


def test_a2_5_npz_file_container_and_header_json_errors(tmp_path: Path) -> None:
    clip = _make_clip_inputs(n=6, nj=2)
    hdr = _make_header(nj=2)
    base = {"t_tick": clip["t_tick"], "qpos": clip["qpos"], "qvel": clip["qvel"]}

    # Extra unknown npz member
    p_extra = _make_raw_npz(tmp_path / "extra.npz", {**base, "mystery": np.arange(6)}, hdr)
    with pytest.raises(L1Invalid) as e:
        load_l1(p_extra)
    assert e.value.code == EXIT_USAGE
    assert any("mystery" in m for m in e.value.errors)

    # Missing each required member
    for missing in ("t_tick", "qpos", "qvel", "header_json"):
        members = {**base, "header_json": np.frombuffer(canonical_json(hdr), dtype=np.uint8)}
        members.pop(missing)
        p_miss = _make_raw_npz(tmp_path / f"miss_{missing}.npz", members, header=None)
        with pytest.raises(L1Invalid) as e_m:
            load_l1(p_miss)
        assert e_m.value.code == EXIT_USAGE
        assert any(missing in m for m in e_m.value.errors)

    # Corrupt zip
    p_corrupt = tmp_path / "corrupt.npz"
    p_corrupt.write_bytes(b"not a zip archive at all")
    with pytest.raises(L1Invalid) as e_c:
        load_l1(p_corrupt)
    assert e_c.value.code == EXIT_USAGE

    # Missing file
    with pytest.raises(L1Invalid) as e_nf:
        load_l1(tmp_path / "does_not_exist.npz")
    assert e_nf.value.code == EXIT_USAGE

    # Single .npy file instead of .npz
    p_npy = tmp_path / "single.npy"
    np.save(p_npy, np.arange(4))
    with pytest.raises(L1Invalid) as e_npy:
        load_l1(p_npy)
    assert e_npy.value.code == EXIT_USAGE

    # header_json wrong dtype / 2-D
    for label, bad_hj in (
        ("dtype", np.frombuffer(canonical_json(hdr), dtype=np.int8)),
        ("ndim", np.frombuffer(canonical_json(hdr), dtype=np.uint8).reshape(1, -1)),
    ):
        p_hj = _make_raw_npz(tmp_path / f"hj_{label}.npz", {**base, "header_json": bad_hj}, header=None)
        with pytest.raises(L1Invalid) as e_hj:
            load_l1(p_hj)
        assert e_hj.value.code == EXIT_USAGE
        assert any("header_json" in m for m in e_hj.value.errors)

    # Non-ASCII header_json
    p_nonascii = _make_raw_npz(
        tmp_path / "nonascii.npz",
        {**base, "header_json": np.frombuffer(b'{"a":"\xc3\xa9"}', dtype=np.uint8)},
        header=None,
    )
    with pytest.raises(L1Invalid) as e_na:
        load_l1(p_nonascii)
    assert e_na.value.code == EXIT_USAGE
    assert any("ASCII JSON" in m for m in e_na.value.errors)

    # JSON NaN in header_json
    p_nan_json = _make_raw_npz(
        tmp_path / "nan_json.npz",
        {**base, "header_json": np.frombuffer(b'{"rate_hz": NaN}', dtype=np.uint8)},
        header=None,
    )
    with pytest.raises(L1Invalid) as e_nj:
        load_l1(p_nan_json)
    assert e_nj.value.code == EXIT_USAGE

    # JSON array instead of object in header_json
    p_list_json = _make_raw_npz(
        tmp_path / "list_json.npz",
        {**base, "header_json": np.frombuffer(b"[1, 2, 3]", dtype=np.uint8)},
        header=None,
    )
    with pytest.raises(L1Invalid) as e_lj:
        load_l1(p_list_json)
    assert e_lj.value.code == EXIT_USAGE
    assert any("not an object" in m for m in e_lj.value.errors)

    # Pickled .npz refused (allow_pickle=False)
    p_pickle = tmp_path / "pickled.npz"
    obj_arr = np.array([{"evil": 1}], dtype=object)
    with open(p_pickle, "wb") as f:
        np.savez(f, **{**base, "contact_names": obj_arr, "header_json": np.frombuffer(canonical_json(hdr), dtype=np.uint8)})
    with pytest.raises(L1Invalid) as e_pk:
        load_l1(p_pickle)
    assert e_pk.value.code == EXIT_USAGE


def test_a2_5_validate_arrays_and_motion_digest_misc_branches() -> None:
    clip = _make_clip_inputs(n=4, nj=1)
    hdr = _make_header(nj=1)
    base = {"t_tick": clip["t_tick"], "qpos": clip["qpos"], "qvel": clip["qvel"]}

    with pytest.raises(L1Invalid):
        validate_arrays("not_a_mapping", hdr)  # type: ignore[arg-type]
    with pytest.raises(L1Invalid):
        validate_arrays(base, "not_a_mapping")  # type: ignore[arg-type]
    with pytest.raises(L1Invalid):
        validate_arrays({**base, "unknown": np.zeros(4)}, hdr)
    with pytest.raises(L1Invalid):
        validate_arrays({"t_tick": clip["t_tick"], "qpos": clip["qpos"]}, hdr)

    # Including header_json inside arrays dict is ignored cleanly by validate_arrays.
    info = validate_arrays(
        {**base, "header_json": np.frombuffer(canonical_json(hdr), dtype=np.uint8)},
        hdr,
    )
    assert isinstance(info, L1Info)

    # motion_digest input contract failures (all exit code 2).
    bad_digest_calls = [
        ("not_map", MODEL_SHA_A, ["j0"], 600),
        (base, "short", ["j0"], 600),
        (base, MODEL_SHA_A, ["j0"], 0),
        (base, MODEL_SHA_A, ["j0"], -600),
        (base, MODEL_SHA_A, ["j0"], True),
        (base, MODEL_SHA_A, "j0", 600),
        (base, MODEL_SHA_A, [""], 600),
        ({**base, "header_json": np.zeros(2, dtype=np.uint8)}, MODEL_SHA_A, ["j0"], 600),
        ({**base, "BadName": np.zeros(2, dtype=np.int64)}, MODEL_SHA_A, ["j0"], 600),
        ({**base, "obj": np.array([None], dtype=object)}, MODEL_SHA_A, ["j0"], 600),
        ({**base, "void": np.zeros(2, dtype=[("a", "<i4")])}, MODEL_SHA_A, ["j0"], 600),
    ]
    for arrs, ms, jn, rate in bad_digest_calls:
        with pytest.raises(DigestError) as exc:
            motion_digest(arrs, model_sha256=ms, joint_names=jn, rate_hz=rate)  # type: ignore[arg-type]
        assert exc.value.code == EXIT_USAGE


def test_a2_5_write_l1_creates_no_file_on_validation_failure_and_validate_l1(tmp_path: Path) -> None:
    clip = _make_clip_inputs(n=6, nj=2)
    p_valid = tmp_path / "valid.npz"
    written = write_l1(p_valid, **clip)

    ok, errs, info = validate_l1(p_valid)
    assert ok is True
    assert errs == []
    assert info is not None
    assert info.digest == written.digest

    # Invalid file on disk -> validate_l1 returns (False, non-empty errors, None)
    p_bad_file = tmp_path / "bad.npz"
    p_bad_file.write_bytes(b"corrupt")
    ok_bad, errs_bad, info_bad = validate_l1(p_bad_file)
    assert ok_bad is False
    assert len(errs_bad) >= 1
    assert info_bad is None

    # write_l1 with invalid rate_hz or bad quaternion creates NO file and no nested parent dir
    p_no_create = tmp_path / "never_created" / "fail.npz"
    with pytest.raises(L1Invalid) as exc:
        write_l1(p_no_create, **clip, rate_hz=599)
    assert exc.value.code == EXIT_USAGE
    assert not p_no_create.exists()
    assert not p_no_create.parent.exists()


# ---------------------------------------------------------------- m5: fix_quaternion_hemisphere


def test_m5_fix_quaternion_hemisphere_repairs_flips_and_preserves_input(tmp_path: Path) -> None:
    clip = _make_clip_inputs(n=10, nj=2)
    q_clean = clip["qpos"].copy()
    q_flipped = q_clean.copy()
    # Flip samples 2, 3, 6, 8, 9 (multiple sign transitions)
    flip_indices = [2, 3, 6, 8, 9]
    q_flipped[flip_indices, 3:7] *= -1.0
    q_snapshot = q_flipped.copy()

    repaired, flips = fix_quaternion_hemisphere(q_flipped)
    # Input must remain unmutated
    assert np.array_equal(q_flipped, q_snapshot)
    assert repaired.dtype == np.float64
    assert flips == len(flip_indices)
    assert np.allclose(repaired, q_clean)

    # Zero-flip case
    repaired_again, flips_again = fix_quaternion_hemisphere(repaired)
    assert flips_again == 0
    assert np.array_equal(repaired_again, repaired)

    # Repaired clip passes load_l1; globally negated sign-consistent track has different digest
    p_rep = tmp_path / "repaired.npz"
    p_neg = tmp_path / "neg_hemi.npz"
    info_rep = write_l1(
        p_rep,
        t_tick=clip["t_tick"],
        qpos=repaired,
        qvel=clip["qvel"],
        model_sha256=MODEL_SHA_A,
        joint_names=clip["joint_names"],
    )
    q_all_neg = q_clean.copy()
    q_all_neg[:, 3:7] *= -1.0
    info_neg = write_l1(
        p_neg,
        t_tick=clip["t_tick"],
        qpos=q_all_neg,
        qvel=clip["qvel"],
        model_sha256=MODEL_SHA_A,
        joint_names=clip["joint_names"],
    )
    assert load_l1(p_rep).digest == info_rep.digest
    assert load_l1(p_neg).digest == info_neg.digest
    assert info_rep.digest != info_neg.digest


def test_m5_fix_quaternion_hemisphere_sample0_lead_and_edge_cases() -> None:
    # Negative w at sample 0 with sample 1 matching sample 0
    q = np.zeros((4, 7), dtype=np.float32)
    q[:, 3] = -1.0
    repaired, flips = fix_quaternion_hemisphere(q, enforce_sample0_lead=True)
    assert repaired.dtype == np.float64
    # Sample 0 flipped (1), then samples 1, 2, 3 each have dot < 0 with previous flipped -> 4 flips total
    assert flips == 4
    assert np.all(repaired[:, 3] == 1.0)

    # w == 0, first non-zero component negative: [0, -1, 0, 0] and [0, 0, 0, -1]
    q_w0_neg = np.array(
        [
            [0.0, 0.0, 1.0, 0.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    rep_w0, flips_w0 = fix_quaternion_hemisphere(q_w0_neg, enforce_sample0_lead=True)
    assert flips_w0 == 1
    assert np.array_equal(rep_w0[0, 3:7], np.array([0.0, 1.0, 0.0, 0.0]))
    assert np.array_equal(rep_w0[1, 3:7], np.array([0.0, 1.0, 0.0, 0.0]))

    q_z_neg = np.array([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]], dtype=np.float64)
    rep_z, flips_z = fix_quaternion_hemisphere(q_z_neg, enforce_sample0_lead=True)
    assert flips_z == 1
    assert np.array_equal(rep_z[0, 3:7], np.array([0.0, 0.0, 0.0, 1.0]))

    # w == 0, first non-zero component positive -> no flip
    q_w0_pos = np.array([[0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
    rep_pos, flips_pos = fix_quaternion_hemisphere(q_w0_pos, enforce_sample0_lead=True)
    assert flips_pos == 0
    assert np.array_equal(rep_pos, q_w0_pos)

    # All-zero quaternion at sample 0 does not crash
    q_zero = np.zeros((2, 7), dtype=np.float64)
    rep_zero, flips_zero = fix_quaternion_hemisphere(q_zero, enforce_sample0_lead=True)
    assert flips_zero == 0
    assert np.array_equal(rep_zero, q_zero)

    # Empty (0, 7) array
    empty = np.zeros((0, 7), dtype=np.float32)
    rep_empty, flips_empty = fix_quaternion_hemisphere(empty, enforce_sample0_lead=True)
    assert flips_empty == 0
    assert rep_empty.shape == (0, 7)
    assert rep_empty.dtype == np.float64

    # Invalid inputs raise L1Invalid (exit code 2)
    for bad in (
        np.zeros((4, 6), dtype=np.float64),
        np.zeros((7,), dtype=np.float64),
        np.zeros((4, 7), dtype=np.int64),
        np.array([[0.0, 0.0, 0.0, np.nan, 0.0, 0.0, 0.0]], dtype=np.float64),
        np.array([[0.0, 0.0, 0.0, np.inf, 0.0, 0.0, 0.0]], dtype=np.float64),
    ):
        with pytest.raises(L1Invalid) as exc:
            fix_quaternion_hemisphere(bad)
        assert exc.value.code == EXIT_USAGE


# ---------------------------------------------------------------- l1_min re-export identity


def test_l1_min_reexports_are_identical_objects() -> None:
    expected = ("DIGEST_REV", "L1Info", "L1Invalid", "NAME_RE", "OPTIONAL", "REQUIRED", "load_l1")
    assert tuple(l1_min.__all__) == expected
    assert l1_min.DIGEST_REV == DIGEST_REV
    for name in expected:
        assert getattr(l1_min, name) is getattr(l1, name)
