"""Audit round 1 fixes for A2: digest known-answer test, golden source, bounds, slerp, canonical reuse."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

import motion_archive.l1 as l1mod
from motion_archive.errors import UsageError
from motion_archive.ids import motion_digest
from motion_archive.l1 import L1Invalid, load_l1, validate_arrays, write_l1
from motion_archive.reuse import compute_reuse, validate_reuse
from motion_archive.timebase import Fps, quat_slerp, resample_arrays

GOLDEN = Path(__file__).resolve().parents[3] / "modules" / "mjbx" / "crates" / "mjbx-core" / "tests" / "golden"
MODEL = "ab" * 32


def _kat_arrays() -> dict[str, np.ndarray]:
    qpos = np.array(
        [[0.0, 0.5, 1.0, 1.0, 0.0, 0.0, 0.0, 0.25],
         [0.1, 0.5, 1.0, 1.0, 0.0, 0.0, 0.0, 0.5],
         [0.2, 0.5, 1.0, 1.0, 0.0, 0.0, 0.0, 0.75]], dtype=np.float64)
    qvel = np.array([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5],
                     [-0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5],
                     [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5]], dtype=np.float32)
    return {
        "t_tick": np.array([10, 11, 12], dtype=np.int64),
        "qpos": qpos,
        "qvel": qvel,
        "contact_flags": np.array([[True, False], [True, True], [False, True]]),
        "contact_names": np.array(["foot_l", "foot_r"], dtype="<U32"),
    }


def _spec_digest(arrays: dict[str, np.ndarray]) -> str:
    """Independent transcription of EK 1.2 (kept separate from ids.motion_digest on purpose)."""
    h = hashlib.sha256()
    h.update(b"motion-digest/2\n")
    hdr = json.dumps({"model_sha256": MODEL, "joint_names": ["j0"], "rate_hz": 600},
                     sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")
    h.update(len(hdr).to_bytes(8, "little") + hdr)
    for name in sorted(arrays):
        a = np.asarray(arrays[name])
        if a.dtype.byteorder == ">":
            a = a.astype(a.dtype.newbyteorder("<"))
        if a.dtype.kind == "f":
            a = a + 0.0
        a = np.ascontiguousarray(a)
        h.update(name.encode() + b"\0" + a.dtype.str.encode() + b"\0" + ",".join(map(str, a.shape)).encode() + b"\0")
        raw = a.tobytes(order="C")
        h.update(len(raw).to_bytes(8, "little") + raw)
    return h.hexdigest()


# Fixed value: any change to the digest encoding (label, header, shape text, length prefix, dtype text,
# byte order, -0.0 handling) changes the motion id and must be a deliberate digest_rev bump.
KAT_DIGEST = "9f9d8bcee4e9b9d2e666a7bb844494ec65555fce63c46001d0c0e3d03b56baae"


def test_motion_digest_known_answer_and_independent_spec() -> None:
    arrays = _kat_arrays()
    got = motion_digest(arrays, model_sha256=MODEL, joint_names=["j0"])
    assert got == _spec_digest(arrays)
    assert got == KAT_DIGEST


def test_motion_digest_known_answer_survives_big_endian_and_negative_zero() -> None:
    arrays = _kat_arrays()
    be = dict(arrays)
    be["qpos"] = arrays["qpos"].astype(">f8")
    be["qvel"] = arrays["qvel"].astype(">f4")
    be["t_tick"] = arrays["t_tick"].astype(">i8")
    assert motion_digest(be, model_sha256=MODEL, joint_names=["j0"]) == KAT_DIGEST
    # the -0.0 in qvel is normalised: the same clip with +0.0 has the same digest
    pz = dict(arrays)
    pz["qvel"] = np.where(arrays["qvel"] == 0.0, np.float32(0.0), arrays["qvel"]).astype(np.float32)
    assert motion_digest(pz, model_sha256=MODEL, joint_names=["j0"]) == KAT_DIGEST


def test_l1_file_digest_equals_known_answer(tmp_path: Path) -> None:
    a = _kat_arrays()
    info = write_l1(tmp_path / "kat.npz", model_sha256=MODEL, joint_names=["j0"], **a)
    assert info.digest == KAT_DIGEST
    assert load_l1(tmp_path / "kat.npz").digest == KAT_DIGEST


# ---------------------------------------------------------------- blender golden is the contract set


def test_blender_golden_pairs_are_the_committed_readback_source() -> None:
    src = json.loads((GOLDEN / "blender_fps_252_source.json").read_text(encoding="ascii"))
    gold = json.loads((GOLDEN / "blender_fps_252_golden.json").read_text(encoding="ascii"))
    assert "Blender 5.3.0" in src["provenance"] and len(src["pairs"]) == 252
    assert [(p["fps"], p["stored"]) for p in src["pairs"]] == [(p["fps"], p["fps_base"]) for p in gold["pairs"]]
    # the real set reaches rates the old made-up grid never had
    rates = {(p["num"], p["den"]) for p in gold["pairs"]}
    assert {Fps.NTSC30.num, Fps.NTSC30.den} <= {x for r in rates for x in r}
    assert any(p["approx"] for p in gold["pairs"])
    # Blender clamps 0.0, -1.0 and 1e-9 to this value; it is not a simple fraction and must be refused
    assert {"fps": 30, "fps_base": 9.999999747378752e-06} in gold["error_cases"]
    with pytest.raises(UsageError):
        Fps.from_blender(30, src["clamp"][0]["stored"])


# ---------------------------------------------------------------- parity bounds with mjbx-core


def test_fps_and_tick_position_bounds_mirror_rust() -> None:
    for bad in (2**33, 2**32):
        with pytest.raises(UsageError):
            Fps(bad, 1)
        with pytest.raises(UsageError):
            Fps.parse(str(bad))
    with pytest.raises(UsageError):
        Fps(30, 2**32 + 1)                                   # coprime with 30: stays above u32
    assert Fps(2**32 - 1, 1).num == 2**32 - 1
    assert Fps(2**33, 2**33) == Fps(1, 1)                    # reduces first, like a reduced fraction
    with pytest.raises(UsageError):
        Fps.NTSC30.frame_to_tick_pos(2**62)
    with pytest.raises(UsageError):
        Fps.NTSC30.frame_to_tick_pos(-(2**62))
    assert Fps(30).frame_to_tick_pos(2**40)[0] == 2**40 * 20


# ---------------------------------------------------------------- resample really uses slerp


def test_resample_root_quaternion_equals_slerp_of_neighbours_and_not_nlerp() -> None:
    n = 4000
    t = np.arange(n, dtype=np.int64)
    ang = 0.3 * np.arange(n)                                  # 0.3 rad per tick about z
    q = np.zeros((n, 7))
    q[:, 3] = np.cos(ang / 2.0)
    q[:, 6] = np.sin(ang / 2.0)
    v = np.zeros((n, 6))
    f = Fps.NTSC30
    out = resample_arrays(t, q, v, f)
    checked = 0
    for k in range(out.frame_count):
        fl, rem, div = f.frame_to_tick_pos(k)
        if rem == 0:
            continue
        a = rem / div
        want = quat_slerp(q[fl, 3:7], q[fl + 1, 3:7], a)
        assert np.array_equal(out.qpos[k, 3:7], want)
        nlerp = (1 - a) * q[fl, 3:7] + a * q[fl + 1, 3:7]
        nlerp /= np.linalg.norm(nlerp)
        checked += 1
        if checked == 1:
            assert not np.allclose(out.qpos[k, 3:7], nlerp, atol=1e-9, rtol=0)   # the two differ here
    assert checked > 100


# ---------------------------------------------------------------- hemisphere boundary


def test_hemisphere_check_rejects_a_dot_product_of_minus_point_one() -> None:
    n = 3
    q = np.zeros((n, 7))
    q[:, 3] = 1.0
    # second sample rotated so that dot(q0, q1) = -0.1 (still a unit quaternion)
    q[1, 3:7] = np.array([-0.1, np.sqrt(1 - 0.01), 0.0, 0.0])
    q[2, 3:7] = q[1, 3:7]
    hdr = {"format": "motion-l1", "rev": 1, "rate_hz": 600, "joint_names": [], "root": "free",
           "model_sha256": MODEL, "synthetic": True}
    arrays = {"t_tick": np.arange(n, dtype=np.int64), "qpos": q, "qvel": np.zeros((n, 6))}
    with pytest.raises(L1Invalid) as exc:
        validate_arrays(arrays, hdr)
    assert any("hemisphere" in e for e in exc.value.errors)


# ---------------------------------------------------------------- canonical reuse documents


def _doc() -> dict:
    t = np.arange(12, dtype=np.int64)
    q = np.zeros((12, 8))
    q[:, 3] = 1.0
    q[:, 2] = 1.0
    return compute_reuse({"t_tick": t, "qpos": q, "qvel": np.zeros((12, 7))})


def test_validate_reuse_rejects_negative_zero_string_and_unreduced_default_fps() -> None:
    doc = _doc()
    assert validate_reuse(doc) == []
    bad = copy.deepcopy(doc)
    bad["poses"]["start"]["root_yaw_rad"] = "-0.0"
    assert validate_reuse(bad)
    bad = copy.deepcopy(doc)
    bad["default_fps"] = {"num": 60000, "den": 2002}
    assert any("lowest terms" in e for e in validate_reuse(bad))
    ok = copy.deepcopy(doc)
    ok["default_fps"] = {"num": 30000, "den": 1001}
    assert validate_reuse(ok) == []


def test_compute_reuse_writes_default_fps_in_lowest_terms() -> None:
    t = np.arange(12, dtype=np.int64)
    q = np.zeros((12, 8))
    q[:, 3] = 1.0
    d = compute_reuse({"t_tick": t, "qpos": q, "qvel": np.zeros((12, 7))}, default_fps={"num": 60000, "den": 2002})
    assert d["default_fps"] == {"num": 30000, "den": 1001}


# ---------------------------------------------------------------- atomic write


def test_write_l1_is_atomic_and_leaves_no_partial_files(tmp_path: Path, monkeypatch) -> None:
    a = _kat_arrays()
    tmp_path = tmp_path / "out"
    tmp_path.mkdir()
    p = tmp_path / "clip.npz"
    write_l1(p, model_sha256=MODEL, joint_names=["j0"], **a)
    before = p.read_bytes()
    assert [x.name for x in tmp_path.iterdir()] == ["clip.npz"]

    def boom(src, dst):
        raise OSError("replace failed")

    monkeypatch.setattr(l1mod, "replace_with_retry", boom)
    a2 = dict(a)
    a2["qpos"] = a["qpos"].copy()
    a2["qpos"][:, 0] += 1.0
    with pytest.raises(OSError):
        write_l1(p, model_sha256=MODEL, joint_names=["j0"], **a2)
    assert p.read_bytes() == before                         # the old file is untouched
    assert [x.name for x in tmp_path.iterdir()] == ["clip.npz"]
