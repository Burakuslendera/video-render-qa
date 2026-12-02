"""A2.6-A2.12 plus branch tests for motion_archive.timebase (exact rational frame mapping, resampling)."""
from __future__ import annotations

import hashlib
import json
import math
import struct
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from motion_archive.errors import EXIT_USAGE, UsageError
from motion_archive.timebase import Fps, quat_slerp, resample, resample_arrays, sample_frame

GOLDEN = Path(__file__).resolve().parents[3] / "modules" / "mjbx" / "crates" / "mjbx-core" / "tests" / "golden"
RATES = [(24, 1), (25, 1), (30, 1), (50, 1), (60, 1), (120, 1),
         (24000, 1001), (30000, 1001), (60000, 1001), (120000, 1001)]


def _load(name: str) -> dict:
    return json.loads((GOLDEN / name).read_text(encoding="ascii"))


class Rows:
    """Row-indexable sequence that records every row read (the read counter of A2.7)."""

    def __init__(self, arr: np.ndarray) -> None:
        self.arr = arr
        self.reads: list[int] = []

    def __len__(self) -> int:
        return len(self.arr)

    def __getitem__(self, i):
        self.reads.append(int(i))
        return self.arr[int(i)]


def _clip(n: int, nj: int = 2, seed: int = 1) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=np.int64) + 7
    q = rng.normal(size=(n, 7 + nj))
    quat = np.cumsum(rng.normal(scale=0.01, size=(n, 4)), axis=0) + np.array([1.0, 0, 0, 0])
    q[:, 3:7] = quat / np.linalg.norm(quat, axis=1, keepdims=True)
    v = rng.normal(size=(n, 6 + nj))
    return t, q, v


# ---------------------------------------------------------------- A2.6 golden


def test_a2_6_explicit_vectors_match_golden_and_fraction_oracle() -> None:
    doc = _load("timebase_golden.json")
    assert [list(r) for r in RATES] == doc["rates"]
    assert len(doc["vectors"]) == 810
    for num, den, k, floor, rem, div in doc["vectors"]:
        assert Fps(num, den).frame_to_tick_pos(k) == (floor, rem, div)
        # independent oracle: exact fractions
        x = Fraction(k * den * 600, num)
        assert floor == math.floor(x)
        frac = x - math.floor(x)
        assert (Fraction(rem, div) == frac) and math.gcd(rem, div) == 1 and 0 <= rem < div


def test_a2_6_full_sweep_hash_matches_golden() -> None:
    sw = _load("timebase_golden.json")["sweep"]
    # regenerate the random ks exactly as the generator documents (splitmix64 mod 2^40+1)
    mask = 0xFFFFFFFFFFFFFFFF
    state = sw["seed"] & mask
    rand_ks = []
    for _ in range(sw["rand_count"]):
        state = (state + 0x9E3779B97F4A7C15) & mask
        z = state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
        z = z ^ (z >> 31)
        rand_ks.append(z % (sw["rand_max"] + 1))
    pack = struct.Struct("<IIqqII").pack
    h = hashlib.sha256()
    total = 0
    for num, den in RATES:
        f = Fps(num, den)
        ks = list(range(sw["pos_min"], sw["pos_max"] + 1)) + rand_ks + list(range(sw["neg_min"], sw["neg_max"] + 1))
        for k in ks:
            fl, rem, div = f.frame_to_tick_pos(k)
            h.update(pack(num, den, k, fl, rem, div))
            total += 1
    assert total == sw["total_cases"] == 1_110_010
    assert h.hexdigest() == sw["sha256"]


def test_frame_to_tick_pos_contract_properties_and_tick_start() -> None:
    f = Fps(30000, 1001)
    assert f.frame_to_tick_pos(0) == (0, 0, 1)
    fl, rem, div = f.frame_to_tick_pos(-1)
    assert Fraction(fl) + Fraction(rem, div) == Fraction(-1001 * 600, 30000)
    assert 0 <= rem < div
    assert f.frame_to_tick_pos(3, tick_start=100)[0] == 100 + f.frame_to_tick_pos(3)[0]
    # divisor of 600: exact, div == 1
    assert Fps(60).frame_to_tick_pos(7) == (70, 0, 1)
    for bad in (1.5, True, "3", None, np.bool_(True)):
        with pytest.raises(UsageError):
            f.frame_to_tick_pos(bad)  # type: ignore[arg-type]
    with pytest.raises(UsageError):
        f.frame_to_tick_pos(1, tick_start=0.5)  # type: ignore[arg-type]
    assert f.frame_to_tick_pos(np.int64(40)) == f.frame_to_tick_pos(40)


# ---------------------------------------------------------------- Fps value type


def test_fps_construction_parse_and_display() -> None:
    assert Fps(60000, 2002) == Fps(30000, 1001)
    assert (Fps(60000, 2002).num, Fps(60000, 2002).den) == (30000, 1001)
    assert Fps.new(48).to_dict() == {"num": 48, "den": 1}
    assert str(Fps(30000, 1001)) == "30000/1001" and Fps(30).to_str() == "30/1"
    assert Fps.parse("30000/1001") == Fps.NTSC30
    assert Fps.parse(" 24 ") == Fps.F24
    assert Fps.parse(25) == Fps.F25 and Fps.parse(np.int64(25)) == Fps.F25
    assert Fps.parse({"num": 24000, "den": 1001}) == Fps.NTSC24
    assert Fps.parse(Fps.F50) is Fps.F50
    assert Fps.NTSC30.as_float() == pytest.approx(29.97, abs=1e-3)
    for const, (n, d) in zip((Fps.F24, Fps.F25, Fps.F30, Fps.F50, Fps.F60, Fps.F120,
                              Fps.NTSC24, Fps.NTSC30, Fps.NTSC60, Fps.NTSC120), RATES):
        assert (const.num, const.den) == (n, d)


@pytest.mark.parametrize("bad", ["29.97", "0", "0/1", "1/0", "-30", "30/", "/30", "1e1", "", "abc", "30/1/1",
                                 29.97, 0, -5, True, None, [30], {"num": 30}, {"num": 30, "den": 1, "x": 1},
                                 {"num": 30.0, "den": 1}, {"num": True, "den": 1}, "\u0663\u0660"])
def test_fps_rejects_decimals_and_malformed_values(bad) -> None:
    with pytest.raises(UsageError) as exc:
        Fps.parse(bad)
    assert exc.value.code == EXIT_USAGE


def test_fps_direct_constructor_validation() -> None:
    for a, b in ((0, 1), (1, 0), (-1, 1), (1.5, 1), (True, 1), (30, False)):
        with pytest.raises(UsageError):
            Fps(a, b)  # type: ignore[arg-type]


def test_divides_600_and_tick_step() -> None:
    for fps, step in ((Fps(1), 600), (Fps(24), 25), (Fps(25), 24), (Fps(30), 20), (Fps(50), 12),
                      (Fps(60), 10), (Fps(120), 5), (Fps(600), 1)):
        assert fps.divides_600() and fps.tick_step() == step
    for fps in (Fps.NTSC30, Fps(29), Fps(7), Fps(1200)):
        assert not fps.divides_600() and fps.tick_step() is None


def test_blender_mapping_to_and_from() -> None:
    assert Fps(30).to_blender() == (30, 1.0)
    fi, base = Fps.NTSC30.to_blender()
    assert fi == 30 and base == pytest.approx(1.001)
    assert Fps(1, 1000).to_blender()[0] == 1          # never below 1
    assert Fps(5, 2).to_blender()[0] == 3             # half rounds up
    f, approx = Fps.from_blender(30, float(np.float32(1.001)))
    assert f == Fps.NTSC30 and approx is False
    f, approx = Fps.from_blender(30, 1.0)
    assert f == Fps(30) and approx is False
    f, approx = Fps.from_blender(30, 1.002)
    assert approx is True and f == Fps(15000, 501)
    assert float(np.float32(1.001)) == 1.0010000467300415


def test_a2_12_blender_252_pairs_match_golden_and_errors_raise() -> None:
    doc = _load("blender_fps_252_golden.json")
    assert len(doc["pairs"]) == 252
    for p in doc["pairs"]:
        f, approx = Fps.from_blender(p["fps"], p["fps_base"])
        assert (f.num, f.den, approx) == (p["num"], p["den"], p["approx"])
    assert len(doc["error_cases"]) == 6
    for c in doc["error_cases"]:
        with pytest.raises(UsageError):
            Fps.from_blender(c["fps"], c["fps_base"])


def test_from_blender_argument_validation() -> None:
    for fps, base in ((0, 1.0), (-1, 1.0), (1.5, 1.0), (True, 1.0), (2**32, 1.0), (30, 0.0), (30, -1.0),
                      (30, float("nan")), (30, float("inf")), (30, 1.0e6 + 1), (30, True), (30, "1"),
                      (30, 1.0 + 2.0**-23)):
        with pytest.raises(UsageError):
            Fps.from_blender(fps, base)  # type: ignore[arg-type]
    # overflow of the reduced fraction (num or den over u32)
    with pytest.raises(UsageError):
        Fps.from_blender(4_000_000_000, 0.001)


def test_fps_base_f32_deviation_ten_minutes_ntsc30() -> None:
    dev = Fps.NTSC30.fps_base_f32_deviation(600.0)
    assert dev == pytest.approx(2.8e-5, rel=0.1) and dev < 1e-4
    assert Fps(30).fps_base_f32_deviation(600.0) == 0.0
    assert Fps.NTSC30.fps_base_f32_deviation(0.0) == 0.0
    for bad in (-1.0, float("nan"), True, "1"):
        with pytest.raises(UsageError):
            Fps.NTSC30.fps_base_f32_deviation(bad)  # type: ignore[arg-type]


# ---------------------------------------------------------------- A2.7 frame count and reads


@pytest.mark.parametrize(("num", "den"), RATES)
def test_a2_7_frame_count_matches_brute_force(num: int, den: int) -> None:
    f = Fps(num, den)
    rng = np.random.default_rng(num + den)
    for tc in rng.integers(2, 4000, size=1000):
        tc = int(tc)
        brute = sum(1 for k in range(tc + 5) if k * den * 600 <= (tc - 1) * num)
        assert f.frame_count(tc) == brute


def test_frame_count_rejects_bad_tick_count() -> None:
    for bad in (0, -1, 2.0, True):
        with pytest.raises(UsageError):
            Fps(30).frame_count(bad)  # type: ignore[arg-type]


def test_a2_7_last_frame_on_a_tick_reads_no_floor_plus_one() -> None:
    # 24000/1001: frame 40 sits exactly on tick 1001, the last tick of a 1002-tick clip
    t, q, v = _clip(1002)
    rq, rv = Rows(q), Rows(v)
    out = resample_arrays(t, rq, rv, Fps.NTSC24)
    assert out.frame_count == 41
    assert max(rq.reads) == 1001 and max(rv.reads) == 1001
    # a clip one tick shorter ends between ticks: the last frame is frame 39 with a fraction
    t2, q2, v2 = _clip(1001)
    rq2 = Rows(q2)
    out2 = resample_arrays(t2, rq2, Rows(v2), Fps.NTSC24)
    assert out2.frame_count == 40
    assert max(rq2.reads) == 976      # frame 39 sits at tick 975.975: floor + 1 is read here
    # exact frames equal the source row
    assert np.array_equal(out.qpos[40], q[1001])
    # single-frame sampler honours the same rule
    assert np.array_equal(sample_frame(Rows(q), Fps.NTSC24, 40), q[1001])
    with pytest.raises(UsageError):
        sample_frame(q[:1001], Fps.NTSC24, 40)
    with pytest.raises(UsageError):
        sample_frame(q[:1002], Fps.NTSC24, 41)


# ---------------------------------------------------------------- A2.8 slicing is bit identical


@pytest.mark.parametrize("rate", [1, 2, 5, 10, 24, 25, 30, 50, 60, 120, 600])
def test_a2_8_dividing_rates_equal_slicing(rate: int) -> None:
    f = Fps(rate)
    step = 600 // rate
    for n in (2, 3, 601, 1000, 1201):
        t, q, v = _clip(n)
        ctrl = np.arange(n * 2, dtype=np.float64).reshape(n, 2)
        out = resample_arrays(t, q, v, f, ctrl=ctrl, act_force=ctrl * 2.0)
        assert out.method == "slice"
        assert np.array_equal(out.qpos, q[::step]) and out.qpos.tobytes() == q[::step].tobytes()
        assert np.array_equal(out.qvel, v[::step])
        assert np.array_equal(out.ctrl, ctrl[::step]) and np.array_equal(out.act_force, ctrl[::step] * 2.0)
        assert out.frame_count == len(q[::step])
        assert out.qpos is not q


def test_slice_path_preserves_and_copies_contacts_and_float32_inputs() -> None:
    t, q, v = _clip(61)
    cf = np.zeros((61, 2), dtype=bool)
    cf[10:30, 0] = True
    names = np.array(["foot_l", "foot_r"], dtype="<U32")
    out = resample_arrays(t, q, v.astype(np.float32), 30, contact_flags=cf, contact_names=names)
    assert np.array_equal(out.contact_flags, cf[::20]) and out.contact_names.dtype == np.dtype("<U32")
    assert out.qvel.dtype == np.float64 and np.array_equal(out.qvel, v.astype(np.float32)[::20].astype(np.float64))
    out.qpos[0, 0] = 99.0
    assert q[0, 0] != 99.0


# ---------------------------------------------------------------- A2.9 / A2.10 accuracy


def _sine_clip(n: int, amp: float = 1.0, hz: float = 5.0):
    t = np.arange(n, dtype=np.int64)
    q = np.zeros((n, 8))
    q[:, 3] = 1.0
    q[:, 0] = amp * np.sin(2 * math.pi * hz * t / 600.0)
    v = np.zeros((n, 7))
    return t, q, v


def test_a2_9_sine_error_within_second_order_bound() -> None:
    amp, hz = 1.0, 5.0
    t, q, v = _sine_clip(1801, amp, hz)
    out = resample_arrays(t, q, v, Fps.NTSC30)
    assert out.method == "linear_slerp"
    tk = np.arange(out.frame_count) * 1001.0 / 30000.0
    exact = amp * np.sin(2 * math.pi * hz * tk)
    err = float(np.max(np.abs(out.qpos[:, 0] - exact)))
    analytic = (1.0 / 600.0) ** 2 / 8.0 * amp * (2 * math.pi * hz) ** 2
    assert analytic == pytest.approx(3.43e-4, rel=0.01)
    assert err <= analytic * 1.01
    assert err > 0.0
    # the receipt numbers are measured from the data and bracket the true error
    assert out.max_abs_acc == pytest.approx(amp * (2 * math.pi * hz) ** 2, rel=0.01)
    assert out.bound_m == pytest.approx(analytic, rel=0.01) and err <= out.bound_m * 1.01


def test_a2_10_nearest_tick_sampling_would_fail_the_bound() -> None:
    amp, hz = 1.0, 5.0
    t, q, v = _sine_clip(1801, amp, hz)
    n = Fps.NTSC30.frame_count(1801)
    nearest = [min(int(round(k * 1001 * 600 / 30000)), 1800) for k in range(n)]
    tk = np.arange(n) * 1001.0 / 30000.0
    err = float(np.max(np.abs(q[nearest, 0] - amp * np.sin(2 * math.pi * hz * tk))))
    analytic = (1.0 / 600.0) ** 2 / 8.0 * amp * (2 * math.pi * hz) ** 2
    assert err > 10 * analytic * 1.01         # about 0.026 m against 3.4e-4 m


def test_bound_is_null_when_unmeasurable() -> None:
    t, q, v = _clip(2)
    out = resample_arrays(t, q, v, 60)
    assert out.max_abs_acc is None and out.bound_m is None      # two ticks: no second difference
    t3, q3, v3 = _clip(300)
    out3 = resample_arrays(t3, Rows(q3), Rows(v3), Fps.NTSC30)
    assert out3.max_abs_acc is None and out3.bound_m is None    # lazy source: unmeasured stays null


# ---------------------------------------------------------------- A2.11 quaternions


def _zq(deg: float) -> np.ndarray:
    h = math.radians(deg) / 2.0
    return np.array([math.cos(h), 0.0, 0.0, math.sin(h)])


def test_a2_11_slerp_179_to_minus_179_takes_the_short_arc() -> None:
    a, b = _zq(179.0), _zq(-179.0)
    prev = a
    for alpha in np.linspace(0.0, 1.0, 11):
        q = quat_slerp(a, b, float(alpha))
        assert np.linalg.norm(q) == pytest.approx(1.0, abs=1e-12)
        ang = math.degrees(2.0 * math.acos(min(1.0, abs(float(np.dot(prev, q))))))
        assert ang < 2.0
        prev = q
    # the middle sample is at +-180 degrees, never near 0
    assert abs(float(quat_slerp(a, b, 0.5)[0])) < 1e-9
    assert np.allclose(quat_slerp(a, b, 0.0), a) and np.allclose(quat_slerp(a, b, 1.0), np.sign(np.dot(a, b)) * b)


def test_a2_11_resample_sign_flipped_neighbours_stay_on_short_arc() -> None:
    n = 61
    t = np.arange(n, dtype=np.int64)
    q = np.zeros((n, 7))
    q[:, 3:7] = _zq(0.0)
    q[10, 3:7] = _zq(179.0)
    q[11, 3:7] = -_zq(-179.0)                          # same rotation class, opposite sign
    v = np.zeros((n, 6))
    out = resample_arrays(t, q, v, 1200)               # two frames per tick: frame 21 sits at tick 10.5
    quat = out.qpos[:, 3:7]
    assert np.allclose(np.linalg.norm(quat, axis=1), 1.0, atol=1e-12)
    assert abs(float(quat[21, 0])) < 1e-9              # half way is 180 degrees, not 0
    for k in (20, 21):
        ang = math.degrees(2.0 * math.acos(min(1.0, abs(float(np.dot(quat[k], quat[k + 1]))))))
        assert ang < 2.0


def test_slerp_branches_and_errors() -> None:
    a = np.array([1.0, 0, 0, 0])
    assert np.allclose(quat_slerp(a, a, 0.3), a)                           # tiny angle branch
    assert np.allclose(quat_slerp(a, -a, 0.3), a)                          # antipodal same rotation
    batch = quat_slerp(np.tile(a, (3, 1)), np.tile(_zq(90), (3, 1)), np.array([0.0, 0.5, 1.0]))
    assert batch.shape == (3, 4) and np.allclose(batch[1], _zq(45))
    assert quat_slerp(np.tile(a, (3, 1)), np.tile(_zq(90), (3, 1)), 0.5).shape == (3, 4)
    col = quat_slerp(np.tile(a, (3, 1)), np.tile(_zq(90), (3, 1)), np.array([[0.0], [0.5], [1.0]]))
    assert np.allclose(col, batch)
    assert quat_slerp(np.empty((0, 4)), np.empty((0, 4)), 0.5).shape == (0, 4)
    q = np.array([2.0, 0, 0, 0])                                           # result is re-normalised
    assert np.linalg.norm(quat_slerp(q, _zq(60) * 3.0, 0.5)) == pytest.approx(1.0)
    bad_cases = [
        (a[:3], a[:3], 0.5), (a, np.tile(a, (2, 1)), 0.5),
        (np.array([np.nan, 0, 0, 1.0]), a, 0.5), (a, np.array([np.inf, 0, 0, 0]), 0.5),
        (np.zeros(4), a, 0.5), (a, np.zeros(4), 0.5),
        (a, a, True), (a, a, np.array([True])), (a, a, "x"), (a, a, float("nan")),
        (np.tile(a, (3, 1)), np.tile(a, (3, 1)), np.array([0.1, 0.2])),
    ]
    for q0, q1, al in bad_cases:
        with pytest.raises(UsageError):
            quat_slerp(q0, q1, al)  # type: ignore[arg-type]


# ---------------------------------------------------------------- linear path, optional members, errors


def test_linear_path_interpolates_positions_hinges_velocities_and_optional_arrays() -> None:
    n = 1202
    t, q, v = _clip(n)
    ctrl = np.linspace(0, 1, n * 2).reshape(n, 2)
    cf = np.zeros((n, 2), dtype=bool)
    cf[100:500, 0] = True
    names = np.array(["foot_l", "foot_r"], dtype="<U32")
    f = Fps.NTSC24
    out = resample_arrays(t, q, v, f, ctrl=ctrl, act_force=ctrl * 3.0, contact_flags=cf, contact_names=names)
    assert out.method == "linear_slerp" and out.frame_count == f.frame_count(n)
    assert out.t_s[0] == 0.0 and out.t_s[1] == pytest.approx(1001 / 24000)
    for k in (0, 1, 7, 40, 41, 47, out.frame_count - 1):
        fl, rem, div = f.frame_to_tick_pos(k)
        a = rem / div
        assert np.allclose(out.qvel[k], (1 - a) * v[fl] + a * (v[fl + 1] if rem else v[fl]), atol=1e-12)
        assert np.allclose(out.ctrl[k], (1 - a) * ctrl[fl] + a * (ctrl[fl + 1] if rem else ctrl[fl]), atol=1e-12)
        assert np.allclose(out.qpos[k, 7:], (1 - a) * q[fl, 7:] + a * (q[fl + 1, 7:] if rem else q[fl, 7:]), atol=1e-12)
        near = fl if 2 * rem < div else fl + 1
        assert np.array_equal(out.contact_flags[k], cf[near])
    assert np.allclose(np.linalg.norm(out.qpos[:, 3:7], axis=1), 1.0, atol=1e-12)
    assert out.contact_names.dtype == np.dtype("<U32")
    # absent optional members stay absent
    bare = resample_arrays(t, q, v, f)
    assert bare.ctrl is None and bare.act_force is None and bare.contact_flags is None and bare.contact_names is None
    # a frame that falls on a tick is bit equal to the source row
    assert np.array_equal(bare.qpos[40], q[1001]) and bare.qvel[40].tobytes() == v[1001].tobytes()


def test_contact_flags_take_the_nearest_tick_and_a_tie_goes_to_the_later_tick() -> None:
    n = 6
    t, q, v = _clip(n)
    cf = np.zeros((n, 1), dtype=bool)
    cf[2:4, 0] = True                                    # ticks 2 and 3 in contact
    out = resample_arrays(t, q, v, 1200, contact_flags=cf, contact_names=np.array(["foot"]))
    # frame k sits at tick k/2: frame 3 is the tie between ticks 1 and 2 and takes tick 2
    expected = [False, False, False, True, True, True, True, False, False, False, False]
    assert out.contact_flags[:, 0].tolist() == expected


def test_resample_accepts_l1_like_object_and_rejects_bad_ones() -> None:
    t, q, v = _clip(700)

    class L1:
        arrays = {"t_tick": t, "qpos": q, "qvel": v}

    out = resample(L1(), "30000/1001")
    assert out.fps == Fps.NTSC30 and out.frame_count == Fps.NTSC30.frame_count(700)

    class NoArrays:
        pass

    with pytest.raises(UsageError):
        resample(NoArrays(), 30)

    class Missing:
        arrays = {"t_tick": t, "qpos": q}

    with pytest.raises(UsageError):
        resample(Missing(), 30)


def test_resample_arrays_input_validation() -> None:
    t, q, v = _clip(40)
    cf = np.zeros((40, 2), dtype=bool)
    names = np.array(["a_b", "c"], dtype="<U32")
    with pytest.raises(UsageError):
        resample_arrays(t, q, v, 29.97)                                # decimal fps
    errors = [
        dict(t_tick=t[:1], qpos=q[:1], qvel=v[:1]),                     # one tick
        dict(t_tick=t.astype(float), qpos=q, qvel=v),                   # not integer ticks
        dict(t_tick=t > 5, qpos=q, qvel=v),                             # bool ticks
        dict(t_tick=t * 2, qpos=q, qvel=v),                             # step != 1
        dict(t_tick=t.reshape(2, 20), qpos=q, qvel=v),
        dict(t_tick=t, qpos=q[:39], qvel=v),
        dict(t_tick=t, qpos=q, qvel=v[:39]),
        dict(t_tick=t, qpos=q, qvel=v, ctrl=np.zeros((39, 2))),
        dict(t_tick=t, qpos=q, qvel=v, act_force=np.zeros((39, 2))),
        dict(t_tick=t, qpos=q, qvel=v, contact_flags=cf),               # flags without names
        dict(t_tick=t, qpos=q, qvel=v, contact_names=names),            # names without flags
        dict(t_tick=t, qpos=q, qvel=v, contact_flags=cf[:39], contact_names=names),
        dict(t_tick=t, qpos=q, qvel=v, contact_flags=cf.astype(np.int8), contact_names=names),
        dict(t_tick=t, qpos=q, qvel=v, contact_flags=cf, contact_names=names[:1]),
        dict(t_tick=t, qpos=q[:, :6], qvel=v[:, :5]),                   # nq < 7
        dict(t_tick=t, qpos=q.reshape(-1), qvel=v),
        dict(t_tick=t, qpos=np.where(np.arange(q.size).reshape(q.shape) == 3, np.nan, q), qvel=v),
        dict(t_tick=t, qpos=q.astype(bool), qvel=v),
        dict(t_tick=t, qpos=q, qvel=np.where(np.arange(v.size).reshape(v.shape) == 3, np.inf, v)),
        dict(t_tick=t, qpos=q, qvel=v, ctrl=np.full((40, 2), np.nan)),
        dict(t_tick=t, qpos=q, qvel=v, act_force=np.full((40, 2), np.inf)),
    ]
    for kw in errors:
        for rate in (30, Fps.NTSC30):                                   # slice path and linear path
            with pytest.raises(UsageError):
                resample_arrays(kw["t_tick"], kw["qpos"], kw["qvel"], rate,
                                **{k: x for k, x in kw.items() if k not in ("t_tick", "qpos", "qvel")})


def test_lazy_sources_are_validated_when_gathered() -> None:
    t, q, v = _clip(64)
    bad = q.copy()
    bad[0, 0] = np.nan
    for rate in (30, Fps.NTSC30):
        with pytest.raises(UsageError):
            resample_arrays(t, Rows(bad), Rows(v), rate)
        with pytest.raises(UsageError):
            resample_arrays(t, Rows(q), Rows(np.where(np.arange(v.size).reshape(v.shape) == 0, np.inf, v)), rate)
    ok = resample_arrays(t, Rows(q), Rows(v), 30, ctrl=Rows(np.ones((64, 2))), act_force=Rows(np.ones((64, 2))),
                         contact_flags=Rows(np.zeros((64, 1), dtype=bool)), contact_names=np.array(["x"]))
    assert ok.ctrl.shape == (4, 2) and ok.contact_flags.shape == (4, 1)
    with pytest.raises(UsageError):
        resample_arrays(t, Rows(q), Rows(v), 30, ctrl=Rows(np.full((64, 2), np.nan)))
    with pytest.raises(UsageError):
        resample_arrays(t, Rows(q), Rows(v), Fps.NTSC30, contact_flags=Rows(np.zeros((64, 1), dtype=bool)),
                        contact_names=np.array(["x", "y"]))
    with pytest.raises(UsageError):
        resample_arrays(t, Rows(q), Rows(v), 30, contact_flags=Rows(np.zeros((64, 1), dtype=bool)),
                        contact_names=np.array(["x", "y"]))


def test_sample_frame_interpolates_and_validates() -> None:
    t, q, v = _clip(50)
    f = Fps.NTSC30
    fl, rem, div = f.frame_to_tick_pos(1)
    got = sample_frame(q, f, 1)
    assert fl == 20 and rem != 0
    a = rem / div
    assert np.allclose(got[:3], (1 - a) * q[fl, :3] + a * q[fl + 1, :3])
    assert np.allclose(got[3:7], quat_slerp(q[fl, 3:7], q[fl + 1, 3:7], a))
    assert np.array_equal(sample_frame(q, f, 0), q[0])
    assert np.array_equal(sample_frame(q, f, 0, tick_start=5), q[5])
    for k in (-1, 10_000):
        with pytest.raises(UsageError):
            sample_frame(q, f, k)
    with pytest.raises(UsageError):
        sample_frame(q[:, :5], f, 1)
    bad = q.copy()
    bad[0, 0] = np.nan
    with pytest.raises(UsageError):
        sample_frame(bad, f, 0)
    bad2 = q.copy()
    bad2[21, 0] = np.nan                               # the next tick of frame 1 is non-finite
    with pytest.raises(UsageError):
        sample_frame(bad2, f, 1)
    with pytest.raises(UsageError):
        sample_frame(q[:20], Fps.NTSC30, 19)       # floor out of range
    with pytest.raises(UsageError):
        sample_frame(q[:86], Fps(7), 1)            # floor 85 is the last row but rem != 0: no next tick
