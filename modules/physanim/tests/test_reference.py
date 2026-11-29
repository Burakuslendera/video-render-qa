import copy

import numpy as np
import pytest

from physanim import reference as R


def _quat_track(n, rng):
    """Smooth unit quaternion track with w >= 0 at the start and no sign flips."""
    ax = rng.normal(size=3)
    ax /= np.linalg.norm(ax)
    ang = np.linspace(0.0, 5.0, n)            # passes through a rotation of pi where w changes sign
    q = np.column_stack([np.cos(ang / 2), np.sin(ang / 2)[:, None] * ax])
    return R.hemisphere_fix(q)


META = {"source": "test", "joint_names": [], "model_profile": {"legs": "athlete", "ranges": "tennis"},
        "model_digest": None, "clip_sha256": "0" * 64, "spline": "natural_cubic", "pad_s": {"pre": 0.5, "post": 2.5},
        "sim_time_of_clip_zero_s": 0.5, "clamp_velocity_rule": "zero_clamped", "time_grid_max_dev_s": 0.0}


def make(n=60, nq=10, seed=0, t0=-0.25):
    rng = np.random.default_rng(seed)
    q = rng.normal(size=(n, nq))
    q[:, 3:7] = _quat_track(n, rng)
    contact = np.zeros((n, 2), bool)
    contact[:20, 0] = True
    contact[35:, 0] = True
    contact[:, 1] = True
    qvel = rng.normal(size=(n, nq - 1))
    qacc = rng.normal(size=(n, nq - 1))
    clamped = np.zeros((n, nq - 1), bool)
    clamped[5:9, 7] = True
    qvel[clamped] = 0.0
    qacc[clamped] = 0.0
    meta = dict(META)
    meta["joint_names"] = [f"j{i}" for i in range(nq - 7)]
    return R.Reference600(t0=t0, q=q, qvel=qvel, qacc=qacc, contact_flags=contact, contact_names=("foot_right", "foot_left"),
                          events=R.events_from_contact(contact, ("foot_right", "foot_left"), t0), meta=meta,
                          clamped=clamped, key_mask=np.arange(n) % 20 == 0)


def test_valid_and_time_grid():
    ref = make().validate()
    assert ref.rate_hz == 600 and ref.n == 60
    assert ref.t[0] == ref.t0 and abs(ref.t[-1] - (ref.t0 + 59 / 600)) < 1e-15


def test_events_from_contact_format():
    ref = make()
    kinds = [(e["kind"], e["frame_sub"]) for e in ref.events]
    assert kinds == [("takeoff:foot_right", 20), ("touchdown:foot_right", 35)]
    for e in ref.events:
        assert set(e) == {"kind", "t_sim", "frame_sub"}
        assert e["t_sim"] == ref.t0 + e["frame_sub"] / 600
        assert isinstance(e["frame_sub"], int)


def test_event_between_samples_floors():
    ref = make()
    ref.events = [R.make_event("racket_contact", ref.t0 + 10.4 / 600, ref.t0)]
    assert ref.events[0]["frame_sub"] == 10
    ref.validate()


def test_save_load_roundtrip_exact(tmp_path):
    ref = make()
    ref.events.append(R.make_event("racket_contact", ref.t0 + 40.5 / 600, ref.t0))
    p = ref.save(tmp_path / "r.npz")
    back = R.Reference600.load(p)
    for name in ("q", "qvel", "qacc", "contact_flags"):
        assert np.array_equal(getattr(back, name), getattr(ref, name))
    assert back.t0 == ref.t0 and back.contact_names == ref.contact_names
    assert back.events == ref.events and back.meta == ref.meta
    assert float(np.abs(back.q - ref.q).max()) <= 1e-12


def test_no_qacc_roundtrip(tmp_path):
    ref = make()
    ref.qacc = None
    back = R.Reference600.load(ref.save(tmp_path / "r.npz"))
    assert back.qacc is None


def test_hemisphere_fix_properties():
    rng = np.random.default_rng(3)
    q = _quat_track(80, rng)
    flipped = q.copy()
    flipped[10:30] *= -1
    flipped[50:] *= -1
    fixed = R.hemisphere_fix(flipped)
    assert np.allclose(np.abs(np.einsum("ij,ij->i", fixed, q)), 1.0)
    assert fixed[0, 0] >= 0 and (np.einsum("ij,ij->i", fixed[1:], fixed[:-1]) >= 0).all()
    assert np.array_equal(R.hemisphere_fix(fixed), fixed)


def test_hemisphere_violations_rejected():
    ref = make()
    ref.q[25:, 3:7] *= -1                       # flip mid-track
    with pytest.raises(R.ReferenceError, match="sign flip at sample 25"):
        ref.validate()
    ref = make()
    ref.q[:, 3:7] *= -1                         # whole track negative: sample 0 has w < 0
    with pytest.raises(R.ReferenceError, match="w >= 0"):
        ref.validate()


def test_non_unit_quaternion_rejected():
    ref = make()
    ref.q[5, 3:7] *= 1.01
    with pytest.raises(R.ReferenceError, match="unit"):
        ref.validate()


@pytest.mark.parametrize("mutate,match", [
    (lambda r: r.events.append({"kind": "x", "t_sim": r.t0}), "exactly the keys"),
    (lambda r: r.events.append({"kind": "x", "t_sim": r.t0, "frame_sub": 0, "extra": 1}), "exactly the keys"),
    (lambda r: r.events.append({"kind": "Bad Kind", "t_sim": r.t0 + 1.0 / 600, "frame_sub": 1}), "kind"),
    (lambda r: r.events.append({"kind": "ok", "t_sim": r.t0 + 50.0 / 600, "frame_sub": 49}), "frame_sub is not"),
    (lambda r: r.events.append({"kind": "ok", "t_sim": r.t0 + 50.0 / 600, "frame_sub": 50.0}), "must be an int"),
    (lambda r: r.events.append({"kind": "ok", "t_sim": r.t0 + 5.0, "frame_sub": 3000}), "outside"),
    (lambda r: r.events.append({"kind": "ok", "t_sim": r.t0 + 2.0 / 600, "frame_sub": 2}), "sorted"),
    (lambda r: setattr(r, "meta", {**META, "x": float("nan")}), "non-finite"),
    (lambda r: setattr(r, "contact_flags", r.contact_flags.astype(np.uint8)), "bool"),
    (lambda r: setattr(r, "qvel", r.qvel[:, :-1].copy()), "qvel must be"),
    (lambda r: setattr(r, "contact_names", ("foot_right", "foot_right")), "unique"),
])
def test_validation_rejects(mutate, match):
    ref = make()
    mutate(ref)
    with pytest.raises(R.ReferenceError, match=match):
        ref.validate()


def test_nonfinite_and_dtype_rejected():
    ref = make()
    ref.q[3, 0] = np.nan
    with pytest.raises(R.ReferenceError, match="non-finite"):
        ref.validate()
    ref = make()
    ref.q = ref.q.astype(np.float32)
    with pytest.raises(R.ReferenceError, match="float64"):
        ref.validate()


def test_sample_zero_flag_has_no_touchdown():
    c = np.array([[True], [True], [False], [False], [True]])
    ev = R.events_from_contact(c, ("foot_left",), 0.0)
    assert [(e["kind"], e["frame_sub"]) for e in ev] == [("takeoff:foot_left", 2), ("touchdown:foot_left", 4)]


def test_deepcopy_independent():
    ref = make()
    c = copy.deepcopy(ref)
    c.q[0, 0] += 1
    assert ref.q[0, 0] != c.q[0, 0]


def test_clamp_rule_enforced():
    ref = make()
    ref.qvel[6, 7] = 0.1                       # clamped sample with a non-zero velocity
    with pytest.raises(R.ReferenceError, match="zero_clamped"):
        ref.validate()
    ref = make()
    ref.qacc[6, 7] = 0.1
    with pytest.raises(R.ReferenceError, match="zero_clamped"):
        ref.validate()
    ref = make()
    ref.clamped = None
    with pytest.raises(R.ReferenceError, match="needs the `clamped` mask"):
        ref.validate()
    ref = make()
    ref.meta["clamp_velocity_rule"] = "source"
    ref.qvel[6, 7] = 0.1
    ref.validate()                              # 'source' makes no consistency claim
    ref.meta["clamp_velocity_rule"] = "nonsense"
    with pytest.raises(R.ReferenceError, match="clamp_velocity_rule"):
        ref.validate()


@pytest.mark.parametrize("key", list(META))
def test_required_meta_keys(key):
    ref = make()
    del ref.meta[key]
    with pytest.raises(R.ReferenceError, match="missing required keys"):
        ref.validate()


@pytest.mark.parametrize("key,val,match", [
    ("model_profile", {"legs": "athlete"}, "model_profile"),
    ("model_digest", "abc", "model_digest"),
    ("model_digest", {"format": "x", "rev": 1, "hash": "abc"}, "model_digest"),
    ("model_digest", {"format": "x", "rev": 1}, "model_digest"),
    ("model_digest", {"format": "other-format", "rev": 1, "hash": "a" * 64}, "needs"),
    ("model_digest", {"format": R.DIGEST_FORMAT, "rev": 99, "hash": "a" * 64}, "needs"),
    ("time_grid_max_dev_s", -1e-9, ">= 0"),
    ("t_clip0_s", 0.5, "t_clip0_s"),
    ("clip_sha256", "G" * 64, "clip_sha256"),
    ("pad_s", {"pre": -1, "post": 0}, "pad_s"),
    ("spline", "", "spline"),
    ("sim_time_of_clip_zero_s", "0.5", "sim_time_of_clip_zero_s"),
    ("joint_names", ["a"], "joint_names"),
])
def test_meta_value_checks(key, val, match):
    ref = make()
    ref.meta[key] = val
    with pytest.raises(R.ReferenceError, match=match):
        ref.validate()


def test_meta_int_keys_rejected_and_nested_nan():
    ref = make()
    ref.meta["x"] = {1: "a"}
    with pytest.raises(R.ReferenceError, match="keys must be str"):
        ref.validate()
    ref = make()
    ref.meta["x"] = [{"y": float("inf")}]
    with pytest.raises(R.ReferenceError, match="non-finite"):
        ref.validate()


def test_numpy_int_frame_sub_saves(tmp_path):
    ref = make()
    ref.events = [{"kind": "racket_contact", "t_sim": np.float64(ref.t0 + 12.0 / 600), "frame_sub": np.int64(12)}]
    back = R.Reference600.load(ref.save(tmp_path / "r.npz"))
    assert back.events[0]["frame_sub"] == 12 and type(back.events[0]["frame_sub"]) is int


def test_kind_trailing_newline_rejected():
    ref = make()
    ref.events = [R.make_event("racket_contact\n", ref.t0 + 1.0 / 600, ref.t0)]
    with pytest.raises(R.ReferenceError, match="kind"):
        ref.validate()


def test_save_returns_real_path(tmp_path):
    p = make().save(tmp_path / "x.ref600")
    assert p.name == "x.ref600.npz" and p.exists()
    p2 = make().save(tmp_path / "y.npz")
    assert p2.name == "y.npz" and p2.exists()


def test_non_contiguous_rejected():
    ref = make()
    ref.q = np.asfortranarray(ref.q)
    with pytest.raises(R.ReferenceError, match="C-contiguous"):
        ref.validate()


def test_foreign_npz_raises_reference_error(tmp_path):
    p = tmp_path / "f.npz"
    np.savez(p, a=np.zeros(3))
    with pytest.raises(R.ReferenceError):
        R.Reference600.load(p)
    np.savez(p, format=np.array(R.FORMAT))        # right tag, nothing else
    with pytest.raises(R.ReferenceError):
        R.Reference600.load(p)
    with pytest.raises(R.ReferenceError):
        R.Reference600.load(tmp_path / "missing.npz")


def test_hemisphere_w_zero():
    q = np.array([[0.0, -1.0, 0.0, 0.0], [0.0, -1.0, 0.0, 0.0]])
    f = R.hemisphere_fix(q)
    assert (f[0] == [0.0, 1.0, 0.0, 0.0]).all()
    ref = make()
    ref.q[:, 3:7] = f[0]
    ref.q[:, 3:7] = [0.0, 1.0, 0.0, 0.0]
    ref.validate()
    ref.q[:, 3:7] = [0.0, -1.0, 0.0, 0.0]
    with pytest.raises(R.ReferenceError, match="w >= 0"):
        ref.validate()


def test_optional_mask_shapes():
    ref = make()
    ref.key_mask = ref.key_mask[:-1].copy()
    with pytest.raises(R.ReferenceError, match="key_mask"):
        ref.validate()
    ref = make()
    ref.strict_mask = np.zeros(ref.n, bool)
    ref.validate()


def test_model_digest_meta_accepted():
    ref = make()
    ref.meta["model_digest"] = {"format": "physanim-model-digest", "rev": 1, "hash": "a" * 64}
    ref.validate()
    ref.meta["model_digest"]["json"] = "{}"
    ref.validate()
    ref.meta["model_digest"] = None
    ref.validate()


def test_clamp_mask_on_root_dofs_rejected():
    ref = make()
    ref.clamped[3, 2] = True
    ref.qvel[3, 2] = 0.0
    ref.qacc[3, 2] = 0.0
    with pytest.raises(R.ReferenceError, match="root dofs"):
        ref.validate()


def test_digest_constants_match_model_module():
    pytest.importorskip("mujoco")
    from physanim import model as M
    assert (R.DIGEST_FORMAT, R.DIGEST_REV) == (M.DIGEST_FORMAT, M.DIGEST_REV)
