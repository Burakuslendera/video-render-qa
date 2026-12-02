"""A3 adapters: built-in physanim-clip and reference600, the plugin loader, the CLI plumbing."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import synth
from a3_helpers import make_a3, write_clip
from conftest import entry_ids, open_archive, verify_doc
from motion_archive import adapters as ad
from motion_archive.adapters._common import alias_of, find_model, qvel_from_keys, ticks_of
from motion_archive.adapters.physanim_clip import PhysanimClipAdapter
from motion_archive.adapters.reference600 import Reference600Adapter
from motion_archive.errors import ConfigError, UsageError


def _load(root, rel="walk.npz", cls=PhysanimClipAdapter):
    a = cls()
    cands = a.scan(root)
    c = next(x for x in cands if x.rel_path == rel)
    return a, c, a.load(c)


def test_physanim_clip_record(tmp_path):
    write_clip(tmp_path, "walk", n=31, fps=30)
    write_clip(tmp_path, "ref", kind="reference")
    a = PhysanimClipAdapter()
    cands = a.scan(tmp_path)
    assert [(c.rel_path, c.kind) for c in cands] == [("ref.npz", "reference"), ("walk.npz", "motion")]
    rec = a.load(cands[1])
    arr = rec.motions[0].arrays
    assert arr["t_tick"].tolist()[:3] == [0, 20, 40] and arr["qpos"].shape == (31, 9) and arr["qvel"].shape == (31, 8)
    assert rec.motions[0].joint_names == ["hip", "knee"] and rec.alias == "walk"
    assert rec.l0["sim"]["dt_ticks"] == 20 and rec.l0["controller"]["params"]["qvel"] == "central-difference-of-keys"
    assert rec.originals == [tmp_path / "walk.npz", tmp_path / "walk.json"] and rec.take_file is None
    assert rec.model_xml.name == "walk.model.xml"
    (km,) = rec.key_map.values()
    assert km.source.name == "walk.json"


def test_physanim_clip_skips_non_clips_and_bad_sidecars(tmp_path):
    write_clip(tmp_path, "walk")
    np.savez(tmp_path / "nosidecar.npz", x=np.zeros(3))
    np.savez(tmp_path / "other.npz", x=np.zeros(3))
    (tmp_path / "other.json").write_text('{"format": "something-else"}', encoding="utf-8")
    np.savez(tmp_path / "broken.npz", x=np.zeros(3))
    (tmp_path / "broken.json").write_text("{", encoding="utf-8")
    np.savez(tmp_path / "list.npz", x=np.zeros(3))
    (tmp_path / "list.json").write_text("[1]", encoding="utf-8")
    assert [c.rel_path for c in PhysanimClipAdapter().scan(tmp_path)] == ["walk.npz"]


@pytest.mark.parametrize("drop", ["fps", "t", "root_pos", "root_quat"])
def test_physanim_clip_missing_array_is_adapter_error(tmp_path, drop):
    write_clip(tmp_path, "walk")
    with np.load(tmp_path / "walk.npz") as z:
        d = {k: z[k] for k in z.files if k != drop}
    np.savez(tmp_path / "walk.npz", **d)
    a = PhysanimClipAdapter()
    c = a.scan(tmp_path)[0]
    with pytest.raises(ad.AdapterError):
        a.load(c)


def test_physanim_clip_errors(tmp_path):
    a = PhysanimClipAdapter()
    with pytest.raises(ad.AdapterError):
        a.load(ad.Candidate("x.npz", "motion"))                          # scan has not run
    write_clip(tmp_path, "off", fps=7)
    c = a.scan(tmp_path)[0]
    with pytest.raises(ad.AdapterError, match="600 Hz"):
        a.load(c)
    write_clip(tmp_path, "walk")
    (tmp_path / "walk.model.xml").unlink()
    c = [x for x in a.scan(tmp_path) if x.rel_path == "walk.npz"][0]
    with pytest.raises(ad.AdapterError, match="model file"):
        a.load(c)


def test_physanim_clip_joint_list_variants(tmp_path):
    write_clip(tmp_path, "walk")
    js = tmp_path / "walk.json"
    for joints, ok in (({"hip": {"qposadr": 7}, "knee": {"qposadr": 8}}, True), (["knee", "hip"], True),
                       (["knee", "nonexistent"], False), ([], True)):
        js.write_text(json.dumps({"format": "physanim-clip", "joints": joints}), encoding="utf-8")
        a = PhysanimClipAdapter()
        c = a.scan(tmp_path)[0]
        if ok:
            assert a.load(c).motions[0].joint_names in (["hip", "knee"], ["knee", "hip"])
        else:
            with pytest.raises(ad.AdapterError):
                a.load(c)
    js.write_text(json.dumps({"format": "physanim-clip"}), encoding="utf-8")   # falls back to the q_<name> arrays
    a = PhysanimClipAdapter()
    assert a.load(a.scan(tmp_path)[0]).motions[0].joint_names == ["hip", "knee"]


def test_physanim_clip_array_length_mismatch_is_adapter_error(tmp_path):
    write_clip(tmp_path, "walk")
    with np.load(tmp_path / "walk.npz") as z:
        d = {k: z[k] for k in z.files}
    d["q_hip"] = d["q_hip"][:-1]
    np.savez(tmp_path / "walk.npz", **d)
    a = PhysanimClipAdapter()
    with pytest.raises(ad.AdapterError, match="matching lengths"):
        a.load(a.scan(tmp_path)[0])


def test_physanim_clip_contact_flags_and_hemisphere(tmp_path):
    write_clip(tmp_path, "walk", n=10)
    with np.load(tmp_path / "walk.npz") as z:
        d = {k: z[k] for k in z.files}
    d["foot_contact_right"] = np.arange(10) % 2 == 0
    d["foot_contact_left"] = np.arange(10) % 2 == 1
    d["root_quat"] = d["root_quat"].copy()
    d["root_quat"][5] *= -1                                   # same rotation, other hemisphere
    np.savez(tmp_path / "walk.npz", **d)
    _, _, rec = _load(tmp_path)
    arr = rec.motions[0].arrays
    assert arr["contact_flags"].shape == (10, 2) and arr["contact_names"].tolist() == ["foot_right", "foot_left"]
    assert np.all(arr["qpos"][:, 3] > 0)


def test_qvel_from_keys_known_motion():
    t = np.arange(0, 1.0, 0.1)
    n = len(t)
    q = np.zeros((n, 8))
    q[:, 0] = 2.0 * t                                          # root x velocity 2
    ang = 0.5 * t                                              # rotation about z at 0.5 rad/s
    q[:, 3], q[:, 6] = np.cos(ang / 2), np.sin(ang / 2)
    q[:, 7] = 3.0 * t                                          # hinge rate 3
    v = qvel_from_keys(q, t)
    assert v.shape == (n, 7)
    assert np.allclose(v[1:-1, 0], 2.0) and np.allclose(v[1:-1, 5], 0.5, atol=1e-3) and np.allclose(v[1:-1, 6], 3.0)
    assert np.allclose(v[1:-1, 3:5], 0.0, atol=1e-6)
    assert qvel_from_keys(q[:1], t[:1]).shape == (1, 7)


def test_ticks_and_alias_and_find_model(tmp_path):
    assert ticks_of(np.array([0.0, 1 / 30, 2 / 30])).tolist() == [0, 20, 40]
    with pytest.raises(ad.AdapterError):
        ticks_of(np.array([0.0, 1 / 7]))
    assert alias_of("Walk Run") == "walk-run" and alias_of(chr(252) + "n" + chr(239)) == "" and alias_of("a" * 70) == ""
    f = tmp_path / "x.npz"
    f.write_bytes(b"")
    with pytest.raises(ad.AdapterError):
        find_model(f)
    (tmp_path / "model.xml").write_text("<m/>", encoding="utf-8")
    assert find_model(f).name == "model.xml"
    (tmp_path / "x.model.xml").write_text("<m/>", encoding="utf-8")
    assert find_model(f).name == "x.model.xml"


def _ref600(path: Path, n=40, t0=1.0, nj=2, rev=1, rate=600, names=True):
    q = np.zeros((n, 7 + nj))
    q[:, 3] = 1.0
    q[:, 0] = np.arange(n) * 0.001
    meta = {"joint_names": [f"j{i}" for i in range(nj)] if names else [], "source": "toy"}
    ev = [{"kind": "contact", "t_sim": 1.05, "frame_sub": 3}]
    np.savez(path, format=np.array("physanim-reference600"), rev=np.array(rev), rate_hz=np.array(rate), t0=np.array(t0), q=q,
             qvel=np.zeros((n, 6 + nj), np.float32), contact_flags=np.zeros((n, 2), bool),
             contact_names=np.array(["l", "r"]), events_json=np.array(json.dumps(ev)), meta_json=np.array(json.dumps(meta)))
    (path.parent / (path.stem + ".model.xml")).write_bytes(synth.model_xml("r").encode("ascii"))


def test_reference600_record(tmp_path):
    _ref600(tmp_path / "ref.npz")
    write_clip(tmp_path, "walk")                                # a physanim clip is not a Reference600 file
    a = Reference600Adapter()
    cands = a.scan(tmp_path)
    assert [(c.rel_path, c.kind) for c in cands] == [("ref.npz", "reference")]
    rec = a.load(cands[0])
    arr = rec.motions[0].arrays
    assert arr["t_tick"][0] == 600 and arr["t_tick"].shape == (40,) and rec.events == [{"kind": "contact", "t_tick": 630, "fields": {"frame_sub": 3}}]
    (km,) = rec.key_map.values()
    assert km.source.name == "ref.meta.json" and rec.originals == [tmp_path / "ref.npz"]


@pytest.mark.parametrize("kw,msg", [({"rev": 2}, "revision"), ({"rate": 300}, "revision"), ({"t0": 1.0001}, "grid"),
                                     ({"names": False}, "joint_names")])
def test_reference600_errors(tmp_path, kw, msg):
    _ref600(tmp_path / "ref.npz", **kw)
    a = Reference600Adapter()
    with pytest.raises(ad.AdapterError, match=msg):
        a.load(a.scan(tmp_path)[0])
    with pytest.raises(ad.AdapterError, match="scan"):
        Reference600Adapter().load(ad.Candidate("ref.npz", "reference"))


def test_reference600_unreadable(tmp_path):
    _ref600(tmp_path / "ref.npz")
    a = Reference600Adapter()
    c = a.scan(tmp_path)[0]
    (tmp_path / "ref.npz").write_bytes(b"garbage")
    with pytest.raises(ad.AdapterError, match="cannot be read"):
        a.load(c)


def test_reference600_end_to_end(tmp_path, monkeypatch):
    a = make_a3(tmp_path, monkeypatch)
    _ref600(a.legacy / "ref.npz")
    sha, r = a.full(adapter="reference600")
    assert r.code == 0, r
    assert len(entry_ids(a.env)) == 1
    assert next(iter(open_archive(a.env).fold().entries.values())).kind == "reference"
    assert verify_doc(a.env)[0] == 0


# ------------------------------------------------------------------ plugin loader and CLI plumbing

def _plugin(base: Path, body: str, name="p.py"):
    (base / name).write_text(body, encoding="utf-8")
    return name


def test_plugin_loader_errors(tmp_path):
    with pytest.raises(ConfigError):
        ad.load_plugin("nocolon", tmp_path)
    with pytest.raises(ConfigError):
        ad.load_plugin("p.py:", tmp_path)
    with pytest.raises(UsageError):
        ad.load_plugin(str(tmp_path / "p.py") + ":Plug", tmp_path)
    with pytest.raises(UsageError):
        ad.load_plugin("../p.py:Plug", tmp_path)
    with pytest.raises(ConfigError, match="does not exist"):
        ad.load_plugin("missing.py:Plug", tmp_path)
    _plugin(tmp_path, "raise RuntimeError('boom')")
    with pytest.raises(ConfigError, match="failed to import"):
        ad.load_plugin("p.py:Plug", tmp_path)
    _plugin(tmp_path, "class B: pass")
    with pytest.raises(ConfigError, match="not found"):
        ad.load_plugin("p.py:Plug", tmp_path)
    _plugin(tmp_path, "class Plug:\n    name = 'Bad Name'")
    with pytest.raises(ConfigError, match="name"):
        ad.load_plugin("p.py:Plug", tmp_path)
    _plugin(tmp_path, "class Plug:\n    name = 'good-name'")
    assert ad.load_plugin("p.py:Plug", tmp_path).name == "good-name"


def test_resolve_builtin_plugin_and_unknown(tmp_path, monkeypatch):
    a = make_a3(tmp_path, monkeypatch, plugin=True)
    cfg = open_archive(a.env).cfg
    assert ad.resolve("physanim-clip", cfg).name == "physanim-clip"
    assert ad.resolve("reference600", cfg).name == "reference600"
    assert ad.resolve("toy-mut", cfg).name == "toy-mut"
    with pytest.raises(UsageError):
        ad.resolve("nope", cfg)
    assert a.plan(adapter="nope").code == 2


def test_untranslated_key_message_has_no_key():
    e = ad.UntranslatedKey("tarama-anahtari")
    assert "tarama" not in str(e) and "untranslated key" in str(e) and e.code == 1


def test_plan_with_missing_root_variable_is_exit_2(tmp_path, monkeypatch):
    a = make_a3(tmp_path, monkeypatch)
    write_clip(a.legacy, "walk")
    monkeypatch.delenv("A3_LEGACY")
    assert a.plan().code == 2
    assert a.env.run("import-legacy", "plan", "--adapter", "physanim-clip", "--root", "undefined").code == 2
