"""The committed real-physics segments of the 3D bridge: hashes, recorded gates, the X06 source parity, the jump insert, the chain tool's helpers."""
import hashlib
import importlib.util
import json
import re
from pathlib import Path

import numpy as np
import pytest

from render_qa.insert_check import run

REPO = Path(__file__).resolve().parents[2]
KIT = REPO / "modules" / "remotion-kit"
SEG = KIT / "test" / "segments"
pytestmark = pytest.mark.skipif(not SEG.is_dir(), reason="segments are not in this checkout")


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def tool():
    spec = importlib.util.spec_from_file_location("regenerate_segment", KIT / "tools" / "regenerate_segment.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.mark.parametrize("name", ["jump", "fall"])
def test_provenance_hashes_match_the_committed_files(name):
    d = SEG / name
    text = (d / "PROVENANCE.md").read_text(encoding="utf-8")
    rows = re.findall(r"^\| `([^`]+)` \| `([0-9a-f]{64})` \|$", text, flags=re.M)
    assert rows, "no file hashes in PROVENANCE.md"
    for rel, h in rows:
        assert sha(d / rel) == h, rel
    listed = {r for r, _ in rows}
    for p in d.rglob("*"):
        rel = p.relative_to(d).as_posix()
        if p.is_file() and p.name != "PROVENANCE.md" and not rel.startswith("insert/f"):
            assert rel in listed, f"{rel} is not in the provenance table"


@pytest.mark.parametrize("name", ["jump", "fall"])
def test_no_machine_path_or_private_word_in_text_files(name):
    for p in (SEG / name).rglob("*"):
        if p.suffix in (".md", ".json") and p.is_file():
            t = p.read_text(encoding="utf-8")
            assert not re.search(r"[A-Za-z]:[\/]", t), p.name
            assert "Users" not in t and "AppData" not in t, p.name


@pytest.mark.parametrize("name", ["jump", "fall"])
def test_recorded_gates_and_truth_files(name):
    d = SEG / name
    chain = json.loads((d / "chain.json").read_text(encoding="utf-8"))
    gates = {g["id"]: g["status"] for g in chain["check_gates"]}
    assert gates == {"X01": "PASS", "X02": "PASS", "X05": "PASS", "X06": "FAIL", "X07": "PASS"}   # X06 is a finding
    assert [g["status"] for g in chain["transfer_gates"]["gates"]] == ["PASS"] * 3
    fk = json.loads((d / "fk.json").read_text(encoding="utf-8"))
    assert fk["fk_npz_sha256"] == sha(d / "fk.npz")
    assert float(fk["fps"][0]) == 30.0 and len(fk["frames"]) == 61
    pos = np.array(fk["pos"])
    assert pos.shape == (61, len(fk["names"]), 3)
    with np.load(d / "fk.npz") as z:
        assert np.array_equal(z["pos"], pos)
    assert (d / "body.glb").read_bytes()[:4] == b"glTF"


def test_jump_insert_meets_the_contract_with_the_racket_hidden():
    bad, warn, data = run(SEG / "jump" / "insert", fps=30, frames=61)
    assert bad == [] and data["coverage"]["frames_measured"] == 61
    assert data["blender"] == "5.3.0"
    assert 0.0 < data["coverage"]["max_share"] < 0.5          # information only
    names = json.loads((SEG / "jump" / "chain.json").read_text(encoding="utf-8"))["steps"][-1]["command"]
    assert "--hide racket_face,racket_handle" in names


def test_cut_is_deterministic_and_foot_slip_is_measured(tmp_path):
    t = tool()
    rec = tmp_path / "rec.npz"
    np.savez(rec, qpos_A=np.arange(40, dtype=float).reshape(20, 2), t_step=np.arange(100, 120))
    a, b = tmp_path / "a.npz", tmp_path / "b.npz"
    info = t.cut_rec(rec, "A", 105, 110, a)
    t.cut_rec(rec, "A", 105, 110, b)
    assert info["samples"] == 6 and a.read_bytes() == b.read_bytes()
    with np.load(a) as z:
        assert z["t_step"].tolist() == [105, 106, 107, 108, 109, 110] and z["qpos_A"].shape == (6, 2)
    with pytest.raises(SystemExit):
        t.cut_rec(rec, "A", 90, 110, tmp_path / "c.npz")
    names = ["foot1_left", "foot1_right", "foot2_left", "foot2_right"]
    pos = np.zeros((3, 4, 3))
    pos[1, :, 0] = 0.01                     # every foot leaf moves 10 mm between frames 0 and 1, all on the ground
    pos[2, :, 0] = 0.01
    fk = tmp_path / "fk.npz"
    np.savez(fk, names=np.array(names), pos=pos, frames=np.arange(3.0), fps=np.array([30.0]))
    s = t.foot_slip_mm(fk)
    assert s["pairs"] == 8 and abs(s["max_mm_per_frame"] - 10.0) < 1e-9


def model_hinges(model_xml: Path) -> list[dict]:
    """[{name, qposadr, range}] of the hinges of a model file, read from the XML alone (no MuJoCo): qpos holds 7 values
    for the free root joint, then one per hinge in document order."""
    import xml.etree.ElementTree as ET
    out, adr = [], 0
    for j in ET.parse(model_xml).getroot().iter("joint"):
        if j.get("name") is None:
            continue                                  # a default class, not a joint of the tree
        if j.get("type") == "free":
            adr += 7
            continue
        lo, hi = (float(v) for v in j.get("range").split())
        out.append({"name": j.get("name"), "qposadr": adr, "range": [lo, hi]})
        adr += 1
    return out


def raw_excess(name: str, label: str) -> tuple[dict, int]:
    """Per hinge: samples outside the model range by more than 1e-6 rad and the worst excess, from the raw recording."""
    h = model_hinges(SEG / name / "src" / "model.xml")
    with np.load(SEG / name / "src" / "rec.npz") as z:
        q = z[f"qpos_{label}"]
    assert q.shape[1] == 7 + len(h)
    out = {}
    for j in h:
        v = q[:, j["qposadr"]]
        ex = np.maximum(j["range"][0] - v, v - j["range"][1])
        if (ex > 1e-6).any():
            out[j["name"]] = {"samples_out": int((ex > 1e-6).sum()), "worst_excess_rad": float(ex.max())}
    return out, len(q)


LABEL = {"jump": "J3", "fall": "I4"}


@pytest.mark.parametrize("name", ["jump", "fall"])
def test_x06_failure_is_the_recordings_own_excess_and_the_chain_adds_nothing(name):
    """X06 FAIL is a property of the source: MuJoCo joint limits are soft and the recording leaves them. The chain is
    exact (clip values equal the recording) and X06 reports the same excess, recomputed here from the committed record."""
    t = tool()
    chain = json.loads((SEG / name / "chain.json").read_text(encoding="utf-8"))
    raw, n = raw_excess(name, LABEL[name])
    jr = chain["joint_range"]
    assert raw and jr["samples"] == n
    assert set(jr["source"]) == set(raw)
    for j, v in raw.items():
        assert jr["source"][j]["samples_out"] == v["samples_out"]
        assert abs(jr["source"][j]["worst_excess_rad"] - v["worst_excess_rad"]) < 1e-9
    assert jr["chain_clip_vs_source_max_abs_diff_rad"] == 0.0            # clip.npz holds the recorded values
    x06 = next(g for g in chain["check_gates"] if g["id"] == "X06")
    par = t.x06_source_parity(raw, x06)
    assert par["ok"], par["problems"]
    assert jr["x06_parity"] == par and par["range_sources"] == 3         # sidecar, model and scene each count a sample
    assert abs(x06["value"] - max(v["worst_excess_rad"] for v in raw.values())) <= 1e-6
    # IP03 (the import clamp) counts exactly the same samples
    cl = jr["import_clamp"]
    assert cl["gate"] == "IP03" and cl["status"] == "WARN" and cl["equals_raw_recording"] is True
    assert cl["clamped_samples"] == {j: v["samples_out"] for j, v in raw.items()}
    assert cl["clamped_total"] == sum(v["samples_out"] for v in raw.values())


def test_x06_source_parity_still_fails_a_violation_the_chain_creates():
    t = tool()
    raw = {"hip_y": {"samples_out": 10, "worst_excess_rad": 0.1}, "ankle": {"samples_out": 4, "worst_excess_rad": 0.5}}
    gate = {"id": "X06", "status": "FAIL", "value": 0.5000004,
            "failed": ["hip_y: 30 value(s) outside the range, worst by 1.000e-1 rad",
                       "ankle: 12 value(s) outside the range, worst by 5.000e-1 rad"]}
    assert t.x06_source_parity(raw, gate)["ok"]
    for what, g in {
        "extra joint": {**gate, "failed": [*gate["failed"], "knee: 3 value(s) outside the range, worst by 1.000e-3 rad"]},
        "joint missing": {**gate, "failed": gate["failed"][:1]},
        "larger worst": {**gate, "failed": [gate["failed"][0].replace("1.000e-1", "1.200e-1"), gate["failed"][1]]},
        "worst value off": {**gate, "value": 0.51},
        "count not a multiple": {**gate, "failed": [gate["failed"][0].replace("30", "31"), gate["failed"][1]]},
        "sources differ": {**gate, "failed": [gate["failed"][0], gate["failed"][1].replace("12", "8")]},
        "status PASS": {**gate, "status": "PASS"},
        "garbled line": {**gate, "failed": [*gate["failed"], "something else"]},
    }.items():
        assert not t.x06_source_parity(raw, g)["ok"], what
    # a clean recording and a clean gate agree; a violation without a raw excess does not
    assert t.x06_source_parity({"a": {"samples_out": 0, "worst_excess_rad": 0.0}}, {"id": "X06", "status": "PASS", "value": None})["ok"]
    assert not t.x06_source_parity({}, gate)["ok"]


def test_source_excess_counts_by_tolerance():
    t = tool()
    q = np.zeros((5, 3))
    q[:, 2] = [0.0, 0.5, 0.5 + 5e-7, 0.5 + 2e-6, -0.2]
    r = t.source_excess(q, [{"name": "h", "qposadr": 2, "range": [-0.1, 0.5]}], 1e-6)
    assert r["h"]["samples_out"] == 2 and abs(r["h"]["worst_excess_rad"] - 0.1) < 1e-12


@pytest.mark.parametrize("name,worst_mm,over,fall_frames", [("jump", 106.2, 2, 9), ("fall", 49.9, 52, 22)])
def test_the_body_is_the_clamped_pose_and_the_chain_says_so(name, worst_mm, over, fall_frames):
    """The glTF body is the pose after the import clamp, not the recording: the recorded gap is part of chain.json."""
    chain = json.loads((SEG / name / "chain.json").read_text(encoding="utf-8"))
    b = chain["body_vs_recording"]
    assert abs(b["worst_mm"] - worst_mm) < 0.06 and b["frames_over_1mm"] == over and b["frames"] == 61
    assert b["foot_below_floor"]["frames_body"] == fall_frames
    assert chain["foot_slip_fk"] == {k: b["foot_slip_body"][k] for k in chain["foot_slip_fk"]}
    t = tool()
    assert t.foot_slip_mm(SEG / name / "fk.npz") == b["foot_slip_body"]
    assert chain["joint_range"]["import_clamp"]["clamped_total"] > 0


def test_text_files_have_lf_line_ends_and_no_file_is_over_500_lines():
    """A generated text file written with CRLF hashes differently on another platform (the provenance tables hash bytes)."""
    n = 0
    for root in (SEG, KIT / "test" / "fixtures", KIT / "blender", KIT / "tools", KIT / "schema", KIT / "docs"):
        for p in root.rglob("*"):
            if p.is_file() and p.suffix in (".json", ".md", ".py", ".xml", ".ts", ".tsx"):
                raw = p.read_bytes()
                assert raw.count(b"\n") <= 500, f"{p.relative_to(KIT)} is over 500 lines"
                n += 1
                if root in (SEG, KIT / "test" / "fixtures"):          # the generated files: the writers emit LF
                    assert b"\r" not in raw, f"{p.relative_to(KIT)} has CR bytes"
    assert n > 20


def test_write_text_lf_and_the_manifest_layout_are_platform_independent(tmp_path):
    t = tool()
    t.write_text_lf(tmp_path / "a.json", '{"a": 1}\n{"b": 2}\n')
    assert (tmp_path / "a.json").read_bytes() == b'{"a": 1}\n{"b": 2}\n'
    import sys
    sys.path.insert(0, str(KIT / "blender"))
    try:
        import manifest_text as mt
    finally:
        sys.path.remove(str(KIT / "blender"))
    m = {"schema": "insert3d/1", "coverage": {"perFrame": [{"alphaShare": 0.1, "bboxPx": [1, 2, 3, 4]}] * 3, "maxShare": 0.1}}
    text = mt.dumps_manifest(m)
    assert json.loads(text) == m and text.endswith("\n") and text.count("\n") < len(json.dumps(m, indent=1).split("\n"))
    mt.write_manifest(tmp_path / "insert.json", m)
    assert (tmp_path / "insert.json").read_bytes() == text.encode("utf-8") and b"\r" not in (tmp_path / "insert.json").read_bytes()
    assert mt.dumps_manifest({"a": 1}) == '{\n "a": 1\n}\n'
    # the committed manifests are in this layout (so their hashes are the hashes of what the writer produces)
    for p in [SEG / "jump" / "insert" / "insert.json", KIT / "test" / "fixtures" / "insert-unit" / "insert.json",
              KIT / "test" / "fixtures" / "insert-unit-agx" / "insert.json"]:
        assert mt.dumps_manifest(json.loads(p.read_text(encoding="utf-8"))) == p.read_text(encoding="utf-8"), p.name
