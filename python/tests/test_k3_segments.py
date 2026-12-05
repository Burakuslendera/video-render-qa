"""The committed real-physics segments of the 3D bridge: hashes, recorded gates, the jump insert, the chain tool's helpers."""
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
