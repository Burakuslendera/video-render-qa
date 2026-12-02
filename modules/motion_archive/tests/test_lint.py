"""A1.6 (line lint), A1.7 (text object lint), A1.8 (gate document redaction)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

import conftest
import synth
from conftest import forge, gate, make_env, open_archive, verify_doc

EXTRA = '\n[lint]\nleak_guard_config = "lg.json"\nforbidden_words_file = "words.txt"\n'


def lint_env(tmp_path) -> conftest.Env:
    e = make_env(tmp_path, config_extra=EXTRA)
    (e.base / "lg.json").write_text(json.dumps({"extraPatterns": ["[0-9]{3}_[a-z]+"],
                                                 "scopedPatterns": [{"pattern": "scopedsecret", "exceptPaths": []}]}),
                                    encoding="utf-8")
    (e.base / "words.txt").write_text("# list\nforbiddenalpha\nforbiddenbeta\n", encoding="utf-8")
    return e


def tree(e: conftest.Env) -> dict:
    return {str(p.relative_to(e.base)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (e.base / "archive").rglob("*") if p.is_file()}


USERPATH = "C:\\Users\\"
LINE_CASES = ["D:/x", USERPATH, "\u015f", "a@b.co", "123_lab", "forbiddenalpha", "ForbiddenBETA", "scopedsecret",
              "/home/someone"]


@pytest.mark.parametrize("bad", LINE_CASES)
def test_a1_6_line_lint_rejects_and_hides_text(tmp_path, bad):
    e = lint_env(tmp_path)
    assert e.add(0).code == 0                                   # a clean baseline entry
    before = tree(e)
    for flag in ("--title", "--tag"):
        d = e.clip_files(1)
        r = e.run(*e.add_args(d, flag, f"x {bad} y"))
        assert r.code == 1, (flag, bad, r)
        assert bad not in r.out + r.err and bad.lower() not in (r.out + r.err).lower()
        assert tree(e) == before, "a rejected add must leave no file behind (catalog or objects)"


def test_a1_6_clean_text_passes(tmp_path):
    e = lint_env(tmp_path)
    assert e.add(0, "--title", "A clean title", "--tag", "serve").code == 0


def _obj_case(e, i, kind):
    """Build a clip whose text object `kind` carries forbidden text."""
    tag = f"m{i}"
    xml = synth.model_xml(tag)
    bad = {"w": "forbiddenalpha", "m": "a@b.co", "p": USERPATH + "q"}[kind[1]]
    if kind[0] == "model":
        xml = xml.replace("<worldbody>", f"<!-- {bad} --><worldbody>")
    d = e.work / f"o{i}"
    d.mkdir()
    (d / "model.xml").write_bytes(xml.encode())
    ms = hashlib.sha256(xml.encode()).hexdigest()
    synth.make_l1(d / "clip.npz", ms, seed=i)
    l0 = synth.l0_doc(ms, tag)
    if kind[0] == "l0":
        l0["controller"]["name"] = bad
    conftest.synth.write_json(d / "l0.json", l0)
    conftest.synth.write_json(d / "prov.json", synth.provenance())
    extra = []
    if kind[0] == "rig":
        conftest.synth.write_json(d / "rig.json", {"schema": "scene-l2/1", "bodies": [bad]})
        extra = ["--rig", d / "rig.json"]
    if kind[0] == "events":
        conftest.synth.write_json(d / "rig.json", {"schema": "scene-l2/1"})
        conftest.synth.write_json(d / "events.json", {"schema": "events/1", "events": [{"kind": bad}]})
        extra = ["--rig", d / "rig.json", "--events", d / "events.json"]
    if kind[0] == "gate":
        doc = synth.gate_doc([("G01", "PASS", 0.1, {})])
        doc["gates"][0]["name"] = f"name {bad}"
        conftest.synth.write_json(d / "g.json", doc)
        extra = ["--gates", d / "g.json"]
    return e.add_args(d, *extra)


OBJ_CASES = [("model", "w"), ("model", "m"), ("model", "p"), ("l0", "w"), ("l0", "m"), ("l0", "p"),
             ("rig", "w"), ("rig", "p"), ("events", "m"), ("gate", "w")]


def test_a1_7_ten_text_objects_with_forbidden_text(tmp_path):
    e = lint_env(tmp_path)
    assert e.add(900).code == 0
    before = tree(e)
    files_before = e.tree_files()
    for n, kind in enumerate(OBJ_CASES):
        r = e.run(*_obj_case(e, n, kind))
        assert r.code == 1, (kind, r)
        assert "forbiddenalpha" not in r.out + r.err and "a@b.co" not in r.out + r.err
        assert e.tree_files() == files_before, f"{kind}: a rejected add wrote a new file"
    assert tree(e) == before                                  # zero new files, no changed bytes


def test_a1_8_gate_document_lesson_is_redacted_numbers_kept(tmp_path):
    e = lint_env(tmp_path)
    d = e.clip_files(1)
    doc = synth.gate_doc([("G01", "PASS", 0.41, {"verdict": "PASS", "note": "ok"}),
                          ("G02", "WARN", 3, {"path": USERPATH + "someone"})])
    doc["gates"][0]["lesson"] = "lesson \u015f\u011f text"
    doc["gates"][1]["lesson"] = "R7,B12"                      # clean lesson stays
    gp = conftest.synth.write_json(e.work / "g.json", doc)
    r = e.run(*e.add_args(d, "--gates", gp))
    assert r.code == 0, r
    ent = e.events()[0]["entry"]
    assert ent["gates"]["G01"]["value"] == "0.41" and ent["gates"]["G02"]["value"] == "3"     # numbers unchanged
    ref = ent["gates"]["G01"]["doc"]
    obj = next((e.base / "archive" / "objects").rglob(ref[7:] + ".json"))
    stored = json.loads(obj.read_bytes())
    g1, g2 = stored["gates"]
    assert set(g1["lesson"]) == {"redacted_sha256"} and len(g1["lesson"]["redacted_sha256"]) == 64
    assert g1["value"] == 0.41 and g1["detail"] == {"verdict": "PASS", "note": "ok"}
    assert set(g2["detail"]) == {"redacted_sha256"} and g2["lesson"] == "R7,B12" and g2["value"] == 3
    assert all(b < 128 for b in obj.read_bytes())            # the object is ASCII
    assert verify_doc(e)[0] == 0


def test_a1_6_private_pattern_file_rejects_line_and_objects(tmp_path, monkeypatch):
    pf = tmp_path / "private_patterns.txt"
    pf.write_text("# comment\nzzprivatezz\n", encoding="utf-8")
    monkeypatch.setenv("LEAK_GUARD_PATTERNS", str(pf))
    e = lint_env(tmp_path)
    assert e.add(0).code == 0                                   # clean baseline entry
    before = tree(e)
    files_before = e.tree_files()

    d = e.clip_files(1)
    r = e.run(*e.add_args(d, "--title", "has zzprivatezz inside"))
    assert r.code == 1, r
    msg = r.out + r.err
    assert "private pattern #1" in msg and "location(s)" in msg
    assert "zzprivatezz" not in msg.lower()
    assert e.tree_files() == files_before
    assert tree(e) == before

    viol = open_archive(e).rules.check_json({"entry": {"title": "has zzprivatezz inside"}}, "catalog line")
    assert [(v.rule, v.location) for v in viol] == [("private pattern #1", "catalog line#entry.title")]

    for label, mutate in (("model", "xml"), ("l0", "json")):
        d2 = e.work / f"priv_{label}"
        d2.mkdir()
        tag = f"p_{label}"
        xml = synth.model_xml(tag)
        if mutate == "xml":
            xml = xml.replace("<worldbody>", "<!-- zzprivatezz --><worldbody>")
        (d2 / "model.xml").write_bytes(xml.encode("ascii"))
        ms = hashlib.sha256(xml.encode("ascii")).hexdigest()
        synth.make_l1(d2 / "clip.npz", ms, seed=10 if mutate == "xml" else 11)
        l0 = synth.l0_doc(ms, tag)
        if mutate == "json":
            l0["controller"]["name"] = "ZZPrivateZZ"
        synth.write_json(d2 / "l0.json", l0)
        synth.write_json(d2 / "prov.json", synth.provenance())
        r2 = e.run(*e.add_args(d2))
        assert r2.code == 1, (label, r2)
        msg2 = r2.out + r2.err
        assert "private pattern #1" in msg2 and "location(s)" in msg2
        assert "zzprivatezz" not in msg2.lower()
        assert e.tree_files() == files_before, f"{label}: a rejected add wrote a new file"
        assert tree(e) == before
