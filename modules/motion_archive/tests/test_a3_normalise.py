"""A3 normalisation: AR16 leaf accounting, key maps, value maps, derived fields, the originals zip (acceptance 6, 7, 8, 20)."""
from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pytest

from a3_helpers import make_a3, write_clip
from conftest import entry_ids
from motion_archive import ids, normalise as nm
from motion_archive.errors import GateFailure, IOFailure, UsageError
from motion_archive.lint import Rules


def _run(tmp_path, monkeypatch, mode, **clip):
    a = make_a3(tmp_path, monkeypatch, plugin=True)
    monkeypatch.setenv("A3_MODE", mode)
    write_clip(a.legacy, "walk", **clip)
    r = a.plan(adapter="toy-mut")
    assert r.code == 0, r
    sha = a.plan_sha(r)
    assert a.approve(sha).code == 0
    lines = a.env.lines()
    out = a.env.work / "apply.json"
    r = a.apply(sha, "--json", out)
    doc = json.loads(out.read_text()) if out.exists() else {}
    return a, r, doc, lines


def _ar16(doc):
    return next(g for g in doc["gates"] if g["id"] == "AR16")


# ------------------------------------------------------------------ end to end (acceptance 6, 7, 8, 20)

def test_unmutated_record_ar16_pass(tmp_path, monkeypatch):
    a, r, doc, _ = _run(tmp_path, monkeypatch, "")
    assert r.code == 0 and _ar16(doc)["status"] == "PASS"
    d = _ar16(doc)["detail"]
    assert d["leaves"] == d["mapped"] == 6 and d["missing"] == 0


def test_removed_key_mapping_is_ar16_fail_and_apply_writes_nothing(tmp_path, monkeypatch):
    a, r, doc, lines = _run(tmp_path, monkeypatch, "dropkey")
    assert r.code == 1
    g = _ar16(doc)
    assert g["status"] == "FAIL" and g["detail"]["missing"] == 1 and g["value"] == 1
    assert a.env.lines() == lines and entry_ids(a.env) == [] and not list(a.zips.iterdir())


def test_wrong_value_translation_is_ar16_fail(tmp_path, monkeypatch):
    a, r, doc, lines = _run(tmp_path, monkeypatch, "badvalue")
    assert r.code == 1 and _ar16(doc)["detail"]["value_diffs"] == 1
    assert a.env.lines() == lines and entry_ids(a.env) == []


def test_correct_value_translation_passes(tmp_path, monkeypatch):
    a, r, doc, _ = _run(tmp_path, monkeypatch, "goodvalue")
    assert r.code == 0 and _ar16(doc)["status"] == "PASS" and len(entry_ids(a.env)) == 1


def test_dropped_reason_outside_the_list_is_exit_2(tmp_path, monkeypatch):
    a, r, doc, lines = _run(tmp_path, monkeypatch, "badreason")
    assert r.code == 2 and "closed list" in r.err
    assert a.env.lines() == lines and entry_ids(a.env) == []


def test_derived_field_dropped_without_recompute_is_ar16_fail(tmp_path, monkeypatch):
    a, r, doc, lines = _run(tmp_path, monkeypatch, "recompute_none")
    assert r.code == 1 and _ar16(doc)["detail"]["unrecomputable"] == 1
    assert a.env.lines() == lines


def test_derived_field_with_matching_recompute_passes(tmp_path, monkeypatch):
    a, r, doc, _ = _run(tmp_path, monkeypatch, "recompute_ok")
    assert r.code == 0 and _ar16(doc)["detail"]["dropped"] == 1 and _ar16(doc)["status"] == "PASS"


def test_derived_field_whose_value_does_not_hold_is_ar16_fail(tmp_path, monkeypatch):
    a, r, doc, lines = _run(tmp_path, monkeypatch, "recompute_ok", extra_meta={"n_joints": 5})
    assert r.code == 1 and _ar16(doc)["detail"]["recompute_diffs"] == 1
    assert a.env.lines() == lines


# ------------------------------------------------------------------ leaves

def test_leaves_pointer_escapes_and_empties():
    doc = {"a/b": {"c~d": [1, {"e": None}]}, "empty": {}, "lst": [], "t": (1, 2)}
    lv = nm.leaves(doc)
    assert lv["/a~1b/c~0d/0"] == 1 and lv["/a~1b/c~0d/1/e"] is None
    assert lv["/empty"] == {} and lv["/lst"] == [] and lv["/t/0"] == 1
    assert nm.get_pointer(doc, "/a~1b/c~0d/1/e") == (True, None)
    assert nm.get_pointer(doc, "/a~1b/zz") == (False, None)
    assert nm.get_pointer(doc, "/a~1b/c~0d/9") == (False, None)
    assert nm.get_pointer(doc, "/a~1b/c~0d/x") == (False, None)
    assert nm.get_pointer(doc, "/empty/x/y") == (False, None)
    assert nm.get_pointer(doc, "") == (True, doc)
    assert nm.leaves(5) == {"": 5}


def test_leaf_equal_semantics():
    assert nm.leaf_equal(1, 1) and not nm.leaf_equal(1, True) and not nm.leaf_equal(True, 1) and nm.leaf_equal(True, True)
    assert nm.leaf_equal(0.1, 0.1) and not nm.leaf_equal(0.1, 0.1000000000000001)
    assert nm.leaf_equal(0.1, "0.1") and not nm.leaf_equal(1, 1.0) and not nm.leaf_equal("1", 1)
    assert nm.leaf_equal("a", "a") and not nm.leaf_equal("a", "b") and nm.leaf_equal(None, None)
    assert nm.leaf_sha256({"b": 1, "a": 2}) == nm.leaf_sha256({"a": 2, "b": 1})
    assert nm.leaf_sha256("x") != nm.leaf_sha256("y")


# ------------------------------------------------------------------ check_normalisation branches

def _km(tmp_path, doc, targets, new_doc=None, value_map=None):
    p = tmp_path / "orig.json"
    p.write_text(json.dumps(doc), encoding="utf-8")
    return nm.KeyMap(p, new_doc if new_doc is not None else json.loads(json.dumps(doc)), targets, value_map or {})


def test_check_identity_pass_and_counts(tmp_path):
    doc = {"a": 1, "b": [True, "x"]}
    km = _km(tmp_path, doc, {p: p for p in nm.leaves(doc)})
    r = nm.check_normalisation(km)
    assert r.ok and (r.leaves, r.mapped) == (3, 3)
    assert nm.Ar16().ok is True


def test_check_extra_target_is_fail(tmp_path):
    doc = {"a": 1}
    km = _km(tmp_path, doc, {"/a": "/a", "/ghost": "/a"})
    r = nm.check_normalisation(km)
    assert not r.ok and r.extra == 1


def test_check_changed_value_and_missing_new_leaf(tmp_path):
    doc = {"a": 1, "b": 2}
    km = _km(tmp_path, doc, {"/a": "/a", "/b": "/b"}, new_doc={"a": 1, "b": 3})
    assert nm.check_normalisation(km).value_diffs == 1
    km = _km(tmp_path, doc, {"/a": "/a", "/b": "/b"}, new_doc={"a": 1})
    assert nm.check_normalisation(km).value_diffs == 1


def test_check_float_compares_by_repr(tmp_path):
    doc = {"x": 0.1}
    assert nm.check_normalisation(_km(tmp_path, doc, {"/x": "/x"}, new_doc={"x": "0.1"})).ok      # hashed JSON carries repr text
    assert not nm.check_normalisation(_km(tmp_path, doc, {"/x": "/x"}, new_doc={"x": 0.1000000000000001})).ok


def test_check_redacted_hash(tmp_path):
    doc = {"secret": "value"}
    ok = _km(tmp_path, doc, {"/secret": {"redacted": nm.leaf_sha256("value")}}, new_doc={})
    r = nm.check_normalisation(ok)
    assert r.ok and r.redacted == 1
    bad = _km(tmp_path, doc, {"/secret": {"redacted": nm.leaf_sha256("other")}}, new_doc={})
    r = nm.check_normalisation(bad)
    assert not r.ok and r.value_diffs == 1


@pytest.mark.parametrize("tool,src,val,good", [
    ("copy", ["/a"], 5, True), ("copy", ["/l"], 5, False),                 # copy needs exactly one leaf
    ("count", ["/l"], 3, True), ("count", ["/l"], 2, False),
    ("sum", ["/l"], 6, True), ("sum", ["/l"], 7, False),
    ("max", ["/l"], 3, True), ("min", ["/l"], 1, True), ("min", ["/l"], 2, False),
    ("sum", ["/s"], 1, False),                                              # a string is not numeric
    ("sum", ["/nothing"], 0, False),                                        # nothing to reduce
    ("nosuchtool", ["/a"], 5, False),
])
def test_recompute_tools(tmp_path, tool, src, val, good):
    doc = {"a": 5, "l": [1, 2, 3], "s": "x", "d": val}
    targets = {p: p for p in nm.leaves(doc) if p != "/d"}
    targets["/d"] = {"dropped": "derived_recomputable", "recompute": {"tool": tool, "from": src}}
    new = {k: v for k, v in doc.items() if k != "d"}
    r = nm.check_normalisation(_km(tmp_path, doc, targets, new_doc=new))
    assert r.ok is good


def test_recompute_float_sum_uses_fsum(tmp_path):
    doc = {"l": [0.1, 0.2, 0.3], "d": 0.6}
    t = {"/l/0": "/l/0", "/l/1": "/l/1", "/l/2": "/l/2",
         "/d": {"dropped": "derived_recomputable", "recompute": {"tool": "sum", "from": ["/l"]}}}
    assert nm.check_normalisation(_km(tmp_path, doc, t, new_doc={"l": [0.1, 0.2, 0.3]})).ok


@pytest.mark.parametrize("reason", ["absolute_path", "machine_local", "duplicate_of_field"])
def test_closed_drop_reasons_are_accepted(tmp_path, reason):
    doc = {"a": 1, "p": "x"}
    t = {"/a": "/a", "/p": {"dropped": reason, "recompute": None}}
    r = nm.check_normalisation(_km(tmp_path, doc, t, new_doc={"a": 1}))
    assert r.ok and r.dropped == 1


@pytest.mark.parametrize("bad", [
    {"dropped": "because"}, {"dropped": "absolute_path", "recompute": {"tool": "copy", "from": ["/a"]}},
    {"dropped": "derived_recomputable", "recompute": {"tool": "copy"}},
    {"dropped": "derived_recomputable", "recompute": {"tool": "copy", "from": []}},
    {"dropped": "derived_recomputable", "recompute": {"tool": 1, "from": ["/a"]}},
    {"redacted": "nothex"}, {"other": 1}, 7,
])
def test_malformed_targets_are_usage_errors(tmp_path, bad):
    with pytest.raises(UsageError):
        nm.check_normalisation(_km(tmp_path, {"a": 1}, {"/a": bad}, new_doc={}))


def test_unreadable_or_invalid_original(tmp_path):
    km = nm.KeyMap(tmp_path / "missing.json", {}, {})
    with pytest.raises(IOFailure):
        nm.check_normalisation(km)
    p = tmp_path / "bad.json"
    p.write_text("{", encoding="utf-8")
    with pytest.raises(UsageError):
        nm.check_normalisation(nm.KeyMap(p, {}, {}))


def test_ar16_add_sums():
    a, b = nm.Ar16(leaves=2, mapped=2), nm.Ar16(leaves=1, missing=1)
    a.add(b)
    assert (a.leaves, a.mapped, a.missing) == (3, 2, 1) and not a.ok
    assert a.as_detail()["missing"] == 1


# ------------------------------------------------------------------ auto key map

def test_auto_key_map_drops_paths_and_redacts_lint_failures(tmp_path):
    rules = Rules.load(base=tmp_path, private_patterns="off", archive_root="archive")
    drive = "C" + ":" + chr(92)
    doc = {"p": drive + "tmpdir" + chr(92) + "x.npz", "q": "/" + "home/dir/y", "mail": "a" + "@" + "b.co", "ok": "fine", "n": 3}
    p = tmp_path / "d.json"
    p.write_text(json.dumps(doc), encoding="utf-8")
    km = nm.auto_key_map(p, doc, rules=rules, location="t")
    assert km.targets["/p"]["dropped"] == "absolute_path" and km.targets["/q"]["dropped"] == "absolute_path"
    assert km.targets["/ok"] == "/ok" and "p" not in km.new_doc and "q" not in km.new_doc
    assert "redacted" in km.targets["/mail"] and "mail" not in km.new_doc
    assert nm.check_normalisation(km).ok


def test_auto_key_map_keeps_list_positions(tmp_path):
    doc = {"l": ["C" + ":" + chr(92) + "a", "x", "y"]}
    p = tmp_path / "d.json"
    p.write_text(json.dumps(doc), encoding="utf-8")
    km = nm.auto_key_map(p, doc)
    assert km.new_doc["l"] == [None, "x", "y"] and nm.check_normalisation(km).ok


def test_key_map_doc_has_only_hashes(tmp_path):
    doc = {"anahtarkelime": 1}
    km = _km(tmp_path, doc, {"/anahtarkelime": "/key"}, new_doc={"key": 1})
    d = nm.key_map_doc([km])
    s = json.dumps(d)
    assert "anahtarkelime" not in s and nm.path_sha256("/anahtarkelime") in s and d["schema"] == "key-map/1"
    assert nm.check_normalisation(km).ok


# ------------------------------------------------------------------ zip and fingerprint

def test_zip_deterministic_and_verifiable(tmp_path):
    f1, f2 = tmp_path / "a.bin", tmp_path / "b.bin"
    f1.write_bytes(b"one" * 100)
    f2.write_bytes(b"two")
    i1 = nm.write_originals_zip(tmp_path / "z1" / "o.zip", {"x/b": f2, "x/a": f1})
    i2 = nm.write_originals_zip(tmp_path / "z2" / "o.zip", {"x/a": f1, "x/b": f2})
    assert i1["sha256"] == i2["sha256"] and [m["size"] for m in i1["members"]] == [300, 3]
    assert nm.verify_originals_zip(tmp_path / "z1" / "o.zip", i1)
    with zipfile.ZipFile(tmp_path / "z1" / "o.zip") as z:
        assert z.namelist() == ["x/a", "x/b"] and {i.date_time for i in z.infolist()} == {(1980, 1, 1, 0, 0, 0)}


def test_zip_verify_fails_on_tamper_and_missing(tmp_path):
    f = tmp_path / "a.bin"
    f.write_bytes(b"data")
    info = nm.write_originals_zip(tmp_path / "o.zip", {"a": f})
    assert nm.verify_originals_zip(tmp_path / "o.zip", info)
    bad = dict(info, members=[dict(info["members"][0], sha256="0" * 64)])
    assert not nm.verify_originals_zip(tmp_path / "o.zip", bad)
    assert not nm.verify_originals_zip(tmp_path / "o.zip", dict(info, sha256="0" * 64))
    (tmp_path / "o.zip").write_bytes(b"not a zip")
    assert not nm.verify_originals_zip(tmp_path / "o.zip", info)
    assert not nm.verify_originals_zip(tmp_path / "gone.zip", info)


def test_zip_write_failures_leave_nothing(tmp_path):
    f = tmp_path / "a.bin"
    f.write_bytes(b"data")
    (tmp_path / "isdir").mkdir()
    with pytest.raises(IOFailure):
        nm.write_originals_zip(tmp_path / "isdir", {"a": f})
    with pytest.raises(IOFailure):
        nm.write_originals_zip(tmp_path / "o.zip", {"a": tmp_path / "missing.bin"})
    assert not list(tmp_path.glob("*.partial")) and not (tmp_path / "o.zip").exists()
    blocker = tmp_path / "blocker"
    blocker.write_text("x", encoding="utf-8")
    with pytest.raises(IOFailure):
        nm.write_originals_zip(blocker / "sub" / "o.zip", {"a": f})


def test_zip_inside_repo():
    assert nm.zip_inside_repo(Path("."), Path("."))
    assert not nm.zip_inside_repo(Path("/definitely/elsewhere"), Path("."), None)


def test_tree_fingerprint_notices_every_change(tmp_path):
    (tmp_path / "s").mkdir()
    f = tmp_path / "s" / "a.txt"
    f.write_bytes(b"x")
    base = nm.tree_fingerprint(tmp_path)
    assert nm.tree_fingerprint(tmp_path) == base
    f.write_bytes(b"xy")
    c1 = nm.tree_fingerprint(tmp_path)
    assert c1 != base
    import os
    os.utime(f, ns=(1, 1))
    c2 = nm.tree_fingerprint(tmp_path)
    assert c2 != c1
    (tmp_path / "s" / "new.txt").write_bytes(b"")
    c3 = nm.tree_fingerprint(tmp_path)
    assert c3 != c2
    f.rename(tmp_path / "s" / "moved.txt")
    assert nm.tree_fingerprint(tmp_path) != c3
