"""A3 import: plan / approve / apply, O1 zip, lint, take identity (acceptance 1, 9, 10, 11, 12, 13)."""
from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np

from a3_helpers import make_a3, write_clip
from conftest import UNISSUED, entry_ids, forge, open_archive, verify_doc
from motion_archive import ids, importer, normalise
from motion_archive.errors import IOFailure


def _ctx(a):
    arc = open_archive(a.env)
    return arc


def _events(a):
    return a.env.lines()


def _objects(a):
    return sorted(p for p in (a.env.base / "archive" / "objects").rglob("*") if p.is_file())


def _tree(a):
    return a.env.tree_files()


def test_plan_counts_and_source_tree_untouched(tmp_path, monkeypatch):
    """Acceptance 1: 3 used, 4 stable, 3 excluded; the source tree fingerprint does not change."""
    a = make_a3(tmp_path, monkeypatch)
    for i in range(3):
        write_clip(a.legacy, f"used{i}", bad=(i == 2))          # a used candidate enters even with a FAIL gate
    for i in range(4):
        write_clip(a.legacy, f"stable{i}")
    for i in range(3):
        write_clip(a.legacy, f"excl{i}", bad=True)
    d = a.delivery("vid", **a.chain("vid", [f"used{i}.npz" for i in range(3)]))
    before = normalise.tree_fingerprint(a.legacy)
    r = a.plan("--delivery", d)
    assert r.code == 0, r
    after = normalise.tree_fingerprint(a.legacy)
    assert before == after
    doc = a.plan_doc(a.plan_sha(r))
    assert doc["totals"]["used"] == 3 and doc["totals"]["stable"] == 4 and doc["totals"]["excluded"] == 3
    assert "AR38 PASS" in r.out and "owner decides" in r.out
    names = {c["group"] for c in doc["candidates"]}
    assert names == {"used", "stable", "excluded"}
    # no real file name enters a stored document
    raw = json.dumps(doc)
    assert "used0" not in raw and "stable0" not in raw


def test_plan_does_not_write_entries(tmp_path, monkeypatch):
    a = make_a3(tmp_path, monkeypatch)
    write_clip(a.legacy, "walk")
    r = a.plan()
    assert r.code == 0 and entry_ids(a.env) == []
    evs = a.env.events()
    assert [e["event"] for e in evs] == ["plan"]


def test_apply_needs_an_approved_plan(tmp_path, monkeypatch):
    """Acceptance 9: no plan-approve, or one without a valid confirmation, is exit 1 and writes nothing."""
    a = make_a3(tmp_path, monkeypatch)
    write_clip(a.legacy, "walk")
    sha = a.plan_sha(a.plan())
    n = len(_events(a))
    r = a.apply(sha)
    assert r.code == 1 and "not approved" in r.err
    forge(a.env, "plan-approve", {"plan_sha256": sha, "weak_ok": [], "drop": [], "confirmation": UNISSUED("00000000")})
    r = a.apply(sha)
    assert r.code == 1 and "not approved" in r.err
    assert entry_ids(a.env) == [] and len(_events(a)) == n + 1


def test_wrong_typed_text_is_refused_at_approve(tmp_path, monkeypatch):
    a = make_a3(tmp_path, monkeypatch)
    write_clip(a.legacy, "walk")
    sha = a.plan_sha(a.plan())
    r = a.approve(sha, typed="deadbeef")
    assert r.code != 0 or a.apply(sha).code == 1
    assert entry_ids(a.env) == []


def test_source_changed_after_plan_exit_1_catalog_unchanged(tmp_path, monkeypatch):
    """Acceptance 9 (second half)."""
    a = make_a3(tmp_path, monkeypatch)
    f = write_clip(a.legacy, "walk")
    r = a.plan()
    sha = a.plan_sha(r)
    assert a.approve(sha).code == 0
    lines, tree = _events(a), _tree(a)
    f.write_bytes(f.read_bytes() + b"x")
    r = a.apply(sha)
    assert r.code == 1, r
    assert _events(a) == lines and _tree(a) == tree
    assert not list(a.zips.iterdir())


def test_apply_happy_path_and_idempotence(tmp_path, monkeypatch):
    a = make_a3(tmp_path, monkeypatch)
    for i in range(3):
        write_clip(a.legacy, f"w{i}")
    write_clip(a.legacy, "bad", bad=True)
    before = normalise.tree_fingerprint(a.legacy)
    sha, r = a.full()
    assert r.code == 0, r
    assert len(entry_ids(a.env)) == 3                              # the excluded candidate is not imported
    assert normalise.tree_fingerprint(a.legacy) == before
    code, doc = verify_doc(a.env)
    assert code == 0, doc
    e = a.env.events()
    adds = [x for x in e if x["event"] == "add"]
    assert all(x["entry"]["quality_at_add"] == "preliminary" for x in adds)
    assert all(x["entry"]["group"] == "stable" for x in adds)
    ids_before = entry_ids(a.env)
    r2 = a.apply(sha)                                              # the same plan again creates no new entry
    assert r2.code == 0 and entry_ids(a.env) == ids_before and "(new)" not in r2.out and "(existing)" in r2.out


def test_originals_zip_is_outside_the_repo_and_verified(tmp_path, monkeypatch):
    """Acceptance 10: the zip is written outside the repository, its hash equals the recorded one, member names
    stay out of the catalog and objects (only name_sha256), AR38 PASS."""
    a = make_a3(tmp_path, monkeypatch)
    write_clip(a.legacy, "uniquestemqq")
    sha, r = a.full()
    assert r.code == 0, r
    z = list(a.zips.iterdir())
    assert len(z) == 1 and z[0].name == f"originals-{sha[:12]}.zip"
    rep = json.loads(r.out.strip().splitlines()[-1])
    assert ids.sha256_file(z[0]) == rep["originals_zip_sha256"]
    with zipfile.ZipFile(z[0]) as zf:
        names = zf.namelist()
        assert names == sorted(names) and all(i.date_time == (1980, 1, 1, 0, 0, 0) for i in zf.infolist())
    assert any("uniquestemqq.npz" in n for n in names) and len(names) == 2
    blob = b"".join(p.read_bytes() for p in _objects(a)) + b"".join(a.env.lines())
    for n in names:
        assert n.encode() not in blob and Path(n).name.encode() not in blob
    plan = a.plan_doc(sha)
    nsh = {o["name_sha256"] for c in plan["candidates"] for o in c["originals"]}
    assert ids.sha256_bytes(b"uniquestemqq.npz") in nsh
    assert "AR38 PASS" in r.out
    # the same plan, applied twice, gives a byte-identical zip
    first = z[0].read_bytes()
    z[0].unlink()
    a.apply(sha)
    assert next(a.zips.iterdir()).read_bytes() == first


def test_zip_folder_inside_the_repo_is_exit_2(tmp_path, monkeypatch):
    a = make_a3(tmp_path, monkeypatch)
    write_clip(a.legacy, "walk")
    sha = a.plan_sha(a.plan())
    a.approve(sha)
    inside = a.env.base / "ziphere"
    inside.mkdir()
    monkeypatch.setenv("A3_ZIPS", str(inside))
    lines, tree = a.env.lines(), _tree(a)
    r = a.apply(sha)
    assert r.code == 2 and "outside the repository" in r.err
    assert a.env.lines() == lines and _tree(a) == tree and not list(inside.iterdir())


def test_zip_root_undefined_is_exit_2(tmp_path, monkeypatch):
    a = make_a3(tmp_path, monkeypatch)
    write_clip(a.legacy, "walk")
    sha = a.plan_sha(a.plan())
    a.approve(sha)
    monkeypatch.setenv("A3_ZIPS", "")
    assert a.apply(sha).code == 2


def test_zip_write_blocked_stops_apply_before_any_object(tmp_path, monkeypatch):
    """Acceptance 11."""
    a = make_a3(tmp_path, monkeypatch)
    write_clip(a.legacy, "walk")
    sha = a.plan_sha(a.plan())
    a.approve(sha)
    lines, tree = a.env.lines(), _tree(a)

    def boom(*args, **kw):
        raise IOFailure("the originals zip could not be written")
    monkeypatch.setattr(normalise, "write_originals_zip", boom)
    r = a.apply(sha)
    assert r.code == 3, r
    assert a.env.lines() == lines and _tree(a) == tree and entry_ids(a.env) == []


def test_zip_path_is_a_file_blocks_apply(tmp_path, monkeypatch):
    a = make_a3(tmp_path, monkeypatch)
    write_clip(a.legacy, "walk")
    sha = a.plan_sha(a.plan())
    a.approve(sha)
    blocker = tmp_path / "blocker"
    blocker.write_text("x", encoding="utf-8")
    monkeypatch.setenv("A3_ZIPS", str(blocker / "sub"))
    lines, tree = a.env.lines(), _tree(a)
    r = a.apply(sha)
    assert r.code in (2, 3), r
    assert a.env.lines() == lines and _tree(a) == tree


def test_forbidden_words_do_not_reach_the_archive(tmp_path, monkeypatch):
    """Acceptance 12: words from the forbidden list are absent from every imported object (case-insensitive)."""
    a = make_a3(tmp_path, monkeypatch, extra_cfg='\n[lint]\nforbidden_words_file = "words.txt"\n')
    (a.env.base / "words.txt").write_text("forbiddenalpha\nforbiddenbeta\n", encoding="utf-8")
    write_clip(a.legacy, "walk", note="ForbiddenAlpha in a note", extra_meta={"forbiddenbeta": 3})
    sha, r = a.full()
    assert r.code == 0, r
    arc = _ctx(a)
    blob = b"".join(p.read_bytes() for p in _objects(a)).lower() + b"".join(a.env.lines()).lower()
    assert b"forbiddenalpha" not in blob and b"forbiddenbeta" not in blob
    rep = json.loads(r.out.strip().splitlines()[-1])
    assert rep["ar16"]["redacted"] == 2 and rep["ar16"]["missing"] == 0
    z = next(a.zips.iterdir())
    with zipfile.ZipFile(z) as zf:                                  # the originals zip keeps the originals as they are
        assert b"forbiddenalpha" in b"".join(zf.read(n) for n in zf.namelist()).lower()
    assert verify_doc(a.env)[0] == 0


def test_take_object_is_byte_identical(tmp_path, monkeypatch):
    """Acceptance 13: the legacy take file becomes the take object byte for byte."""
    a = make_a3(tmp_path, monkeypatch, plugin=True)
    monkeypatch.setenv("A3_MODE", "take")
    f = write_clip(a.legacy, "rec")
    sha, r = a.full(adapter="toy-mut") if False else (None, None)
    rp = a.plan(adapter="toy-mut")
    assert rp.code == 0, rp
    sha = a.plan_sha(rp)
    assert a.approve(sha).code == 0
    r = a.apply(sha)
    assert r.code == 0, r
    arc = _ctx(a)
    tid = ids.take_id(ids.sha256_file(f))
    st = arc.fold().entries[tid]
    obj = ids.ref_hex(st.latest["entry"]["layers"]["L1take"]["object"])
    assert arc.store.find(obj).read_bytes() == f.read_bytes()
    kinds = sorted(e.kind for e in arc.fold().entries.values())
    assert kinds == ["motion", "take"]
    child = next(e for e in arc.fold().entries.values() if e.kind == "motion")
    assert child.latest["entry"]["take"]["id"] == tid
    assert verify_doc(a.env)[0] == 0


def test_drop_removes_a_candidate(tmp_path, monkeypatch):
    a = make_a3(tmp_path, monkeypatch)
    write_clip(a.legacy, "one")
    write_clip(a.legacy, "two")
    sha = a.plan_sha(a.plan())
    doc = a.plan_doc(sha)
    ref = doc["candidates"][0]["ref"]
    assert a.approve(sha, "--drop", ref).code == 0
    r = a.apply(sha)
    assert r.code == 0 and "dropped by the owner" in r.out and len(entry_ids(a.env)) == 1


def test_approve_rejects_unknown_drop_and_weak(tmp_path, monkeypatch):
    a = make_a3(tmp_path, monkeypatch)
    write_clip(a.legacy, "one")
    sha = a.plan_sha(a.plan())
    assert a.approve(sha, "--drop", "r_0000000000000000").code == 2
    assert a.approve(sha, "--weak-ok", "r_0000000000000000").code == 2
    assert a.env.run("import-legacy", "approve", "--plan", "xyz").code == 2


def test_adapter_load_error_is_exit_1_and_names_no_file(tmp_path, monkeypatch):
    a = make_a3(tmp_path, monkeypatch)
    write_clip(a.legacy, "ok")
    write_clip(a.legacy, "off", fps=7)                            # 7 does not divide 600: no resampling
    r = a.plan()
    assert r.code == 1 and "off" not in r.err
    assert entry_ids(a.env) == []


def test_scan_glob_and_expect_known_answer(tmp_path, monkeypatch):
    a = make_a3(tmp_path, monkeypatch)
    write_clip(a.legacy, "keep")
    write_clip(a.legacy, "bad", bad=True)
    r = a.plan("--scan", "keep*", "--expect", "keep.npz:T01=PASS")
    assert r.code == 0 and "bad.npz" not in r.out
    r = a.plan("--expect", "bad.npz:T01=FAIL")
    assert r.code == 0
    r = a.plan("--expect", "bad.npz:T01=PASS")
    assert r.code == 1 and "known answer differs" in r.err
    r = a.plan("--expect", "nothing.npz:T01=PASS")
    assert r.code == 1
    assert a.plan("--expect", "malformed").code == 2


def test_import_aliases_and_clashes(tmp_path, monkeypatch):
    a = make_a3(tmp_path, monkeypatch)
    write_clip(a.legacy, "same", sub="x")
    write_clip(a.legacy, "same", sub="y", n=31)
    sha, r = a.full()
    assert r.code == 0, r
    rep = json.loads(r.out.strip().splitlines()[-1])
    assert rep["alias_clashes"] == 1 and rep["new"] == 2


def test_report_and_json_outputs(tmp_path, monkeypatch):
    a = make_a3(tmp_path, monkeypatch)
    write_clip(a.legacy, "walk")
    sha = a.plan_sha(a.plan("--json", a.env.work / "plan.json"))
    assert json.loads((a.env.work / "plan.json").read_text())["gates"][0]["id"] == "AR38"
    a.approve(sha)
    r = a.apply(sha, "--json", a.env.work / "apply.json", "--report", a.env.work / "rep.json")
    assert r.code == 0
    ids_ = [g["id"] for g in json.loads((a.env.work / "apply.json").read_text())["gates"]]
    assert ids_ == ["AR32", "AR16", "AR38"]
    assert json.loads((a.env.work / "rep.json").read_text())["schema"] == "import-report/1"
