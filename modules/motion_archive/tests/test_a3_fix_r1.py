"""A3 round-1 audit fixes: evidence bound to the real two ends, weak_ok / drop bound to the confirmed decision,
invalid evidence never imported, plan-time AR32, O1 records, and the tests the audit's surviving mutants asked for."""
from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import pytest

from a3_helpers import make_a3, write_clip
from conftest import FakeTTY, entry_ids, gate, open_archive, verify_doc
from motion_archive import delivery as dlv
from motion_archive import human, ids, importer, normalise
from motion_archive.errors import GateFailure, UsageError


def _sub(tmp_path, name):
    p = tmp_path / name
    p.mkdir()
    return p


def _ref(rel):
    return importer.candidate_ref("legacy", rel)


def _apply_json(a, sha, *extra):
    out = a.env.work / "apply.json"
    out.unlink(missing_ok=True)
    r = a.apply(sha, "--json", out, *extra)
    return r, (json.loads(out.read_text()) if out.exists() else {})


def _g(doc, gid):
    return next(g for g in doc["gates"] if g["id"] == gid)


def _cand(a, sha, rel):
    return next(c for c in a.plan_doc(sha)["candidates"] if c["ref"] == _ref(rel))


def _force_approve(a, sha, weak_ok=(), drop=()):
    """A confirmed plan-approve written straight to the archive (what a merge of an owner's line could bring),
    bypassing the checks of ``approve_plan`` so the apply side is measured alone."""
    arc = open_archive(a.env)
    ev = {"plan_sha256": sha, "weak_ok": sorted(weak_ok), "drop": sorted(drop)}
    conf = human.terminal_confirmation(human.expected_typed({"event": "plan-approve", **ev}),
                                       stdin=FakeTTY(), stdout=FakeTTY())
    with arc.lock():
        arc.append("plan-approve", {**ev, "confirmation": conf})


# ------------------------------------------------------------------ BLOCKER-1: sha256 binds the real two ends

def test_unused_clip_declared_by_sha256_use_is_weak_and_fails(tmp_path, monkeypatch):
    """The audit's probe P1: a clip that no video used, listed as a sha256 use of another output hash."""
    a = make_a3(tmp_path, monkeypatch)
    write_clip(a.legacy, "unused")
    d = a.delivery("vid", [a.use("unused.npz")], output="cd" * 32)
    r = a.plan("--delivery", d)
    assert r.code == 0, r
    sha = a.plan_sha(r)
    c = _cand(a, sha, "unused.npz")
    assert c["weak"] == [_ref("unused.npz")] and c["evidence_chain"][0]["class"] == "path"
    assert "AR32 FAIL" in r.out
    assert a.approve(sha).code == 0
    r, out = _apply_json(a, sha)
    assert r.code == 1 and _g(out, "AR32")["status"] == "FAIL" and entry_ids(a.env) == []


def test_sha256_use_is_strong_only_when_the_file_is_the_output(tmp_path, monkeypatch):
    a = make_a3(tmp_path, monkeypatch)
    write_clip(a.legacy, "shipped")
    d = a.delivery("vid", [a.use("shipped.npz")], output=ids.sha256_file(a.legacy / "shipped.npz"))
    sha = a.plan_sha(a.plan("--delivery", d))
    c = _cand(a, sha, "shipped.npz")
    assert c["weak"] == [] and c["evidence_chain"][0]["grade"] == "strong"


def test_sha256_use_with_wrong_declared_hash_is_weak(tmp_path, monkeypatch):
    a = make_a3(tmp_path, monkeypatch)
    write_clip(a.legacy, "shipped")
    out = ids.sha256_file(a.legacy / "shipped.npz")
    d = a.delivery("vid", [a.use("shipped.npz", sha="11" * 32)], output="11" * 32)
    sha = a.plan_sha(a.plan("--delivery", d))
    assert _cand(a, sha, "shipped.npz")["evidence_chain"][0]["class"] == "path" and out != "11" * 32


def _video_link(a, name, text, to_rel, *, to_sha=None, from_sha=None, cls="sha256"):
    video = a.legacy / f"{name}.video.txt"
    video.write_text(text, encoding="ascii")
    use = a.use(video.name, kind="plan")
    frm, to = a.ref(video.name), a.ref(to_rel)
    if to_sha:
        to["sha256"] = to_sha
    if from_sha:
        frm["sha256"] = from_sha
    return a.delivery(name, [use], [{"from": frm, "to": to, "evidence": {"class": cls}}],
                      output=ids.sha256_file(video))


def test_sha256_link_needs_the_to_hash_inside_the_from_file(tmp_path, monkeypatch):
    a = make_a3(tmp_path, monkeypatch)
    write_clip(a.legacy, "clip")
    h = ids.sha256_file(a.legacy / "clip.npz")
    ok = _video_link(a, "ok", f"hash {h} end\n", "clip.npz")
    sha = a.plan_sha(a.plan("--delivery", ok))
    c = _cand(a, sha, "clip.npz")
    assert c["weak"] == [] and [e["grade"] for e in c["evidence_chain"]] == ["strong", "strong"]


@pytest.mark.parametrize("text", ["nothing here\n", "{} {}\n".format("ab" * 32, "cd" * 32), "x" * 3 + "\n"])
def test_sha256_link_without_the_hash_in_from_is_weak(tmp_path, monkeypatch, text):
    """The audit's mutant X10: only the from end was checked. A link whose from file never names the to file is path."""
    a = make_a3(tmp_path, monkeypatch)
    write_clip(a.legacy, "clip")
    d = _video_link(a, "bad", text, "clip.npz")
    sha = a.plan_sha(a.plan("--delivery", d))
    c = _cand(a, sha, "clip.npz")
    assert c["weak"] == [_ref("clip.npz")] and c["evidence_chain"][-1]["class"] == "path"


@pytest.mark.parametrize("shape", ["0{h}", "{h}0", "{h}{h}"])
def test_sha256_link_hash_must_be_a_whole_token(tmp_path, monkeypatch, shape):
    a = make_a3(tmp_path, monkeypatch)
    write_clip(a.legacy, "clip")
    h = ids.sha256_file(a.legacy / "clip.npz")
    d = _video_link(a, "tok", shape.format(h=h) + chr(10), "clip.npz")   # a longer hex run is not that hash
    sha = a.plan_sha(a.plan("--delivery", d))
    assert _cand(a, sha, "clip.npz")["weak"] == [_ref("clip.npz")]


def test_sha256_link_with_wrong_declared_to_or_from_hash_is_weak(tmp_path, monkeypatch):
    a = make_a3(tmp_path, monkeypatch)
    write_clip(a.legacy, "clip")
    h = ids.sha256_file(a.legacy / "clip.npz")
    for kw in ({"to_sha": "00" * 32}, {"from_sha": "00" * 32}):
        d = _video_link(a, "w", f"{h}\n", "clip.npz", **kw)
        sha = a.plan_sha(a.plan("--delivery", d))
        c = _cand(a, sha, "clip.npz")
        assert c["evidence_chain"][-1]["class"] == "path", kw


def test_sha256_link_between_byte_equal_copies_is_strong(tmp_path, monkeypatch):
    a = make_a3(tmp_path, monkeypatch)
    write_clip(a.legacy, "clip")
    (a.legacy / "copy.bin").write_bytes((a.legacy / "clip.npz").read_bytes())
    d = a.delivery("vid", [a.use("copy.bin", kind="plan")],
                   [{"from": a.ref("copy.bin"), "to": a.ref("clip.npz"), "evidence": {"class": "sha256"}}],
                   output=ids.sha256_file(a.legacy / "copy.bin"))
    sha = a.plan_sha(a.plan("--delivery", d))
    assert _cand(a, sha, "clip.npz")["weak"] == []


def test_a_link_from_a_reference_to_itself_is_exit_2(tmp_path, monkeypatch):
    a = make_a3(tmp_path, monkeypatch)
    write_clip(a.legacy, "clip")
    d = a.delivery("vid", [a.use("clip.npz")], [{"from": a.ref("clip.npz"), "to": a.ref("clip.npz"),
                                                 "evidence": {"class": "sha256"}}])
    assert a.env.run("delivery", "add", d).code == 2


def test_embedded_hashes_reads_compressed_npz_text(tmp_path):
    h = "ab" * 32
    p = tmp_path / "r.npz"
    np.savez_compressed(p, meta=np.array(json.dumps({"clip_npz_sha256": h})), x=np.arange(3))
    assert h in dlv.embedded_hashes(p)
    (tmp_path / "e.bin").write_bytes(b"")
    assert dlv.embedded_hashes(tmp_path / "e.bin") == set()


# ------------------------------------------------------------------ MAJOR-1: content binds the link's own ends

def _content_link(tmp_path, monkeypatch, *, doc_ends, evid_cls="content", as_use=False):
    """x -> y link of two equal-content clips; the document compares ``doc_ends``."""
    a = make_a3(tmp_path, monkeypatch)
    write_clip(a.legacy, "x", n=40)
    write_clip(a.legacy, "y", n=40)
    write_clip(a.legacy, "z", n=40)
    with np.load(a.legacy / "x.npz") as z:
        rows = z["root_pos"]
    np.savez(a.legacy / "y.npz", **{k: v for k, v in np.load(a.legacy / "x.npz").items()})
    (a.legacy / "y.json").write_bytes((a.legacy / "x.json").read_bytes())
    refs = {k: _ref(f"{k}.npz") for k in "xyz"}
    arrs = {k: np.load(a.legacy / f"{k}.npz")["root_pos"] for k in "xyz"}
    p, q = doc_ends
    doc = dlv.build_content_evidence(refs[p], "root_pos", arrs[p], refs[q], "root_pos", arrs[q], 0)
    (a.env.work / "c.json").write_text(json.dumps(doc), encoding="utf-8")
    ch = a.chain("vid", ["x.npz"])
    ev = {"class": evid_cls, "doc_path": "c.json"}
    if as_use:
        uses = [{**a.use("x.npz"), "evidence": ev}]
        return a, a.delivery("vid", uses, [], output=ch["output"]), rows
    link = {"from": a.ref("x.npz"), "to": a.ref("y.npz"), "evidence": ev}
    return a, a.delivery("vid", ch["uses"], [*ch["links"], link], output=ch["output"]), rows


def test_content_document_of_the_real_two_ends_is_strong(tmp_path, monkeypatch):
    a, d, _ = _content_link(tmp_path, monkeypatch, doc_ends="xy")
    sha = a.plan_sha(a.plan("--delivery", d))
    c = _cand(a, sha, "y.npz")
    assert c["weak"] == [] and c["evidence_chain"][-1]["class"] == "content"
    a2, d2, _ = _content_link(_sub(tmp_path, "rev"), monkeypatch, doc_ends="yx")          # order of the two ends is free
    assert a2.plan("--delivery", d2).code == 0


@pytest.mark.parametrize("ends", ["xx", "yy", "xz", "zy", "zz"])
def test_content_document_that_is_not_about_the_links_ends_is_exit_2(tmp_path, monkeypatch, ends):
    """The audit's probe P2: x compared with x must not make x -> y strong."""
    a, d, _ = _content_link(_sub(tmp_path, "t"), monkeypatch, doc_ends=ends)
    r = a.plan("--delivery", d)
    assert r.code == 2 and "two ends" in r.err
    assert a.env.events() == []


def test_content_evidence_on_a_use_is_exit_2(tmp_path, monkeypatch):
    a, d, _ = _content_link(tmp_path, monkeypatch, doc_ends="xy", as_use=True)
    r = a.plan("--delivery", d)
    assert r.code == 2 and "cannot be used on a use" in r.err


def test_content_link_with_a_wrong_declared_hash_is_not_strong(tmp_path, monkeypatch):
    a, d, _ = _content_link(tmp_path, monkeypatch, doc_ends="xy")
    m = json.loads(d.read_text())
    m["links"][-1]["to"]["sha256"] = "00" * 32
    d.write_text(json.dumps(m), encoding="utf-8")
    sha = a.plan_sha(a.plan("--delivery", d))
    assert _cand(a, sha, "y.npz")["evidence_chain"][-1]["class"] == "path"


# ------------------------------------------------------------------ MAJOR-2: invalid evidence never enters

def _frames_similar_case(tmp_path, monkeypatch):
    a = make_a3(tmp_path, monkeypatch)
    write_clip(a.legacy, "trk")
    fr = [{"index": i, "prerender_sha256": f"{i:064x}", "delivered_decoded_sha256": f"{i + 1000:064x}"} for i in range(8)]
    doc = {"schema": "evidence-frames/1", "renderer": {"name": "t", "version": "1"},
           "decoder": {"name": "t", "version": "1"}, "frames": fr, "match": "similar", "metric": "psnr", "threshold": 40}
    (a.env.work / "f.json").write_text(json.dumps(doc), encoding="utf-8")
    d = a.delivery("vid", [a.use("trk.npz", cls="frames", doc_path="f.json")])
    r = a.plan("--delivery", d)
    return a, a.plan_sha(r), r


def test_invalid_evidence_cannot_be_approved_with_weak_ok(tmp_path, monkeypatch):
    """The audit's probe P3."""
    a, sha, r = _frames_similar_case(tmp_path, monkeypatch)
    c = _cand(a, sha, "trk.npz")
    assert c["weak"] == [] and c["unapprovable"] == [_ref("trk.npz")]
    assert "cannot be approved" in r.out and "AR32 FAIL" in r.out
    n = len(a.env.events())
    r = a.approve(sha, "--weak-ok", _ref("trk.npz"))
    assert r.code == 2 and "can never be approved" in r.err and len(a.env.events()) == n


def test_an_approval_of_an_invalid_link_that_reached_the_archive_still_writes_nothing(tmp_path, monkeypatch):
    a, sha, _ = _frames_similar_case(tmp_path, monkeypatch)
    _force_approve(a, sha, weak_ok=[_ref("trk.npz")])
    r, out = _apply_json(a, sha)
    assert r.code == 1 and _g(out, "AR32")["status"] == "FAIL"
    assert "evidence is invalid" in r.out and entry_ids(a.env) == []


def test_invalid_evidence_blocks_without_any_approval_too(tmp_path, monkeypatch):
    a, sha, _ = _frames_similar_case(tmp_path, monkeypatch)
    assert a.approve(sha).code == 0
    r, _out = _apply_json(a, sha)
    assert r.code == 1 and entry_ids(a.env) == []


# ------------------------------------------------------------------ X12: every weak link needs its own approval

def _two_weak(a):
    write_clip(a.legacy, "mid")
    write_clip(a.legacy, "leaf")
    video = a.legacy / "v.video.txt"
    video.write_text("v\n", encoding="ascii")
    links = [{"from": a.ref("v.video.txt"), "to": a.ref("mid.npz"), "evidence": {"class": "path"}},
             {"from": a.ref("mid.npz"), "to": a.ref("leaf.npz"), "evidence": {"class": "path"}}]
    d = a.delivery("vid", [a.use("v.video.txt", kind="plan")], links, output=ids.sha256_file(video))
    return a.plan_sha(a.plan("--delivery", d))


@pytest.mark.parametrize("approved", ["mid", "leaf"])
def test_a_candidate_with_two_weak_links_needs_both_approved(tmp_path, monkeypatch, approved):
    a = make_a3(tmp_path, monkeypatch)
    sha = _two_weak(a)
    assert sorted(_cand(a, sha, "leaf.npz")["weak"]) == sorted([_ref("mid.npz"), _ref("leaf.npz")])
    assert a.approve(sha, "--weak-ok", _ref(approved + ".npz")).code == 0
    r, out = _apply_json(a, sha)
    assert r.code == 1 and _g(out, "AR32")["status"] == "FAIL"
    assert len(entry_ids(a.env)) == (1 if approved == "mid" else 0)                 # mid has one weak link only
    assert "not imported" in r.out


def test_both_weak_links_approved_takes_both(tmp_path, monkeypatch):
    a = make_a3(tmp_path, monkeypatch)
    sha = _two_weak(a)
    assert a.approve(sha, "--weak-ok", _ref("mid.npz"), "--weak-ok", _ref("leaf.npz")).code == 0
    r, out = _apply_json(a, sha)
    assert r.code == 0 and _g(out, "AR32")["status"] == "WARN" and len(entry_ids(a.env)) == 2


# ------------------------------------------------------------------ MAJOR-3: weak_ok and drop bound to the confirmation

def test_terminal_code_binds_the_lists(tmp_path, monkeypatch):
    a = make_a3(tmp_path, monkeypatch)
    sha = _two_weak(a)
    base = sha[:8]
    r = a.approve(sha, "--weak-ok", _ref("mid.npz"), typed=base)                     # the plain plan prefix is not enough
    assert r.code == 2 and "typed text" in r.err
    r = a.approve(sha, "--weak-ok", _ref("leaf.npz"), "--weak-ok", _ref("mid.npz"))   # order does not matter
    assert r.code == 0, r
    assert human.expected_typed({"event": "plan-approve", "plan_sha256": sha}) == base
    only_mid = human.expected_typed({"event": "plan-approve", "plan_sha256": sha, "weak_ok": [_ref("mid.npz")]})
    both = human.expected_typed({"event": "plan-approve", "plan_sha256": sha, "weak_ok": [_ref("mid.npz"), _ref("leaf.npz")]})
    drop = human.expected_typed({"event": "plan-approve", "plan_sha256": sha, "drop": [_ref("mid.npz")]})
    assert len({base, only_mid, both, drop}) == 4 and only_mid.startswith(base + "-")


def test_terminal_statement_names_every_id():
    ev = {"event": "plan-approve", "plan_sha256": "ab" * 32, "weak_ok": ["r_1111111111111111", "r_2222222222222222"],
          "drop": ["r_3333333333333333"]}
    s = human.english_statement(ev, "x")
    assert all(i in s for i in ("r_1111111111111111", "r_2222222222222222", "r_3333333333333333"))


def _log_setup(a, tmp_path, sha, text):
    log = tmp_path / "outside" / "decisions.txt"
    log.parent.mkdir(exist_ok=True)
    log.write_text(text, encoding="utf-8")
    assert a.env.run("decisions", "init", log).code == 0


def test_log_quote_that_refuses_weak_links_cannot_approve_them(tmp_path, monkeypatch):
    """The audit's probe P4: the row says nothing about the weak links (it carries no decision code); --weak-ok must
    not take them."""
    a = make_a3(tmp_path, monkeypatch)
    sha = _two_weak(a)
    quote = f"2026-12-02 10:00 approve plan {sha[:12]} ; but keep weak links out"
    _log_setup(a, tmp_path, sha, f"{quote}\n")
    n = len(a.env.events())
    r = a.env.run("import-legacy", "approve", "--plan", sha, "--weak-ok", _ref("mid.npz"), "--quote", quote,
                  "--quote-at", "2026-12-02 10:00")
    assert r.code == 1 and "decision code" in r.err
    assert len(a.env.events()) == n
    r = a.env.run("import-legacy", "approve", "--plan", sha, "--quote", quote, "--quote-at", "2026-12-02 10:00")
    assert r.code == 0, r                                       # without weak_ok the same quote is a valid approval
    r, _ = _apply_json(a, sha)
    assert r.code == 1 and entry_ids(a.env) == []


@pytest.mark.parametrize("flag", ["--weak-ok", "--drop"])
def test_log_quote_must_name_each_id_not_just_the_first(tmp_path, monkeypatch, flag):
    a = make_a3(tmp_path, monkeypatch)
    sha = _two_weak(a)
    m, lf = _ref("mid.npz"), _ref("leaf.npz")
    from motion_archive import human
    both = sorted([m, lf])
    wo, dr = (both, []) if flag == "--weak-ok" else ([], both)
    q1 = f"2026-12-02 10:00 approve plan {sha[:12]} code {human._lists_digest([m] if flag == '--weak-ok' else [], [m] if flag == '--drop' else [], human.ROW_HEX)}"
    q2 = f"2026-12-02 10:01 " + human.approve_row_template(sha, wo, dr)
    _log_setup(a, tmp_path, sha, f"{q1}\n{q2}\n")
    args = ("import-legacy", "approve", "--plan", sha, flag, m, flag, lf)
    r = a.env.run(*args, "--quote", q1, "--quote-at", "2026-12-02 10:00")            # the code of the first id only
    assert r.code == 1 and "decision code" in r.err
    r = a.env.run(*args, "--quote", q2, "--quote-at", "2026-12-02 10:01")
    assert r.code == 0, r


def test_drop_in_log_mode_needs_the_id_in_the_quote(tmp_path, monkeypatch):
    a = make_a3(tmp_path, monkeypatch)
    sha = _two_weak(a)
    quote = f"2026-12-02 10:00 approve plan {sha[:12]}"
    _log_setup(a, tmp_path, sha, f"{quote}\n")
    r = a.env.run("import-legacy", "approve", "--plan", sha, "--drop", _ref("leaf.npz"), "--quote", quote,
                  "--quote-at", "2026-12-02 10:00")
    assert r.code == 1


# ------------------------------------------------------------------ plan-time AR32 and records

def test_plan_shows_and_stores_ar32(tmp_path, monkeypatch):
    a = make_a3(tmp_path, monkeypatch)
    write_clip(a.legacy, "one")
    r = a.plan()
    assert "AR32 SKIP" in r.out and a.plan_doc(a.plan_sha(r))["ar32_at_plan"]["status"] == "SKIP"
    a2 = make_a3(_sub(tmp_path, "s"), monkeypatch)
    write_clip(a2.legacy, "good")
    r2 = a2.plan("--delivery", a2.delivery("vid", **a2.chain("vid", ["good.npz"])))
    assert "AR32 PASS" in r2.out and a2.plan_doc(a2.plan_sha(r2))["ar32_at_plan"]["status"] == "PASS"
    a3 = make_a3(_sub(tmp_path, "w"), monkeypatch)
    sha = _two_weak(a3)
    doc = a3.plan_doc(sha)
    assert doc["ar32_at_plan"]["status"] == "FAIL" and doc["ar32_at_plan"]["detail"]["weak_unapproved"] == 2


def test_apply_stores_the_zip_member_list_and_report_as_an_object(tmp_path, monkeypatch):
    a = make_a3(tmp_path, monkeypatch)
    write_clip(a.legacy, "one")
    sha, r = a.full()
    assert r.code == 0, r
    arc = open_archive(a.env)
    e = next(iter(arc.fold().entries.values())).latest["entry"]
    ref = e["provenance"]["legacy"]["import_report"]
    doc = json.loads(arc.store.find_ref(ref).read_bytes())
    assert doc["schema"] == "import-report/1" and doc["plan"] == "sha256:" + sha
    assert len(doc["members"]) == 2 and all(set(m) == {"name_sha256", "sha256", "size"} for m in doc["members"])
    assert doc["originals_zip_sha256"] == e["provenance"]["legacy"]["originals_zip_sha256"]
    code, v = verify_doc(a.env)
    assert gate(v, "AR09")["status"] in ("PASS", "SKIP")


def test_dropped_absolute_path_keeps_its_hash(tmp_path, monkeypatch):
    a = make_a3(tmp_path, monkeypatch)
    secret = "/".join(["C:", "Users", "someone", "clip.bin"])          # a synthetic absolute path, built at run time
    write_clip(a.legacy, "one", extra_meta={"src": secret})
    sha, r = a.full()
    assert r.code == 0, r
    arc = open_archive(a.env)
    e = next(iter(arc.fold().entries.values())).latest["entry"]
    kdoc = json.loads(arc.store.find_ref(e["provenance"]["legacy"]["key_map"]).read_bytes())
    drops = [m["to"] for d in kdoc["documents"] for m in d["map"]
             if isinstance(m["to"], dict) and m["to"].get("dropped") == "absolute_path"]
    assert [d["sha256"] for d in drops] == [normalise.leaf_sha256(secret)]
    assert secret not in json.dumps(kdoc)


def test_key_map_drop_hash_only_for_absolute_path():
    km = normalise.KeyMap(Path(__file__), {}, {
        "/a": {"dropped": "machine_local", "recompute": None, "sha256": "ab" * 32}})
    with pytest.raises(UsageError):
        km.validate()


# ------------------------------------------------------------------ tests the audit's surviving mutants asked for

def test_x02_source_tree_that_changes_while_planning_is_exit_1(tmp_path, monkeypatch):
    a = make_a3(tmp_path, monkeypatch, plugin=True)
    monkeypatch.setenv("A3_MODE", "touch")
    write_clip(a.legacy, "walk")
    r = a.plan(adapter="toy-mut")
    assert r.code == 1 and "AR38" in r.err and not any(e["event"] == "plan" for e in a.env.events())


def test_x03_zip_that_is_damaged_after_it_was_written_fails_ar38(tmp_path, monkeypatch):
    a = make_a3(tmp_path, monkeypatch)
    write_clip(a.legacy, "walk")
    real = normalise.write_originals_zip

    def damaged(dest, members):
        info = real(dest, members)
        data = dest.read_bytes()
        dest.write_bytes(data[:-8] + b"damaged!")
        return info

    monkeypatch.setattr(normalise, "write_originals_zip", damaged)
    sha = a.plan_sha(a.plan())
    a.approve(sha)
    r, out = _apply_json(a, sha)
    assert r.code == 1 and _g(out, "AR38")["status"] == "FAIL"


def test_x05_a_zip_member_that_differs_on_read_back_raises(tmp_path, monkeypatch):
    src = tmp_path / "f.bin"
    src.write_bytes(b"hello" * 100)
    real = zipfile.ZipFile.read
    monkeypatch.setattr(zipfile.ZipFile, "read", lambda self, name, pwd=None: real(self, name, pwd) + b"x")
    with pytest.raises(GateFailure):
        normalise.write_originals_zip(tmp_path / "out" / "o.zip", {"r/f.bin": src})
    assert not (tmp_path / "out" / "o.zip").exists()


def test_x04_an_evidence_document_missing_from_the_store_is_not_measured(tmp_path, monkeypatch):
    a = make_a3(tmp_path, monkeypatch)
    write_clip(a.legacy, "trk")
    fr = [{"index": i, "prerender_sha256": f"{i:064x}", "delivered_decoded_sha256": f"{i:064x}"} for i in range(8)]
    doc = {"schema": "evidence-frames/1", "renderer": {"name": "t", "version": "1"},
           "decoder": {"name": "t", "version": "1"}, "frames": fr, "match": "exact"}
    (a.env.work / "f.json").write_text(json.dumps(doc), encoding="utf-8")
    d = a.delivery("vid", [a.use("trk.npz", cls="frames", doc_path="f.json")])
    sha = a.plan_sha(a.plan("--delivery", d))
    a.approve(sha)
    arc = open_archive(a.env)
    ev = next(u["evidence"]["doc"] for u in json.loads(arc.store.find(
        ids.ref_hex(arc.fold().effective_events("delivery")[0]["doc"])).read_bytes())["uses"])
    arc.store.find_ref(ev).unlink()
    r, out = _apply_json(a, sha)
    assert _g(out, "AR32")["status"] == "NOTM" and _g(out, "AR32")["detail"]["not_measured"] == 1
    assert r.code != 0


def test_x07_adapter_path_with_dotdot_is_refused_even_when_the_file_exists(tmp_path):
    from motion_archive import adapters as ad
    (tmp_path / "base").mkdir()
    (tmp_path / "p.py").write_text("class Plug:\n    name = 'plug'\n", encoding="utf-8")
    with pytest.raises(UsageError, match="no absolute path, no"):
        ad.load_plugin("../p.py:Plug", tmp_path / "base")
    assert ad.load_plugin("p.py:Plug", tmp_path).name == "plug"


def test_x11_a_multi_row_gate_command_runs_for_the_row_that_applies(tmp_path, monkeypatch):
    a = make_a3(tmp_path, monkeypatch, gates={"T01": ["data"]})
    p = a.env.base / "motion-archive.toml"
    txt = p.read_text(encoding="utf-8").replace("[import.gates.T01]", '[import.gates.T01]\nprovides = ["T01", "T02"]')
    p.write_text(txt, encoding="utf-8")
    write_clip(a.legacy, "walk")
    sha = a.plan_sha(a.plan())
    assert _cand(a, sha, "walk.npz")["gates"]["T01"]["verdict"] == "PASS"


def test_x04b_ar32_does_not_treat_unmeasured_as_strong():
    from motion_archive.delivery import Edge, bad_edges, weak_edges
    chain = [Edge("a", "content", "notm", "link"), Edge("b", "frames", "invalid", "link"),
             Edge("c", "path", "weak", "link"), Edge("d", "sha256", "strong", "link")]
    assert [e.to for e in bad_edges(chain)] == ["a", "b"] and [e.to for e in weak_edges(chain)] == ["c"]
