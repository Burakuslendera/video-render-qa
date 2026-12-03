"""A3 delivery evidence: classes, AR32, weak links, content and frames documents (acceptance 5, 14, 15, 16)."""
from __future__ import annotations

import json

import numpy as np
import pytest

from a3_helpers import make_a3, write_clip
from conftest import FakeTTY, TERMINAL, entry_ids, gate, open_archive, setup_preview, select_fields, verify_doc
from motion_archive import delivery as dlv
from motion_archive import ids, importer
from motion_archive.errors import UsageError


def _ref(rel):
    return importer.candidate_ref("legacy", rel)


def _apply_json(a, sha, *extra):
    out = a.env.work / "apply.json"
    r = a.apply(sha, "--json", out, *extra)
    doc = json.loads(out.read_text()) if out.exists() else {}
    return r, doc


def _g(doc, gid):
    return next(g for g in doc["gates"] if g["id"] == gid)


def test_broken_hash_falls_to_path_weak_then_approved(tmp_path, monkeypatch):
    """Acceptance 5: a broken hash makes the link weak, AR32 FAIL, the candidate is not taken; weak_ok gives WARN."""
    a = make_a3(tmp_path, monkeypatch)
    write_clip(a.legacy, "good")
    write_clip(a.legacy, "broken")
    d = a.delivery("vid", **a.chain("vid", ["good.npz", "broken.npz"], bad={"broken.npz": "00" * 32}))
    r = a.plan("--delivery", d)
    assert r.code == 0 and "weak evidence" in r.out
    sha = a.plan_sha(r)
    doc = a.plan_doc(sha)
    byref = {c["ref"]: c for c in doc["candidates"]}
    assert byref[_ref("broken.npz")]["weak"] == [_ref("broken.npz")] and byref[_ref("good.npz")]["weak"] == []
    assert byref[_ref("broken.npz")]["evidence_chain"][-1]["class"] == "path"
    assert byref[_ref("broken.npz")]["group"] == "used"
    assert a.approve(sha).code == 0
    r, out = _apply_json(a, sha)
    assert r.code == 1 and _g(out, "AR32")["status"] == "FAIL"
    assert "not imported" in r.out and len(entry_ids(a.env)) == 1            # only the strong one
    # the owner approves the weak link: WARN, and the candidate is taken
    assert a.approve(sha, "--weak-ok", _ref("broken.npz")).code == 0
    r, out = _apply_json(a, sha)
    assert r.code == 0 and _g(out, "AR32")["status"] == "WARN" and len(entry_ids(a.env)) == 2


def test_strong_delivery_is_pass(tmp_path, monkeypatch):
    a = make_a3(tmp_path, monkeypatch)
    write_clip(a.legacy, "good")
    d = a.delivery("vid", **a.chain("vid", ["good.npz"]))
    sha = a.plan_sha(a.plan("--delivery", d))
    a.approve(sha)
    r, out = _apply_json(a, sha)
    assert r.code == 0 and _g(out, "AR32")["status"] == "PASS" and _g(out, "AR32")["detail"]["strong"] == 2
    code, v = verify_doc(a.env)
    assert code == 0 and gate(v, "AR32")["status"] == "PASS"


def test_used_candidate_with_failing_gate_still_enters(tmp_path, monkeypatch):
    a = make_a3(tmp_path, monkeypatch)
    write_clip(a.legacy, "shipped", bad=True)
    d = a.delivery("vid", **a.chain("vid", ["shipped.npz"]))
    sha = a.plan_sha(a.plan("--delivery", d))
    doc = a.plan_doc(sha)
    assert doc["candidates"][0]["group"] == "used" and doc["candidates"][0]["gates"]["T01"]["verdict"] == "FAIL"
    a.approve(sha)
    assert a.apply(sha).code == 0
    f = open_archive(a.env).fold()
    assert [e.latest["entry"]["group"] for e in f.entries.values()] == ["used"]


def test_unapproved_manual_delivery_is_ignored_by_verify(tmp_path, monkeypatch):
    a = make_a3(tmp_path, monkeypatch)
    write_clip(a.legacy, "good")
    d = a.delivery("vid", [a.use("good.npz", sha="11" * 32)])      # would be a FAIL if it counted
    assert a.env.run("delivery", "add", d).code == 0
    assert a.env.run("delivery", "add", d).code == 0               # idempotent
    assert len([e for e in a.env.events() if e["event"] == "delivery"]) == 1
    code, v = verify_doc(a.env)
    assert gate(v, "AR32")["status"] == "SKIP"
    # once a confirmed plan-approve lists it, it counts
    sha = a.plan_sha(a.plan("--delivery", d))
    a.approve(sha)
    code, v = verify_doc(a.env)
    assert code == 1 and gate(v, "AR32")["status"] == "FAIL"


def test_objects_named_only_by_other_objects_are_not_orphans(tmp_path, monkeypatch):
    a = make_a3(tmp_path, monkeypatch)
    write_clip(a.legacy, "good")
    write_clip(a.legacy, "other")
    d = a.delivery("vid", **a.chain("vid", ["good.npz"]))
    sha, r = a.full("--delivery", d)
    assert r.code == 0
    code, v = verify_doc(a.env)
    assert code == 0 and gate(v, "AR09")["status"] in ("PASS", "SKIP"), gate(v, "AR09")


# ------------------------------------------------------------------ content evidence (acceptance 15)

def test_content_equal_6601_rows_offset_300_is_bit_equal():
    rng = np.random.default_rng(3)
    big = rng.normal(0, 1, (6901, 8))
    trk = big[300:300 + 6601].copy()
    c = dlv.compare_content(trk, big, 300)
    assert c == {"rows_compared": 6601, "rows_total": 6601, "equal": True}
    assert dlv.compare_content(trk, big, 299)["equal"] is False        # mutation: offset 299
    assert dlv.compare_content(trk, big, 301)["equal"] is False
    assert dlv.compare_content(trk, big, 400)["equal"] is False        # runs past the end
    assert dlv.compare_content(trk, big, -1)["equal"] is False
    assert dlv.compare_content(trk, big.astype(np.float32), 300)["equal"] is False     # dtype differs
    assert dlv.compare_content(trk, big[:, :7], 300)["equal"] is False               # row width differs
    tweaked = trk.copy()
    tweaked[4000, 3] += 1e-12
    assert dlv.compare_content(tweaked, big, 300)["equal"] is False    # one bit in one row


def _content_setup(tmp_path, monkeypatch, offset=300, claim="content", mutate=None, n=420, extra=300):
    a = make_a3(tmp_path, monkeypatch)
    write_clip(a.legacy, "src056", n=n + extra)
    write_clip(a.legacy, "trk", n=n)
    with np.load(a.legacy / "src056.npz") as z:
        big = {k: z[k] for k in z.files}
    trk = {k: v for k, v in big.items()}
    trk["root_pos"] = big["root_pos"][300:300 + n].copy()
    for k in ("root_quat", "q_hip", "q_knee"):
        trk[k] = big[k][:n].copy()
    if mutate:
        mutate(trk)
    np.savez(a.legacy / "trk.npz", **{k: trk[k] for k in ("fps", "root_pos", "root_quat", "q_hip", "q_knee")} | {"t": np.arange(n) / 30})
    with np.load(a.legacy / "trk.npz") as z:
        arr_a = z["root_pos"]
    doc = dlv.build_content_evidence(_ref("trk.npz"), "root_pos", arr_a, _ref("src056.npz"), "root_pos", big["root_pos"], offset)
    dp = a.env.work / "content.json"
    dp.write_text(json.dumps(doc), encoding="utf-8")
    link = {"from": a.ref("trk.npz"), "to": a.ref("src056.npz"), "evidence": {"class": claim, "doc_path": "content.json"}}
    ch = a.chain("vid", ["trk.npz"])
    d = a.delivery("vid", ch["uses"], [*ch["links"], link], output=ch["output"])
    return a, d, dp


def test_content_evidence_strong_link_makes_source_used(tmp_path, monkeypatch):
    a, d, _ = _content_setup(tmp_path, monkeypatch)
    r = a.plan("--delivery", d)
    assert r.code == 0, r
    doc = a.plan_doc(a.plan_sha(r))
    by = {c["ref"]: c for c in doc["candidates"]}
    src = by[_ref("src056.npz")]
    assert src["group"] == "used" and src["weak"] == []
    assert [e["class"] for e in src["evidence_chain"]] == ["sha256", "sha256", "content"]
    assert all(e["grade"] == "strong" for e in src["evidence_chain"])


def test_content_evidence_offset_299_is_weak(tmp_path, monkeypatch):
    a, d, _ = _content_setup(tmp_path, monkeypatch, offset=299)
    r = a.plan("--delivery", d)
    assert r.code == 0, r
    doc = a.plan_doc(a.plan_sha(r))
    src = next(c for c in doc["candidates"] if c["ref"] == _ref("src056.npz"))
    assert src["evidence_chain"][-1]["class"] == "path" and src["weak"] == [_ref("src056.npz")]


def test_content_doc_that_lies_is_remeasured(tmp_path, monkeypatch):
    """A document that claims equal but whose arrays differ is re-run and falls to path."""
    def bump(t):
        t["root_pos"][5, 0] += 1.0
    a, d, dp = _content_setup(tmp_path, monkeypatch, mutate=bump)
    doc = json.loads(dp.read_text())
    doc["equal"] = True
    dp.write_text(json.dumps(doc), encoding="utf-8")
    r = a.plan("--delivery", d)
    sha = a.plan_sha(r)
    src = next(c for c in a.plan_doc(sha)["candidates"] if c["ref"] == _ref("src056.npz"))
    assert src["evidence_chain"][-1]["class"] == "path"


@pytest.mark.parametrize("edit", [
    {"full_rows": False},
    {"rows_compared": 3},
    {"rows_total": 0, "rows_compared": 0},
    {"equal": "yes"},
    {"schema": "evidence-other/1"},
    {"offset": -1},
    {"a": {"ref": "x"}},
])
def test_partial_or_malformed_content_doc_is_exit_2(tmp_path, monkeypatch, edit):
    a, d, dp = _content_setup(tmp_path, monkeypatch)
    doc = json.loads(dp.read_text())
    doc.update(edit)
    dp.write_text(json.dumps(doc), encoding="utf-8")
    assert a.plan("--delivery", d).code == 2


def test_content_without_document_is_exit_2(tmp_path, monkeypatch):
    a, d, dp = _content_setup(tmp_path, monkeypatch)
    m = json.loads(d.read_text())
    del m["links"][-1]["evidence"]["doc_path"]
    d.write_text(json.dumps(m), encoding="utf-8")
    assert a.plan("--delivery", d).code == 2


# ------------------------------------------------------------------ frames evidence (acceptance 16)

def _frames_doc(n=8, match="exact", same=True, **over):
    fr = [{"index": i, "prerender_sha256": f"{i:064x}", "delivered_decoded_sha256": f"{i:064x}" if same else f"{i + 1000:064x}"}
          for i in range(n)]
    d = {"schema": "evidence-frames/1", "renderer": {"name": "toy", "version": "1"}, "decoder": {"name": "toy", "version": "1"},
         "frames": fr, "match": match}
    if match == "similar":
        d.update({"metric": "psnr", "threshold": 40})
    d.update(over)
    return d


def _frames_case(tmp_path, monkeypatch, doc, claim="frames"):
    a = make_a3(tmp_path, monkeypatch)
    write_clip(a.legacy, "trk")
    (a.env.work / "frames.json").write_text(json.dumps(doc), encoding="utf-8")
    d = a.delivery("vid", [a.use("trk.npz", cls=claim, doc_path="frames.json")])
    return a, d


def test_frames_exact_eight_frames_is_strong_pass(tmp_path, monkeypatch):
    a, d = _frames_case(tmp_path, monkeypatch, _frames_doc(8))
    sha = a.plan_sha(a.plan("--delivery", d))
    a.approve(sha)
    r, out = _apply_json(a, sha)
    assert r.code == 0 and _g(out, "AR32")["status"] == "PASS"


def test_frames_seven_frames_is_exit_2(tmp_path, monkeypatch):
    a, d = _frames_case(tmp_path, monkeypatch, _frames_doc(7))
    assert a.plan("--delivery", d).code == 2


def test_similar_match_written_as_frames_is_ar32_fail(tmp_path, monkeypatch):
    """Mutation: a tolerant match recorded as frames evidence."""
    a, d = _frames_case(tmp_path, monkeypatch, _frames_doc(8, match="similar", same=False))
    sha = a.plan_sha(a.plan("--delivery", d))
    a.approve(sha)
    r, out = _apply_json(a, sha)
    assert r.code == 1 and _g(out, "AR32")["status"] == "FAIL" and _g(out, "AR32")["detail"]["invalid"] == 1


def test_exact_claim_with_different_hashes_is_ar32_fail(tmp_path, monkeypatch):
    a, d = _frames_case(tmp_path, monkeypatch, _frames_doc(8, match="exact", same=False))
    sha = a.plan_sha(a.plan("--delivery", d))
    a.approve(sha)
    r, out = _apply_json(a, sha)
    assert r.code == 1 and _g(out, "AR32")["status"] == "FAIL"


def test_similar_class_is_weak_not_promoted(tmp_path, monkeypatch):
    a, d = _frames_case(tmp_path, monkeypatch, _frames_doc(8, match="similar", same=False), claim="similar")
    sha = a.plan_sha(a.plan("--delivery", d))
    c = a.plan_doc(sha)["candidates"][0]
    assert c["weak"] == [c["ref"]] and c["evidence_chain"][0]["class"] == "similar"


@pytest.mark.parametrize("edit", [
    {"renderer": {"name": "x"}}, {"match": "close"}, {"match": "similar"},
    {"frames": [{"index": 0, "prerender_sha256": "zz", "delivered_decoded_sha256": "zz"}] * 8},
])
def test_malformed_frames_docs_are_exit_2(tmp_path, monkeypatch, edit):
    doc = _frames_doc(8)
    doc.update(edit)
    a, d = _frames_case(tmp_path, monkeypatch, doc)
    assert a.plan("--delivery", d).code == 2


def test_duplicate_frame_index_is_exit_2():
    doc = _frames_doc(8)
    doc["frames"][1]["index"] = 0
    with pytest.raises(UsageError):
        dlv.validate_frames_doc(doc)


# ------------------------------------------------------------------ manifest validation

@pytest.mark.parametrize("edit", [
    {"name": "Bad Name"}, {"output_sha256": "zz"}, {"approved": {"by": "bot", "at": "x"}},
    {"approved": {"by": "owner", "at": "2026-12-01T10:00:00Z", "note": "x" * 300}},
    {"uses": [], "links": []}, {"schema": "delivery/2"},
])
def test_bad_delivery_manifest_is_exit_2(tmp_path, monkeypatch, edit):
    a = make_a3(tmp_path, monkeypatch)
    write_clip(a.legacy, "good")
    d = a.delivery("vid", [a.use("good.npz")])
    m = json.loads(d.read_text())
    m.update(edit)
    d.write_text(json.dumps(m), encoding="utf-8")
    assert a.env.run("delivery", "add", d).code == 2


def test_delivery_use_with_unknown_class_or_kind_is_exit_2(tmp_path, monkeypatch):
    a = make_a3(tmp_path, monkeypatch)
    write_clip(a.legacy, "good")
    for bad in (a.use("good.npz", cls="magic"), a.use("good.npz", kind="spaceship")):
        assert a.env.run("delivery", "add", a.delivery("vid", [bad])).code == 2
    assert a.env.run("delivery", "add", tmp_path / "nothing.json").code == 3
    p = tmp_path / "notjson.json"
    p.write_text("{", encoding="utf-8")
    assert a.env.run("delivery", "add", p).code == 2


def test_delivery_path_text_is_hashed_and_lint_checked(tmp_path, monkeypatch):
    a = make_a3(tmp_path, monkeypatch)
    write_clip(a.legacy, "good")
    u = a.use("good.npz")
    d = a.delivery("vid", [u])
    assert a.env.run("delivery", "add", d).code == 0
    doc = json.loads(open_archive(a.env).store.find(
        ids.ref_hex(next(e["doc"] for e in a.env.events() if e["event"] == "delivery"))).read_bytes())
    ref = doc["uses"][0]["ref"]
    assert ref["path_sha256"] == dlv.path_hash("good.npz") and ref["path"] == "good.npz"


# ------------------------------------------------------------------ derived deliveries

def test_derived_delivery_follows_the_confirmed_choice(tmp_path):
    from conftest import make_env
    env = make_env(tmp_path)
    arc, mids, pv = setup_preview(env, 3)
    r = env.run("delivery", "derive", "vid")
    assert r.code == 1 and "no confirmed human choice" in r.err
    chosen = mids[1]
    with arc.lock():
        sel = arc.append("select", select_fields(pv, chosen, [m for m in mids if m != chosen], TERMINAL(str(mids.index(chosen) + 1))))
    r = env.run("delivery", "derive", "vid")
    assert r.code == 1 and "no render event" in r.err
    l1 = ids.ref_hex(arc.fold().entries[chosen].latest["entry"]["layers"]["L1"]["object"])
    with arc.lock():
        arc.append("render", {"video": "vid", "output_sha256": "c" * 64, "inputs": [{"id": chosen, "sha256": l1}], "run_digest": None, "inputs_basis": "opened"})
    r = env.run("delivery", "derive", "vid")
    assert r.code == 0, r
    code, v = verify_doc(env)
    assert code == 0 and gate(v, "AR32")["status"] == "PASS"
    # retract the decision: the derived delivery stops counting
    r = env.run("retract", "--event", sel["event_id"], "--reason", "changed my mind", stdin=FakeTTY(sel["event_id"][:8] + "\n"), stdout=FakeTTY())
    assert r.code == 0, r
    code, v = verify_doc(env)
    assert gate(v, "AR32")["status"] == "SKIP"


def test_derived_delivery_with_other_input_is_weak(tmp_path):
    from conftest import make_env
    env = make_env(tmp_path)
    arc, mids, pv = setup_preview(env, 2)
    with arc.lock():
        arc.append("select", select_fields(pv, mids[0], [mids[1]], TERMINAL("1")))
        arc.append("render", {"video": "vid", "output_sha256": "c" * 64, "inputs": [{"id": mids[0], "sha256": "d" * 64}], "run_digest": None})
    assert env.run("delivery", "derive", "vid").code == 0
    code, v = verify_doc(env)
    assert code == 1 and gate(v, "AR32")["status"] == "FAIL"


def test_evidence_documents_named_only_by_a_delivery_are_not_orphans(tmp_path, monkeypatch):
    a, d, _ = _content_setup(tmp_path, monkeypatch)
    sha, r = a.full("--delivery", d)
    assert r.code == 0, r
    code, v = verify_doc(a.env)
    assert code == 0 and gate(v, "AR09")["status"] == "PASS", gate(v, "AR09")
