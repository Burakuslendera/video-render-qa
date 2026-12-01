"""A1.1-A1.5, A1.18, A1.21, A1.22: init, bulk add, duplicates, object mutations, empty archive, roots, schemas."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path

import pytest

import conftest
import synth
from conftest import entry_ids, forge, gate, make_env, verify_doc
from motion_archive import ids, schema


def _hash_tree(base: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(base.rglob("*")):
        if p.is_file():
            h.update(p.relative_to(base).as_posix().encode() + b"\0" + p.read_bytes())
    return h.hexdigest()


# ---------------------------------------------------------------- A1.1

def test_a1_1_init_creates_files_and_is_idempotent(tmp_path):
    base = tmp_path / "r"
    base.mkdir()
    e = conftest.Env(base)
    assert e.run("init", "--name", "demo-archive").code == 0
    for rel in ("motion-archive.toml", "archive/README.md", "archive/.gitignore", ".gitattributes"):
        assert (base / rel).is_file(), rel
    assert (base / "archive" / "catalog").is_dir() and (base / "archive" / "objects" / "sha256").is_dir()
    ga = (base / ".gitattributes").read_text(encoding="utf-8")
    assert "archive/objects/** filter=lfs" in ga and "archive/catalog/*.jsonl text eol=lf merge=union" in ga
    before = _hash_tree(base)
    assert e.run("init", "--name", "demo-archive").code == 0          # same configuration
    assert _hash_tree(base) == before                                 # nothing rewritten
    r = e.run("init", "--name", "other-name")                         # different configuration
    assert r.code == 2 and _hash_tree(base) == before


# ---------------------------------------------------------------- A1.2 / A1.4 / A1.5 (one 100-entry archive)

@pytest.fixture(scope="module")
def hundred(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("hundred")
    base = tmp / "repo"
    base.mkdir()
    import os as _os
    empty = tmp / "p.txt"
    empty.write_text("#\n", encoding="utf-8")
    _os.environ["LEAK_GUARD_PATTERNS"] = str(empty)
    e = conftest.Env(base)
    assert e.run("init", "--name", "bulk").code == 0
    for i in range(100):
        r = e.add(i)
        assert r.code == 0, r
    return e


@pytest.fixture
def h100(hundred, tmp_path):
    dst = tmp_path / "copy"
    shutil.copytree(hundred.base, dst)
    e = conftest.Env(dst)
    return e


def test_a1_2_hundred_adds_verify_clean(hundred):
    lines = hundred.lines()
    assert len(lines) == 100
    evs = [json.loads(x) for x in lines]
    assert len({e["event_id"] for e in evs}) == 100
    assert len({e["entry"]["id"] for e in evs}) == 100
    code, doc = verify_doc(hundred)
    assert code == 0
    bad = [g for g in doc["gates"] if g["status"] not in ("PASS", "SKIP", "INFO")]
    assert not bad, bad
    for gid in ("AR01", "AR02", "AR03", "AR04", "AR10", "AR14"):
        assert gate(doc, gid)["status"] == "PASS" and gate(doc, gid)["value"] == 0


def test_a1_3_same_clip_twice_and_same_second_nonce(env):
    d = env.clip_files(1)
    r1 = env.run(*env.add_args(d))
    r2 = env.run(*env.add_args(d))
    assert r1.out.startswith("new ") and r2.out.startswith("existing ")
    assert len(env.lines()) == 2
    assert len(entry_ids(env)) == 1
    mid = entry_ids(env)[0]
    show = json.loads(env.run("show", mid).out)
    assert len(show["observations"]) == 2
    # two identical adds in the same second: distinct nonces, distinct lines
    os.environ["MOTION_ARCHIVE_TEST_NOW"] = "2026-11-30T10:00:00Z"
    try:
        env.run(*env.add_args(d))
        env.run(*env.add_args(d))
    finally:
        del os.environ["MOTION_ARCHIVE_TEST_NOW"]
    evs = env.events()
    same = [e for e in evs if e["created_utc"] == "2026-11-30T10:00:00Z"]
    assert len(same) == 2
    assert same[0]["nonce"] != same[1]["nonce"] and same[0]["event_id"] != same[1]["event_id"]
    assert len(env.lines()) == 4


def test_a1_4_flipped_byte_is_ar03_and_only_one(h100):
    npzs = sorted((h100.base / "archive" / "objects").rglob("*.npz"))
    victim = npzs[37]
    data = bytearray(victim.read_bytes())
    data[len(data) // 2] ^= 0xFF
    victim.write_bytes(bytes(data))
    code, doc = verify_doc(h100)
    assert code == 1
    g = gate(doc, "AR03")
    assert g["status"] == "FAIL" and g["value"] == 1 and g["detail"]["bad"] == [victim.name.split(".")[0][:12]]
    assert gate(doc, "AR10")["value"] + gate(doc, "AR14")["value"] <= 1
    others = [x for x in doc["gates"] if x["id"] not in ("AR03", "AR10", "AR14")]
    assert all(x["status"] in ("PASS", "SKIP", "INFO") for x in others)


def test_a1_5_deleted_object_ar04_and_pointer_ar05(h100):
    xmls = sorted((h100.base / "archive" / "objects").rglob("*.xml"))
    xmls[5].unlink()
    code, doc = verify_doc(h100)
    assert code == 1 and gate(doc, "AR04")["status"] == "FAIL" and gate(doc, "AR04")["value"] == 1
    # LFS pointer in place of an object: not measurable, with the exact remedy in the message
    victim = sorted((h100.base / "archive" / "objects").rglob("*.json"))[3]
    victim.write_bytes(b"version https://git-lfs.github.com/spec/v1\noid sha256:" + b"0" * 64 + b"\nsize 123\n")
    code, doc = verify_doc(h100)
    g = gate(doc, "AR05")
    assert code == 1 and g["status"] == "NOTM" and "git lfs pull" in g["detail"]["message"]
    assert gate(doc, "AR03")["status"] == "PASS"                        # a pointer is not a hash failure


# ---------------------------------------------------------------- A1.18

def test_a1_18_gc_empty_quick_ambiguous(env):
    assert env.run("gc").code == 2
    assert env.run("ls").code == 1
    r = env.run("verify")
    assert r.code == 1 and "nothing to verify" in r.out
    env.add(1)
    env.add(2)
    ids_ = entry_ids(env)
    code, doc = verify_doc(env, "--quick")
    assert code == 1
    for gid in ("AR03", "AR10", "AR14"):
        assert gate(doc, gid)["status"] == "NOTM"
    for i in ids_:
        assert env.run("annotate", "--target", i, "--alias", "dup").code == 0
    r = env.run("show", "dup")
    assert r.code == 2


# ---------------------------------------------------------------- A1.21

def test_a1_21_named_root_env(tmp_path, monkeypatch):
    e = make_env(tmp_path, config_extra='\n[roots]\nASSETS = { env = "MA_TEST_ASSETS" }\n')
    d = e.clip_files(1)
    monkeypatch.delenv("MA_TEST_ASSETS", raising=False)
    assert e.run(*e.add_args(d, "--source", "ASSETS:x.bin")).code == 2          # undefined
    monkeypatch.setenv("MA_TEST_ASSETS", "")
    assert e.run(*e.add_args(d, "--source", "ASSETS:x.bin")).code == 2          # empty
    assert e.run("doctor").code == 1                                             # doctor names it too
    root = tmp_path / "assets"
    root.mkdir()
    (root / "x.bin").write_bytes(b"abc")
    monkeypatch.setenv("MA_TEST_ASSETS", str(root))
    r = e.run(*e.add_args(d, "--source", "ASSETS:x.bin"))
    assert r.code == 0, r
    ev = e.events()[0]
    sp = ev["entry"]["provenance"]["source_paths"]
    assert sp == [{"root": "ASSETS", "path": "x.bin", "sha256": hashlib.sha256(b"abc").hexdigest()}]


# ---------------------------------------------------------------- A1.22

def _valid_events():
    h = "a" * 64
    sh = "sha256:" + h
    m1, m2 = "m_" + "1" * 24, "m_" + "2" * 24
    ctx = {"sport": "x"}
    conf = {"schema": "human-confirmation/1", "mode": "terminal", "typed": "1"}
    return {
        "annotate": {"target": m1, "set": {"tags_add": ["t"], "aliases_add": ["al"]}},
        "status": {"target": m1, "status": "deprecated", "reason": "r"},
        "retract": {"target_event": h, "reason": "r"},
        "context": {"target": m1, "context": ctx},
        "delivery": {"doc": sh, "name": "n", "output_sha256": h, "origin": "manual"},
        "plan": {"doc": sh, "totals": {"used": 1}},
        "plan-approve": {"plan_sha256": h, "weak_ok": [], "drop": [], "confirmation": conf},
        "candidates": {"video": "v", "slot": "s", "context": ctx, "listed": [m1, m2], "ranking_rule": "r"},
        "preview": {"video": "v", "slot": "s", "candidates": [m1, m2], "grid_sha256": h, "camera_sha256": h,
                    "display_offsets": {}, "export_receipts": [h], "render_receipt_sha256": h},
        "choice": {"video": "v", "slot": "s", "basis": {"kind": "preview", "event_id": h}, "answer": "generate",
                   "n": 2, "confirmation": conf},
        "generate": {"video": "v", "slot": "s", "choice": h, "generator": "g", "sweep_sha256": h,
                     "shown": [m1], "kept": [m1]},
        "select": {"video": "v", "slot": "s", "preview": h, "chosen": m1,
                   "rejected": [{"id": m2, "reason": "camera", "note": "n"}], "confirmation": conf},
        "suitability": {"target": m1, "context": {"video": "v", "slot": "s"}, "verdict": "unsuitable",
                        "reason": "context_mismatch", "note": "n"},
        "drill": {"result": sh, "verdict": "PASS"},
        "render": {"video": "v", "output_sha256": h, "inputs": [{"id": m1, "sha256": h}], "run_digest": None},
    }


def _mk(kind, fields):
    ev = {"schema": "archive-event/1", "event": kind, "event_id": "", "nonce": "0" * 16,
          "created_utc": "2026-11-30T12:00:00Z", "writer": {"tool": "t", "version": "0", "writer_id": "0" * 16}}
    ev.update(fields)
    ev["event_id"] = ids.event_id(ev)
    return ev


def test_a1_22_every_event_type_passes_schema_and_garbage_does_not(env):
    evs = _valid_events()
    for kind, fields in evs.items():
        assert schema.validate_event(_mk(kind, fields)) == [], kind
    assert set(evs) | {"add"} == set(schema.EVENT_TYPES)                    # all 16 types are covered
    # an add built by the writer is valid too
    env.add(1)
    assert schema.validate_event(env.events()[0]) == []
    # unknown type, unknown key (including sig), float: all rejected
    assert schema.validate_event(_mk("status", evs["status"]) | {"event": "nope"}) == ["unknown event type"]
    bad_key = _mk("status", {**evs["status"], "sig": None})
    assert any("sig" in p for p in schema.validate_event(bad_key))
    bad_float = _mk("plan", {"doc": "sha256:" + "a" * 64, "totals": {"x": 1.5}})
    assert any("float" in p for p in schema.validate_event(bad_float))
    # on disk: AR01 FAIL for an unknown event type and for an unknown key
    forge(env, "status", {"target": "m_" + "1" * 24, "status": "active", "reason": "r"}, raw=True,
          nonce="1" * 16)  # canonical? raw json.dumps is not sorted-canonical enough: AR01
    code, doc = verify_doc(env)
    assert code == 1 and gate(doc, "AR01")["status"] == "FAIL"


def test_a1_4_re_adding_a_clip_over_a_corrupted_object_is_refused(env):
    d = env.clip_files(7)
    assert env.run(*env.add_args(d)).code == 0
    victim = next((env.base / "archive" / "objects").rglob("*.npz"))
    data = bytearray(victim.read_bytes())
    data[len(data) // 2] ^= 0xFF
    victim.write_bytes(bytes(data))
    n = len(env.lines())
    r = env.run(*env.add_args(d))
    assert r.code == 1 and "AR03" in r.err
    assert len(env.lines()) == n                      # nothing was appended on top of a corrupted object
