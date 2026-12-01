"""A1.9-A1.12, A1.26: structure checks, corrupt parts, retract, status precedence, retract chains, fold order."""
from __future__ import annotations

import json
import random

import conftest
from conftest import entry_ids, forge, gate, verify_doc
from motion_archive import catalog, ids


def part_bytes(e):
    return {p.name: p.read_bytes() for p in e.parts()}


def test_a1_9_cycle_half_line_and_key_order(env):
    env.add(1)
    env.add(2)
    a, b = entry_ids(env)
    assert env.run("annotate", "--target", a, "--parent", f"{b}:edit:{'1' * 64}").code == 0
    assert verify_doc(env)[0] == 0                                   # a single edge is fine
    assert env.run("annotate", "--target", b, "--parent", f"{a}:edit:{'2' * 64}").code == 0
    code, doc = verify_doc(env)
    assert code == 1 and gate(doc, "AR06")["status"] == "FAIL" and gate(doc, "AR06")["detail"]["cycle"] is True


def test_a1_9_missing_parent_is_ar06(env):
    env.add(1, "--parent", f"m_{'9' * 24}:seed:{'3' * 64}")
    code, doc = verify_doc(env)
    assert code == 1 and gate(doc, "AR06")["value"] == 1


def test_a1_9_half_line_and_reordered_keys(env):
    env.add(1)
    env.add(2)
    part = env.parts()[0]
    good = part.read_bytes()
    # half line: cut the last line in the middle
    part.write_bytes(good[: len(good) - 40])
    code, doc = verify_doc(env)
    assert code == 1 and gate(doc, "AR01")["status"] == "FAIL" and gate(doc, "AR01")["value"] >= 1
    # key order: re-serialise the first line with reversed key order (same content, same event id)
    lines = good.splitlines(keepends=True)
    ev = json.loads(lines[0])
    rev = json.dumps(dict(reversed(list(ev.items()))), separators=(",", ":"), ensure_ascii=True) + "\n"
    part.write_bytes(rev.encode() + b"".join(lines[1:]))
    code, doc = verify_doc(env)
    assert code == 1 and gate(doc, "AR01")["status"] == "FAIL"
    assert "not canonical" in json.dumps(gate(doc, "AR01")["detail"])


def test_a1_9_unknown_event_type_and_sig_key_on_disk(env):
    env.add(1)
    forge(env, "nope", {})
    code, doc = verify_doc(env)
    assert code == 1 and gate(doc, "AR01")["status"] == "FAIL"


def test_a1_10_corrupt_line_add_1_unchanged_and_folding_commands_2(env):
    env.add(1)
    part = env.parts()[0]
    part.write_bytes(part.read_bytes() + b'{"broken":true}\n')
    snap = part_bytes(env)
    d = env.clip_files(2)
    r = env.run(*env.add_args(d))
    assert r.code == 1 and part_bytes(env) == snap
    assert env.run("ls").code == 2
    assert env.run("show", "m_1234").code == 2
    assert env.run("search", "x").code == 2
    assert env.run("annotate", "--target", "m_1234", "--tag", "x").code == 2


def test_a1_11_retract_wrong_alias(env):
    env.add(1)
    mid = entry_ids(env)[0]
    env.run("annotate", "--target", mid, "--alias", "wrong-name")
    assert "wrong-name" in json.loads(env.run("show", mid).out)["aliases"]
    before_lines = env.lines()
    ann = [e for e in env.events() if e["event"] == "annotate"][0]
    assert env.run("retract", "--event", ann["event_id"], "--reason", "typo").code == 0
    assert "wrong-name" not in json.loads(env.run("show", mid).out)["aliases"]
    after = env.lines()
    assert len(after) == len(before_lines) + 1
    assert all(x in after for x in before_lines)                     # the old lines are still there, byte for byte
    assert env.run("show", "wrong-name").code == 1                   # the alias no longer resolves


def test_a1_12_status_precedence_both_orders(tmp_path):
    out = []
    for order in (("quarantined", "active"), ("active", "quarantined")):
        e = conftest.make_env(tmp_path, name="r_" + order[0])
        e.add(1)
        mid = entry_ids(e)[0]
        for st in order:
            assert e.run("status", "--target", mid, "--set", st, "--reason", "test").code == 0
        out.append(json.loads(e.run("show", mid).out)["status"])
        # the same events in the opposite line order fold to the same result
        evs = e.events()
        a = catalog.snapshot(catalog.fold(evs))
        b = catalog.snapshot(catalog.fold(list(reversed(evs))))
        assert a == b
    assert out == ["quarantined", "quarantined"]


def test_a1_12_deprecated_beats_active_and_quarantined_beats_deprecated(env):
    env.add(1)
    mid = entry_ids(env)[0]
    for st in ("deprecated", "active"):
        env.run("status", "--target", mid, "--set", st, "--reason", "r")
    assert json.loads(env.run("show", mid).out)["status"] == "deprecated"
    env.run("status", "--target", mid, "--set", "quarantined", "--reason", "r")
    assert json.loads(env.run("show", mid).out)["status"] == "quarantined"


def test_a1_26_retract_chains_and_order_independence(env):
    env.add(1)
    mid = entry_ids(env)[0]
    env.run("annotate", "--target", mid, "--alias", "chain-a")
    e1 = [e for e in env.events() if e["event"] == "annotate"][0]["event_id"]

    def aliases():
        return json.loads(env.run("show", mid).out)["aliases"]

    def retract(target):
        assert env.run("retract", "--event", target, "--reason", "r").code == 0
        return [e for e in env.events() if e["event"] == "retract"][-1]["event_id"]

    assert aliases() == ["chain-a"]
    r1 = retract(e1)
    assert aliases() == []                       # one retract: gone
    r2 = retract(r1)
    assert aliases() == ["chain-a"]              # the retract is retracted: active again
    r3 = retract(r2)
    assert aliases() == []                       # a 3-chain: gone again
    evs = env.events()
    base = catalog.snapshot(catalog.fold(evs))
    for seed in range(5):
        shuffled = evs[:]
        random.Random(seed).shuffle(shuffled)
        assert catalog.snapshot(catalog.fold(shuffled)) == base, "fold depends on line order"
    assert e1 not in catalog.fold(evs).effective and r2 not in catalog.fold(evs).effective


def test_fold_is_a_function_of_the_set_not_the_order(env):
    for i in range(6):
        env.add(i)
    mids = entry_ids(env)
    env.run("annotate", "--target", mids[0], "--alias", "x-one", "--tag", "serve")
    env.run("status", "--target", mids[1], "--set", "deprecated", "--reason", "r")
    evs = env.events()
    base = catalog.snapshot(catalog.fold(evs))
    for seed in range(10):
        s = evs[:]
        random.Random(seed).shuffle(s)
        assert catalog.snapshot(catalog.fold(s)) == base


def test_missing_targets_return_1(env):
    env.add(1)
    assert env.run("status", "--target", "m_" + "e" * 24, "--set", "deprecated", "--reason", "r").code == 1
    assert env.run("retract", "--event", "f" * 64, "--reason", "r").code == 1
    assert env.run("annotate", "--target", "m_" + "e" * 24, "--tag", "x").code == 1


def test_append_preserves_existing_bytes(env):
    env.add(1)
    part = env.parts()[0]
    before = part.read_bytes()
    env.add(2)
    after = part.read_bytes()
    assert after.startswith(before) and len(after) > len(before)


def test_writer_never_reserialises_foreign_lines(env):
    """A line written by a foreign tool in valid canonical form is copied byte for byte when we append."""
    env.add(1)
    ev = forge(env, "status", {"target": entry_ids(env)[0], "status": "deprecated", "reason": "r"},
               created=env.events()[0]["created_utc"])
    snap_prefix = env.parts()[0].read_bytes()
    env.add(2)
    assert env.parts()[0].read_bytes().startswith(snap_prefix)


def test_a1_9_tampered_event_id_is_ar02_fail(env):
    env.add(1)
    env.add(2)
    part = env.parts()[0]
    lines = part.read_bytes().splitlines(keepends=True)
    ev = json.loads(lines[0])
    ev["event_id"] = "f" * 64                                   # still canonical JSON, but not the hash of the line
    lines[0] = ids.canonical_line(ev)
    part.write_bytes(b"".join(lines))
    code, doc = verify_doc(env)
    assert code == 1 and gate(doc, "AR02")["status"] == "FAIL" and gate(doc, "AR02")["value"] >= 1
