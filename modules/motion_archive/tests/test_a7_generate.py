"""A7 acceptance: the sweep, the gate filter, the shortlist, ``sweep/1``, the human request guard and replay."""
from __future__ import annotations

import contextlib
import json
import re
from pathlib import Path

import pytest

from a7_helpers import make_a7
from conftest import TERMINAL, entry_ids, forge, gate, verify_doc
from render_qa import gates as rq_gates

from motion_archive import ids
from motion_archive.errors import ConfigError, GateFailure, IOFailure, UsageError
from motion_archive.generate import run as genrun
from motion_archive.generate import sweep as sw
from motion_archive.generate.api import SlotSpec
from motion_archive.generate.toy import ToyGenerator

STD = {"amp": ["0.25", "0.5", "0.75", "1.0"], "freq": [1, 2], "seed": [0, 1]}      # 16 combinations
# gate T01 over the toy: rows 0-3 PASS, 4-7 WARN, 8-15 FAIL (see a7_helpers.GATE_SCRIPT)
PASSING_ROWS = set(range(8))


def slot(hints=None, **kw):
    return SlotSpec(kw.get("video", "vid"), kw.get("slot", "slot1"), {}, kw.get("base", []), hints or STD)


def _slot_file(tmp_path, hints):
    p = tmp_path / "slot.json"
    p.write_text(json.dumps({"hints": hints}), encoding="utf-8")
    return str(p)


@pytest.fixture
def calls(monkeypatch):
    log = []
    orig = ToyGenerator.run_batch

    def counting(self, params, out_dir):
        log.append(len(params))
        return orig(self, params, out_dir)
    monkeypatch.setattr(ToyGenerator, "run_batch", counting)
    return log


def go(a, n=2, **kw):
    cid = a.request(n)
    kw.setdefault("slot", slot())
    kw.setdefault("sweep_size", 16)
    kw.setdefault("seed", 3)
    return genrun.generate(a.open(), cid, **kw)


def verdicts(res):
    return [r.verdict for r in res.sweep.rows]


# ---------------------------------------------------------------- A7.1 nothing starts without a recorded request

def test_a7_01_no_effective_human_request_means_zero_generator_calls(tmp_path, calls):
    a = make_a7(tmp_path)
    arc = a.open()
    stop = a.request(answer="stop")
    good = a.request(2)
    with arc.lock():
        cand = arc.append("candidates", {"video": "vid", "slot": "slot1", "context": {}, "listed": [], "ranking_rule": "r"})
    forged = forge(a.env, "choice", {"video": "vid", "slot": "slot1",
                                     "basis": {"kind": "candidates", "event_id": cand["event_id"]}, "answer": "generate",
                                     "n": 2, "confirmation": {"schema": "human-confirmation/1", "mode": "terminal", "typed": "3"}})   # wrong number: inert
    arc = a.open()
    for ref in ["0" * 64, "deadbeef", cand["event_id"], stop, forged["event_id"]]:
        with pytest.raises(GateFailure):
            genrun.generate(arc, ref, slot=slot())
    assert calls == []
    # a retracted request is no request: a person's retraction needs the person's confirmation
    with arc.lock():
        arc.append("retract", {"target_event": good, "reason": "changed my mind", "confirmation": TERMINAL(good[:8])})
    with pytest.raises(GateFailure):
        genrun.generate(a.open(), good, slot=slot())
    assert calls == []
    assert [e["event"] for e in a.events() if e["event"] in ("generate", "select")] == []


def test_a7_01_cli_without_a_request_is_exit_1_and_without_choice_is_exit_2(tmp_path, calls):
    a = make_a7(tmp_path)
    assert a.env.run("generate").code == 2
    assert a.env.run("generate", "--choice", "f" * 64).code == 1
    assert calls == []


def test_a7_01_request_is_used_once_and_limited_by_max_per_round(tmp_path, calls):
    a = make_a7(tmp_path)
    cid = a.request(2)
    genrun.generate(a.open(), cid, slot=slot(), seed=1, sweep_size=4)
    n_calls = len(calls)
    with pytest.raises(GateFailure, match="already started"):
        genrun.generate(a.open(), cid, slot=slot(), seed=1, sweep_size=4)
    assert len(calls) == n_calls
    big = a.request(6)                                 # the writer allows it; [workflow] max_per_round (5) does not
    with pytest.raises(UsageError, match="max_per_round"):
        genrun.generate(a.open(), big, slot=slot())
    assert len(calls) == n_calls


def test_a7_01_no_generator_configured_is_exit_3_and_unknown_name_is_2(tmp_path, calls):
    a = make_a7(tmp_path, plugins=())
    cid = a.request(2)
    with pytest.raises(IOFailure, match="no generator configured"):
        genrun.generate(a.open(), cid, slot=slot())
    assert a.env.run("generate", "--choice", cid).code == 3
    b = make_a7(tmp_path, name="repo2")
    cid2 = b.request(2)
    with pytest.raises(UsageError):
        genrun.generate(b.open(), cid2, generator="nope", slot=slot())
    assert calls == []


# ---------------------------------------------------------------- A7.2 one batched sweep, one lock

def test_a7_02_two_batches_one_lock_thirty_two_rows_two_shown(tmp_path, calls):
    a = make_a7(tmp_path)
    locks = []

    @contextlib.contextmanager
    def lock(owner, needs_gpu):
        locks.append((owner, needs_gpu))
        yield None
    cid = a.request(2)
    res = genrun.generate(a.open(), cid, slot=SlotSpec("vid", "slot1", {}, [], {}), sweep_size=32, seed=9,
                          lock_factory=lock)
    assert calls == [16, 16]                           # exactly two run_batch calls, never one per item
    assert len(locks) == 1                             # the lock is taken once for the whole sweep
    assert len(res.sweep.rows) == 32 and res.sweep.doc["k"] == 32 and res.sweep.doc["grid_size"] == 64
    assert res.sweep.batches == res.sweep.expected_batches == 2
    assert len(res.shown) == 2 == len(res.sweep.shortlist)
    ar = {g["id"]: g["status"] for g in res.sweep.gate_doc["gates"]}
    assert ar == {"AR35": "PASS", "AR36": "SKIP", "AR37": "PASS"}       # a CPU sweep has no GPU call to judge


def test_a7_02_batch_count_follows_max_batch(tmp_path, monkeypatch, calls):
    monkeypatch.setattr(ToyGenerator, "max_batch", 5)
    a = make_a7(tmp_path)
    res = go(a, 2, sweep_size=12)
    assert calls == [5, 5, 2] and res.sweep.expected_batches == 3


# ---------------------------------------------------------------- A7.3 coverage faults are internal errors

@pytest.mark.parametrize("fault", ["drop", "dup", "unknown"])
def test_a7_03_run_batch_coverage_faults_are_exit_4(tmp_path, fault):
    a = make_a7(tmp_path, flaky=True)
    (a.env.base / "fault.txt").write_text(fault, encoding="utf-8")
    cid = a.request(2)
    r = a.env.run("generate", "--choice", cid, "--sweep-size", "4", "--seed", "1")
    assert r.code == 4 and "AR35" in r.err
    assert not [e for e in a.events() if e["event"] in ("generate", "add")]      # nothing entered the archive
    assert not list((a.env.base / "archive" / ".pending").glob("run-*"))          # the work folder is gone


def test_a7_03_recipe_row_count_must_equal_k():
    rows = [sw.Row(i=i, params=None, params_sha256="0" * 64) for i in range(3)]
    assert {g["id"]: g["status"] for g in sw.sweep_gates(rows, [], 1, 1, 4)["gates"]}["AR35"] == "FAIL"
    assert {g["id"]: g["status"] for g in sw.sweep_gates(rows, [], 1, 1, 3)["gates"]}["AR35"] == "PASS"


def test_a7_03_per_item_calls_fail_ar36_and_failed_representatives_fail_ar37():
    rows = [sw.Row(i=i, params=None, params_sha256="0" * 64, verdict=v)
            for i, v in enumerate(["PASS", "FAIL", "NOTM", "SKIP", "WARN"])]
    g = {x["id"]: x["status"] for x in sw.sweep_gates(rows, [0, 4], 3, 3, 5)["gates"]}
    assert g == {"AR35": "PASS", "AR36": "PASS", "AR37": "PASS"}
    assert {x["id"]: x["status"] for x in sw.sweep_gates(rows, [0], 5, 3, 5)["gates"]}["AR36"] == "FAIL"
    for bad in (1, 2, 3):
        assert {x["id"]: x["status"] for x in sw.sweep_gates(rows, [0, bad], 3, 3, 5)["gates"]}["AR37"] == "FAIL"


# ---------------------------------------------------------------- A7.4 failures never reach the grid or the archive

def test_a7_04_failed_combinations_are_recipe_rows_only(tmp_path):
    a = make_a7(tmp_path)
    res = go(a, 5)
    v = verdicts(res)
    assert [i for i, x in enumerate(v) if x in ("PASS", "WARN")] == sorted(PASSING_ROWS)
    assert [i for i, x in enumerate(v) if x == "FAIL"] == sorted(set(range(16)) - PASSING_ROWS)
    assert all(v[i] in ("PASS", "WARN") for i in res.sweep.shortlist)
    rec = json.loads(sw.doc_bytes(res.sweep.doc))
    assert [r["verdict"] for r in rec["rows"]] == v                     # failed ones are in the recipe as FAIL
    in_archive = set(entry_ids(a.env))
    for r in res.sweep.rows:
        if r.verdict == "FAIL":
            assert ids.motion_id(r.motion_digest) not in in_archive
    assert {g["id"]: g["status"] for g in res.sweep.gate_doc["gates"]}["AR37"] == "PASS"


# ---------------------------------------------------------------- A7.5 what enters the archive

def test_a7_05_shown_passing_representatives_enter_as_variants_and_nothing_else(tmp_path):
    a = make_a7(tmp_path)
    a.env.add(1)                                               # one earlier motion to vary
    base = entry_ids(a.env)[0]
    cid = a.request(3)
    res = genrun.generate(a.open(), cid, slot=slot(base=[base]), sweep_size=16, seed=3)
    f = a.open().fold()
    new = set(f.entries) - {base}
    assert new == set(res.kept) == set(res.shown) and len(res.kept) == 3
    for mid in res.kept:
        st = f.entries[mid]
        assert st.latest["entry"]["group"] == "variant"
        (par,) = st.parents
        assert par["id"] == base and par["relation"] == "sweep"
        row = next(r for r in res.sweep.rows if r.motion_digest and ids.motion_id(r.motion_digest) == mid)
        assert par["params_sha256"] == row.params_sha256 and row.verdict in ("PASS", "WARN")
    # passing but not shown: no catalog entry and no L1 object in the store
    arc = a.open()
    seen = 0
    for r in res.sweep.rows:
        if r.passed and r.rank is None:
            seen += 1
            assert ids.motion_id(r.motion_digest) not in f.entries
            assert arc.store.find(ids.sha256_file(r.gen.l1)) is None
    assert seen > 0
    ev = a.events("generate")[-1]
    assert ev["shown"] == res.shown and ev["kept"] == res.kept and ev["choice"] == cid
    assert ev["sweep_sha256"] == res.sweep_sha256 and ev["generator"] == "toy"
    assert arc.store.find(res.sweep_sha256) is not None             # the recipe is in the store


def test_a7_05_pending_candidates_stay_local_until_cleared(tmp_path):
    a = make_a7(tmp_path)
    res = go(a, 2)
    assert res.pending.is_dir() and res.pending.parent.name == ".pending"
    assert len(list(res.pending.rglob("clip_*.npz"))) == 16                  # every candidate of the sweep, locally
    assert ".pending/" in (a.env.base / "archive" / ".gitignore").read_text(encoding="utf-8")
    arc = a.open()
    assert genrun.clear_pending(arc, res.sweep_sha256) is True and not res.pending.exists()
    assert genrun.clear_pending(arc, res.sweep_sha256) is False
    outside = a.env.base / "archive" / "aaaaaaaaa"
    outside.mkdir()
    assert genrun.clear_pending(arc, "../" + "a" * 60) is False and outside.is_dir()      # never outside .pending


# ---------------------------------------------------------------- A7.6 / A7.7 diversity and niches at run level

def test_a7_06_same_input_same_shortlist_and_recipe(tmp_path):
    a = make_a7(tmp_path)
    r1 = go(a, 3, seed=5)
    r2 = go(make_a7(tmp_path, name="repo2"), 3, seed=5)

    def strip(doc):
        d = json.loads(sw.doc_bytes(doc))
        for row in d["rows"]:
            row.pop("compute_s")
        d.pop("engine")
        return d
    assert r1.sweep.shortlist == r2.sweep.shortlist and strip(r1.sweep.doc) == strip(r2.sweep.doc)
    assert r1.sweep.doc["seed"] == 5 and r1.shown == r2.shown


def test_a7_06_kmedoids_option_gives_a_valid_deterministic_shortlist(tmp_path):
    a = make_a7(tmp_path)
    r1 = go(a, 3, diversity="kmedoids")
    r2 = go(make_a7(tmp_path, name="repo2"), 3, diversity="kmedoids")
    assert r1.sweep.shortlist == r2.sweep.shortlist and len(set(r1.sweep.shortlist)) == len(r1.sweep.shortlist)
    assert r1.sweep.doc["diversity"] == "kmedoids" and len(r1.sweep.shortlist) <= 3
    assert sorted(r.rank for r in r1.sweep.rows if r.rank) == list(range(1, len(r1.sweep.shortlist) + 1))


def test_a7_07_one_elite_per_filled_cell_and_zero_iqr_dimensions_are_written_down(tmp_path):
    a = make_a7(tmp_path)
    res = go(a, 5)
    passing = [r for r in res.sweep.rows if r.passed]
    cells = {tuple(r.niche_cell) for r in passing}
    assert res.sweep.elites == len(cells)
    assert len(res.sweep.shortlist) <= res.sweep.elites
    shown_cells = [tuple(res.sweep.rows[i].niche_cell) for i in res.sweep.shortlist]
    assert len(set(shown_cells)) == len(shown_cells)                             # never two from one cell
    dropped = {d["name"]: d["reason"] for d in res.sweep.doc["dropped_dims"]}
    assert dropped.get("contact_count") == "IQR is 0"                             # the toy has no contacts: IQR = 0
    assert "contact_count" not in res.sweep.doc["normalisation"]
    assert all(m["iqr"] != "0.0" for m in res.sweep.doc["normalisation"].values())


def test_a7_07_generator_quality_decides_the_first_pick(tmp_path, monkeypatch):
    monkeypatch.setattr(ToyGenerator, "quality", lambda self, l1, gates: float(Path(l1).stem.split("_")[1]))
    a = make_a7(tmp_path)
    res = go(a, 1)
    best = max(i for i in range(16) if i in PASSING_ROWS)
    assert res.sweep.shortlist == [best]                                           # highest quality starts the list


def test_a7_07_default_quality_prefers_fewer_warnings(tmp_path):
    a = make_a7(tmp_path)
    res = go(a, 1, slot=slot({"amp": ["0.5", "0.25"], "freq": [1, 2], "seed": [0, 1]}))      # rows 0-3 WARN, 4-7 PASS
    assert {v for v in verdicts(res)} == {"WARN", "PASS"}
    first = res.sweep.rows[res.sweep.shortlist[0]]
    assert first.verdict == "PASS"                                                 # a PASS beats a WARN for the first pick


# ---------------------------------------------------------------- A7.8 too few: report, never fill

def test_a7_08_fewer_passing_than_requested_are_reported_not_filled(tmp_path):
    a = make_a7(tmp_path)
    hints = {"amp": ["0.25", "1.0"], "freq": [1], "seed": [0]}                     # one passes, one fails
    res = go(a, 3, slot=slot(hints))
    assert res.sweep.passed == 1 and len(res.shown) == 1 and res.sweep.shortfall == 2
    assert "nothing was added" in res.sweep.message and "decides" in res.sweep.message
    assert len(entry_ids(a.env)) == 1                                               # the failed one is not there
    assert verdicts(res) == ["PASS", "FAIL"]
    cid = a.request(3)
    r = a.env.run("generate", "--choice", cid, "--seed", "4", "--sweep-size", "16",
                  "--slot-file", _slot_file(tmp_path, hints))
    assert r.code == 0 and "ask the person first" in r.out and "nothing was filled in" in r.out


def test_a7_08_nothing_passing_is_exit_1_and_still_recorded(tmp_path):
    a = make_a7(tmp_path)
    hints = {"amp": ["1.0"], "freq": [2], "seed": [0, 1]}                           # both fail
    cid = a.request(2)
    r = a.env.run("generate", "--choice", cid, "--seed", "1", "--slot-file", _slot_file(tmp_path, hints))
    assert r.code == 1 and "none of the" in r.out
    (ev,) = a.events("generate")
    assert ev["shown"] == [] and ev["kept"] == [] and entry_ids(a.env) == []


def test_a7_08_few_niche_cells_are_reported_and_not_padded(tmp_path, monkeypatch):
    monkeypatch.setattr(ToyGenerator, "niche", [("peak_height", 1), ("duration", 1)])      # one cell: one elite
    a = make_a7(tmp_path)
    res = go(a, 3)
    assert res.sweep.passed == len(PASSING_ROWS) and res.sweep.elites == 1 and len(res.shown) == 1
    assert res.sweep.shortfall == 2 and "niche cells" in res.sweep.message


# ---------------------------------------------------------------- A7.9 replay

def test_a7_09_replay_reproduces_the_digest_and_reports_a_difference(tmp_path, monkeypatch):
    a = make_a7(tmp_path)
    res = go(a, 2)
    arc = a.open()
    for i in (0, 5, 12):                                                            # a PASS, a WARN and a FAIL row
        r = genrun.replay(arc, res.sweep_sha256, i, slot=slot())
        assert r.status == "reproduced" and r.expected == r.got and r.expected == res.sweep.rows[i].motion_digest
    orig = ToyGenerator._clip

    def jitter(self, path, model_sha, values, seed):
        return orig(self, path, model_sha, {**values, "seed": int(values["seed"]) + 5}, seed)
    monkeypatch.setattr(ToyGenerator, "_clip", jitter)
    r = genrun.replay(arc, res.sweep_sha256, 0, slot=slot())
    assert r.status == "not-reproducible" and "not bit-reproducible" in r.message and r.expected != r.got


def test_a7_09_replay_refuses_a_different_slot_a_bad_index_and_a_missing_recipe(tmp_path):
    a = make_a7(tmp_path)
    res = go(a, 2)
    arc = a.open()
    with pytest.raises(UsageError, match="slot"):
        genrun.replay(arc, res.sweep_sha256, 0, slot=slot({"amp": ["0.5"]}))
    for bad in (-1, 16, True):
        with pytest.raises(UsageError):
            genrun.replay(arc, res.sweep_sha256, bad, slot=slot())
    with pytest.raises(UsageError):
        genrun.replay(arc, "abc", 0, slot=slot())
    with pytest.raises(GateFailure):
        genrun.replay(arc, "f" * 64, 0, slot=slot())


def test_a7_09_replay_of_a_run_that_made_no_clip_is_refused(tmp_path):
    a = make_a7(tmp_path, flaky=True)
    (a.env.base / "fault.txt").write_text("none", encoding="utf-8")
    res = go(a, 1, slot=slot({"amp": ["0.25"], "freq": [1, 2], "seed": [0, 1]}), sweep_size=4)
    (a.env.base / "fault.txt").write_text("", encoding="utf-8")
    with pytest.raises(GateFailure, match="nothing to compare"):
        genrun.replay(a.open(), res.sweep_sha256, 1, slot=slot({"amp": ["0.25"], "freq": [1, 2], "seed": [0, 1]}))


def test_a7_09_replay_cli(tmp_path):
    a = make_a7(tmp_path)
    cid = a.request(2)
    sf = _slot_file(tmp_path, STD)
    r = a.env.run("generate", "--choice", cid, "--seed", "3", "--sweep-size", "16", "--slot-file", sf)
    assert r.code == 0
    (ev,) = a.events("generate")
    r2 = a.env.run("generate", "--replay", ev["sweep_sha256"], "--index", "0", "--slot-file", sf)
    assert r2.code == 0 and "reproduced" in r2.out
    assert a.env.run("generate", "--replay", ev["sweep_sha256"], "--slot-file", sf).code == 2


# ---------------------------------------------------------------- A7.10 budget

def test_a7_10_budget_overrun_makes_the_rest_notm_and_never_shown(tmp_path, monkeypatch, calls):
    monkeypatch.setattr(ToyGenerator, "max_batch", 4)
    monkeypatch.setattr(ToyGenerator, "budget_s", 10)
    a = make_a7(tmp_path)
    ticks = iter([0.0, 0.0, 5.0, 50.0, 50.0, 50.0])                      # start, batch 0, batch 1, batch 2 (over), ...
    res = go(a, 5, clock=lambda: next(ticks))
    assert calls == [4, 4]                                              # batches 2 and 3 never ran
    v = verdicts(res)
    assert v[8:] == ["NOTM"] * 8 and all(r.reason == "the generator budget was exceeded" for r in res.sweep.rows[8:])
    assert all(i < 8 for i in res.sweep.shortlist) and set(res.shown) <= set(entry_ids(a.env))


# ---------------------------------------------------------------- A7.11 the engine names no sport, scene or player

def test_a7_11_no_sport_scene_or_player_words_in_the_generator_package():
    import motion_archive.generate as pkg
    root = Path(pkg.__file__).parent
    words = ("tennis", "racket", "racquet", "court", "player", "scene", "sport", "badminton", "football")
    hits = [(p.name, w) for p in root.glob("*.py") for w in words if w in p.read_text(encoding="utf-8").lower()]
    assert hits == [], hits


# ---------------------------------------------------------------- A7.13 end to end on an empty archive

def test_a7_13_empty_archive_to_a_shortlist_verifies_clean(tmp_path):
    a = make_a7(tmp_path)
    assert entry_ids(a.env) == []
    cid = a.request(2)
    sf = _slot_file(tmp_path, STD)
    r = a.env.run("generate", "--choice", cid, "--seed", "3", "--sweep-size", "16", "--slot-file", sf,
                  "--json", a.env.work / "ar.json")
    assert r.code == 0 and len(entry_ids(a.env)) == 2 and "a person picks; nothing was selected" in r.out
    ar = json.loads((a.env.work / "ar.json").read_text(encoding="utf-8"))
    assert [g["status"] for g in ar["gates"]] == ["PASS", "SKIP", "PASS"]
    code, doc = verify_doc(a.env)
    bad = {g["id"]: g["status"] for g in doc["gates"] if g["status"] in ("FAIL", "NOTM")}
    assert bad == {}, bad
    assert gate(doc, "AR09")["status"] == "PASS"                                     # the recipe object is reachable


def test_a7_13_verify_notices_a_missing_recipe_object(tmp_path):
    a = make_a7(tmp_path)
    res = go(a, 2)
    a.open().store.find(res.sweep_sha256).unlink()
    code, doc = verify_doc(a.env)
    assert code == 1 and gate(doc, "AR04")["status"] == "FAIL"


# ---------------------------------------------------------------- A7.14 invariant I1 and unmeasured candidates

def test_a7_14_all_gates_skipped_never_pass_and_never_show(tmp_path):
    a = make_a7(tmp_path, gates={"T01": "SKIP"})
    res = go(a, 3)
    assert set(verdicts(res)) == {"SKIP"} and {r.reason for r in res.sweep.rows} == {"no gates measured"}
    assert res.shown == [] and res.sweep.passed == 0 and entry_ids(a.env) == []
    rec = json.loads(sw.doc_bytes(res.sweep.doc))
    assert {r["verdict"] for r in rec["rows"]} == {"SKIP"} and rec["rows"][0]["reason"] == "no gates measured"


def test_a7_14_a_missing_gate_tool_is_notm_and_never_passes(tmp_path):
    a = make_a7(tmp_path)
    cfg = a.env.base / "motion-archive.toml"
    cfg.write_text(cfg.read_text(encoding="utf-8").replace("{python}", "no-such-tool-xyz"), encoding="utf-8")
    res = go(a, 2)
    assert set(verdicts(res)) == {"NOTM"} and res.shown == [] and res.sweep.passed == 0


def test_a7_14_no_applicable_gate_is_a_configuration_error_before_any_run(tmp_path, calls):
    a = make_a7(tmp_path, applies=())
    cid = a.request(2)
    with pytest.raises(ConfigError, match="nothing could be measured"):
        genrun.generate(a.open(), cid, slot=slot())
    assert calls == []
    b = make_a7(tmp_path, name="r2")
    cfg = b.env.base / "motion-archive.toml"
    cfg.write_text(cfg.read_text(encoding="utf-8").replace("motion = [", "# motion = ["), encoding="utf-8")
    with pytest.raises(ConfigError):
        genrun.generate(b.open(), b.request(2), slot=slot())
    assert calls == []


# ---------------------------------------------------------------- generator faults become NOTM rows, not passes

@pytest.mark.parametrize("fault,idx", [("nofile", 0), ("none", 1), ("nomodel", 0)])
def test_generator_clip_faults_are_notm(tmp_path, fault, idx):
    a = make_a7(tmp_path, flaky=True)
    (a.env.base / "fault.txt").write_text(fault, encoding="utf-8")
    res = go(a, 2, slot=slot({"amp": ["0.25"], "freq": [1, 2], "seed": [0, 1]}), sweep_size=4)
    assert res.sweep.rows[idx].verdict == "NOTM" and res.sweep.rows[idx].i not in res.sweep.shortlist
    assert sum(1 for r in res.sweep.rows if r.verdict == "PASS") == 3


def test_a_bad_compute_time_is_an_interface_error(tmp_path):
    a = make_a7(tmp_path, flaky=True)
    (a.env.base / "fault.txt").write_text("badcompute", encoding="utf-8")
    with pytest.raises(UsageError):
        go(a, 2, slot=slot({"amp": ["0.25"], "freq": [1], "seed": [0, 1]}), sweep_size=2)


def test_a_gpu_generator_must_declare_its_backend():
    class G(ToyGenerator):
        needs_gpu = True
    with pytest.raises(UsageError, match="backend"):
        sw.backend_of(G())
    G.backend = "cpu"
    with pytest.raises(UsageError):
        sw.backend_of(G())
    G.backend = "warp"
    assert sw.backend_of(G()) == "warp" and sw.backend_of(ToyGenerator()) == "cpu"


# ---------------------------------------------------------------- never selects

def test_the_generator_package_writes_no_decision_and_has_no_select_or_choose():
    import motion_archive.generate as pkg
    root = Path(pkg.__file__).parent
    for p in sorted(root.glob("*.py")):
        text = p.read_text(encoding="utf-8")
        assert not re.search(r"""(append|prepare|build_event)\(\s*["'](select|choice|plan-approve)["']""", text), p.name
        assert not re.search(r"def\s+(select|choose|pick|auto)\w*\(", text), p.name


def test_a_run_adds_variants_and_one_generate_event_and_no_decision(tmp_path):
    a = make_a7(tmp_path)
    cid = a.request(2)
    before = a.events()
    genrun.generate(a.open(), cid, slot=slot(), seed=3, sweep_size=16)
    kinds = sorted(e["event"] for e in a.events() if e not in before)
    assert kinds == ["add", "add", "generate"]
    fold = a.open().fold()
    assert all(not st.selected_in and not st.rejected_in for st in fold.entries.values())    # nothing is selected
    for w in ("select", "choose", "pick"):
        assert a.env.run(w).code == 2


# ---------------------------------------------------------------- slot checks, plugins and the recipe

def test_slot_checks(tmp_path):
    a = make_a7(tmp_path)
    arc = a.open()
    cid = a.request(2)
    for bad in (SlotSpec("vid", "slot1", {"mood": "x"}, [], {}), SlotSpec("vid", "slot1", {"setting": "x"}, [], {}),
                SlotSpec("vid", "slot1", {}, ["m_" + "1" * 24], {}), SlotSpec("vid", "slot1", {}, [], {"x": 1.5})):
        with pytest.raises(UsageError):
            genrun.generate(arc, cid, slot=bad)
    b = make_a7(tmp_path, name="r2")
    cfg = b.env.base / "motion-archive.toml"
    cfg.write_text(cfg.read_text(encoding="utf-8") + '\n[context]\nsetting = ["indoor"]\n', encoding="utf-8")
    cid2 = b.request(2)
    sp = SlotSpec("vid", "slot1", {"setting": "indoor"}, [], STD)
    res = genrun.generate(b.open(), cid2, slot=sp, seed=1, sweep_size=4)
    assert res.sweep.doc["slot_sha256"] == sp.sha256()


def test_the_recipe_has_no_floats_no_arrays_and_records_the_seed_and_code(tmp_path):
    a = make_a7(tmp_path)
    res = go(a, 2, seed=7)
    d = res.sweep.doc
    assert ids.find_floats(d) == [] and d["schema"] == "sweep/1" and d["seed"] == 7
    assert d["generator"]["name"] == "toy" and d["generator"]["version"] == "1" and len(d["generator"]["file_sha256"]) == 64
    assert set(d["engine"]) >= {"commit", "dirty"} and d["max_batch"] == 16 and d["backend"] == "cpu"
    assert d["niche"] == [{"name": "peak_height", "bins": 4}, {"name": "duration", "bins": 4}]
    assert [x["name"] for x in d["axes"]] == ["amp", "freq", "seed"]
    row = d["rows"][0]
    assert set(row) == {"i", "params_sha256", "verdict", "reason", "gates", "descriptors", "niche_cell", "rank",
                        "compute_s", "motion_digest"}
    assert all(isinstance(v, str) for v in row["descriptors"].values()) and isinstance(row["compute_s"], str)
    assert len(sw.doc_bytes(d)) < 40_000                                            # ~25 KB for 64 rows, no arrays


def test_derived_seed_is_recorded_when_none_is_given(tmp_path):
    a = make_a7(tmp_path)
    cid = a.request(2)
    res = genrun.generate(a.open(), cid, slot=slot(), sweep_size=4)
    assert res.sweep.doc["seed"] == int(cid[:8], 16) % (2 ** 31 - 1)


def test_plugin_loading_rules(tmp_path):
    a = make_a7(tmp_path)
    base = a.open().cfg.base
    for spec, exc in (("noclass", ConfigError), ("/abs/x.py:C", UsageError), ("../x.py:C", UsageError),
                      ("nofile.py:C", ConfigError), ("os.path:join", ConfigError),
                      ("motion_archive.generate.toy:Nope", ConfigError)):
        with pytest.raises(exc):
            genrun.load_plugin_generator(spec, base)
    (base / "badgen.py").write_text("class Bad(object):\n    name = 'b'\n", encoding="utf-8")
    with pytest.raises(UsageError):
        genrun.load_plugin_generator("badgen.py:B", base)
    (base / "boom.py").write_text("raise RuntimeError('x')\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        genrun.load_plugin_generator("boom.py:B", base)
    assert genrun.load_plugin_generator("motion_archive.generate.toy:ToyGenerator", base).name == "toy"


def test_generator_choice_rules(tmp_path):
    two = make_a7(tmp_path, plugins=("motion_archive.generate.toy:ToyGenerator", "motion_archive.generate.toy:ToyGenerator"))
    with pytest.raises(ConfigError):                                                 # two with one name
        genrun.resolve_generator(two.open().cfg)
    a = make_a7(tmp_path, name="r3", flaky=True)
    cfg = a.open().cfg
    assert genrun.resolve_generator(cfg).name == "flaky" and genrun.resolve_generator(cfg, "flaky").name == "flaky"


def test_descriptor_and_quality_interface_errors_are_raised(tmp_path, monkeypatch):
    one = slot({"amp": ["0.25"], "freq": [1], "seed": [0]})
    a = make_a7(tmp_path)
    monkeypatch.setattr(ToyGenerator, "descriptors", lambda self, l1: [1, 2])
    with pytest.raises(UsageError):
        go(a, 2, slot=one, sweep_size=1)
    monkeypatch.setattr(ToyGenerator, "descriptors", lambda self, l1: {"peak_height": float("nan"), "duration": 1.0})
    res = go(make_a7(tmp_path, name="r2"), 2, slot=one, sweep_size=1)
    assert res.sweep.rows[0].verdict == "NOTM" and res.shown == []                   # unmeasured is never a pass
    monkeypatch.undo()
    monkeypatch.setattr(ToyGenerator, "quality", lambda self, l1, g: float("inf"))
    with pytest.raises(UsageError):
        go(make_a7(tmp_path, name="r3"), 2, slot=one, sweep_size=1)


# ================================================================ round 1 fixes (audit of PR 84)

def _st(doc):
    return {g["id"]: g["status"] for g in doc["gates"]}


def _cli_generate(a, tmp_path, cid, *extra):
    return a.env.run("generate", "--choice", cid, "--seed", "3", "--sweep-size", "16",
                     "--slot-file", _slot_file(tmp_path, STD), *extra)


# ---- MAJOR-1: nothing is PASS for work that did not happen (probes P1 and P2)

def test_a7_14_p1_all_gates_skipped_gate_document_is_not_pass(tmp_path):
    a = make_a7(tmp_path, gates={"T01": "SKIP"})
    r = _cli_generate(a, tmp_path, a.request(2), "--json", a.env.work / "ar.json")
    assert r.code == 1
    doc = json.loads((a.env.work / "ar.json").read_text(encoding="utf-8"))
    assert _st(doc) == {"AR35": "PASS", "AR36": "SKIP", "AR37": "NOTM"}
    assert rq_gates.overall(doc) != "PASS" and rq_gates.exit_code(doc) == 1


def test_a7_14_p2_budget_spent_before_the_first_batch_is_notm_not_pass(tmp_path, monkeypatch, calls):
    monkeypatch.setattr(ToyGenerator, "budget_s", 10)
    a = make_a7(tmp_path)
    ticks = iter([0.0, 50.0, 50.0, 50.0])
    res = go(a, 2, clock=lambda: next(ticks))
    assert calls == [] and res.sweep.batches == 0 and res.shown == []
    doc = res.sweep.gate_doc
    assert _st(doc) == {"AR35": "NOTM", "AR36": "SKIP", "AR37": "NOTM"}
    d35 = next(g for g in doc["gates"] if g["id"] == "AR35")["detail"]
    assert d35["not_run"] == 16 and d35["returned"] == 0
    assert rq_gates.overall(doc) != "PASS"


def test_a7_14_a_partly_skipped_budget_keeps_ar35_notm(tmp_path, monkeypatch):
    monkeypatch.setattr(ToyGenerator, "max_batch", 4)
    monkeypatch.setattr(ToyGenerator, "budget_s", 10)
    a = make_a7(tmp_path)
    ticks = iter([0.0, 0.0, 5.0, 50.0, 50.0, 50.0])
    res = go(a, 3, clock=lambda: next(ticks))
    st = _st(res.sweep.gate_doc)
    assert st["AR35"] == "NOTM" and st["AR37"] == "PASS" and rq_gates.overall(res.sweep.gate_doc) == "NOTM"


def test_a7_14_gate_rows_say_what_was_not_measured():
    rows = [sw.Row(i=i, params=None, params_sha256="0" * 64, verdict="PASS") for i in range(3)]
    f = sw.sweep_gates
    assert _st(f(rows, [0], 1, 1, 3, needs_gpu=False)) == {"AR35": "PASS", "AR36": "SKIP", "AR37": "PASS"}
    assert _st(f(rows, [0], 1, 1, 3, needs_gpu=True)) == {"AR35": "PASS", "AR36": "PASS", "AR37": "PASS"}
    assert _st(f(rows, [0], 0, 1, 3, needs_gpu=True))["AR36"] == "NOTM"        # a GPU generator that made no call
    assert _st(f(rows, [], 1, 1, 3))["AR37"] == "NOTM"                          # nobody to check
    assert _st(f(rows, [0], 1, 1, 3, returned=0))["AR35"] == "NOTM"
    assert _st(f(rows, [0], 1, 1, 3, not_run=2))["AR35"] == "NOTM"
    assert _st(f(rows, [0], 1, 1, 3, coverage_error="x"))["AR35"] == "FAIL"
    assert rq_gates.overall(f(rows, [], 1, 1, 3, needs_gpu=False)) == "NOTM"


@pytest.mark.parametrize("fault", ["drop", "dup", "unknown"])
def test_a7_03_a_coverage_fault_writes_an_ar35_fail_document_and_exits_4(tmp_path, fault):
    a = make_a7(tmp_path, flaky=True)
    (a.env.base / "fault.txt").write_text(fault, encoding="utf-8")
    r = a.env.run("generate", "--choice", a.request(2), "--sweep-size", "4", "--seed", "1",
                  "--json", a.env.work / "ar.json")
    assert r.code == 4
    doc = json.loads((a.env.work / "ar.json").read_text(encoding="utf-8"))
    assert _st(doc)["AR35"] == "FAIL" and rq_gates.overall(doc) == "FAIL"
    assert not [e for e in a.events() if e["event"] in ("generate", "add")]


# ---- MAJOR-2: one request, one sweep; the acceptance is finished, never repeated

def _fail_second_add(monkeypatch):
    orig = genrun.add_motion
    n = {"c": 0}

    def flaky_add(arc, req, **kw):
        n["c"] += 1
        if n["c"] == 2:
            raise OSError("injected: disk full")
        return orig(arc, req, **kw)
    monkeypatch.setattr(genrun, "add_motion", flaky_add)
    return orig


def test_a7_15_p3_a_stopped_acceptance_is_finished_by_running_again_and_starts_no_sweep(tmp_path, monkeypatch, calls):
    a = make_a7(tmp_path)
    cid = a.request(2)
    orig = _fail_second_add(monkeypatch)
    with pytest.raises(OSError, match="injected"):
        genrun.generate(a.open(), cid, slot=slot(), seed=3, sweep_size=16)
    (gev,) = a.events("generate")                                   # the recipe and the event came first
    assert len(gev["kept"]) == 2 and len(entry_ids(a.env)) == 1
    assert a.open().store.find(gev["sweep_sha256"]) is not None
    code, vdoc = verify_doc(a.env)
    ar06 = gate(vdoc, "AR06")
    assert ar06["status"] == "WARN" and len(ar06["detail"]["generate_kept_missing"]) == 1
    batches = list(calls)
    monkeypatch.setattr(genrun, "add_motion", orig)
    res = genrun.generate(a.open(), cid, slot=slot(), seed=3, sweep_size=16)
    assert calls == batches and res.sweep is None and res.resumed == 1        # no second sweep
    assert sorted(entry_ids(a.env)) == sorted(gev["kept"]) and len(a.events("generate")) == 1
    assert gate(verify_doc(a.env)[1], "AR06")["status"] == "PASS"
    with pytest.raises(GateFailure, match="already started"):
        genrun.generate(a.open(), cid, slot=slot(), seed=3, sweep_size=16)
    assert calls == batches


def test_a7_15_cli_finishes_a_stopped_acceptance_and_says_no_sweep_was_run(tmp_path, monkeypatch, calls):
    a = make_a7(tmp_path)
    cid = a.request(2)
    _fail_second_add(monkeypatch)
    with pytest.raises(OSError):
        genrun.generate(a.open(), cid, slot=slot(), seed=3, sweep_size=16)
    monkeypatch.undo()
    n = len(calls)
    r = a.env.run("generate", "--choice", cid)
    assert r.code == 0 and "no new sweep was run" in r.out and len(entry_ids(a.env)) == 2
    assert len(a.events("generate")) == 1
    assert a.env.run("generate", "--choice", cid).code == 1                     # now the request is used up


def test_a7_15_a_cut_off_acceptance_without_staged_candidates_is_refused_not_rerun(tmp_path, monkeypatch, calls):
    import shutil
    a = make_a7(tmp_path)
    cid = a.request(2)
    _fail_second_add(monkeypatch)
    with pytest.raises(OSError):
        genrun.generate(a.open(), cid, slot=slot(), seed=3, sweep_size=16)
    monkeypatch.undo()
    (gev,) = a.events("generate")
    shutil.rmtree(genrun.pending_dir(a.open(), gev["sweep_sha256"]))
    n = len(calls)
    with pytest.raises(GateFailure, match="cut off"):
        genrun.generate(a.open(), cid, slot=slot(), seed=3, sweep_size=16)
    assert len(calls) == n and len(a.events("generate")) == 1


def test_a7_15_a_failure_before_the_event_leaves_no_generate_event_and_no_entry(tmp_path, monkeypatch):
    a = make_a7(tmp_path)
    cid = a.request(2)
    monkeypatch.setattr(genrun, "_stage", lambda *x, **k: (_ for _ in ()).throw(OSError("injected")))
    with pytest.raises(OSError):
        genrun.generate(a.open(), cid, slot=slot(), seed=3, sweep_size=16)
    assert a.events("generate") == [] and entry_ids(a.env) == []


def test_a7_15_two_runs_of_one_request_make_one_sweep_and_one_event(tmp_path, monkeypatch):
    import threading
    a = make_a7(tmp_path)
    cid = a.request(2)
    inside, release = threading.Event(), threading.Event()
    seen = []
    orig = ToyGenerator.run_batch

    def slow(self, params, out_dir):
        seen.append(len(params))
        inside.set()
        assert release.wait(60)
        return orig(self, params, out_dir)
    monkeypatch.setattr(ToyGenerator, "run_batch", slow)
    box = {}

    def first():
        try:
            box["res"] = genrun.generate(a.open(), cid, slot=slot(), seed=3, sweep_size=16)
        except BaseException as e:                                  # reported by the assertion below
            box["err"] = e
    t = threading.Thread(target=first)
    t.start()
    try:
        assert inside.wait(60)
        with pytest.raises(GateFailure, match="already being generated"):
            genrun.generate(a.open(), cid, slot=slot(), seed=3, sweep_size=16)
        assert a.env.run("generate", "--choice", cid).code == 1     # the CLI refuses too, and starts nothing
    finally:
        release.set()
        t.join(120)
    assert "err" not in box and seen == [16]
    assert len(a.events("generate")) == 1 and len(entry_ids(a.env)) == 2
    assert not list((a.env.base / "archive" / ".pending").glob("run-*"))


def test_a7_15_the_event_is_rechecked_under_the_writer_lock(tmp_path, monkeypatch):
    a = make_a7(tmp_path)
    cid = a.request(2)
    orig = ToyGenerator.run_batch

    def sneaky(self, params, out_dir):                              # another writer records a generate for this request
        res = orig(self, params, out_dir)
        arc = a.open()
        with arc.lock():
            arc.append("generate", {"video": "vid", "slot": "slot1", "choice": cid, "generator": "toy",
                                    "sweep_sha256": "a" * 64, "shown": [], "kept": []})
        return res
    monkeypatch.setattr(ToyGenerator, "run_batch", sneaky)
    with pytest.raises(GateFailure, match="already started"):
        genrun.generate(a.open(), cid, slot=slot(), seed=3, sweep_size=16)
    assert len(a.events("generate")) == 1 and entry_ids(a.env) == []


# ---- MINOR-2: a variant is traceable to its recipe row even without a base

def test_a7_16_variants_name_their_sweep_and_row_in_the_title_without_a_base(tmp_path):
    a = make_a7(tmp_path)
    res = go(a, 3)
    f = a.open().fold()
    for mid, ri in zip(res.kept, res.sweep.shortlist):
        t = f.entries[mid].latest["entry"]["title"]
        assert t == f"toy sweep {res.sweep_sha256[:12]} params {res.sweep.rows[ri].params_sha256[:12]}"
        assert f.entries[mid].latest["entry"]["tags"] == ["generated"]
        assert f.entries[mid].latest["entry"]["group"] == "variant"      # rank 1 is not promoted: no choice by code


# ---- MINOR-3: replay says when the generator is no longer the one that made the recipe

def test_a7_17_replay_names_a_changed_generator(tmp_path, monkeypatch):
    a = make_a7(tmp_path)
    res = go(a, 2)
    arc = a.open()
    orig = ToyGenerator._clip

    def jitter(self, path, model_sha, values, seed):
        return orig(self, path, model_sha, {**values, "seed": int(values["seed"]) + 5}, seed)
    monkeypatch.setattr(ToyGenerator, "_clip", jitter)
    plain = genrun.replay(arc, res.sweep_sha256, 0, slot=slot())
    assert plain.status == "not-reproducible" and "changed" not in plain.message
    monkeypatch.setattr(ToyGenerator, "version", "99")
    r = genrun.replay(arc, res.sweep_sha256, 0, slot=slot())
    assert r.status == "not-reproducible" and "generator changed since the recipe" in r.message and "version" in r.message
    monkeypatch.undo()
    monkeypatch.setattr(ToyGenerator, "_clip", jitter)
    monkeypatch.setattr(genrun, "generator_file_sha256", lambda g: "0" * 64)
    r = genrun.replay(arc, res.sweep_sha256, 0, slot=slot())
    assert "file hash" in r.message


# ---- MINOR-1: tests for the mutants the audit found alive

def test_a7_18_nothing_is_run_again_after_a_shortfall_is_reported(tmp_path, monkeypatch, calls):          # X01
    monkeypatch.setattr(ToyGenerator, "niche", [("peak_height", 1), ("duration", 1)])
    a = make_a7(tmp_path)
    res = go(a, 3)
    assert res.sweep.shortfall == 2 and calls == [16]


@pytest.mark.parametrize("mode", ["farthest", "kmedoids"])
def test_a7_18_few_niche_cells_are_not_padded_in_either_diversity_mode(tmp_path, monkeypatch, mode):      # X04
    monkeypatch.setattr(ToyGenerator, "niche", [("peak_height", 1), ("duration", 1)])
    a = make_a7(tmp_path)
    res = go(a, 3, diversity=mode)
    assert res.sweep.passed == len(PASSING_ROWS) and len(res.shown) == 1 and res.sweep.shortfall == 2


def test_a7_18_the_cli_asks_the_person_first_when_niche_cells_are_the_reason(tmp_path, monkeypatch):      # X17
    monkeypatch.setattr(ToyGenerator, "niche", [("peak_height", 1), ("duration", 1)])
    a = make_a7(tmp_path)
    r = _cli_generate(a, tmp_path, a.request(3))
    assert r.code == 0 and "ask the person first: 2 fewer than requested; nothing was filled in" in r.out
    assert "niche cells" in r.out


def test_a7_18_default_lock_is_opt_in_and_cpu_generators_never_lock(tmp_path, monkeypatch):                # X08, X09
    lk = tmp_path / "gpu-lock-dir"
    monkeypatch.setenv("RENDER_QA_GPU_LOCK", str(lk))
    with sw.default_lock("t", False) as held:
        assert held is None and not lk.exists()                    # a CPU generator ignores a configured folder
    monkeypatch.delenv("RENDER_QA_GPU_LOCK")
    with sw.default_lock("t", True) as held:
        assert held is None                                        # no folder: unlocked, no error


def test_a7_18_replay_takes_the_lock_once_and_writes_nothing(tmp_path):                                    # X10, X16
    a = make_a7(tmp_path)
    res = go(a, 2)
    arc = a.open()
    locks = []

    @contextlib.contextmanager
    def lock(owner, needs_gpu):
        locks.append((owner, needs_gpu))
        yield None
    objs = sorted(p.name for p in arc.store.all_objects())
    n_events = len(a.env.events())
    r = genrun.replay(arc, res.sweep_sha256, 12, slot=slot(), lock_factory=lock)      # a FAIL row: its clip is in no store
    assert r.status == "reproduced" and len(locks) == 1
    assert sorted(p.name for p in arc.store.all_objects()) == objs and len(a.env.events()) == n_events
    assert not list((a.env.base / "archive").glob("replay-*"))


def test_a7_18_the_code_never_writes_a_label_that_ranks_a_candidate(tmp_path):                            # X02
    a = make_a7(tmp_path)
    res = go(a, 4)
    for mid in res.kept:
        e = a.open().fold().entries[mid].latest["entry"]
        assert e["tags"] == ["generated"] and e["group"] == "variant" and e["aliases"] == []
        assert "picked" not in json.dumps(e) and "rank" not in e["title"]
