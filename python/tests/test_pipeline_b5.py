"""Package B5: coverage evidence bound to the key material (#58) and the remaining cache-key gaps (#46).

Every mutant in here is a monkeypatch that makes ONE part of the key evaluation lie while the evidence stays well
formed; the run must end as an internal error (exit 4) whose reason is ``input coverage broken``, never as a
cached result.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

from pipeline_helpers import Proj
from render_qa import gates, provenance
from render_qa.pipeline import keying, runner
from test_pipeline_audit2 import single
from test_pipeline_audit4 import _node_project, gate_doc

BROKEN = "input coverage broken"


@pytest.fixture
def proj(tmp_path):
    (tmp_path / "in").mkdir()
    return Proj(tmp_path / "in")


# ---------------------------------------------------------------- #58 item 2: an interrupt after the last stage

def _result(*statuses, interrupted=False):
    m = type("M", (), {"sha256": "", "name": "x"})()
    return runner.RunResult(m, [runner.StageResult(f"s{i}", s) for i, s in enumerate(statuses, 1)], "now", 0.1,
                            interrupted)


def test_an_interrupted_run_with_only_pass_rows_gets_a_notm_run_row():
    r = _result("PASS", "PASS", interrupted=True)
    doc = r.gate_doc()
    assert r.label()[0] == "incomplete"
    assert gates.overall(doc) == "NOTM" and r.exit_code() == gates.EXIT_FAIL
    row = doc["gates"][-1]
    assert row["name"] == "run" and row["status"] == "NOTM" and "interrupted" in json_text(row)
    r.assert_gate()                                                       # the invariant holds


def json_text(x) -> str:
    import json
    return json.dumps(x)


def test_an_incomplete_run_that_already_has_a_notm_stage_row_gets_no_extra_row():
    doc = _result("PASS", "NOTM", interrupted=True).gate_doc()
    assert [g["name"] for g in doc["gates"]] == ["s1", "s2"] and gates.overall(doc) == "NOTM"


def test_a_complete_final_run_has_no_run_row():
    doc = _result("PASS", "PASS").gate_doc()
    assert [g["name"] for g in doc["gates"]] == ["s1", "s2"] and gates.overall(doc) == "PASS"


def _old_run_row(self, label, why):
    """The run_row of main before B5: incomplete never got a row."""
    if label in ("final", "failed", "incomplete"):
        return None
    return orig_run_row(self, label, why)


orig_run_row = runner.RunResult.run_row


def test_mutant_without_the_incomplete_row_the_old_pass_verdict_is_caught_by_the_invariant(monkeypatch):
    monkeypatch.setattr(runner.RunResult, "run_row", _old_run_row)
    r = _result("PASS", "PASS", interrupted=True)
    assert gates.overall(r.gate_doc()) == "PASS" and r.exit_code() == 0       # what the old code wrote
    with pytest.raises(AssertionError, match="incomplete"):
        r.assert_gate()


def _interrupt_after_the_last_stage(monkeypatch):
    orig = runner.Runner._loop

    def loop(self, selected, results):
        orig(self, selected, results)
        raise KeyboardInterrupt
    monkeypatch.setattr(runner.Runner, "_loop", loop)


def test_an_interrupt_after_the_last_stage_writes_a_notm_gate_result_and_a_matching_table(proj, capsys, monkeypatch):
    proj.write(proj.chain(2))
    _interrupt_after_the_last_stage(monkeypatch)
    assert proj.run(capsys)[0] == 130
    t = proj.table()
    assert t["interrupted"] is True and t["label"] == "incomplete" and all(s["status"] == "PASS" for s in t["stages"])
    doc = gate_doc(proj)
    assert gates.overall(doc) == "NOTM" and t["overall"] == "NOTM" and t["exit_code"] == gates.EXIT_FAIL
    assert doc["gates"][-1]["name"] == "run"


def test_mutant_the_interrupt_path_checks_the_gate_invariant(proj, capsys, monkeypatch):
    """With the NOTM row gone (old behaviour) the interrupt path must stop with an internal error and write no
    PASS document, instead of leaving gate-result.json at PASS next to a table that says incomplete."""
    proj.write(proj.chain(2))
    monkeypatch.setattr(runner.RunResult, "run_row", _old_run_row)
    _interrupt_after_the_last_stage(monkeypatch)
    code, _out, err = proj.run(capsys)
    assert code == 4 and "internal error" in err
    assert not (proj.root / ".pipeline" / "gate-result.json").exists()


# ---------------------------------------------------------------- #58 item 1: evidence is bound to the key

def _mutate(monkeypatch, fn):
    """Run ``fn(implicit, cov)`` on the result of every keying.analyze call."""
    orig = keying.analyze

    def analyze(*a, **k):
        implicit, reasons, cov = orig(*a, **k)
        fn(implicit, cov)
        return implicit, reasons, cov
    monkeypatch.setattr(keying, "analyze", analyze)


def _pydist(implicit):
    return next(k for k in implicit if k.startswith("pydists/"))


def _broken(proj, capsys, needle):
    code, _out, err = proj.run(capsys)
    assert code == 4, err
    assert BROKEN in err and needle in err, err


def _evidence(cov, *cats, **kw):
    for c in cats:
        cov[c] = keying.evidence("keyed", **kw)


def test_a_clean_stage_passes_the_binding(proj, capsys, monkeypatch):
    proj.write(single(proj))
    seen = []
    orig = keying.bound_problems
    monkeypatch.setattr(keying, "bound_problems", lambda *a: seen.append(1) or orig(*a))
    assert proj.run(capsys)[0] == 0 and seen                                  # it ran, and found nothing


@pytest.mark.parametrize("how", ["zero", "delete"])
def test_mutant_zeroed_or_dropped_pydists_key(proj, capsys, monkeypatch, how):
    proj.write(single(proj))

    def m(implicit, cov):
        k = _pydist(implicit)
        if how == "zero":
            implicit[k] = ""
        else:
            del implicit[k]
    _mutate(monkeypatch, m)
    _broken(proj, capsys, "pydists/")


def test_mutant_fake_pydists_key_with_the_real_evidence(proj, capsys, monkeypatch):
    proj.write(single(proj))
    _mutate(monkeypatch, lambda implicit, cov: implicit.__setitem__(_pydist(implicit), "a" * 64))
    _broken(proj, capsys, "pydists/")


def test_mutant_fake_pydists_key_and_matching_fake_evidence(proj, capsys, monkeypatch):
    """Well formed and self-consistent, but not the hash of what is installed: only a recount finds it."""
    proj.write(single(proj))

    def m(implicit, cov):
        implicit[_pydist(implicit)] = "a" * 64
        _evidence(cov, "interpreter", "packages", digest="a" * 64, items=1)
    _mutate(monkeypatch, m)
    _broken(proj, capsys, "installed packages now")


def test_mutant_python_probe_returns_a_constant(proj, capsys, monkeypatch):
    proj.write(single(proj))
    monkeypatch.setattr(keying, "python_probe", lambda exe, env=None: ("c" * 64, [], []))
    _broken(proj, capsys, "installed packages now")


def test_mutant_fake_program_key(proj, capsys, monkeypatch):
    proj.write(single(proj))

    def m(implicit, cov):
        k = next(x for x in implicit if x.startswith("exe/"))
        implicit[k] = "b" * 64
        _evidence(cov, "program", digest="b" * 64, items=1)
    _mutate(monkeypatch, m)
    _broken(proj, capsys, "program")


def _node_stage(proj):
    index = _node_project(proj)
    proj.write('[pipeline]\nrepo = "."\n' + proj.stage("s1", ["--out", "{out:o}", "--text", "app.mjs"],
                                                       outputs={"o": "out/s1.txt"}))
    return index


def test_a_clean_node_stage_passes_the_binding(proj, capsys):
    _node_stage(proj)
    assert proj.run(capsys)[0] == 0


def _nodekey(implicit):
    return next(k for k in implicit if k.startswith("node/"))


@pytest.mark.parametrize("how", ["zero", "delete"])
def test_mutant_zeroed_or_dropped_node_key(proj, capsys, monkeypatch, how):
    _node_stage(proj)
    _mutate(monkeypatch, lambda implicit, cov: implicit.__setitem__(_nodekey(implicit), "") if how == "zero"
            else implicit.pop(_nodekey(implicit)))
    _broken(proj, capsys, "node")


def test_mutant_fake_node_digest_and_count(proj, capsys, monkeypatch):
    """Digest and count that look right (one hashed item) but are not what node_modules holds."""
    _node_stage(proj)

    def m(implicit, cov):
        implicit[_nodekey(implicit)] = "d" * 64
        _evidence(cov, "node_deps", digest=keying.digest_of("d" * 64), items=1)
    _mutate(monkeypatch, m)
    _broken(proj, capsys, "node_deps")


def test_mutant_node_modules_hashed_only_in_part(proj, capsys, monkeypatch):
    """A probe that signs only the first file: the count is wrong against the recount of every file."""
    pkg = _node_stage(proj).parent
    (pkg / "second.js").write_text("module.exports = 2;\n", encoding="utf-8")
    real = keying.node_modules_stats

    def partial(d):
        h, n = real(d)
        return h, max(1, n - 1)
    monkeypatch.setattr(keying, "node_modules_stats", partial)
    _broken(proj, capsys, "node_deps: 1 files hashed but 2 exist")


def test_mutant_node_signature_of_a_subset_with_the_right_count(proj, capsys, monkeypatch):
    _node_stage(proj)
    real = keying.node_modules_stats
    monkeypatch.setattr(keying, "node_modules_stats", lambda d: ("e" * 64, real(d)[1]))
    _broken(proj, capsys, "node_modules directories now")


def test_the_node_recount_does_not_use_the_probe_helpers(proj, monkeypatch):
    """expectations() counts without find_node_dirs and node_modules_stats (a mutated helper cannot hide itself)."""
    _node_stage(proj)
    monkeypatch.setattr(keying, "find_node_dirs", lambda *a: [])
    monkeypatch.setattr(keying, "node_modules_stats", lambda d: ("0" * 64, 0))
    argv = [sys.executable, "app.mjs"]
    exp = keying.expectations(_Stage(), argv, "node", {}, proj.root, [], [], [], 1)
    assert exp["node_dirs"] and exp["node_files"] == 1 and len(exp["node_sigs"]) == 1


class _Stage:
    inputs: dict = {}
    env: dict = {}


def test_mutant_hash_files_is_constant(proj, capsys, monkeypatch):
    (proj.root / "data" / "b.txt").write_text("beta beta", encoding="utf-8")
    proj.write('[pipeline]\nrepo = "."\n' + proj.stage(
        "s1", ["--in", "{in:a}", "--in", "{in:b}", "--out", "{out:o}"], inputs={"a": "data/a.txt", "b": "data/b.txt"},
        outputs={"o": "out/s1.txt"}))
    monkeypatch.setattr(provenance, "hash_files", lambda files: {provenance.normalize_name(k): "0" * 64 for k in files})
    _broken(proj, capsys, "inputs:")


def test_mutant_env_fingerprint_is_constant(proj, capsys, monkeypatch):
    proj.write(single(proj))
    monkeypatch.setattr(provenance, "env_fingerprint", lambda env: "f" * 64)
    _broken(proj, capsys, "env_declared")


def test_mutant_command_key_is_constant(proj, capsys, monkeypatch):
    proj.write(single(proj))
    monkeypatch.setattr(provenance, "command_key", lambda *a, **k: "9" * 64)
    _broken(proj, capsys, "command:")


@pytest.mark.parametrize("part", ["implicit", "inputs", "env_sha256", "command_sha256"])
def test_mutant_the_digest_ignores_a_part_of_the_key(proj, capsys, monkeypatch, part):
    """A digest that leaves one part out would let two different keys share one cache entry."""
    (proj.root / "data" / "b.txt").write_text("beta", encoding="utf-8")
    proj.write('[pipeline]\nrepo = "."\n' + proj.stage("s1", ["--in", "{in:a}", "--out", "{out:o}"],
                                                       inputs={"a": "data/a.txt"}, outputs={"o": "out/s1.txt"}))
    real = provenance.digest

    def blind(rec):
        r = dict(rec)
        r.pop(part, None)
        if part == "command_sha256":
            r["command_sha256"] = ""
        return real(r)
    monkeypatch.setattr(provenance, "digest", blind)
    code, _o, err = proj.run(capsys)
    assert code == 4 and BROKEN in err and "does not change the digest" in err, err


def test_mutant_the_record_drops_the_implicit_key(proj, capsys, monkeypatch):
    proj.write(single(proj))
    real = provenance.collect

    def collect(*a, **k):
        k["implicit"] = {}
        return real(*a, **k)
    monkeypatch.setattr(provenance, "collect", collect)
    _broken(proj, capsys, "implicit")


def test_mutant_a_declared_tool_key_is_dropped(proj, capsys, monkeypatch):
    proj.write('[pipeline]\nrepo = "."\ntools = ["python"]\n' + single(proj).split("\n", 2)[2])
    _mutate(monkeypatch, lambda implicit, cov: implicit.pop("tool/python"))
    _broken(proj, capsys, "tools:")


def test_binding_helper_accepts_a_consistent_set_and_rejects_each_hole():
    """Unit level: bound_problems on a hand-made consistent set is empty, and breaking one field names it."""
    imp = {"pydists/python.exe": "1" * 64}
    rec = {"inputs": {}, "command_sha256": "c", "env_sha256": provenance.env_fingerprint({}), "tools": {},
           "implicit": dict(imp), "repos": {}}
    rec["digest"] = provenance.digest(rec)
    cov = {"interpreter": keying.evidence("keyed", digest="1" * 64, items=1),
           "packages": keying.evidence("keyed", digest="1" * 64, items=1)}
    bound = {"implicit": imp, "rec": rec, "slice": {}, "exe": "python.exe", "roots": [], "inputs": {}, "tools": [],
             "tokens": [], "argv": []}
    assert keying.bound_problems(cov, bound, {"python": True}) == []
    bad = {**bound, "implicit": {"pydists/python.exe": ""}}
    assert any("empty" in p or "implicit" in p for p in keying.bound_problems(cov, bad, {"python": True}))


# ---------------------------------------------------------------- #46 item 4: one spelling of one path

@pytest.fixture
def tree(tmp_path, monkeypatch):
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "a.txt").write_text("a", encoding="utf-8")
    (tmp_path / "data" / "b.txt").write_text("b", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _key(root, *args):
    return provenance.command_key(["tool", *args], root, verbatim=True)


def test_dot_and_dotdot_in_a_relative_token_give_the_same_key(tree):
    assert _key(tree, "./data/../data/a.txt") == _key(tree, "data/a.txt") == _key(tree, "./data/a.txt")


def test_an_absolute_and_a_relative_spelling_give_the_same_key(tree):
    assert _key(tree, str(tree / "data" / "a.txt")) == _key(tree, "data/a.txt")
    assert _key(tree, "--in=" + str(tree / "data" / "a.txt")) == _key(tree, "--in=data/a.txt")


def test_backslashes_in_a_relative_token_give_the_same_key(tree):
    assert _key(tree, "data\\a.txt") == _key(tree, "data/a.txt")


def test_different_files_keep_different_keys(tree):
    assert _key(tree, "data/a.txt") != _key(tree, "data/b.txt")
    assert _key(tree, "data/a.txt") != _key(tree, "../data/a.txt")        # outside the root is not inside it


def test_a_non_path_token_is_not_touched(tree):
    assert _key(tree, "--fps=30000/1001") != _key(tree, "--fps=30000/1002")
    assert _key(tree, "scale=iw/2:ih/2") != _key(tree, "scale=iw/2:ih/3")


@pytest.mark.skipif(sys.platform != "win32", reason="case folding and 8.3 names are Windows rules")
def test_windows_case_of_the_whole_path_does_not_change_the_key(tree):
    assert _key(tree, "DATA\\A.TXT") == _key(tree, "data/a.txt")
    # only the part below the temp directory is upper-cased: a dotless i in a profile name has no ASCII upper case
    assert _key(tree, str(tree) + "\\DATA\\A.TXT") == _key(tree, "data/a.txt")


@pytest.mark.skipif(sys.platform != "win32", reason="8.3 names exist on Windows only")
def test_windows_short_names_give_the_same_key(tree):
    import ctypes
    long_dir = tree / "a long directory name"
    long_dir.mkdir()
    (long_dir / "f.txt").write_text("x", encoding="utf-8")
    buf = ctypes.create_unicode_buffer(300)
    if not ctypes.windll.kernel32.GetShortPathNameW(str(long_dir), buf, 300) or buf.value.lower() == str(long_dir).lower():
        pytest.skip("8.3 names are switched off on this volume")
    assert _key(tree, str(Path(buf.value) / "f.txt")) == _key(tree, "a long directory name/f.txt")


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX paths are case-sensitive")
def test_posix_case_still_matters(tree):
    (tree / "data" / "A.txt").write_text("other", encoding="utf-8")
    assert _key(tree, "data/A.txt") != _key(tree, "data/a.txt")


def test_dotdot_after_a_link_is_not_collapsed_lexically(tree):
    (tree / "real").mkdir()
    (tree / "real" / "sub").mkdir()
    (tree / "real" / "x.txt").write_text("in real", encoding="utf-8")
    (tree / "x.txt").write_text("top", encoding="utf-8")
    try:
        os.symlink(tree / "real" / "sub", tree / "link", target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symbolic links are not available here")
    # The key must name the file the OS really opens for that spelling. A POSIX kernel resolves `link/..` to the
    # link's parent (real/); the Win32 path normaliser collapses `..` lexically before it looks anything up, so on
    # Windows the same spelling opens the top x.txt. Either way the two files must keep two different keys.
    opened = {"in real": "real/x.txt", "top": "x.txt"}[(tree / "link" / ".." / "x.txt").read_text(encoding="utf-8")]
    other = "x.txt" if opened == "real/x.txt" else "real/x.txt"
    if sys.platform != "win32":
        assert opened == "real/x.txt"
    assert _key(tree, "link/../x.txt") == _key(tree, opened)
    assert _key(tree, "link/../x.txt") != _key(tree, other)


def test_mutant_without_the_normalisation_the_spellings_differ(tree, monkeypatch):
    monkeypatch.setattr(provenance, "_canon", lambda p: p.replace("\\", "/"))
    assert _key(tree, "./data/../data/a.txt") != _key(tree, "data/a.txt")


# ---------------------------------------------------------------- #46 item 6: durable writes

def test_gate_and_record_writes_flush_to_disk_and_use_unique_temp_names(tmp_path, monkeypatch):
    synced, names = [], []
    real_fsync, real_replace = os.fsync, Path.replace
    monkeypatch.setattr(os, "fsync", lambda fd: synced.append(fd) or real_fsync(fd))

    def replace(self, target):
        names.append(self.name)
        return real_replace(self, target)
    monkeypatch.setattr(Path, "replace", replace)
    doc = gates.make_result("t", "1", [gates.make_gate("G01", "g", gates.PASS)], {})
    gates.write(tmp_path / "g.json", doc)
    gates.write(tmp_path / "g.json", doc)
    assert len(synced) == 2 and len(set(names)) == 2 and gates.read(tmp_path / "g.json")
    rec = provenance.collect({}, command=["t"], running={"tools": {}, "tool_notes": {}, "tool_errors": {},
                                                          "repos": {"engine": {"commit": "c", "dirty": False,
                                                                               "tree_hash": "t"}}, "locks": {}})
    synced.clear()
    names.clear()
    provenance.write(tmp_path / "run.json", rec)
    provenance.write(tmp_path / "run.json", rec)
    assert len(synced) == 2 and len(set(names)) == 2 and provenance.read(tmp_path / "run.json")["digest"] == rec["digest"]
    assert not list(tmp_path.glob("*.tmp"))


def test_mutant_hash_files_returns_a_wrong_but_well_formed_hash(proj, capsys, monkeypatch):
    """One input, a 64-hex digest that is not the file's: only the recount from the file's bytes finds it."""
    proj.write('[pipeline]\nrepo = "."\n' + proj.stage("s1", ["--in", "{in:a}", "--out", "{out:o}"],
                                                       inputs={"a": "data/a.txt"}, outputs={"o": "out/s1.txt"}))
    monkeypatch.setattr(provenance, "hash_files", lambda files: {provenance.normalize_name(k): "7" * 64 for k in files})
    _broken(proj, capsys, "is not the hash of the file")
