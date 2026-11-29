"""Cache-key safety of pipeline-run (issue #46 items 1-3): verbatim command, allow-listed environment, undeclared
files. Each test is a collision test: two situations that must not share a cache hit."""
from __future__ import annotations

import os

import pytest

from pipeline_helpers import PY, Proj
from render_qa import provenance


@pytest.fixture
def proj(tmp_path):
    return Proj(tmp_path)


# ---------------------------------------------------------------- provenance additions

def test_command_key_drops_dash_o_only_for_provenance_itself():
    a, b = ["s", "-o", "a.mp4"], ["s", "-o", "b.mp4"]
    assert provenance.command_key(a) == provenance.command_key(b)                       # provenance's own argv
    assert provenance.command_key(a, verbatim=True) != provenance.command_key(b, verbatim=True)
    for x, y in ((["s", "-ofast"], ["s", "-oslow"]), (["s", "--out", "a"], ["s", "--out", "b"]),
                 (["s", "--out=a"], ["s", "--out=b"])):
        assert provenance.command_key(x, verbatim=True) != provenance.command_key(y, verbatim=True)


def test_verbatim_key_keeps_the_program_directory():
    assert (provenance.command_key(["/a/tool", "x"], verbatim=True) !=
            provenance.command_key(["/b/tool", "x"], verbatim=True))
    assert provenance.command_key(["/a/tool", "x"]) == provenance.command_key(["/b/tool", "x"])


def test_env_fingerprint_separates_unset_empty_and_values():
    f = provenance.env_fingerprint
    assert f({"A": None}) != f({"A": ""}) != f({"A": "1"})
    assert f({"A": "1", "B": "2"}) == f({"B": "2", "A": "1"})
    assert f({"A": "1"}) != f({"B": "1"})


def test_new_record_fields_are_optional_and_change_the_digest(tmp_path):
    base = provenance.collect(command=["x"], repo=tmp_path)
    assert "env_sha256" not in base and "implicit" not in base
    with_env = provenance.collect(command=["x"], repo=tmp_path, env={"A": "1"})
    other_env = provenance.collect(command=["x"], repo=tmp_path, env={"A": "2"})
    with_imp = provenance.collect(command=["x"], repo=tmp_path, implicit={"file/1": "ab"})
    digests = {r["digest"] for r in (base, with_env, other_env, with_imp)}
    assert len(digests) == 4
    for r in (base, with_env, with_imp):
        provenance.validate_record(r)
    for bad in ({"env_sha256": 5}, {"implicit": {"a": 1}}, {"implicit": []}):
        with pytest.raises(provenance.ProvenanceError):
            provenance.validate_record({**with_env, **bad})


def test_old_records_keep_their_digest():
    rec = provenance.collect(command=["x"])
    stripped = {k: v for k, v in rec.items() if k not in ("env_sha256", "implicit")}
    assert provenance.digest(stripped) == rec["digest"]


# ---------------------------------------------------------------- A2: environment

def test_allow_listed_variable_changes_the_key(proj, capsys, monkeypatch):
    proj.write(proj.chain(2, pipeline_extra='env_allow = ["VARIANT"]'))
    assert proj.run(capsys)[0] == 0
    first = proj.out("s2.txt").read_text()
    monkeypatch.setenv("VARIANT", "v2")
    assert proj.run(capsys)[0] == 0
    assert proj.statuses() == {"s1": "PASS", "s2": "PASS"}
    assert proj.out("s2.txt").read_text() != first                  # not a stale hit
    assert proj.run(capsys)[0] == 0 and proj.statuses() == {"s1": "CACHE", "s2": "CACHE"}
    monkeypatch.setenv("VARIANT", "")                               # empty is not unset and not v2
    assert proj.run(capsys)[0] == 0 and proj.statuses()["s1"] == "PASS"
    monkeypatch.delenv("VARIANT")
    assert proj.run(capsys)[0] == 0 and proj.statuses()["s1"] == "PASS"


@pytest.mark.parametrize("name", ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MUJOCO_GL", "PYTHONHASHSEED",
                                  "STUDIO_ASSETS_ROOT"])
def test_default_allow_list_variables_change_the_key(proj, capsys, monkeypatch, name):
    proj.write(proj.chain(1))
    monkeypatch.delenv(name, raising=False)
    assert proj.run(capsys)[0] == 0
    monkeypatch.setenv(name, "7")
    assert proj.run(capsys)[0] == 0 and proj.statuses() == {"s1": "PASS"}
    assert proj.run(capsys)[0] == 0 and proj.statuses() == {"s1": "CACHE"}


def test_variable_that_is_not_allow_listed_is_not_part_of_the_key(proj, capsys, monkeypatch):
    # Documented limit: only the allow-list is hashed. A stage that depends on another variable must declare it.
    proj.write(proj.chain(1))
    assert proj.run(capsys)[0] == 0
    monkeypatch.setenv("SOME_UNLISTED_VARIABLE", "x")
    assert proj.run(capsys)[0] == 0 and proj.statuses() == {"s1": "CACHE"}


def test_stage_env_table_is_part_of_the_key(proj, capsys):
    text = "[pipeline]\nrepo = \".\"\n" + proj.stage("s1", ["--in", "{in:i}", "--out", "{out:o}"],
                                                      inputs={"i": "data/a.txt"}, outputs={"o": "out/s1.txt"},
                                                      env={"VARIANT": "one"})
    proj.write(text)
    assert proj.run(capsys)[0] == 0 and proj.out("s1.txt").read_text().endswith("one")
    proj.write(text.replace('"one"', '"two"'))
    assert proj.run(capsys)[0] == 0 and proj.statuses() == {"s1": "PASS"}
    assert proj.out("s1.txt").read_text().endswith("two")


def test_two_stages_that_differ_only_in_an_env_var_have_different_digests(proj, capsys):
    a = proj.stage("a", ["--out", "{out:o}"], outputs={"o": "out/a.txt"}, env={"VARIANT": "1"}, count=False)
    b = proj.stage("b", ["--out", "{out:o}"], outputs={"o": "out/a2.txt"}, env={"VARIANT": "2"}, count=False)
    c = proj.stage("c", ["--out", "{out:o}"], outputs={"o": "out/a3.txt"}, env={"VARIANT": "1"}, count=False)
    proj.write('[pipeline]\nrepo = "."\n' + a + b + c)
    assert proj.run(capsys)[0] == 0
    d = {r["stage"]: r["digest"] for r in proj.table()["stages"]}
    # the commands differ in their output file name too, so compare through the environment slice alone
    from render_qa.pipeline import keying
    assert keying.env_slice({"VARIANT": "1"}, ["VARIANT"]) != keying.env_slice({"VARIANT": "2"}, ["VARIANT"])
    assert len(set(d.values())) == 3


# ---------------------------------------------------------------- A3: -o is part of a stage's key

def test_dash_o_value_in_a_stage_command_is_part_of_the_key(proj, capsys):
    def text(v):
        return "[pipeline]\nrepo = \".\"\n" + proj.stage("s1", ["--out", "{out:o}", "-o", v], outputs={"o": "out/s1.txt"})
    proj.write(text("fast"))
    assert proj.run(capsys)[0] == 0 and proj.out("s1.txt").read_text() == "fast"
    proj.write(text("slow"))
    assert proj.run(capsys)[0] == 0 and proj.statuses() == {"s1": "PASS"}
    assert proj.out("s1.txt").read_text() == "slow"
    proj.write(text("slow"))
    assert proj.run(capsys)[0] == 0 and proj.statuses() == {"s1": "CACHE"}


# ---------------------------------------------------------------- A1: undeclared path-like tokens

def _cfg_stage(proj, cfg, extra=""):
    return "[pipeline]\nrepo = \".\"\n" + proj.stage(
        "s1", ["--cfg", str(cfg), "--out", "{out:o}"], outputs={"o": "out/s1.txt"}, extra=extra)


def test_undeclared_file_outside_the_repository_makes_the_stage_not_cacheable(proj, capsys):
    cfg = proj.side / "cfg.txt"
    cfg.write_text("one", encoding="utf-8")
    proj.write(_cfg_stage(proj, cfg))
    code, out, err = proj.run(capsys)
    assert code == 0 and "NOT CACHEABLE" in out and "undeclared path-like token" in out
    assert proj.table()["stages"][0]["cacheable"] is False
    cfg.write_text("two", encoding="utf-8")
    assert proj.run(capsys)[0] == 0 and proj.statuses() == {"s1": "PASS"}       # runs again, never a stale CACHE
    assert proj.out("s1.txt").read_text() == "two" and proj.runs("s1") == 2
    assert proj.run(capsys)[0] == 0 and proj.runs("s1") == 3                    # and again, even when unchanged


def test_glued_option_form_is_detected_too(proj, capsys):
    cfg = proj.side / "cfg.txt"
    cfg.write_text("one", encoding="utf-8")
    text = "[pipeline]\nrepo = \".\"\n" + proj.stage("s1", [f"--cfg={cfg}", "--out", "{out:o}"],
                                                      outputs={"o": "out/s1.txt"})
    proj.write(text)
    code, out, err = proj.run(capsys)
    assert code == 0 and proj.table()["stages"][0]["cacheable"] is False


def test_hashed_undeclared_file_is_cached_until_its_content_changes(proj, capsys):
    cfg = proj.side / "cfg.txt"
    cfg.write_text("one", encoding="utf-8")
    proj.write(_cfg_stage(proj, cfg, "hash_undeclared = true"))
    assert proj.run(capsys)[0] == 0 and proj.statuses() == {"s1": "PASS"}
    assert proj.table()["stages"][0]["cacheable"] is True
    d1 = proj.table()["stages"][0]["digest"]
    assert proj.run(capsys)[0] == 0 and proj.statuses() == {"s1": "CACHE"}
    cfg.write_text("two", encoding="utf-8")                                    # same path, other content
    assert proj.run(capsys)[0] == 0 and proj.statuses() == {"s1": "PASS"}
    assert proj.out("s1.txt").read_text() == "two"
    assert proj.table()["stages"][0]["digest"] != d1


def test_file_of_the_repository_is_covered_by_the_source_tree_hash(proj, capsys):
    text = "[pipeline]\nrepo = \".\"\n" + proj.stage("s1", ["--cfg", "note.txt", "--out", "{out:o}"],
                                                      outputs={"o": "out/s1.txt"})
    proj.write(text)
    assert proj.run(capsys)[0] == 0 and proj.table()["stages"][0]["cacheable"] is True
    assert proj.run(capsys)[0] == 0 and proj.statuses() == {"s1": "CACHE"}
    (proj.root / "note.txt").write_text("edited", encoding="utf-8")            # uncommitted edit of a read file
    assert proj.run(capsys)[0] == 0 and proj.statuses() == {"s1": "PASS"}
    assert proj.out("s1.txt").read_text() == "edited"


def test_git_ignored_file_is_not_covered(proj, capsys):
    (proj.root / "ignored").mkdir()
    cfg = proj.root / "ignored" / "cfg.txt"
    cfg.write_text("one", encoding="utf-8")
    proj.write(_cfg_stage(proj, "ignored/cfg.txt"))
    code, out, err = proj.run(capsys)
    assert code == 0 and proj.table()["stages"][0]["cacheable"] is False


def test_nonexistent_and_directory_tokens_are_not_cacheable(proj, capsys):
    for tok, why in ((str(proj.side / "nope.txt"), "does not exist"), (str(proj.side), "directory")):
        proj.write("[pipeline]\nrepo = \".\"\n" + proj.stage("s1", ["--text", tok, "--out", "{out:o}"],
                                                              outputs={"o": "out/s1.txt"}))
        code, out, err = proj.run(capsys)
        row = proj.table()["stages"][0]
        assert code == 0 and row["cacheable"] is False and any(why in n for n in row["notes"]), row["notes"]


def test_declared_paths_are_not_flagged(proj, capsys):
    proj.write(proj.chain(2))
    assert proj.run(capsys)[0] == 0
    assert all(r["cacheable"] for r in proj.table()["stages"])


def test_values_that_are_not_paths_are_not_flagged(proj, capsys):
    text = "[pipeline]\nrepo = \".\"\n" + proj.stage("s1", ["--text", "30000/1001", "--out", "{out:o}"],
                                                      outputs={"o": "out/s1.txt"})
    proj.write(text)
    assert proj.run(capsys)[0] == 0 and proj.table()["stages"][0]["cacheable"] is True


def test_interpreter_content_is_part_of_the_key(proj, capsys):
    # an executable outside the repository is fingerprinted; a different file with the same name must not hit
    import shutil
    exe_dir = proj.side / "bin"
    exe_dir.mkdir()
    copy = exe_dir / os.path.basename(PY)
    shutil.copy2(PY, copy)
    text = "[pipeline]\nrepo = \".\"\n" + proj.stage("s1", ["--out", "{out:o}"], outputs={"o": "out/s1.txt"},
                                                      prog=[str(copy), "stage.py", "--out", "{out:o}"])
    proj.write(text)
    code, out, err = proj.run(capsys)
    if code != 0:
        pytest.skip("a copied interpreter cannot run here")
    d1 = proj.table()["stages"][0]["digest"]
    assert proj.run(capsys)[0] == 0 and proj.statuses() == {"s1": "CACHE"}
    with open(copy, "ab") as f:                       # same name and path, different bytes
        f.write(b"\0")
    code, out, err = proj.run(capsys)
    assert proj.table()["stages"][0]["digest"] != d1
