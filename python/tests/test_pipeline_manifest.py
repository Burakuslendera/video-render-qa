"""pipeline-run: garbage in gives a clear error and exit 2 or 3, never PASS and never a traceback."""
from __future__ import annotations

import pytest

from pipeline_helpers import PY, Proj, git, q
from render_qa.pipeline import cli, manifest as mf

OK_STAGE = f'[[stage]]\nname = "a"\ncommand = [{q(PY)}, "stage.py", "--out", "{{out:o}}"]\noutputs = {{ o = "out/a.txt" }}\n'


def run_text(tmp_path, capsys, text: bytes | str, *args: str):
    p = tmp_path / "m.toml"
    p.write_bytes(text if isinstance(text, bytes) else text.encode("utf-8"))
    capsys.readouterr()
    code = cli.main([str(p), *args])
    cap = capsys.readouterr()
    assert "Traceback" not in cap.err and "Traceback" not in cap.out
    return code, cap.out, cap.err


BAD_MANIFESTS = {
    "empty file": ("", "no [[stage]]"),
    "bad toml": ("[[stage\nname =", "invalid TOML"),
    "binary junk": (b"\xff\xfe\x00\x01garbage", "UTF-8"),
    "no stages": ('[pipeline]\nname = "x"\n', "no [[stage]]"),
    "unknown top-level key": (OK_STAGE + "\n[extra]\nx = 1\n", "unknown top-level key"),
    "unknown stage key": (OK_STAGE + 'ouputs = ["x"]\n', "unknown key"),
    "unknown pipeline key": ('[pipeline]\nfoo = 1\n' + OK_STAGE, "unknown key"),
    "missing command": ('[[stage]]\nname = "a"\n', "command is missing"),
    "empty command": ('[[stage]]\nname = "a"\ncommand = []\n', "missing or empty"),
    "shell string command": ('[[stage]]\nname = "a"\ncommand = "python x.py"\n', "not a shell string"),
    "non-string argument": ('[[stage]]\nname = "a"\ncommand = ["x", 3]\n', "array of strings"),
    "missing name": ('[[stage]]\ncommand = ["x"]\n', "name is missing"),
    "bad name": ('[[stage]]\nname = "a b"\ncommand = ["x"]\n', "must match"),
    "duplicate names": ('[[stage]]\nname = "a"\ncommand = ["x"]\n[[stage]]\nname = "A"\ncommand = ["x"]\n',
                        "duplicate stage name"),
    "cycle by after": ('[[stage]]\nname = "a"\ncommand = ["x"]\nafter = ["b"]\n'
                       '[[stage]]\nname = "b"\ncommand = ["x"]\nafter = ["a"]\n', "cyclic"),
    "cycle by files": ('[[stage]]\nname = "a"\ncommand = ["x", "{out:o}"]\ninputs = { i = "b.txt" }\noutputs = { o = "a.txt" }\n'
                       '[[stage]]\nname = "b"\ncommand = ["x", "{out:o}"]\ninputs = { i = "a.txt" }\noutputs = { o = "b.txt" }\n',
                       "cyclic"),
    "after itself": ('[[stage]]\nname = "a"\ncommand = ["x"]\nafter = ["a"]\n', "itself"),
    "after unknown": ('[[stage]]\nname = "a"\ncommand = ["x"]\nafter = ["zz"]\n', "unknown stage"),
    "unknown placeholder": ('[[stage]]\nname = "a"\ncommand = ["x", "{out:nope}"]\n', "not a declared output"),
    "unknown input placeholder": ('[[stage]]\nname = "a"\ncommand = ["x", "{in:nope}"]\n', "not a declared input"),
    "atomic output not used": ('[[stage]]\nname = "a"\ncommand = ["x"]\noutputs = { o = "o.txt" }\n',
                               "not written through"),
    "gate is not an output": ('[[stage]]\nname = "a"\ncommand = ["x"]\ngate = "g"\n', "declared output"),
    "bad lock": ('[[stage]]\nname = "a"\ncommand = ["x"]\nlock = "tpu"\n', "lock must be"),
    "bad timeout": ('[[stage]]\nname = "a"\ncommand = ["x"]\ntimeout_s = -1\n', "timeout_s"),
    "bad env": ('[[stage]]\nname = "a"\ncommand = ["x"]\nenv = { A = 3 }\n', "env must be"),
    "bad env_ignore": ('[pipeline]\nenv_ignore = ["a b"]\n[[stage]]\nname = "a"\ncommand = ["x"]\n', "not a variable name"),
    "same output twice": ('[[stage]]\nname = "a"\ncommand = ["x", "{out:o}"]\noutputs = ["o.txt"]\n'
                          '[[stage]]\nname = "b"\ncommand = ["x", "{out:o}"]\noutputs = ["o.txt"]\n',
                          "also an output of stage"),
    "output equals input": ('[[stage]]\nname = "a"\ncommand = ["x", "{out:o}"]\ninputs = ["o.txt"]\n'
                            'outputs = ["o.txt"]\n', "also one of its inputs"),
    "inputs wrong type": ('[[stage]]\nname = "a"\ncommand = ["x"]\ninputs = 5\n', "array of paths"),
    "empty path": ('[[stage]]\nname = "a"\ncommand = ["x"]\ninputs = [""]\n', "non-empty path"),
    "atomic not a bool": ('[[stage]]\nname = "a"\ncommand = ["x"]\natomic = "no"\n', "true or false"),
}


@pytest.mark.parametrize("name", sorted(BAD_MANIFESTS))
def test_bad_manifest_is_exit_2_with_a_message(tmp_path, capsys, name):
    text, needle = BAD_MANIFESTS[name]
    code, out, err = run_text(tmp_path, capsys, text)
    assert code == 2, (code, out, err)
    assert needle in err, err
    assert not (tmp_path / ".pipeline").exists()          # nothing was run or written


def test_every_problem_is_listed_not_just_the_first(tmp_path, capsys):
    text = '[[stage]]\nname = "a"\n[[stage]]\nname = "a"\ncommand = "x"\n[[stage]]\ncommand = ["x"]\n'
    code, out, err = run_text(tmp_path, capsys, text)
    assert code == 2 and err.count("\n  ") >= 3


def test_missing_manifest_file_and_directory_are_exit_3(tmp_path, capsys):
    capsys.readouterr()
    assert cli.main([str(tmp_path / "nope.toml")]) == 3
    assert cli.main([str(tmp_path)]) == 3
    err = capsys.readouterr().err
    assert "Traceback" not in err


def test_usage_errors(capsys):
    assert cli.main([]) == 2
    assert cli.main(["--nope"]) == 2
    assert cli.main(["--help"]) == 0


def test_topological_order_puts_producers_first(tmp_path):
    text = ('[[stage]]\nname = "late"\ncommand = ["x", "{in:i}"]\ninputs = { i = "mid.txt" }\n'
            '[[stage]]\nname = "mid"\ncommand = ["x", "{out:o}"]\noutputs = { o = "mid.txt" }\n')
    m = mf.parse(text, tmp_path / "m.toml")
    assert [s.name for s in m.stages] == ["mid", "late"]
    assert m.stage("late").deps == ("mid",)


def test_list_form_names_are_sanitised_and_unique(tmp_path):
    text = '[[stage]]\nname = "a"\ncommand = ["x"]\ninputs = ["../d/a b.txt", "data/a_b.txt"]\n'
    m = mf.parse(text, tmp_path / "m.toml")
    assert len(m.stage("a").inputs) == 2
    dup = '[[stage]]\nname = "a"\ncommand = ["x"]\ninputs = ["a/b.txt", "a_b.txt"]\n'
    with pytest.raises(mf.ManifestError):           # both become a_b.txt: refuse instead of merging silently
        mf.parse(dup, tmp_path / "m.toml")


# ---------------------------------------------------------------- inputs and options that need a repository

@pytest.fixture
def proj(tmp_path):
    return Proj(tmp_path)


def test_missing_input_is_exit_3_and_no_stage_runs(proj, capsys):
    proj.write(proj.chain(2, first_in="data/missing.txt"))
    code, out, err = proj.run(capsys)
    assert code == 3 and "does not exist" in err and "Traceback" not in err
    assert proj.runs("s1") == 0


def test_input_that_is_a_directory_is_exit_3(proj, capsys):
    proj.write(proj.chain(2, first_in="data"))
    code, out, err = proj.run(capsys)
    assert code == 3 and "directory" in err


def test_output_that_is_a_tracked_file_is_exit_2(proj, capsys):
    proj.write(proj.chain(2).replace("out/s1.txt", "note.txt"))
    code, out, err = proj.run(capsys)
    assert code == 2 and "tracked file" in err
    assert (proj.root / "note.txt").read_text() == "note"      # untouched


def test_input_produced_by_a_stage_that_is_missing_at_run_time_is_notm(proj, capsys):
    proj.write(proj.chain(2))
    assert proj.run(capsys, "--only", "s2")[0] == 2            # s1 never ran: nothing good to build on
    assert proj.run(capsys)[0] == 0
    proj.out("s1.txt").unlink()
    code, out, err = proj.run(capsys, "--only", "s2")
    assert code == 2 and "stale upstream" in err                # the recorded output no longer exists


def test_corrupt_state_file_is_ignored_not_trusted(proj, capsys):
    proj.write(proj.chain(2))
    assert proj.run(capsys)[0] == 0
    (proj.root / ".pipeline" / "state.json").write_text("{not json", encoding="utf-8")
    code, out, err = proj.run(capsys)
    assert code == 0 and proj.statuses() == {"s1": "PASS", "s2": "PASS"}      # everything ran again
    assert "state.json unreadable" in err


def test_edited_run_json_is_not_trusted(proj, capsys):
    proj.write(proj.chain(2))
    assert proj.run(capsys)[0] == 0
    rj = proj.root / ".pipeline" / "stages" / "s1" / "run.json"
    rj.write_text(rj.read_text().replace('"outputs": {', '"outputs": {"out.zz": "00", '), encoding="utf-8")
    assert proj.run(capsys)[0] == 0
    assert proj.statuses()["s1"] == "PASS"                      # the digest check failed, so the stage ran


def test_project_without_git_is_never_cached(tmp_path, capsys):
    root = tmp_path / "nogit"
    root.mkdir()
    (root / "stage.py").write_text("import sys; open(sys.argv[1], 'w').write('x')", encoding="utf-8")
    text = (f'[pipeline]\nrepo = "."\n[[stage]]\nname = "a"\ncommand = [{q(PY)}, "stage.py", "{{out:o}}"]\n'
            'outputs = { o = "o.txt" }\n')
    p = root / "pipeline.toml"
    p.write_text(text, encoding="utf-8")
    for _ in range(2):
        capsys.readouterr()
        assert cli.main([str(p)]) == 0
    import json
    t = json.loads((root / ".pipeline" / "table.json").read_text())
    assert t["stages"][0]["status"] == "PASS"                   # second run ran again
    assert t["label"] == "preliminary" and "never cached" in " ".join(t["stages"][0]["notes"])
