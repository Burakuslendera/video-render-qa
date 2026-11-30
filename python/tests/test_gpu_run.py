"""gpu-run: commands run under the GPU lock, exit codes, release."""
import json
import sys

import pytest

from render_qa import gpu_lock as gl
from render_qa.gpu_run import main, split_commands

PY = sys.executable


PROBE = r"""import json, os, sys
lock = os.environ["RENDER_QA_GPU_LOCK"]
with open(os.path.join(lock, "owner.json"), encoding="utf-8") as f:
    o = json.load(f)
with open(sys.argv[1], "a", encoding="utf-8") as f:
    f.write(json.dumps({"owner": o["owner"], "tree": len(o["tree"])}) + "\n")
"""


def probe(out):
    """A child that records whether the lock is held (and by whom) while it runs."""
    script = out.parent / "probe.py"
    script.write_text(PROBE, encoding="utf-8")
    return [PY, str(script), str(out)]


def test_runs_all_commands_under_the_lock(tmp_path):
    out = tmp_path / "seen.jsonl"
    rc = main(["--owner", "test job", "--", *probe(out), "--next--", *probe(out)])
    assert rc == 0
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    assert len(rows) == 2 and all(r["owner"].startswith("test job [") for r in rows)  # the nonce of the nesting contract is appended
    assert not gl.gpu_lock_dir().exists()


def test_exit_code_and_stop_on_error(tmp_path):
    out = tmp_path / "seen.jsonl"
    fail = [PY, "-c", "import sys; sys.exit(3)"]
    assert main(["--", *fail, "--next--", *probe(out)]) == 3
    assert out.exists()                       # later commands still run by default
    out.unlink()
    assert main(["--stop-on-error", "--", *fail, "--next--", *probe(out)]) == 3
    assert not out.exists()
    assert not gl.gpu_lock_dir().exists()


def test_missing_command(tmp_path):
    out = tmp_path / "seen.jsonl"
    missing = [str(tmp_path / "no-such-program.exe")]
    assert main(["--", *missing, "--next--", *probe(out)]) == 127
    assert out.exists()
    out.unlink()
    assert main(["--stop-on-error", "--", *missing, "--next--", *probe(out)]) == 127
    assert not out.exists()
    assert not gl.gpu_lock_dir().exists()


def test_stderr_is_not_merged_into_stdout(tmp_path, capfd):
    code = "import sys; print('to-out'); print('to-err', file=sys.stderr)"
    assert main(["--", PY, "-c", code]) == 0
    cap = capfd.readouterr()
    assert "to-out" in cap.out and "to-err" not in cap.out
    assert "to-err" in cap.err


def test_lock_timeout(tmp_path):
    lock = gl.gpu_lock_dir()
    with gl.gpu_lock("someone else", lock=lock):
        assert main(["--wait", "0.05", "--max-wait", "0.2", "--", PY, "-c", "pass"]) == 75
    assert not lock.exists()


def test_usage_and_help(capsys):
    assert main(["--owner", "x"]) == 2
    assert main(["--", "a", "--next--"]) == 2
    assert main(["--bogus", "--", PY, "-c", "pass"]) == 2
    assert main(["--help"]) == 0
    assert "--stop-on-error" in capsys.readouterr().out
    with pytest.raises(ValueError):
        split_commands(["a", "--next--"])
    assert split_commands(["a", "b", "--next--", "c"]) == [["a", "b"], ["c"]]
