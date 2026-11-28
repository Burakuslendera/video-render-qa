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
    assert len(rows) == 2 and all(r["owner"] == "test job" for r in rows)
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


def test_usage_errors():
    assert main(["--owner", "x"]) == 2
    with pytest.raises(SystemExit):
        split_commands(["a", "--next--"])
    assert split_commands(["a", "b", "--next--", "c"]) == [["a", "b"], ["c"]]
