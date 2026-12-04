"""``gen_golden.py`` regeneration must be idempotent (mjbx-core follow-up, golden ``repo_head_when_generated``).

The script runs on import, so the one function under test is taken out of the source with ``ast``.
"""
import ast
import json
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "gen_golden.py"


def load():
    tree = ast.parse(SRC.read_text(encoding="utf-8"))
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "keep_head_when_unchanged")
    ns = {"json": json}
    exec(compile(ast.Module([fn], []), str(SRC), "exec"), ns)
    return ns["keep_head_when_unchanged"]


def disk(tmp_path, doc):
    p = tmp_path / "g.json"
    p.write_text(json.dumps(doc), encoding="ascii")
    return p


def test_same_content_keeps_the_recorded_head(tmp_path):
    keep = load()
    p = disk(tmp_path, {"cases": {"a": 1}, "repo_head_when_generated": "old"})
    assert keep(p, {"cases": {"a": 1}, "repo_head_when_generated": "new"})["repo_head_when_generated"] == "old"


def test_changed_content_takes_the_new_head(tmp_path):
    keep = load()
    p = disk(tmp_path, {"cases": {"a": 1}, "repo_head_when_generated": "old"})
    assert keep(p, {"cases": {"a": 2}, "repo_head_when_generated": "new"})["repo_head_when_generated"] == "new"
    assert keep(p, {"cases": {"a": 1}, "extra": 0, "repo_head_when_generated": "new"})["repo_head_when_generated"] == "new"


def test_missing_or_broken_file_takes_the_new_head(tmp_path):
    keep = load()
    d = {"cases": {}, "repo_head_when_generated": "new"}
    assert keep(tmp_path / "none.json", d) == d
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="ascii")
    assert keep(bad, d) == d
