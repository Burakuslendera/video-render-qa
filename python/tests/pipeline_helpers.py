"""Shared helpers for the pipeline-run tests: a throw-away git project with a dummy stage program.

The dummy program (``stage.py``) is the only thing the stages run. It reads its inputs, appends a line to the
file named by ``STAGE_COUNT`` (so a test can count how often a stage really ran), optionally waits while the
``HOLD`` file exists, optionally exits with a given code, writes a gate document, and writes its output.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from render_qa.pipeline import cli

SRC = str(Path(__file__).resolve().parents[1] / "src")

# The interpreter that runs the pipeline-run CLI in a child process. It must be able to import render_qa and its
# dependencies, so it is the interpreter of the test run itself.
CHILD_PY = sys.executable


def _stage_python() -> str:
    """The interpreter the dummy stages run under.

    A stage is cacheable only when the interpreter's code is keyed. ``.pth`` files and editable installs that point
    outside the repositories are not keyed (by design, see test_pipeline_audit2), and ``uv sync`` installs render_qa
    itself editable into the project venv, so under that venv every stage is "not cacheable" and each cache test fails
    with PASS where CACHE is expected. The documented environment (docs/TESTING.md) has no project install. To make the
    suite independent of that choice, the stages run under the base interpreter of the venv when the test interpreter
    reports code paths outside site-packages; the tests that exercise ``.pth`` / editable code build their own
    interpreter environments and are unaffected."""
    from render_qa.pipeline import keying

    try:
        _, extra, _ = keying.python_probe(sys.executable)
    except Exception:
        return sys.executable
    if not extra:
        return sys.executable
    base = getattr(sys, "_base_executable", None)
    if base and os.path.exists(base) and base != sys.executable:
        try:
            if not keying.python_probe(base)[1]:
                return base
        except Exception:
            pass
    return sys.executable


PY = _stage_python()


def with_cache(args) -> tuple[str, ...]:
    """Most tests are about the cache, which is opt-in now: add ``--cache`` unless the test chose a mode itself.
    ``run_plain`` / ``start_plain`` pass the arguments untouched."""
    a = tuple(args)
    return a if {"--cache", "--no-cache", "--resume"} & set(a) else ("--cache", *a)


def start(proj, *args, env=None):
    return start_plain(proj, *with_cache(args), env=env)


def start_plain(proj, *args, env=None):
    """pipeline-run in a child process (so a test can kill it); the sources are put on sys.path inside the child,
    and PYTHONPATH is NOT set (it would be part of every stage's key and, outside the repository, uncacheable)."""
    e = {k: v for k, v in os.environ.items() if k.upper() != "PYTHONPATH"}
    e.update(env or {})
    code = f"import sys; sys.path.insert(0, {SRC!r}); from render_qa.pipeline.cli import main; sys.exit(main())"
    return subprocess.Popen([CHILD_PY, "-c", code, str(proj.manifest_path), *args], stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True, env=e,
                            creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))

STAGE_PY = r'''
import argparse, json, os, sys, time

ap = argparse.ArgumentParser()
ap.add_argument("--out")
ap.add_argument("--in", dest="ins", action="append", default=[])
ap.add_argument("--cfg", action="append", default=[])
ap.add_argument("--text", default="")
ap.add_argument("-o", dest="opt", default="")
ap.add_argument("--exit", type=int, default=0)
ap.add_argument("--gate")
ap.add_argument("--gate-status", default="PASS")
ap.add_argument("--half", action="store_true", help="write half of the output, then wait for HOLD to go away")
ap.add_argument("--no-output", action="store_true")
ap.add_argument("--sleep", type=float, default=0.0)
a = ap.parse_args()

count = os.environ.get("STAGE_COUNT")
if count:
    with open(count, "a", encoding="utf-8") as f:
        f.write(f"{time.time()}\n")

def hold():
    h = os.environ.get("HOLD")
    while h and os.path.exists(h):
        time.sleep(0.05)

time.sleep(a.sleep)
body = "".join(open(p, encoding="utf-8").read() for p in a.ins + a.cfg) + a.text + a.opt + os.environ.get("VARIANT", "")
if a.out and not a.no_output:
    with open(a.out, "w", encoding="utf-8") as f:
        if a.half:
            f.write(body[: len(body) // 2] or "x")
            f.flush()
            hold()
            f.write(body[len(body) // 2:])
        else:
            f.write(body)
if not a.half:
    hold()
if a.gate:
    g = {"schema": "gate-result/1", "tool": "dummy", "tool_version": "1", "inputs": {},
         "gates": [{"id": "X01", "name": "dummy gate", "status": a.gate_status, "value": 1.5,
                    "threshold": "<= 1", "lesson": "R1", "detail": {}}]}
    with open(a.gate, "w", encoding="utf-8") as f:
        json.dump(g, f)
sys.exit(a.exit)
'''


def q(s) -> str:
    """A TOML basic string (JSON string syntax is a subset of it)."""
    return json.dumps(str(s))


def val(v) -> str:
    """TOML value for a list of strings or a table of strings."""
    if isinstance(v, dict):
        return "{ " + ", ".join(f"{q(k)} = {q(x)}" for k, x in v.items()) + " }"
    return json.dumps(list(v))


def git(root: Path, *args: str) -> None:
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=tester", "-c", "commit.gpgsign=false",
                    *args], cwd=root, check=True, capture_output=True)


class Proj:
    """A git repository ``proj`` (scripts and data committed) plus ``side`` outside it for counters and locks."""

    def __init__(self, tmp: Path):
        self.root = tmp / "proj"
        self.side = tmp / "side"
        self.root.mkdir()
        self.side.mkdir()
        (self.root / "stage.py").write_text(STAGE_PY, encoding="utf-8")
        (self.root / "data").mkdir()
        (self.root / "data" / "a.txt").write_text("alpha", encoding="utf-8")
        (self.root / "note.txt").write_text("note", encoding="utf-8")
        (self.root / ".gitignore").write_text("ignored/\npipeline.toml\n", encoding="utf-8")
        git(self.root, "init", "-q")
        git(self.root, "add", ".")
        git(self.root, "commit", "-q", "-m", "init")
        self.manifest_path = self.root / "pipeline.toml"
        self.hold = self.side / "hold"

    # -- manifest building
    def stage(self, name: str, args: list[str] | None = None, *, inputs=None, outputs=None, env=None,
              extra: str = "", count: bool = True, hold: bool = False, prog: list[str] | None = None) -> str:
        cmd = prog if prog is not None else [PY, "stage.py", *(args or [])]
        env = dict(env or {})
        if count:
            env["STAGE_COUNT"] = str(self.side / f"{name}.count")
        if hold:
            env["HOLD"] = str(self.hold)
        lines = ["[[stage]]", f"name = {q(name)}", f"command = {json.dumps(cmd)}"]
        if inputs is not None:
            lines.append(f"inputs = {val(inputs)}")
        if outputs is not None:
            lines.append(f"outputs = {val(outputs)}")
        if env:
            lines.append("env = {" + ", ".join(f"{k} = {q(v)}" for k, v in env.items()) + "}")
        if extra:
            lines.append(extra)
        return "\n".join(lines) + "\n"

    def chain(self, n: int = 3, *, hold_at: int | None = None, gate_at: int | None = None, fail_at: int | None = None,
              first_in: str = "data/a.txt", pipeline_extra: str = "", stage_extra: dict | None = None) -> str:
        """n stages: s1 reads data/a.txt, every later one reads the previous output (out/sK.txt)."""
        parts = ['[pipeline]\nname = "dummy"\nrepo = "."\n' + pipeline_extra + "\n"]
        for k in range(1, n + 1):
            src = first_in if k == 1 else f"out/s{k - 1}.txt"
            out = f"out/s{k}.txt"
            args = ["--in", "{in:i}", "--out", "{out:o}", "--text", f"[s{k}]"]
            outputs = {"o": out}
            extra = (stage_extra or {}).get(k, "")
            if gate_at == k:
                args += ["--gate", "{out:g}", "--gate-status", "PASS"]
                outputs["g"] = f"out/s{k}.gate.json"
                extra += '\ngate = "g"'
            if fail_at == k:
                args += ["--exit", "1"]
            parts.append(self.stage(f"s{k}", args, inputs={"i": src}, outputs=outputs, hold=(hold_at == k), extra=extra))
        return "\n".join(parts)

    def write(self, text: str) -> Path:
        self.manifest_path.write_text(text, encoding="utf-8")
        return self.manifest_path

    # -- running
    def run(self, capsys, *args: str) -> tuple[int, str, str]:
        return self.run_plain(capsys, *with_cache(args))

    def run_plain(self, capsys, *args: str) -> tuple[int, str, str]:
        capsys.readouterr()
        code = cli.main([str(self.manifest_path), *args])
        cap = capsys.readouterr()
        return code, cap.out, cap.err

    def table(self) -> dict:
        return json.loads((self.root / ".pipeline" / "table.json").read_text(encoding="utf-8"))

    def statuses(self) -> dict[str, str]:
        return {r["stage"]: r["status"] for r in self.table()["stages"]}

    def runs(self, name: str) -> int:
        f = self.side / f"{name}.count"
        return len(f.read_text().splitlines()) if f.exists() else 0

    def out(self, name: str) -> Path:
        return self.root / "out" / name
