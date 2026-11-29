"""provenance: write and read ``run.json`` and assert that the running tools match the recorded ones.

``run.json`` (schema ``run-provenance/1``) records what produced an output: the sha256 of every input, the
command line, tool versions (Python, numpy, MuJoCo, ffmpeg, optionally Blender), the git commit with a dirty
flag, and the platform. ``check`` compares a record with the running environment and returns a
``gate-result/1`` document built with ``render_qa.gates``:

* P01 MuJoCo version: recorded != running is FAIL (exit 1). A record without a MuJoCo version while MuJoCo
  is installed is NOTM (cannot be verified, never a pass); neither side has MuJoCo: SKIP.
* P02 other tool versions (Python, numpy, ffmpeg, Blender): a difference is WARN.
* P03 git: a dirty tree (recorded or running) or a different commit is WARN; no repository is NOTM.
* P04 input hashes: a changed or missing input is FAIL (only when inputs are given to ``check``).

``digest`` is the sha256 of the deterministic part of a record (inputs, tools, git commit, platform), so two
records of the same inputs in the same environment have equal digests. Timestamps and the command line are
stored but excluded from it.

Cross-platform: pathlib only, LF line endings, ASCII-only JSON.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

from . import __version__, gates

SCHEMA = "run-provenance/1"
TOOL = "provenance"
GIT_TIMEOUT = 30
VERSION_TIMEOUT = 20


class ProvenanceError(ValueError):
    """The record is missing or does not follow run-provenance/1."""


# ---------------------------------------------------------------- collecting

def _run_first_line(cmd: Sequence[str], cwd: str | Path | None = None, timeout: int = VERSION_TIMEOUT) -> str | None:
    try:
        r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=timeout, cwd=None if cwd is None else str(cwd))
    except (OSError, subprocess.SubprocessError):
        return None
    if r.returncode != 0:
        return None
    lines = r.stdout.strip().splitlines()
    return lines[0].strip() if lines else None


def mujoco_version() -> str | None:
    try:
        import mujoco  # type: ignore
    except Exception:
        return None
    return str(getattr(mujoco, "__version__", None) or "unknown")


def numpy_version() -> str | None:
    try:
        import numpy
    except Exception:
        return None
    return str(numpy.__version__)


def ffmpeg_version(exe: str = "ffmpeg") -> str | None:
    return _run_first_line([exe, "-version"])


def blender_version(exe: str | Path | None) -> str | None:
    """First line of ``blender --version`` (starts Blender for an instant: no scene, no GPU work)."""
    if not exe:
        return None
    return _run_first_line([str(exe), "--version"])


def tool_versions(blender: str | Path | None = None, ffmpeg: str = "ffmpeg") -> dict[str, str | None]:
    return {
        "python": platform.python_version(),
        "numpy": numpy_version(),
        "mujoco": mujoco_version(),
        "ffmpeg": ffmpeg_version(ffmpeg),
        "blender": blender_version(blender),
    }


def git_state(repo: str | Path | None = None) -> dict[str, Any]:
    """Commit and dirty flag of the repository containing ``repo`` (default: current directory).

    ``dirty`` counts modified and staged tracked files; untracked files are ignored on purpose, so writing
    ``run.json`` into the tree does not make it dirty. ``commit`` is None outside a repository.
    """
    cwd = Path(repo) if repo else Path.cwd()
    commit = _run_first_line(["git", "rev-parse", "HEAD"], cwd=cwd, timeout=GIT_TIMEOUT)
    if commit is None:
        return {"commit": None, "dirty": None}
    try:
        r = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True,
                           text=True, encoding="utf-8", errors="replace", timeout=GIT_TIMEOUT, cwd=str(cwd))
    except (OSError, subprocess.SubprocessError):
        return {"commit": commit, "dirty": None}
    if r.returncode != 0:
        return {"commit": commit, "dirty": None}
    return {"commit": commit, "dirty": bool(r.stdout.strip())}


def platform_info() -> dict[str, str]:
    return {"system": platform.system(), "release": platform.release(), "machine": platform.machine()}


def parse_inputs(specs: Sequence[str | Path]) -> dict[str, Path]:
    """``NAME=PATH`` or ``PATH`` (the name is then the file name). Duplicate names are an error."""
    out: dict[str, Path] = {}
    for s in specs:
        s = str(s)
        name, sep, p = s.partition("=")
        if sep and name and not Path(s).exists():
            path = Path(p)
        else:
            path, name = Path(s), Path(s).name
        if name in out:
            raise ProvenanceError(f"duplicate input name {name!r}; use NAME=PATH to disambiguate")
        out[name] = path
    return out


def hash_inputs(inputs: Mapping[str, str | Path]) -> dict[str, str]:
    return {name: gates.sha256_file(p) for name, p in sorted(inputs.items())}


def collect(inputs: Mapping[str, str | Path] | None = None, *, command: Sequence[str] | None = None,
            blender: str | Path | None = None, ffmpeg: str = "ffmpeg", repo: str | Path | None = None) -> dict:
    """Build a record for the running environment. ``command`` defaults to ``sys.argv``."""
    rec = {
        "schema": SCHEMA,
        "created": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "command": [str(a) for a in (sys.argv if command is None else command)],
        "inputs": hash_inputs(inputs or {}),
        "tools": tool_versions(blender, ffmpeg),
        "git": git_state(repo),
        "platform": platform_info(),
    }
    rec["digest"] = digest(rec)
    return rec


def digest(rec: Mapping[str, Any]) -> str:
    """sha256 of the deterministic part of a record (no timestamp, no command line, no digest)."""
    part = {"inputs": rec.get("inputs", {}), "tools": rec.get("tools", {}),
            "git_commit": (rec.get("git") or {}).get("commit"), "platform": rec.get("platform", {})}
    text = json.dumps(part, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("ascii")).hexdigest()


# ---------------------------------------------------------------- read / write

def validate_record(rec: Any) -> dict:
    if not isinstance(rec, Mapping):
        raise ProvenanceError("run.json is not an object")
    if rec.get("schema") != SCHEMA:
        raise ProvenanceError(f"schema must be {SCHEMA!r}, got {rec.get('schema')!r}")
    for key, typ in (("inputs", Mapping), ("tools", Mapping), ("git", Mapping), ("command", list)):
        if not isinstance(rec.get(key), typ):
            raise ProvenanceError(f"{key!r} is missing or has the wrong type")
    for name, h in rec["inputs"].items():
        if not isinstance(h, str) or not h:
            raise ProvenanceError(f"inputs[{name!r}] must be a hash string")
    return dict(rec)


def write(path: str | Path, rec: Mapping[str, Any]) -> None:
    validate_record(rec)
    text = json.dumps(rec, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n"
    p = Path(path)
    tmp = p.with_name(f"{p.name}.{os.getpid()}.tmp")
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        tmp.replace(p)
    finally:
        tmp.unlink(missing_ok=True)


def read(path: str | Path) -> dict:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as e:
        raise ProvenanceError(f"invalid JSON: {e}") from e
    return validate_record(data)


# ---------------------------------------------------------------- checking

def _g(gid, name, status, value=None, threshold=None, detail=None):
    return gates.make_gate(gid, name, status, value, threshold, None, detail)


def check(rec: Mapping[str, Any], *, running: Mapping[str, Any] | None = None,
          inputs: Mapping[str, str | Path] | None = None) -> dict:
    """Compare a record with the running environment; returns a ``gate-result/1`` document.

    ``running`` is a dict with ``tools`` and ``git`` (default: measured now, without Blender). A tool that
    is None on one side only (for example Blender when no path is given) is listed as not compared, never as
    a difference. ``inputs`` are re-hashed and compared with the recorded hashes (names given only).
    """
    rec = validate_record(rec)
    tools_rec = rec["tools"]
    if running is None:
        running = {"tools": tool_versions(blender=None), "git": git_state()}
    tools_now = running["tools"]
    rows = []

    # P01 MuJoCo
    name = "MuJoCo version matches the record"
    rm, nm = tools_rec.get("mujoco"), tools_now.get("mujoco")
    if rm is None and nm is None:
        rows.append(_g("P01", name, gates.SKIP, None, "recorded == running",
                       {"note": "MuJoCo is not recorded and not installed"}))
    elif rm is None:
        rows.append(_g("P01", name, gates.NOTM, {"recorded": None, "running": nm}, "recorded == running",
                       {"note": "the record has no MuJoCo version to compare"}))
    else:
        rows.append(_g("P01", name, gates.PASS if rm == nm else gates.FAIL,
                       {"recorded": rm, "running": nm}, "recorded == running"))

    # P02 other tools
    diffs: dict[str, Any] = {}
    skipped: list[str] = []
    for k in sorted(set(tools_rec) | set(tools_now)):
        if k == "mujoco":
            continue
        a, b = tools_rec.get(k), tools_now.get(k)
        if a is None and b is None:
            continue
        if a is None or b is None:
            skipped.append(k)
        elif a != b:
            diffs[k] = {"recorded": a, "running": b}
    rows.append(_g("P02", "other tool versions match the record", gates.WARN if diffs else gates.PASS,
                   diffs or None, "recorded == running", {"not_compared": skipped} if skipped else None))

    # P03 git
    name = "git tree is clean and at the recorded commit"
    g_rec, g_now = rec["git"], running.get("git") or {}
    if g_now.get("commit") is None:
        rows.append(_g("P03", name, gates.NOTM, None, "clean, same commit",
                       {"note": "no git repository at the working directory"}))
    else:
        notes = []
        if g_rec.get("dirty"):
            notes.append("the record was made on a dirty tree")
        if g_now.get("dirty"):
            notes.append("the running tree is dirty")
        if g_rec.get("commit") and g_rec["commit"] != g_now["commit"]:
            notes.append("the running commit differs from the recorded one")
        rows.append(_g("P03", name, gates.WARN if notes else gates.PASS,
                       {"recorded_commit": g_rec.get("commit"), "running_commit": g_now["commit"],
                        "recorded_dirty": g_rec.get("dirty"), "running_dirty": g_now.get("dirty")},
                       "clean, same commit", {"notes": notes} if notes else None))

    # P04 inputs
    if inputs:
        bad: dict[str, Any] = {}
        for iname, p in sorted(inputs.items()):
            want = rec["inputs"].get(iname)
            try:
                got = gates.sha256_file(p)
            except OSError as e:
                bad[iname] = {"recorded": want, "running": None, "error": type(e).__name__}
                continue
            if want is None or want != got:
                bad[iname] = {"recorded": want, "running": got}
        rows.append(_g("P04", "input hashes match the record", gates.FAIL if bad else gates.PASS,
                       bad or None, "sha256 equal"))

    return gates.make_result(TOOL, __version__, rows, rec["inputs"])


# ---------------------------------------------------------------- CLI

def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="provenance", description="Record and check run.json provenance.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record", help="write run.json for the running environment")
    r.add_argument("-o", "--out", default="run.json")
    r.add_argument("-i", "--input", action="append", default=[], help="input file, PATH or NAME=PATH (repeatable)")
    r.add_argument("--blender", help="Blender executable whose version is recorded")
    r.add_argument("--ffmpeg", default="ffmpeg")
    r.add_argument("--repo", help="directory inside the git repository to record (default: current directory)")
    c = sub.add_parser("check", help="compare run.json with the running environment")
    c.add_argument("run_json")
    c.add_argument("-i", "--input", action="append", default=[], help="re-hash this input and compare")
    c.add_argument("--blender", help="Blender executable to compare with the recorded version")
    c.add_argument("--ffmpeg", default="ffmpeg")
    c.add_argument("--repo", help="directory inside the git repository to check (default: current directory)")
    c.add_argument("--out", help="also write the gate-result/1 document here")
    try:
        x = ap.parse_args(argv)
    except SystemExit as e:
        return gates.EXIT_USAGE if e.code not in (0, None) else 0
    try:
        if x.cmd == "record":
            rec = collect(parse_inputs(x.input), blender=x.blender, ffmpeg=x.ffmpeg, repo=x.repo)
            write(x.out, rec)
            print(f"wrote {x.out} digest={rec['digest']}")
            return gates.EXIT_OK
        rec = read(x.run_json)
        running = {"tools": tool_versions(x.blender, x.ffmpeg), "git": git_state(x.repo)}
        doc = check(rec, running=running, inputs=parse_inputs(x.input))
        text = gates.dumps(doc)
        if x.out:
            gates.write(x.out, doc)
        print(text)
        return gates.exit_code(doc)
    except (ProvenanceError, OSError) as e:
        print(f"provenance: {e}", file=sys.stderr)
        return gates.EXIT_IO


if __name__ == "__main__":
    sys.exit(main())
