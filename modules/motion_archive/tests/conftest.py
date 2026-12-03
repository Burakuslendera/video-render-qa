from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "src"
RQA = HERE.parents[2] / "python" / "src"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(RQA))
os.environ["PYTHONPATH"] = os.pathsep.join([str(SRC), str(RQA)])

import synth  # noqa: E402
from motion_archive import cli  # noqa: E402


@pytest.fixture(autouse=True)
def _isolate(tmp_path, monkeypatch):
    empty = tmp_path / "_private_patterns.txt"
    empty.write_text("# none\n", encoding="utf-8")
    monkeypatch.setenv("LEAK_GUARD_PATTERNS", str(empty))
    from motion_archive import human
    human._ISSUED.clear()                                   # no issued confirmation leaks from one test to the next
    monkeypatch.setenv("MOTION_ARCHIVE_TEST_HOOKS", "1")    # duck-typed terminals; real-console tests unset it
    monkeypatch.setenv("MOTION_ARCHIVE_TEST_NO_GRID", "1")  # fixture previews have no grid file; tests of the grid
                                                            # measurement at select and bind time unset it (real_grid_checks)
    for k in ("MOTION_ARCHIVE", "MOTION_ARCHIVE_TEST_NOW", "MOTION_ARCHIVE_TEST_CRASH_AT"):
        monkeypatch.delenv(k, raising=False)
    yield


class Env:
    """A temporary archive plus helpers that run the CLI in-process or as a subprocess."""

    def __init__(self, base: Path):
        self.base = base
        self.work = base.parent / (base.name + "_work")
        self.work.mkdir(exist_ok=True)
        self.counter = 0

    def run(self, *argv, stdin=None, stdout=None):
        out, err = io.StringIO(), io.StringIO()
        code = cli.main(["--archive", str(self.base), *map(str, argv)], stdin=stdin, stdout=stdout or out, stderr=err)
        r = Result(code, out.getvalue() if stdout is None else "", err.getvalue())
        return r

    def sub(self, *argv, env=None, timeout=120):
        e = dict(os.environ)
        e.update(env or {})
        p = subprocess.run([sys.executable, "-m", "motion_archive", "--archive", str(self.base), *map(str, argv)],
                           capture_output=True, text=True, env=e, timeout=timeout)
        return Result(p.returncode, p.stdout, p.stderr)

    def popen(self, *argv, env=None):
        e = dict(os.environ)
        e.update(env or {})
        return subprocess.Popen([sys.executable, "-m", "motion_archive", "--archive", str(self.base), *map(str, argv)],
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=e)

    def clip_files(self, i: int, *, dirty=False, tag=None, n=24, extra_prov=None, nj=3):
        tag = tag or f"m{i}"
        d = self.work / f"c{i}"
        d.mkdir(exist_ok=True)
        xml = synth.model_xml(tag)
        (d / "model.xml").write_bytes(xml.encode("ascii"))
        ms = synth.sha(xml.encode())
        synth.make_l1(d / "clip.npz", ms, seed=i, n=n, nj=nj)
        synth.write_json(d / "l0.json", synth.l0_doc(ms, tag))
        synth.write_json(d / "prov.json", synth.provenance(dirty=dirty, **(extra_prov or {})))
        return d

    def add_args(self, d: Path, *extra):
        return ["add", "--l1", d / "clip.npz", "--model", d / "model.xml", "--l0", d / "l0.json",
                "--provenance", d / "prov.json", *extra]

    def add(self, i: int, *extra, **kw):
        d = self.clip_files(i, **kw)
        return self.run(*self.add_args(d, *extra))

    def lines(self) -> list[bytes]:
        out = []
        for p in sorted((self.base / "archive" / "catalog").glob("*.jsonl")):
            out.extend(p.read_bytes().splitlines(keepends=True))
        return out

    def events(self) -> list[dict]:
        return [json.loads(x) for x in self.lines()]

    def parts(self):
        return sorted((self.base / "archive" / "catalog").glob("*.jsonl"))

    def tree_files(self) -> set[str]:
        return {str(p.relative_to(self.base)) for p in (self.base / "archive").rglob("*") if p.is_file()}


class Result:
    def __init__(self, code, out, err):
        self.code, self.out, self.err = code, out, err

    def __repr__(self):
        return f"Result({self.code}, out={self.out[:300]!r}, err={self.err[:300]!r})"


def make_env(tmp_path: Path, name: str = "repo", config_extra: str = "") -> Env:
    base = tmp_path / name
    base.mkdir()
    env = Env(base)
    r = env.run("init", "--name", "test-archive")
    assert r.code == 0, r
    if config_extra:
        p = base / "motion-archive.toml"
        p.write_text(p.read_text(encoding="utf-8") + config_extra, encoding="utf-8")
    return env


@pytest.fixture
def env(tmp_path):
    return make_env(tmp_path)


class FakeTTY(io.StringIO):
    def isatty(self):
        return True


# ---------------------------------------------------------------- helpers shared by several test files

def forge(env: Env, kind: str, fields: dict, *, created="2026-11-30T12:00:00Z", nonce=None, raw=False) -> dict:
    """Append a canonical, correctly hashed line WITHOUT any of the writer's checks (what a merge of foreign
    lines could bring in). Returns the event."""
    from motion_archive import ids
    ev = {"schema": "archive-event/1", "event": kind, "event_id": "", "nonce": nonce or ids.new_nonce(),
          "created_utc": created, "writer": {"tool": "forge", "version": "0", "writer_id": "0" * 16}}
    ev.update(fields)
    ev["event_id"] = ids.event_id(ev)
    part = env.base / "archive" / "catalog" / f"{created[:7]}.jsonl"
    part.parent.mkdir(parents=True, exist_ok=True)
    line = ids.canonical_line(ev) if not raw else (json.dumps(ev) + "\n").encode("ascii")
    with open(part, "ab") as f:
        f.write(line)
    return ev


def entry_ids(env: Env) -> list[str]:
    r = env.run("ls")
    return [ln.split("\t")[0] for ln in r.out.splitlines() if ln]


def verify_doc(env: Env, *extra) -> tuple[int, dict]:
    p = env.work / "verify.json"
    r = env.run("verify", "--json", p, *extra)
    return r.code, json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def gate(doc: dict, gid: str) -> dict:
    return next(g for g in doc["gates"] if g["id"] == gid)


def open_archive(env: Env):
    from motion_archive import config as cfgmod
    from motion_archive.archive import Archive
    return Archive(cfgmod.load(env.base / "motion-archive.toml"))


def setup_preview(env: Env, n: int = 3):
    """n entries and a preview event listing them (not a decision, so no confirmation is involved)."""
    for i in range(n):
        assert env.add(i).code == 0
    mids = entry_ids(env)
    arc = open_archive(env)
    h = "a" * 64
    with arc.lock():
        pv = arc.append("preview", {"order_verified": True, "video": "vid", "slot": "slot1", "candidates": mids, "grid_sha256": h,
                                    "camera_sha256": h, "display_offsets": {}, "export_receipts": [h],
                                    "render_receipt_sha256": h})
    return arc, mids, pv


def select_fields(pv: dict, chosen: str, rejected: list[str], conf) -> dict:
    return {"video": "vid", "slot": "slot1", "preview": pv["event_id"], "chosen": chosen,
            "rejected": [{"id": r, "reason": "camera", "note": "no"} for r in rejected], "confirmation": conf}


def select_row(pv: dict, number: int, *, video: str = "vid", slot: str = "slot1", at: str | None = None,
               tail: str = "") -> tuple[str, str]:
    """``(row, at)``: the decisions-file row a person writes after watching the grid of ``pv``."""
    from motion_archive import human
    at = at or pv["created_utc"][:10] + " " + pv["created_utc"][11:16]
    cands = pv["candidates"]
    cand = cands[number - 1] if 1 <= number <= len(cands) else "m_" + "f" * 24       # a number outside the list names nothing
    row = f"{at} " + human.select_row_template(number, pv["event_id"], pv["grid_sha256"], video, slot, cand) + tail
    return row, at


def TERMINAL(typed):  # noqa: N802
    """A terminal confirmation the way a person at a console would produce it (test hook streams)."""
    from motion_archive import human
    return human.terminal_confirmation(typed, stdin=FakeTTY(), stdout=FakeTTY())


def UNISSUED(typed):  # noqa: N802
    """The same dict, but never produced by a console: the writer must refuse it."""
    return {"schema": "human-confirmation/1", "mode": "terminal", "typed": typed}


@pytest.fixture
def real_grid_checks(monkeypatch):
    """Select and bind measure the local grid of the preview again; fixture previews have no grid, so the default
    test environment skips that measurement. A test that builds a real grid asks for the real check with this."""
    monkeypatch.delenv("MOTION_ARCHIVE_TEST_NO_GRID", raising=False)
