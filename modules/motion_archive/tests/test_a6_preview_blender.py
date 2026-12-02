"""A6 acceptance tests that run a real Blender (headless, factory settings) and a real ffmpeg: ``preview``.

Needs ``RENDER_QA_BLENDER`` (Blender 5.x), ``MJBX_BLENDER_BIN`` (``cargo build -p mjbx-blender``), MuJoCo and ffmpeg.
Without a configured Blender the module is skipped (visibly). A Blender that is configured but unusable fails.
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pytest

pytest.importorskip("mujoco")
_CONFIGURED = os.environ.get("RENDER_QA_BLENDER") or os.environ.get("PHYSANIM_BLENDER")
if not _CONFIGURED:
    pytest.skip("no Blender configured (set RENDER_QA_BLENDER)", allow_module_level=True)
if not (os.environ.get("MJBX_BLENDER_BIN") and Path(os.environ["MJBX_BLENDER_BIN"]).is_file()):
    pytest.fail("a Blender is configured but MJBX_BLENDER_BIN does not name the mjbx-blender executable", pytrace=False)
if not shutil.which("ffmpeg"):
    pytest.fail("ffmpeg is not on PATH", pytrace=False)

import a4_synth as S  # noqa: E402
from conftest import FakeTTY, gate, make_env, open_archive  # noqa: E402
from motion_archive import cli, human, preview as pvm, workflow as wf  # noqa: E402
from motion_archive.errors import EXIT_FAIL, EXIT_OK, EXIT_USAGE  # noqa: E402


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv("RENDER_QA_GPU_LOCK", raising=False)
    monkeypatch.delenv("STUDIO_GPU_LOCK_HELD", raising=False)


def world(tmp_path, n=3, extra=""):
    env = make_env(tmp_path, config_extra=extra)
    mids = [S.add_entry(env, f"e{i}", events=S.EVENTS, n_ticks=241 + 120 * i, amp=0.6 + 0.2 * i) for i in range(n)]
    arc = open_archive(env)
    wf.list_candidates(arc, "vid", "jump", {})
    return env, mids, open_archive(env)


def test_scratch_preview_three(tmp_path):
    env, mids, arc = world(tmp_path)
    r = pvm.run_preview(arc, "vid", "jump", out_dir=tmp_path / "out", timeout=600)
    for g in r.doc["gates"]:
        print(g["id"], g["status"], g["value"], json.dumps(g["detail"])[:300])
    print(r.exit_code, r.grid, r.blender_runs, r.ffmpeg_builds, [ (c.id, c.status) for c in r.cells], r.notes)
    assert r.exit_code == 0
