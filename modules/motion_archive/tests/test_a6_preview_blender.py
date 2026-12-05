"""A6 acceptance tests that run a real Blender (headless, factory settings) and a real ffmpeg: ``preview`` and ``slot``.

Needs ``RENDER_QA_BLENDER`` (Blender 5.x), ``MJBX_BLENDER_BIN`` (``cargo build -p mjbx-blender``), MuJoCo and ffmpeg.
Without a configured Blender the module is skipped (visibly). A Blender that is configured but unusable fails.
The expensive renders are shared by the tests of one fixture; Blender, lock and ffmpeg calls are counted here by
wrapping the real functions, not taken from the result object.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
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

from render_qa import blender_run, common, gpu_lock  # noqa: E402


class Counters:
    def __init__(self):
        self.blender = 0
        self.lock = 0
        self.ffmpeg_builds = 0
        self.ffmpeg_other = 0


@pytest.fixture
def counted(monkeypatch):
    c = Counters()
    real_run, real_lock, real_sub = blender_run.run_blender, gpu_lock.gpu_lock, subprocess.run

    def run_blender(*a, **k):
        c.blender += 1
        return real_run(*a, **k)

    def lock(*a, **k):
        c.lock += 1
        return real_lock(*a, **k)

    def sub(args, *a, **k):
        if isinstance(args, (list, tuple)) and args and "ffmpeg" in str(args[0]).lower() and "-filter_complex" in args:
            c.ffmpeg_builds += 1
        elif isinstance(args, (list, tuple)) and args and "ffmpeg" in str(args[0]).lower():
            c.ffmpeg_other += 1
        return real_sub(args, *a, **k)

    monkeypatch.setattr(blender_run, "run_blender", run_blender)
    monkeypatch.setattr(gpu_lock, "gpu_lock", lock)
    monkeypatch.setattr(pvm.subprocess, "run", sub)
    monkeypatch.setattr(common.subprocess, "run", sub)
    return c


def tty(env, *argv, typed: str):
    out = FakeTTY()
    r = env.run(*argv, stdin=FakeTTY(typed + "\n"), stdout=out)
    r.out = out.getvalue()
    return r


def events(env, kind):
    return [e for e in env.events() if e["event"] == kind]


def ticks(arc, mid):
    return open_archive_entry(arc, mid)["layers"]["L1"]["tick_count"]


def open_archive_entry(arc, mid):
    return arc.fold().entries[mid].latest["entry"]


def grid_path(env, pv_event) -> Path:
    return env.base / "archive" / ".pending" / "previews" / f"preview_{pv_event['grid_sha256'][:16]}.mp4"


# ------------------------------------------------------------------------------------------------ fixtures
@pytest.fixture(scope="module")
def five(tmp_path_factory):
    """Five candidates of different lengths, rendered by the default ``slot`` command under a configured lock."""
    tmp = tmp_path_factory.mktemp("a6five")
    env = make_env(tmp)
    mids = [S.add_entry(env, f"e{i}", events=S.EVENTS, n_ticks=241 + 90 * i, amp=0.5 + 0.1 * i) for i in range(5)]
    c = Counters()
    real_run, real_lock, real_sub = blender_run.run_blender, gpu_lock.gpu_lock, subprocess.run
    mp = pytest.MonkeyPatch()

    def run_blender(*a, **k):
        c.blender += 1
        return real_run(*a, **k)

    def lock(*a, **k):
        c.lock += 1
        return real_lock(*a, **k)

    def sub(args, *a, **k):
        if isinstance(args, (list, tuple)) and args and "ffmpeg" in str(args[0]).lower() and "-filter_complex" in args:
            c.ffmpeg_builds += 1
        elif isinstance(args, (list, tuple)) and args and "ffmpeg" in str(args[0]).lower():
            c.ffmpeg_other += 1
        return real_sub(args, *a, **k)

    mp.setattr(blender_run, "run_blender", run_blender)
    mp.setattr(gpu_lock, "gpu_lock", lock)
    mp.setattr(pvm.subprocess, "run", sub)
    mp.setattr(common.subprocess, "run", sub)
    lockdir = tmp / "gpulock"
    try:
        r = env.run("slot", "vid", "jump", "--lock", lockdir, "--json", env.work / "slot.json", "--timeout", "900")
    finally:
        mp.undo()
    pv = events(env, "preview")
    return {"env": env, "mids": mids, "r": r, "c": c, "pv": pv[0] if pv else None, "lockdir": lockdir,
            "doc": json.loads((env.work / "slot.json").read_text(encoding="utf-8")) if (env.work / "slot.json").exists() else None}


def _frames_rgb(path, idxs):
    info = common.video_info(path)
    w, h = int(info["width"]), int(info["height"])
    fr = common.read_video_frames(path, idxs, None, pix="rgb24")
    return {k: v.reshape(h, w, 3) for k, v in fr.items()}


# ------------------------------------------------------------------------------------------------ A6.1 / A6.4 / A6.5
def test_a6_01_slot_runs_candidates_preview_then_stops_at_the_choice_point(five):
    env, r = five["env"], five["r"]
    assert r.code == EXIT_OK, r
    assert r.out.rstrip().splitlines()[-1].startswith("owner decides:")
    assert not events(env, "select") and not events(env, "choice")             # nothing was decided
    assert len(events(env, "candidates")) == 1 and len(events(env, "preview")) == 1
    assert five["pv"]["candidates"] == events(env, "candidates")[0]["listed"] and len(five["pv"]["candidates"]) == 5


def test_a6_04_one_blender_process_one_lock_one_ffmpeg_build_ar36_pass(five):
    c, doc = five["c"], five["doc"]
    assert (c.blender, c.lock, c.ffmpeg_builds) == (1, 1, 1)
    g = gate(doc, "AR36")
    assert g["status"] == "PASS" and g["detail"]["blender_runs"] == 1 and g["detail"]["lock_acquisitions"] == 1
    assert g["detail"]["ffmpeg_builds"] == 1 and g["detail"]["candidates"] == 5
    assert gate(doc, "AR20")["detail"]["lock"]["mode"] == "held"


def test_a6_04_five_cells_sit_in_a_3x2_grid_with_the_empty_cell_black(five):
    env, pv = five["env"], five["pv"]
    info = common.video_info(grid_path(env, pv))
    assert (int(info["width"]), int(info["height"])) == (1440, 540)
    f0 = _frames_rgb(grid_path(env, pv), [0])[0]
    assert f0[270:540, 960:1440].max() <= 20                                # the sixth cell is black
    for pos in range(5):
        r_, c_ = divmod(pos, 3)
        assert f0[r_ * 270:(r_ + 1) * 270, c_ * 480:(c_ + 1) * 480].std() > 3


def test_a6_05_ar34_cells_order_camera_and_hold(five):
    env, pv, doc = five["env"], five["pv"], five["doc"]
    assert gate(doc, "AR34")["status"] == "PASS" and gate(doc, "AR34")["detail"]["cells"] == 5, json.dumps(gate(doc, "AR34")["detail"])
    arc = open_archive(env)
    prof = pvm.camera_profile(arc, None)
    assert pv["camera_sha256"] == pvm.camera_sha256(*prof)
    gp = grid_path(env, pv)
    assert hashlib.sha256(gp.read_bytes()).hexdigest() == pv["grid_sha256"]
    assert set(pv["display_offsets"]) == set(pv["candidates"])
    assert all(isinstance(v["x"], str) and isinstance(v["y"], str) for v in pv["display_offsets"].values())
    assert env.run("preview", "vid", "jump", "--recheck", pv["event_id"]).code == 0          # re-measured from the stored grid
    # the shortest candidate holds its last frame: its cell is identical over the last 10 frames
    n_total = int(common.video_info(gp, count=True)["nb_read_packets"])
    shortest = min(range(5), key=lambda i: ticks(arc, pv["candidates"][i]))
    r_, c_ = divmod(shortest, 3)
    fr = _frames_rgb(gp, list(range(n_total - 10, n_total)))
    def spread(rr, cc):
        cs = [fr[k][rr * 270:(rr + 1) * 270, cc * 480:(cc + 1) * 480].astype(int) for k in sorted(fr)]
        return max(int(np.abs(cs[i + 1] - cs[i]).max()) for i in range(len(cs) - 1))

    # the codec is lossy, so "identical" is measured as a difference of a few levels at most (the frames before the
    # hold differ by more than 40 levels); the hold itself is exact before encoding (tpad stop_mode=clone)
    assert spread(r_, c_) <= 10
    longest = max(range(5), key=lambda i: ticks(arc, pv["candidates"][i]))
    assert spread(*divmod(longest, 3)) > 40                                             # the longest one still moves


def test_a6_05_a_reordered_real_grid_fails_the_recheck_and_the_receipt_holds_the_fingerprints(five, tmp_path):
    env, pv, doc = five["env"], five["pv"], five["doc"]
    arc = open_archive(env)
    order = gate(doc, "AR34")["detail"]["order"]
    digits = gate(doc, "AR34")["detail"]["digits"]
    assert order["status"] == "PASS" and digits["status"] == "PASS", (order, digits)
    assert pv["order_verified"] is True
    ids_ = gate(doc, "AR34")["detail"]["ids"]                                   # the motion id drawn in every cell is read back
    assert ids_["status"] == "PASS" and [c["status"] for c in ids_["cells"]] == ["PASS"] * 5, ids_
    assert [c["status"] for c in order["cells"]] == ["PASS"] * 5 and [c["status"] for c in digits["cells"]] == ["PASS"] * 5
    gp = grid_path(env, pv)
    rec = json.loads(Path(str(gp) + ".receipt.json").read_text(encoding="utf-8"))["gates"][0]["detail"]
    assert rec["font"] == pvm.receipt_font() and "path" not in rec["font"]
    assert len(rec["order_fingerprints"]) == 5 and all(len(x) == 2 * pvm.FP_ROWS * pvm.FP_COLS * pvm.FP_SAMPLES
                                                       for x in rec["order_fingerprints"])
    g = pvm.recheck(arc, pv["event_id"])
    assert g["status"] == "PASS" and g["detail"]["order"]["status"] == "PASS"
    # the same video with cells 1 and 2 exchanged (numbers and captions move with the pictures, so only the order
    # against the candidates' own frames can tell)
    swapped = tmp_path / "swapped.mp4"
    w, h = 480, 270
    g_ = ";".join(f"[0:v]crop={w}:{h}:{(i % 3) * w}:{(i // 3) * h}[k{i}]" for i in range(6))
    graph = g_ + ";[k1][k0][k2][k3][k4][k5]xstack=inputs=6:layout=0_0|480_0|960_0|0_270|480_270|960_270[out]"
    p = subprocess.run([shutil.which("ffmpeg"), "-v", "error", "-y", "-i", str(gp), "-filter_complex", graph, "-map", "[out]",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "12", str(swapped)], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    shutil.copyfile(Path(str(gp) + ".receipt.json"), str(swapped) + ".receipt.json")
    g = pvm.recheck(arc, pv["event_id"], swapped)
    assert g["status"] == "FAIL" and any("does not show the candidate" in b for b in g["detail"]["bad"]), g


def test_a6_05_receipts_hash_to_the_event_and_carry_no_path(five):
    env, pv = five["env"], five["pv"]
    gp = grid_path(env, pv)
    rp = Path(str(gp) + ".receipt.json")
    assert hashlib.sha256(rp.read_bytes()).hexdigest() == pv["render_receipt_sha256"]
    assert len(pv["export_receipts"]) == 5
    for k, h in enumerate(pv["export_receipts"], 1):
        assert hashlib.sha256(Path(str(gp) + f".cell{k}.json").read_bytes()).hexdigest() == h
    detail = json.loads(rp.read_text(encoding="utf-8"))["gates"][0]["detail"]
    assert detail["cells"] == 5 and detail["render_s"] > 0 and detail["blender_version"].startswith("5.")      # time measured, recorded
    assert detail["render_preview_sha256"] == hashlib.sha256(
        (Path(os.environ["MJBX_BLENDER_BIN"]).parents[0] and exportcmd_scripts() / "render_preview.py").read_bytes()).hexdigest()
    for p in [rp, *[Path(str(gp) + f".cell{k}.json") for k in range(1, 6)]]:
        text = p.read_text(encoding="utf-8")
        assert "\\\\" not in text and ":/" not in text


def exportcmd_scripts():
    from motion_archive import exportcmd
    return exportcmd.blender_scripts_dir()


def test_a6_every_cell_went_through_the_export_gates(five):
    doc = five["doc"]
    for gid in ("AR20", "AR21", "AR22", "AR23", "AR24", "AR25", "AR28", "AR29", "AR31"):
        g = gate(doc, gid)
        assert g["status"] in ("PASS", "WARN") and len(g["detail"]["per_candidate"]) == 5, gid
    assert gate(doc, "AR27")["status"] == "PASS"


# ------------------------------------------------------------------------------------------------ choice after the grid
def test_a6_choice_after_the_grid_binds_the_export_and_the_mark_never_enters_the_output(five):
    env, mids, pv = five["env"], five["mids"], five["pv"]
    r = tty(env, "select", "vid", "jump", "--why", "smoothest landing", "--reject-reason", "context_mismatch", typed="3")
    assert r.code == EXIT_OK, r
    sel = events(env, "select")[0]
    chosen = pv["candidates"][2]
    assert sel["chosen"] == chosen and sel["preview"] == pv["event_id"] and sel["confirmation"]["mode"] == "terminal"
    assert len(events(env, "suitability")) == 5                                    # one reason + four rejections
    out = env.work / "chosen.blend"
    r = env.run("export", chosen, "--blender", "--for-video", "vid", "--slot", "jump", "--out", out, "--timeout", "600")
    assert r.code == EXIT_OK, r
    other = pv["candidates"][0]
    r2 = env.run("export", other, "--blender", "--for-video", "vid", "--slot", "jump", "--out", env.work / "no.blend")
    assert r2.code == EXIT_FAIL and "AR39" in r2.out
    # the human-choice mark is local: it is not in the delivered file or its receipt
    mark = human.build_mark(sel, pv, total=5)
    assert human.validate_mark(mark) == []
    data = out.read_bytes()                                                       # the delivered file
    assert b"human-choice" not in data and sel["event_id"].encode() not in data and b"decision_id" not in data
    rec = Path(str(out) + ".receipt.json").read_bytes()                           # its local receipt names the select it is bound to,
    assert b"human-choice" not in rec and b"decision_id" not in rec               # but carries no mark
    from motion_archive.verify import run_verify  # noqa: F401
    assert not any("human-choice" in json.dumps(e) for e in env.events())          # not in the catalog either


# ------------------------------------------------------------------------------------------------ one candidate, no lock
def test_a6_03_one_candidate_is_a_valid_grid_and_no_lock_is_taken_unless_configured(tmp_path, counted):
    env = make_env(tmp_path)
    mid = S.add_entry(env, "solo", events=S.EVENTS)
    arc = open_archive(env)
    r = env.run("slot", "vid", "jump", "--json", env.work / "p.json", "--timeout", "600")
    assert r.code == EXIT_OK, r
    assert "few candidates (1 of 3)" in r.out and "owner decides" in r.out.splitlines()[-1]          # told, never generated
    assert not events(env, "generate")
    pv = events(env, "preview")[0]
    assert pv["candidates"] == [mid]
    assert (counted.blender, counted.lock, counted.ffmpeg_builds) == (1, 0, 1)          # LOCK-OFF: nothing taken
    doc = json.loads((env.work / "p.json").read_text(encoding="utf-8"))
    assert gate(doc, "AR36")["detail"]["lock_acquisitions"] == 0 and gate(doc, "AR20")["detail"]["lock"]["mode"] == "off"
    info = common.video_info(grid_path(env, pv))
    assert (int(info["width"]), int(info["height"])) == (480, 270)
    assert tty(env, "select", "vid", "jump", "--why", "only one available", typed="1").code == EXIT_OK
    assert env.run("export", mid, "--blender", "--for-video", "vid", "--slot", "jump", "--out", env.work / "s.blend",
                   "--timeout", "600").code == EXIT_OK                               # A6.10


# ------------------------------------------------------------------------------------------------ failures are shown red or not at all
def test_a6_failed_candidates_are_reported_never_padded_and_marked_red_on_request(tmp_path):
    env = make_env(tmp_path)
    good1 = S.add_entry(env, "g1", events=S.EVENTS)
    good2 = S.add_entry(env, "g2", events=S.EVENTS, amp=0.8)
    bad = S.add_entry(env, "b1", events=S.EVENTS, knee_over=0.4)                       # clamped samples: AR31 FAIL
    d = S.make_files(env, "dfr", events=S.EVENTS, amp=0.7)
    r = env.run(*S.add_args(d, events=True), "--deferred-objects", "--deferred-reason", "not uploaded")
    assert r.code == 0, r
    deferred = r.out.split()[-1]
    arc = open_archive(env)
    wf.list_candidates(arc, "vid", "jump", {})
    ids = [good1, good2, bad, deferred]
    r = env.run("preview", "vid", "jump", "--ids", *ids, "--json", env.work / "a.json", "--timeout", "900")
    assert r.code == EXIT_FAIL, r                                                    # something could not be shown: a person must look
    pv = events(env, "preview")[0]
    assert set(pv["candidates"]) == {good1, good2} and "ask the person first" in r.out
    doc = json.loads((env.work / "a.json").read_text(encoding="utf-8"))
    # the two shown candidates are two amplitudes of one toy motion: close pictures may leave the order unmeasured (WARN);
    # what is never allowed is a FAIL of the grid or a PASS that nobody measured
    assert gate(doc, "AR31")["status"] == "FAIL" and gate(doc, "AR34")["status"] in ("PASS", "WARN")
    r = env.run("preview", "vid", "jump", "--ids", *ids, "--show-failed", "--out", env.work / "o2", "--timeout", "900")
    pv2 = events(env, "preview")[1]
    assert set(pv2["candidates"]) == {good1, good2, bad} and deferred not in pv2["candidates"] and r.code == EXIT_FAIL
    cell = pv2["candidates"].index(bad)
    gp = env.work / "o2" / f"preview_{pv2['grid_sha256'][:16]}.mp4"
    f0 = _frames_rgb(gp, [0])[0]
    x0 = cell * 480
    border = f0[135, x0 + 2]
    assert int(border[0]) > 180 and int(border[1]) < 90 and int(border[2]) < 90, border         # the red frame of a failed cell
    ok_cell = pv2["candidates"].index(good1)
    ok_border = f0[135, ok_cell * 480 + 2]
    assert not (int(ok_border[0]) > 180 and int(ok_border[1]) < 90)


def test_a6_nothing_shown_is_not_a_pass(tmp_path):
    env = make_env(tmp_path)
    d = S.make_files(env, "dfr", events=S.EVENTS)
    r = env.run(*S.add_args(d, events=True), "--deferred-objects", "--deferred-reason", "not uploaded")
    mid = r.out.split()[-1]
    wf.list_candidates(open_archive(env), "vid", "jump", {})
    r = env.run("preview", "vid", "jump", "--json", env.work / "n.json")
    assert r.code == EXIT_FAIL and not events(env, "preview")
    doc = json.loads((env.work / "n.json").read_text(encoding="utf-8"))
    assert gate(doc, "AR34")["status"] == "NOTM" and gate(doc, "AR36")["status"] == "NOTM"


# ------------------------------------------------------------------------------------------------ round 2: what the writer records
def _two_candidates(tmp_path):
    env = make_env(tmp_path)
    mids = [S.add_entry(env, f"w{i}", events=S.EVENTS, amp=0.5 + 0.3 * i) for i in range(2)]
    return env, mids


def test_a6_writer_records_an_order_that_nobody_verified_as_unverified_and_select_is_refused(tmp_path, monkeypatch):
    """Audit M2 / C07: neither the pictures nor the drawn numbers could be measured -> AR34 NOTM, the event is written
    with order_verified false, and no select can use it."""
    env, mids = _two_candidates(tmp_path)
    monkeypatch.setattr(pvm, "digit_template", lambda *a, **k: None)                 # the drawn numbers cannot be read
    monkeypatch.setattr(pvm, "measure_order", lambda *a, **k: {"status": "WARN", "cells": [], "message": "inconclusive"})
    r = env.run("slot", "vid", "jump", "--json", env.work / "w.json", "--timeout", "900")
    doc = json.loads((env.work / "w.json").read_text(encoding="utf-8"))
    assert gate(doc, "AR34")["status"] == "NOTM", gate(doc, "AR34")
    pvs = events(env, "preview")
    assert len(pvs) == 1 and pvs[0]["order_verified"] is False
    r = tty(env, "select", "vid", "jump", "--why", "x", typed="1")
    assert r.code == EXIT_FAIL and "verified cell order" in r.err and not events(env, "select"), r


def test_a6_writer_records_a_verified_order_when_the_drawn_numbers_verify_even_if_the_pictures_are_alike(tmp_path, monkeypatch):
    env, mids = _two_candidates(tmp_path)
    monkeypatch.setattr(pvm, "measure_order", lambda *a, **k: {"status": "WARN", "cells": [], "message": "inconclusive"})
    env.run("slot", "vid", "jump", "--json", env.work / "w.json", "--timeout", "900")
    doc = json.loads((env.work / "w.json").read_text(encoding="utf-8"))
    g = gate(doc, "AR34")
    assert g["status"] == "WARN" and "drawn labels only" in json.dumps(g["detail"]), g
    pvs = events(env, "preview")
    assert len(pvs) == 1 and pvs[0]["order_verified"] is True
    assert tty(env, "select", "vid", "jump", "--why", "x", typed="1").code == EXIT_OK


def test_a6_a_grid_that_fails_ar34_does_not_become_a_preview_event(tmp_path, monkeypatch):
    """Audit C08: a FAIL of the cell order or the drawn numbers writes no event and exits 1."""
    env, mids = _two_candidates(tmp_path)
    bad = {"status": "FAIL", "cells": [{"cell": 1, "status": "FAIL"}, {"cell": 2, "status": "FAIL"}]}
    monkeypatch.setattr(pvm, "measure_digits", lambda *a, **k: bad)
    r = env.run("slot", "vid", "jump", "--json", env.work / "w.json", "--timeout", "900")
    doc = json.loads((env.work / "w.json").read_text(encoding="utf-8"))
    assert gate(doc, "AR34")["status"] == "FAIL"
    assert r.code == EXIT_FAIL and not events(env, "preview")


def test_a6_recheck_of_a_real_permuted_preview_event_fails_ar34(five):
    """Audit M1 on a real grid: the same grid and receipt under an event that lists the candidates in another order."""
    env, pv = five["env"], five["pv"]
    arc = open_archive(env)
    c = list(pv["candidates"])
    c[0], c[1] = c[1], c[0]
    with arc.lock():
        fake = arc.append("preview", {"order_verified": True, "video": pv["video"], "slot": pv["slot"], "candidates": c,
                                      "grid_sha256": pv["grid_sha256"], "camera_sha256": pv["camera_sha256"],
                                      "display_offsets": pv["display_offsets"], "export_receipts": pv["export_receipts"],
                                      "render_receipt_sha256": pv["render_receipt_sha256"]})
    g = pvm.recheck(arc, fake["event_id"])
    assert g["status"] == "FAIL" and any("another order" in b for b in g["detail"]["bad"]), g
    assert pvm.recheck(arc, pv["event_id"])["status"] == "PASS"                       # the real one is untouched


# ------------------------------------------------------------------------------------------------ round 3: the drawn motion id (audit N1)
def _copy_grid(five, tmp_path, name, *, receipt=True, cells=True):
    src = grid_path(five["env"], five["pv"])
    d = tmp_path / name
    d.mkdir()
    dst = d / src.name
    shutil.copyfile(src, dst)
    if receipt:
        shutil.copyfile(str(src) + ".receipt.json", str(dst) + ".receipt.json")
    if cells:
        for k in range(1, 6):
            shutil.copyfile(str(src) + f".cell{k}.json", str(dst) + f".cell{k}.json")
    return dst


def _forged_preview(five, candidates, *, render_receipt_sha256=None, export_receipts=None, slot=None, grid_sha256=None):
    pv = five["pv"]
    arc = open_archive(five["env"])
    with arc.lock():
        return arc.append("preview", {"order_verified": True, "video": pv["video"], "slot": slot or pv["slot"], "candidates": candidates,
                                      "grid_sha256": grid_sha256 or pv["grid_sha256"], "camera_sha256": pv["camera_sha256"],
                                      "display_offsets": pv["display_offsets"],
                                      "export_receipts": export_receipts or pv["export_receipts"],
                                      "render_receipt_sha256": render_receipt_sha256 or pv["render_receipt_sha256"]})


def _rewrite_receipt(dst, candidates):
    from render_qa import gates as rq_gates
    rp = Path(str(dst) + ".receipt.json")
    doc = json.loads(rp.read_text(encoding="utf-8"))
    doc["gates"][0]["detail"]["candidates"] = candidates
    rq_gates.write(rp, doc)
    return hashlib.sha256(rp.read_bytes()).hexdigest()


def test_a6_n1_every_cell_draws_the_motion_id_and_the_select_row_copies_it(five):
    """The id in the top right corner of cell k is the 12 hex characters of candidate k, measured on the grid itself."""
    env, pv = five["env"], five["pv"]
    f0 = _frames_rgb(grid_path(env, pv), [0])[0]
    for pos, cid in enumerate(pv["candidates"]):
        r_, c_ = divmod(pos, 3)
        cell = f0[r_ * 270:(r_ + 1) * 270, c_ * 480:(c_ + 1) * 480]
        corner = cell[0:40, 480 - 175:480]
        assert corner.max() >= 200 and corner.std() > 5, pos               # bright text on a dark box in the top right corner
    res = pvm.measure_ids(np.asarray(common.read_video_frames(grid_path(env, pv), [0], None, pix="gray")[0]).reshape(540, 1440),
                          [human.motion_prefix(c) for c in pv["candidates"]], (480, 270), common.ffmpeg_path())
    assert res["status"] == "PASS", res
    wrong = pvm.measure_ids(np.asarray(common.read_video_frames(grid_path(env, pv), [0], None, pix="gray")[0]).reshape(540, 1440),
                            [human.motion_prefix(c) for c in reversed(pv["candidates"])], (480, 270), common.ffmpeg_path())
    assert wrong["status"] == "FAIL"                                           # the ids are not those of the reversed list


def test_a6_n1_v2_rewriting_the_render_receipt_candidates_cannot_make_a_permuted_preview_pass(five, tmp_path):
    pv = five["pv"]
    arc = open_archive(five["env"])
    perm = [pv["candidates"][2], pv["candidates"][0], pv["candidates"][1], pv["candidates"][3], pv["candidates"][4]]
    dst = _copy_grid(five, tmp_path, "v2", cells=False)
    new_sha = _rewrite_receipt(dst, perm)
    fake = _forged_preview(five, perm, render_receipt_sha256=new_sha)
    g = pvm.recheck(arc, fake["event_id"], dst)
    assert g["status"] == "FAIL" and any("motion id" in b for b in g["detail"]["bad"]), g


def test_a6_n1_v3_rewriting_receipt_and_cell_receipts_together_cannot_make_a_permuted_preview_pass(five, tmp_path):
    pv = five["pv"]
    arc = open_archive(five["env"])
    order = [2, 0, 1, 3, 4]
    perm = [pv["candidates"][i] for i in order]
    dst = _copy_grid(five, tmp_path, "v3")
    originals = {k: Path(str(dst) + f".cell{k}.json").read_bytes() for k in range(1, 6)}
    for newpos, old in enumerate(order, 1):                                     # cell files follow the permutation
        Path(str(dst) + f".cell{newpos}.json").write_bytes(originals[old + 1])
    new_sha = _rewrite_receipt(dst, perm)
    hashes = [hashlib.sha256(Path(str(dst) + f".cell{k}.json").read_bytes()).hexdigest() for k in range(1, 6)]
    fake = _forged_preview(five, perm, render_receipt_sha256=new_sha, export_receipts=hashes)
    g = pvm.recheck(arc, fake["event_id"], dst)
    assert g["status"] == "FAIL" and any("motion id" in b for b in g["detail"]["bad"]), g


def test_a6_n1_v4_without_any_receipt_a_permuted_preview_fails_and_an_honest_one_is_not_a_pass(five, tmp_path):
    pv = five["pv"]
    arc = open_archive(five["env"])
    perm = list(reversed(pv["candidates"]))
    bare = _copy_grid(five, tmp_path, "v4", receipt=False, cells=False)
    fake = _forged_preview(five, perm)
    assert pvm.recheck(arc, fake["event_id"], bare)["status"] == "FAIL"
    g = pvm.recheck(arc, pv["event_id"], bare)                                  # the honest event, no receipts: labels only
    assert g["status"] == "WARN" and g["detail"]["ids"]["status"] == "PASS", g
    no_cells = _copy_grid(five, tmp_path, "nocells", cells=False)               # the render receipt but no cell receipts
    g = pvm.recheck(arc, pv["event_id"], no_cells)
    assert g["status"] == "WARN" and g["detail"]["missing_cell_receipts"] == [1, 2, 3, 4, 5], g
    full = _copy_grid(five, tmp_path, "full")
    assert pvm.recheck(arc, pv["event_id"], full)["status"] == "PASS"


# ---------------------------------------------------------------- round 3b: the drawn id is measured where a choice is made and used

def _events(env, kind):
    return [e for e in open_archive(env).fold().events.values() if e["event"] == kind]


def test_a6_m_a_terminal_select_on_a_permuted_preview_is_refused_and_nothing_is_written(five, real_grid_checks):
    """Audit R3b M-a: the default (terminal) select used to record the wrong motion with exit 0."""
    env, pv = five["env"], five["pv"]
    fake = _forged_preview(five, list(reversed(pv["candidates"])), slot="permuted")   # the grid shows another order than this event
    before = len(_events(env, "select"))                                        # the module-scoped env may hold selects of other tests
    assert pvm.grid_status_for_choice(open_archive(env), pv["event_id"])[0] in ("PASS", "WARN")   # the honest event measures fine
    st, why = pvm.grid_status_for_choice(open_archive(env), fake["event_id"])
    assert st == "FAIL", (st, why)
    out = FakeTTY()
    r = env.run("select", pv["video"], "permuted", "--preview", fake["event_id"], "--why", "cell two looks right",
                stdin=FakeTTY("2\n"), stdout=out)
    assert r.code == EXIT_FAIL and "AR34" in r.err and "nothing was written" in r.err, r
    assert len(_events(env, "select")) == before
    assert "Type the number" not in out.getvalue()                                # the person is not even asked


def test_a6_m_a_a_grid_that_is_not_here_cannot_be_selected_on(five, real_grid_checks):
    env, pv = five["env"], five["pv"]
    gone = _forged_preview(five, pv["candidates"], slot="gone", grid_sha256="e" * 64)      # no file for this hash
    before = len(_events(env, "select"))
    r = env.run("select", pv["video"], "gone", "--why", "x", stdin=FakeTTY("1\n"), stdout=FakeTTY())
    assert r.code == EXIT_FAIL and "NOTM" in r.err and len(_events(env, "select")) == before, r


def test_a6_m_a_bind_and_export_refuse_a_select_whose_preview_fails_ar34(five, real_grid_checks, tmp_path):
    env, pv = five["env"], five["pv"]
    arc = open_archive(env)
    fake = _forged_preview(five, list(reversed(pv["candidates"])), slot="forged")
    with arc.lock():
        arc.append("select", {"video": pv["video"], "slot": "forged", "preview": fake["event_id"], "chosen": fake["candidates"][1],
                              "rejected": [], "confirmation": human.terminal_confirmation("2", stdin=FakeTTY(), stdout=FakeTTY())})
    p = tmp_path / "bind.json"
    r = env.run("stage", "bind", "--video", pv["video"], "--slot", "forged", "--out", tmp_path / "o", "--no-blend", "--json", p)
    doc = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}
    ar39 = [g for g in doc.get("gates", []) if g["id"] == "AR39"]
    assert r.code == EXIT_FAIL and ar39 and ar39[0]["status"] == "FAIL", (r, ar39)
    r = env.run("export", fake["candidates"][1], "--blender", "--for-video", pv["video"], "--slot", "forged",
                "--out", tmp_path / "x.blend")
    assert r.code == EXIT_FAIL and "AR39" in r.out + r.err, r
    gone = _forged_preview(five, pv["candidates"], slot="gone2", grid_sha256="d" * 64)       # a grid that is not on this machine
    with arc.lock():
        arc.append("select", {"video": pv["video"], "slot": "gone2", "preview": gone["event_id"], "chosen": gone["candidates"][0],
                              "rejected": [], "confirmation": human.terminal_confirmation("1", stdin=FakeTTY(), stdout=FakeTTY())})
    p2 = tmp_path / "bind2.json"
    r = env.run("stage", "bind", "--video", pv["video"], "--slot", "gone2", "--out", tmp_path / "o2", "--no-blend", "--json", p2)
    ar39 = [g for g in json.loads(p2.read_text(encoding="utf-8"))["gates"] if g["id"] == "AR39"]
    assert r.code == EXIT_FAIL and ar39[0]["status"] == "NOTM", (r, ar39)                    # never PASS


# ------------------------------------------------------------------------------------------------ round 4 (Opus R1, 4 Dec)
def _log_copy_of_five(five, tmp_path):
    """The five-candidate archive (real grid on disk) copied into a decisions-file archive."""
    from conftest import Env
    base = tmp_path / "logcopy"
    shutil.copytree(five["env"].base, base)
    env2 = Env(base)
    f = tmp_path / "outside" / "decisions.txt"
    f.parent.mkdir()
    f.write_text("", encoding="utf-8")
    assert env2.run("decisions", "init", f).code == 0
    return env2, f


def test_a6_m_a_log_mode_select_on_a_permuted_preview_is_refused_and_nothing_is_written(five, real_grid_checks, tmp_path):
    """Audit R1 M2: the decisions-file half of the M-a fix. A row copied from a forged, reverse-ordered preview used to
    record the wrong motion with exit 0; the grid is measured again before the row is accepted."""
    from conftest import select_row
    env2, f = _log_copy_of_five(five, tmp_path)
    pv = five["pv"]
    fake = _forged_preview({"env": env2, "pv": pv}, list(reversed(pv["candidates"])), slot="permuted")
    row, at = select_row(fake, 2, slot="permuted")
    f.write_text(row + "\n", encoding="utf-8")
    before = len(env2.lines())
    r = env2.run("select", pv["video"], "permuted", "--why", "cell two looks right", "--quote", row, "--quote-at", at)
    assert r.code == EXIT_FAIL and "AR34" in r.err and "nothing was written" in r.err, r
    assert len(env2.lines()) == before
    gone = _forged_preview({"env": env2, "pv": pv}, pv["candidates"], slot="gone3", grid_sha256="c" * 64)      # no such grid here
    row, at = select_row(gone, 1, slot="gone3")
    f.write_text(row + "\n", encoding="utf-8")
    before = len(env2.lines())                                       # the forged preview event itself is one more line
    r = env2.run("select", pv["video"], "gone3", "--why", "x", "--quote", row, "--quote-at", at)
    assert r.code == EXIT_FAIL and "NOTM" in r.err and len(env2.lines()) == before, r


def test_a6_r2_n1_a_missing_font_never_lets_a_forged_permuted_preview_through(five, real_grid_checks, tmp_path, monkeypatch):
    """Audit R2 N1: with no font file on the machine the drawn ids cannot be measured; the order then agreed with the
    forged receipt and the result was WARN, so select recorded the wrong motion (exit 0) and bind passed with AR39 WARN.
    A choice rests on PASS or on WARN with the drawn ids measured; anything else is NOTM."""
    from conftest import Env
    from render_qa import gates as rq_gates
    base = tmp_path / "n1copy"
    shutil.copytree(five["env"].base, base)
    env2 = Env(base)
    pv = five["pv"]
    grid = grid_path(env2, pv)
    order = [2, 0, 1, 3, 4]                                                       # the V3 forgery, done in place in the pending folder
    perm = [pv["candidates"][i] for i in order]
    cells = {k: Path(str(grid) + f".cell{k}.json").read_bytes() for k in range(1, 6)}
    for newpos, old in enumerate(order, 1):
        Path(str(grid) + f".cell{newpos}.json").write_bytes(cells[old + 1])
    rp = Path(str(grid) + ".receipt.json")
    doc = json.loads(rp.read_text(encoding="utf-8"))
    doc["gates"][0]["detail"]["candidates"] = perm
    rq_gates.write(rp, doc)
    arc = open_archive(env2)
    with arc.lock():
        fake = arc.append("preview", {"order_verified": True, "video": pv["video"], "slot": "forged_nofont", "candidates": perm,
                                      "grid_sha256": pv["grid_sha256"], "camera_sha256": pv["camera_sha256"],
                                      "display_offsets": pv["display_offsets"],
                                      "export_receipts": [hashlib.sha256(Path(str(grid) + f".cell{k}.json").read_bytes()).hexdigest() for k in range(1, 6)],
                                      "render_receipt_sha256": hashlib.sha256(rp.read_bytes()).hexdigest()})
    st, why = pvm.grid_status_for_choice(open_archive(env2), fake["event_id"])
    assert st == "FAIL", (st, why)                                                # the font is there: the drawn ids show the forgery
    monkeypatch.setenv(pvm.FONT_ENV, str(tmp_path / "no_such_font.ttf"))
    g = pvm.recheck(open_archive(env2), fake["event_id"])
    assert g["status"] != "FAIL" and not g["detail"]["bad"], g                    # the receipts agree with each other: the forgery is invisible without the ids
    st, why = pvm.grid_status_for_choice(open_archive(env2), fake["event_id"])
    assert st == "NOTM" and "drawn motion ids" in why, (st, why)
    before = len(_events(env2, "select"))
    out = FakeTTY()
    r = env2.run("select", pv["video"], "forged_nofont", "--why", "cell two looks right", stdin=FakeTTY("2\n"), stdout=out)
    assert r.code == EXIT_FAIL and "NOTM" in r.err and "nothing was written" in r.err, r
    assert len(_events(env2, "select")) == before and "Type the number" not in out.getvalue()
    arc = open_archive(env2)
    with arc.lock():                                                              # a select that was written before (log) must not bind either
        arc.append("select", {"video": pv["video"], "slot": "forged_nofont", "preview": fake["event_id"], "chosen": fake["candidates"][1],
                              "rejected": [], "confirmation": human.terminal_confirmation("2", stdin=FakeTTY(), stdout=FakeTTY())})
    p = tmp_path / "bind.json"
    r = env2.run("stage", "bind", "--video", pv["video"], "--slot", "forged_nofont", "--out", tmp_path / "o", "--no-blend", "--json", p)
    ar39 = [x for x in json.loads(p.read_text(encoding="utf-8"))["gates"] if x["id"] == "AR39"]
    assert r.code == EXIT_FAIL and ar39 and ar39[0]["status"] == "NOTM", (r, ar39)
    assert not (tmp_path / "o").exists() or not any((tmp_path / "o").iterdir())


def test_a6_r2_m_c_a_real_grid_measured_with_another_font_is_a_fail_not_a_warn(five, real_grid_checks, monkeypatch):
    """Audit R2 m-C: the docs say what is measured. The labels are matched against templates drawn with this machine's
    font, so another existing font makes the honest grid FAIL (safe: never a pass, and never a WARN that a choice accepts)."""
    arc = open_archive(five["env"])
    pv = five["pv"]
    assert pvm.recheck(arc, pv["event_id"])["status"] == "PASS"
    here = pvm.font_info()["file"].lower()
    winfonts = Path(os.environ.get("WINDIR", "")) / "Fonts"
    other = [Path(p) for p in (winfonts / "consola.ttf", winfonts / "arial.ttf", winfonts / "cour.ttf",
                               "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
             if Path(p).is_file() and Path(p).name.lower() != here]
    if not other:
        pytest.skip("no second font file on this machine")
    monkeypatch.setenv(pvm.FONT_ENV, str(other[0]))
    pvm._TEMPLATES.clear()
    try:
        g = pvm.recheck(arc, pv["event_id"])
        assert g["status"] == "FAIL" and "another font" in g["detail"].get("font", ""), g
        assert pvm.grid_status_for_choice(arc, pv["event_id"])[0] == "FAIL"
    finally:
        pvm._TEMPLATES.clear()                                                        # templates of the other font must not leak into other tests


def test_a6_m_a_export_for_video_gives_notm_not_pass_when_the_grid_is_not_here(five, real_grid_checks, tmp_path):
    """Audit R1 m4: the NOTM branch of export --for-video (the bind test only covered stage bind)."""
    env, pv = five["env"], five["pv"]
    arc = open_archive(env)
    gone = _forged_preview(five, pv["candidates"], slot="gone4", grid_sha256="b" * 64)
    with arc.lock():
        arc.append("select", {"video": pv["video"], "slot": "gone4", "preview": gone["event_id"], "chosen": gone["candidates"][0],
                              "rejected": [], "confirmation": human.terminal_confirmation("1", stdin=FakeTTY(), stdout=FakeTTY())})
    p = tmp_path / "exp.json"
    r = env.run("export", gone["candidates"][0], "--blender", "--for-video", pv["video"], "--slot", "gone4",
                "--out", tmp_path / "x.blend", "--json", p)
    ar39 = [g for g in json.loads(p.read_text(encoding="utf-8"))["gates"] if g["id"] == "AR39"]
    assert r.code == EXIT_FAIL and ar39 and ar39[0]["status"] == "NOTM", (r, ar39)
    assert not (tmp_path / "x.blend").exists()


def test_a6_ar39_carries_a_warning_of_the_grid_measurement_it_is_not_a_bare_pass(five, real_grid_checks, tmp_path, monkeypatch):
    """Audit R1 m6: a grid measured only partly (WARN) must show in AR39 of bind and export."""
    env, pv = five["env"], five["pv"]
    arc = open_archive(env)
    warn_pv = _forged_preview(five, pv["candidates"], slot="warned")
    with arc.lock():
        arc.append("select", {"video": pv["video"], "slot": "warned", "preview": warn_pv["event_id"], "chosen": warn_pv["candidates"][0],
                              "rejected": [], "confirmation": human.terminal_confirmation("1", stdin=FakeTTY(), stdout=FakeTTY())})
    real = pvm.grid_status_for_choice
    monkeypatch.setattr(pvm, "grid_status_for_choice",
                        lambda a, e: ("WARN", "order verified by drawn labels only") if e == warn_pv["event_id"] else real(a, e))
    p = tmp_path / "bind.json"
    r = env.run("stage", "bind", "--video", pv["video"], "--slot", "warned", "--out", tmp_path / "o", "--no-blend", "--json", p)
    ar39 = [g for g in json.loads(p.read_text(encoding="utf-8"))["gates"] if g["id"] == "AR39"][0]
    assert r.code == EXIT_OK and ar39["status"] == "WARN" and ar39["detail"]["grid_warnings"][0]["status"] == "WARN", (r, ar39)


def test_a6_a_preview_made_with_out_can_be_selected_bound_and_exported(tmp_path, real_grid_checks):
    """Audit R1 M1: ``--out`` put the grid outside the folder recheck looks in, so the preview could never be chosen.
    With the real measurement on (no test hook) select, stage bind and export --for-video all succeed."""
    env = make_env(tmp_path)
    mid = S.add_entry(env, "solo", events=S.EVENTS)
    wf.list_candidates(open_archive(env), "vid", "jump", {})
    out = env.work / "chosen_out"
    r = env.run("slot", "vid", "jump", "--out", out, "--json", env.work / "p.json", "--timeout", "600")
    assert r.code == EXIT_OK, r
    pv = events(env, "preview")[0]
    assert (out / f"preview_{pv['grid_sha256'][:16]}.mp4").is_file()                   # where the person asked for it
    assert grid_path(env, pv).is_file() and Path(str(grid_path(env, pv)) + ".receipt.json").is_file()     # and where it is looked for
    assert Path(str(grid_path(env, pv)) + ".cell1.json").is_file()                      # the cell receipt was kept too (Opus R2 m-B)
    st, why = pvm.grid_status_for_choice(open_archive(env), pv["event_id"])
    assert st == "PASS", (st, why)                                                      # an honest grid with all its receipts is a PASS, not a WARN
    assert tty(env, "select", "vid", "jump", "--why", "only one available", typed="1").code == EXIT_OK
    p = env.work / "bind.json"
    r = env.run("stage", "bind", "--video", "vid", "--slot", "jump", "--out", env.work / "bound", "--no-blend", "--json", p)
    ar39 = [g for g in json.loads(p.read_text(encoding="utf-8"))["gates"] if g["id"] == "AR39"][0]
    assert r.code == EXIT_OK and ar39["status"] == "PASS", (r, ar39)
    r = env.run("export", mid, "--blender", "--for-video", "vid", "--slot", "jump", "--out", env.work / "s.blend", "--timeout", "600")
    assert r.code == EXIT_OK, r
    # a grid that was moved away is NOTM, never a pass
    moved = grid_path(env, pv)
    moved.rename(str(moved) + ".moved")
    assert pvm.grid_status_for_choice(open_archive(env), pv["event_id"])[0] == "NOTM"
