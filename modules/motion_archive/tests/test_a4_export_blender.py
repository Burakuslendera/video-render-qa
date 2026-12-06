"""A4 acceptance tests that run a real Blender (headless, factory settings): ``export --blender``.

Needs ``RENDER_QA_BLENDER`` (Blender 5.x) and ``MJBX_BLENDER_BIN`` (``cargo build -p mjbx-blender``) and MuJoCo.
Without a configured Blender the module is skipped (visibly). A Blender that is configured but unusable fails.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")
_CONFIGURED = os.environ.get("RENDER_QA_BLENDER") or os.environ.get("PHYSANIM_BLENDER")
if not _CONFIGURED:
    pytest.skip("no Blender configured (set RENDER_QA_BLENDER)", allow_module_level=True)
if not (os.environ.get("MJBX_BLENDER_BIN") and Path(os.environ["MJBX_BLENDER_BIN"]).is_file()):
    pytest.fail("a Blender is configured but MJBX_BLENDER_BIN does not name the mjbx-blender executable",
                pytrace=False)

import a4_synth as S  # noqa: E402
from conftest import gate, make_env, open_archive  # noqa: E402
from motion_archive import cli, exportcmd  # noqa: E402
from motion_archive.errors import EXIT_FAIL, EXIT_IO, EXIT_LOCK, EXIT_OK, EXIT_USAGE  # noqa: E402

RATES = ["30000/1001", "30/1", "24000/1001"]


@pytest.fixture(autouse=True)
def _faults(monkeypatch):
    monkeypatch.setenv(exportcmd.FAULT_ENV, "1")
    monkeypatch.delenv("RENDER_QA_GPU_LOCK", raising=False)
    monkeypatch.delenv("STUDIO_GPU_LOCK_HELD", raising=False)


@pytest.fixture
def world(tmp_path):
    env = make_env(tmp_path)
    mid = S.add_entry(env, "ev", events=S.EVENTS)
    return env, mid, open_archive(env), tmp_path


def run(world, name="o.blend", **kw):
    env, mid, arc, tmp = world
    kw.setdefault("timeout", 200)
    return exportcmd.export_blender(arc, kw.pop("ref", mid), tmp / name, **kw)


def show(res):
    return "; ".join(f"{g['id']} {g['status']} {g['value']} {json.dumps(g['detail'])[:400]}" for g in res.doc["gates"])


def statuses(res):
    return {g["id"]: g["status"] for g in res.doc["gates"]}


# ------------------------------------------------------------------------------------------ A4.1 / A4.2
@pytest.mark.parametrize("rate", RATES)
def test_a4_01_three_rates_pass_or_skip(world, rate):
    """Every rate: AR20-AR31 PASS or SKIP, exit 0, the .blend and its receipt exist."""
    r = run(world, fps=rate)
    st = statuses(r)
    assert r.exit_code == EXIT_OK, show(r)
    assert set(st.values()) <= {"PASS", "SKIP"}, st
    assert {"AR20", "AR21", "AR22", "AR23", "AR24", "AR25", "AR26", "AR27", "AR28", "AR29", "AR31"} <= set(st)
    assert (world[3] / "o.blend").stat().st_size > 0 and r.receipt_path.is_file()
    assert gate(r.doc, "AR21")["value"] == rate
    assert gate(r.doc, "AR26")["detail"]["expected"] == 2


def test_a4_02_fps_base_read_back_is_the_fraction(world):
    """fps=30 with fps_base=1.0010000467300415 reads back as 30000/1001 (Blender stores fps_base as float32)."""
    r = run(world, fps="30000/1001")
    assert gate(r.doc, "AR21")["status"] == "PASS"
    fin = json.loads((world[3] / "o.blend.receipt.json").read_text(encoding="utf-8"))
    assert gate(fin, "AR27")["detail"]["fps"] == {"num": 30000, "den": 1001}


# ------------------------------------------------------------------------------------------ mutations
def test_a4_03_fps_base_mutation(world):
    r = run(world, faults={"post": {"fps_base": 1.0}})
    assert r.exit_code == EXIT_FAIL
    assert gate(r.doc, "AR21")["status"] == "FAIL" and gate(r.doc, "AR28")["status"] == "FAIL"
    assert not (world[3] / "o.blend").exists() and gate(r.doc, "AR27")["status"] == "NOTM"


def test_a4_04_materials_and_foreign_ids(world):
    r = run(world, materials="rgba")                         # the mutant: a rig built with materials
    assert gate(r.doc, "AR24")["status"] == "FAIL" and gate(r.doc, "AR24")["detail"]["outside_whitelist"]["materials"] > 0
    assert not (world[3] / "o.blend").exists()
    r = run(world, name="p.blend", faults={"post": {"extra_id": "light"}})
    assert gate(r.doc, "AR24")["status"] == "FAIL" and gate(r.doc, "AR24")["detail"]["outside_whitelist"] == {"lights": 1}
    r = run(world, name="q.blend", faults={"post": {"extra_id": "world"}})
    assert gate(r.doc, "AR24")["detail"]["outside_whitelist"] == {"worlds": 1}


def test_a4_05_missing_joint_and_dropped_frame(world):
    r = run(world, faults={"post": {"drop_bone": "knee_r"}})
    g = gate(r.doc, "AR25")
    assert g["status"] == "FAIL" and g["detail"]["bad"][0]["missing"] == ["knee_r"]
    r = run(world, name="x.blend", faults={"post": {"extra_bone": "stowaway"}})
    assert gate(r.doc, "AR25")["detail"]["bad"][0]["extra"] == ["stowaway"]
    r = run(world, name="y.blend", faults={"post": {"frame_end_delta": -1}})
    assert gate(r.doc, "AR22")["status"] == "FAIL" and r.exit_code == EXIT_FAIL
    r = run(world, name="z.blend", faults={"drop_key": {"bone": "knee_r", "key": 3}})
    assert gate(r.doc, "AR22")["status"] == "FAIL"           # a curve with one key less
    r = run(world, name="w.blend", faults={"post": {"drop_marker": True}})
    assert gate(r.doc, "AR26")["status"] == "FAIL"


def test_a4_06_noise_on_the_keys(world):
    r = run(world, faults={"noise": {"amplitude": 1e-3}})
    g = gate(r.doc, "AR23")
    assert g["status"] == "FAIL" and g["detail"]["post_eps32"] > exportcmd.ULP_BUDGET
    assert gate(r.doc, "AR29")["status"] == "FAIL"           # the read-back clip no longer matches the intent


def test_a4_07_value_outside_the_joint_range(tmp_path, world):
    """M5: a hinge value outside the joint range. (a) pushed in Blender after keying: the constraint clamps, so AR31
    FAILs by two independent measures (export_clip counts clamped samples; the pose after the constraint differs
    from ``matrix_basis``) and AR23 shows the difference. (b) in the source motion itself: AR31 FAILs from the
    rig ranges (the importer clamps, so Blender never holds the value) and AR29 FAILs against the intent."""
    r = run(world, faults={"push": {"bone": "knee_r", "key": 3, "delta": 2.5}})
    d31 = gate(r.doc, "AR31")
    assert r.exit_code == EXIT_FAIL and d31["status"] == "FAIL"
    assert sum(next(iter(d31["detail"]["clamped"].values())).values()) > 0
    assert d31["detail"]["pose_after_constraint_vs_matrix_basis_eps32"] > 1000
    assert gate(r.doc, "AR23")["status"] == "FAIL"
    assert not (world[3] / "o.blend").exists()
    (tmp_path / "second").mkdir()
    env = make_env(tmp_path / "second")
    mid = S.add_entry(env, "over", knee_over=0.4)
    r = exportcmd.export_blender(open_archive(env), mid, tmp_path / "o2.blend", timeout=200)
    assert r.exit_code == EXIT_FAIL and gate(r.doc, "AR31")["status"] == "FAIL"
    assert gate(r.doc, "AR31")["detail"]["source_out_of_range"] and gate(r.doc, "AR29")["status"] == "FAIL"


def test_a4_08_empty_event_list_is_skip(tmp_path):
    env = make_env(tmp_path)
    mid = S.add_entry(env, "noev")
    r = exportcmd.export_blender(open_archive(env), mid, tmp_path / "o.blend", timeout=200)
    assert r.exit_code == EXIT_OK and gate(r.doc, "AR26")["status"] == "SKIP"


# ------------------------------------------------------------------------------------------ lock, process
def test_a4_10_one_process_one_lock(world, monkeypatch, tmp_path):
    """Exactly one Blender process in the whole export (sampled from the process tree) and one lock acquisition."""
    import psutil
    lockdir = tmp_path / "gpulock"
    acq = []
    real = exportcmd.__dict__.get("gpu_lock")
    from render_qa import gpu_lock as gl
    orig = gl.gpu_lock

    def counting(*a, **kw):
        acq.append(1)
        return orig(*a, **kw)
    monkeypatch.setattr(gl, "gpu_lock", counting)
    seen: set[int] = set()
    stop = threading.Event()

    def sample():
        me = psutil.Process()
        while not stop.is_set():
            try:
                for ch in me.children(recursive=True):
                    try:
                        if ch.exe().lower() == os.path.normcase(os.environ["RENDER_QA_BLENDER"]).lower():
                            seen.add(ch.pid)
                    except psutil.Error:
                        pass
            except psutil.Error:
                pass
            time.sleep(0.02)
    th = threading.Thread(target=sample, daemon=True)
    th.start()
    try:
        r = run(world, lock=str(lockdir))
    finally:
        stop.set()
        th.join()
    assert r.exit_code == EXIT_OK, show(r)
    assert len(seen) == 1, seen
    assert len(acq) == 1 and r.lock_acquisitions == 1 and r.blender_runs == 1 and r.lock_mode == "held"
    assert gate(r.doc, "AR20")["detail"]["lock"] == {"mode": "held", "acquisitions": 1}
    assert not lockdir.exists()                              # released


def test_a4_09_nested_lock_and_busy_lock(world, tmp_path, monkeypatch):
    from render_qa import gpu_lock as gl
    from render_qa.gpu_lock import HELD_ENV, gpu_lock
    lockdir = tmp_path / "gpulock"
    env, mid, arc, _ = world
    # What the export asks of the lock, and what the lock itself measures (not the wall clock of Python and ffmpeg
    # start-ups, which takes 2.1 s on a quiet machine and 3.5-9 s on a loaded one): --lock-max-wait 2 must reach the
    # lock as max_s == 2.0 and the wait inside the lock must end near 2 s (the step is wait_s <= 1 s).
    seen: list = []
    real_lock = gl.gpu_lock

    def spy(*a, **k):
        cm = real_lock(*a, **k)
        rec = {"kw": dict(k), "entered_after": None}
        seen.append(rec)

        class Timed:
            def __enter__(self):
                t = time.monotonic()
                try:
                    return cm.__enter__()
                finally:
                    rec["entered_after"] = time.monotonic() - t

            def __exit__(self, *exc):
                return cm.__exit__(*exc)
        return Timed()

    # busy: another holder (this process), no inheritance -> --lock-max-wait 2 -> exit 75 and Blender never started
    with gpu_lock("someone else", wait_s=0.2, max_s=5, lock=lockdir):
        monkeypatch.setattr(gl, "gpu_lock", spy)
        t0 = time.monotonic()
        argv = ["--archive", str(env.base), "export", mid, "--blender", "--out", str(tmp_path / "b.blend"),
                "--lock", str(lockdir), "--lock-max-wait", "2"]
        code = cli.main(argv)
        waited = time.monotonic() - t0
        monkeypatch.setattr(gl, "gpu_lock", real_lock)
        assert code == EXIT_LOCK
        assert len(seen) == 1 and seen[0]["kw"]["max_s"] == 2.0, seen              # --lock-max-wait reached the lock
        assert 1.5 < seen[0]["entered_after"] < 4.0, seen                           # the wait inside the lock: ~2 s, plus one step
        assert waited < 60, waited                                                  # sanity cap against a hang only
        assert not (tmp_path / "b.blend").exists()
    # nested: a holder whose child runs the export: no waiting (< 5 s of lock handling), mode inherited
    with gpu_lock("holder", wait_s=0.2, max_s=5, lock=lockdir) as lk:
        nonce = "abc123def456"
        from render_qa import gpu_lock as gl
        owner = gl.read_lock_owner(lockdir)
        owner = dict(owner, owner=f"holder [{nonce}]")
        lk.record = owner
        gl._write_owner(lockdir, owner)
        e = dict(os.environ)
        e[HELD_ENV] = f"{os.path.abspath(lockdir)}|{nonce}"
        e["RENDER_QA_GPU_LOCK"] = str(lockdir)
        e["PYTHONPATH"] = os.pathsep.join([e.get("PYTHONPATH", ""), str(S.REPO / "modules" / "physanim" / "src")])
        t0 = time.monotonic()
        p = subprocess.run([sys.executable, "-m", "motion_archive", "--archive", str(env.base), "export", mid, "--blender",
                            "--out", str(tmp_path / "n.blend"), "--lock-max-wait", "5", "--json", str(tmp_path / "n.json")],
                           capture_output=True, text=True, env=e, timeout=240)
        assert p.returncode == 0, p.stderr[-800:] + p.stdout[-800:]
        doc = json.loads((tmp_path / "n.json").read_text(encoding="utf-8"))
        assert gate(doc, "AR20")["detail"]["lock"] == {"mode": "inherited", "acquisitions": 0}
        assert gate(doc, "AR27")["detail"]["lock_wait_s"] < 5.0           # no waiting on the parent's lock
        assert (tmp_path / "n.blend").exists()


def test_a4_lock_modes_off_and_configured_failure(world, tmp_path):
    r = run(world)
    assert r.lock_mode == "off" and r.lock_acquisitions == 0 and r.exit_code == EXIT_OK
    bad = tmp_path / "afile"
    bad.write_text("x")
    code = cli.main(["--archive", str(world[0].base), "export", world[1], "--blender", "--out", str(tmp_path / "c.blend"),
                     "--lock", str(bad)])
    assert code == EXIT_IO and not (tmp_path / "c.blend").exists()


def test_a4_11_blender_missing_and_timeout(world, tmp_path, monkeypatch):
    env, mid, arc, _ = world
    code = cli.main(["--archive", str(env.base), "export", mid, "--blender", "--out", str(tmp_path / "m.blend"),
                     "--blender-exe", str(tmp_path / "no_such_blender.exe")])
    assert code == EXIT_IO
    monkeypatch.delenv("RENDER_QA_BLENDER")
    monkeypatch.delenv("PHYSANIM_BLENDER", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path))
    code = cli.main(["--archive", str(env.base), "export", mid, "--blender", "--out", str(tmp_path / "m.blend")])
    assert code == EXIT_IO


def test_a4_11b_timeout_is_not_measured_and_the_tree_is_dead(world, tmp_path):
    import psutil
    r = run(world, timeout=0.4, work_dir=tmp_path / "wk", keep_work=True)
    assert r.exit_code == EXIT_FAIL
    assert gate(r.doc, "AR20")["status"] == "NOTM" and gate(r.doc, "AR29")["status"] == "NOTM"
    assert not (tmp_path / "o.blend").exists()
    tag = str(tmp_path / "wk")
    alive = []
    for p in psutil.process_iter(["name", "cmdline"]):
        try:
            if "blender" in (p.info["name"] or "").lower() and any(tag in (c or "") for c in p.info["cmdline"] or []):
                alive.append(p.pid)
        except psutil.Error:
            pass
    assert alive == []


# ------------------------------------------------------------------------------------------ receipt
def test_a4_12_receipt_is_reproducible(world, tmp_path):
    a = run(world, name="a.blend")
    b = run(world, name="b.blend")
    ra, rb = gate(a.doc, "AR27")["detail"], gate(b.doc, "AR27")["detail"]
    assert ra["readback_sha256"] == rb["readback_sha256"] and len(ra["readback_sha256"]) >= 10
    assert ra["scripts"] == rb["scripts"]
    sc = exportcmd.blender_scripts_dir()
    for k, f in exportcmd.SCRIPT_FILES.items():
        assert ra["scripts"][k] == hashlib.sha256((sc / f).read_bytes()).hexdigest()
    # A6 ships render_preview.py, so its hash is now recorded (it was the A4 placeholder None)
    assert ra["scripts"]["render_preview"] == hashlib.sha256((sc / "render_preview.py").read_bytes()).hexdigest()
    assert ra["blend_sha256"] == hashlib.sha256((tmp_path / "a.blend").read_bytes()).hexdigest()
    head = subprocess.run(["git", "-C", str(Path(__file__).parent), "rev-parse", "HEAD"], capture_output=True,
                          text=True).stdout.strip()
    assert ra["engine"]["commit"] == head and isinstance(ra["engine"]["dirty"], bool)
    assert ra["resample"] and ra["bound"] == "unbound" and ra["blender_version"].startswith("5.")
    assert gate(a.doc, "AR27")["status"] == "PASS"


# ------------------------------------------------------------------------------------------ take
def _make_take(tmp_path):
    from motion_archive import ids
    from motion_archive.addcmd import AddRequest, add_motion
    env = make_env(tmp_path)
    arc = open_archive(env)
    take_bytes = b"synthetic take payload"
    with arc.lock():
        sha = arc.store.put(take_bytes, "npz", label="take", lint=False)
        tid = ids.take_id(sha[7:])
        arc.append("add", {"entry": _take_entry(arc, tid, sha)})
    kids = []
    for lab, amp in (("A", 1.0), ("B", 0.6)):
        d = S.make_files(env, "t" + lab, amp=amp, events=S.EVENTS)
        orig = arc.prepare

        def prep(kind, fields, _o=orig, _lab=lab):
            if kind == "add":
                fields = {"entry": {**fields["entry"], "take": {"id": tid, "label": _lab}}}
            return _o(kind, fields)
        arc.prepare = prep
        req = AddRequest(l1=d / "clip.npz", model=d / "model.xml", l0=d / "l0.json", provenance=d / "prov.json",
                         rig=d / "rig.json", events=d / "events.json")
        kids.append(add_motion(arc, req).entry_id)
        arc.prepare = orig
    return env, arc, tid


def test_a4_13_take_two_characters_and_a_ball(tmp_path):
    env, arc, tid = _make_take(tmp_path)
    r = exportcmd.export_blender(arc, tid, tmp_path / "take.blend", timeout=200)
    assert r.exit_code == EXIT_OK, show(r)
    g = gate(r.doc, "AR25")["detail"]
    assert g["characters"] == 2 and g["ball"] is True
    assert gate(r.doc, "AR26")["detail"]["expected"] == 4
    det = gate(r.doc, "AR27")["detail"]
    assert det["characters"] == ["A", "B"] and "ball" in det
    assert set(det["observations"]) == {"A", "B"} and all(v["obs_id"] and v["entry_id"] for v in det["observations"].values())
    assert gate(r.doc, "AR23")["detail"]["assembled_file_measured"] is True
    assert gate(r.doc, "AR24")["status"] == "PASS"


def _take_entry(arc, tid, sha):
    from motion_archive.l1 import DIGEST_REV  # noqa: F401
    import a4_synth
    return {"id": tid, "kind": "take", "title": tid, "aliases": [], "tags": [], "parents": [],
            "layers": {"L1take": {"object": sha, "format": "synthetic-take"}},
            "provenance": a4_synth.synth.provenance(), "gates": {}, "quality_at_add": "preliminary",
            "default_fps": {"num": 30000, "den": 1001}, "group": "new", "objects": "stored"}


# ------------------------------------------------------------------------------------------ observations, binding
def test_a4_14_observations_that_disagree_need_obs(tmp_path):
    env = make_env(tmp_path)
    d = S.make_files(env, "same")
    assert env.run(*S.add_args(d, rig=False)).code == 0           # observation 1: no stored rig
    r2 = env.run(*S.add_args(d, rig=True))                        # observation 2: with a rig -> L2 differs
    assert r2.code == 0
    mid = r2.out.split()[-1]
    arc = open_archive(env)
    with pytest.raises(Exception) as ei:
        exportcmd.export_blender(arc, mid, tmp_path / "o.blend")
    assert getattr(ei.value, "code", None) == EXIT_USAGE
    assert cli.main(["--archive", str(env.base), "export", mid, "--blender", "--out", str(tmp_path / "o.blend")]) == EXIT_USAGE
    allobs = arc.fold().entries[mid].observations
    with_rig = [o["event_id"] for o in allobs if o["entry"]["layers"].get("L2")]
    no_rig = [o["event_id"] for o in allobs if not o["entry"]["layers"].get("L2")]
    assert len(with_rig) == 1 and len(no_rig) == 1
    obs = [no_rig[0], with_rig[0]]
    r = exportcmd.export_blender(arc, mid, tmp_path / "o.blend", obs=obs[1][:12], timeout=200)
    assert r.exit_code == EXIT_OK and gate(r.doc, "AR17")["status"] == "PASS"
    r = exportcmd.export_blender(arc, mid, tmp_path / "o2.blend", obs=obs[0][:12], timeout=200)   # derived rig
    assert r.exit_code == EXIT_OK
    assert gate(r.doc, "AR27")["detail"]["rig_derived"] == {mid: True}


def test_a4_15_for_video_needs_a_recorded_select(tmp_path):
    from conftest import TERMINAL, select_fields
    env = make_env(tmp_path)
    mids = [S.add_entry(env, f"v{i}", amp=1.0 - 0.2 * i) for i in range(2)]
    arc = open_archive(env)
    h = "a" * 64
    with arc.lock():
        pv = arc.append("preview", {"order_verified": True, "video": "vid", "slot": "slot1", "candidates": mids, "grid_sha256": h,
                                    "camera_sha256": h, "display_offsets": {}, "export_receipts": [h],
                                    "render_receipt_sha256": h})
    r = exportcmd.export_blender(arc, mids[0], tmp_path / "o.blend", for_video="vid", slot="slot1", timeout=200)
    assert r.exit_code == EXIT_FAIL and gate(r.doc, "AR39")["status"] == "FAIL" and r.blender_runs == 0
    assert not (tmp_path / "o.blend").exists()
    with arc.lock():
        sel = arc.append("select", select_fields(pv, mids[0], [mids[1]], TERMINAL("1")))
    r = exportcmd.export_blender(arc, mids[0], tmp_path / "o.blend", for_video="vid", slot="slot1", timeout=200)
    assert r.exit_code == EXIT_OK and gate(r.doc, "AR39")["status"] == "PASS"
    assert gate(r.doc, "AR27")["detail"]["bound"] == {"video": "vid", "slot": "slot1", "select_event": sel["event_id"]}
    r = exportcmd.export_blender(arc, mids[1], tmp_path / "o3.blend", for_video="vid", slot="slot1", timeout=200)
    assert r.exit_code == EXIT_FAIL and gate(r.doc, "AR39")["status"] == "FAIL"        # the rejected one is not bound
    r = exportcmd.export_blender(arc, mids[0], tmp_path / "o4.blend", timeout=200)
    assert gate(r.doc, "AR27")["detail"]["bound"] == "unbound"
    # a choice recorded for ANOTHER slot of the same video does not bind this slot (audit mutant X08)
    with arc.lock():
        pv2 = arc.append("preview", {"order_verified": True, "video": "vid", "slot": "slot2", "candidates": mids, "grid_sha256": h,
                                     "camera_sha256": h, "display_offsets": {}, "export_receipts": [h],
                                     "render_receipt_sha256": h})
        arc.append("select", {**select_fields(pv2, mids[1], [mids[0]], TERMINAL("2")), "slot": "slot2"})
    r = exportcmd.export_blender(arc, mids[1], tmp_path / "o6.blend", for_video="vid", slot="slot1", timeout=200)
    assert r.exit_code == EXIT_FAIL and gate(r.doc, "AR39")["status"] == "FAIL"
    r = exportcmd.export_blender(arc, mids[1], tmp_path / "o7.blend", for_video="vid", slot="slot2", timeout=200)
    d39 = gate(r.doc, "AR39")
    assert r.exit_code == EXIT_OK and d39["status"] == "PASS" and "no signature" in d39["detail"]["authenticity"]
    with pytest.raises(Exception) as ei:
        exportcmd.export_blender(arc, mids[0], tmp_path / "o5.blend", for_video="vid")
    assert getattr(ei.value, "code", None) == EXIT_USAGE


def test_a4_cli_and_existing_target(world, tmp_path):
    """The command line end to end; an earlier output of the same name is not left looking current on failure."""
    env, mid, arc, _ = world
    out = tmp_path / "cli.blend"
    code = cli.main(["--archive", str(env.base), "export", mid, "--blender", "--out", str(out), "--fps", "30",
                     "--json", str(tmp_path / "cli.json")])
    assert code == EXIT_OK and out.is_file()
    first = out.read_bytes()
    r = run(world, name="cli.blend", faults={"post": {"fps_base": 1.0}})
    assert r.exit_code == EXIT_FAIL and not out.exists() and Path(str(out) + ".stale").read_bytes() == first


def test_a4_not_measured_gate_blocks_the_output(world, monkeypatch):
    """A gate that stays NOT MEASURED after a good Blender run must not let the file be placed (never a silent pass)."""
    real = exportcmd.evaluate

    def downgraded(*a, **k):
        gates, rb = real(*a, **k)
        for g in gates:
            if g["id"] == "AR29":
                g["status"], g["detail"] = "NOTM", {"message": "forced for the test"}
        return gates, rb

    monkeypatch.setattr(exportcmd, "evaluate", downgraded)
    r = run(world, name="blocked.blend")
    assert r.exit_code == EXIT_FAIL and not (world[3] / "blocked.blend").exists()
    assert gate(r.doc, "AR27")["status"] == "NOTM" and gate(r.doc, "AR29")["status"] == "NOTM"


# ------------------------------------------------------------------------------------------ audit round 1
def test_a4_take_assembled_file_is_measured(tmp_path):
    """The file that is delivered is measured again after the merge: wiping the animation in the merge (audit
    mutant X12) or breaking the scene rate of the merged scene is caught, and no output is placed."""
    env, arc, tid = _make_take(tmp_path)
    r = exportcmd.export_blender(arc, tid, tmp_path / "t1.blend", timeout=200, faults={"assembled": {"clear_anim": True}})
    d23 = gate(r.doc, "AR23")
    assert r.exit_code == EXIT_FAIL and d23["status"] == "FAIL" and d23["detail"]["assembled_file_missing"] == ["A", "B"]
    assert not (tmp_path / "t1.blend").exists()
    r = exportcmd.export_blender(arc, tid, tmp_path / "t2.blend", timeout=200, faults={"assembled": {"fps_base": 1.0}})
    assert r.exit_code == EXIT_FAIL and gate(r.doc, "AR21")["status"] == "FAIL"
    assert any(b["label"] == "(take scene)" for b in gate(r.doc, "AR21")["detail"]["bad"])


def test_a4_09_constraint_narrowed_after_keying_is_seen_by_the_delta_alone(world):
    """M09: keys stay in range, export_clip clamps nothing, the source is in range; only the pose after the Limit
    Rotation constraint differs from matrix_basis."""
    r = run(world, faults={"narrow": {"bone": "knee_r", "max_x": 0.8982}})
    d31 = gate(r.doc, "AR31")
    assert d31["status"] == "FAIL" and r.exit_code == EXIT_FAIL
    assert not d31["detail"]["clamped"] and not d31["detail"]["source_out_of_range"]
    assert d31["detail"]["pose_after_constraint_vs_matrix_basis_eps32"] > 1000
    assert not (world[3] / "o.blend").exists()


def test_a4_readback_hashes_follow_the_motion(world):
    """The receipt hashes are of the read-back arrays: a different motion gives different hashes."""
    env, mid, arc, tmp = world
    mid2 = S.add_entry(env, "other", amp=0.5)
    a = run(world, name="h1.blend")
    b = exportcmd.export_blender(open_archive(env), mid2, tmp / "h2.blend", timeout=200)
    ha, hb = gate(a.doc, "AR27")["detail"]["readback_sha256"], gate(b.doc, "AR27")["detail"]["readback_sha256"]
    assert set(ha) == set(hb) and any(ha[k] != hb[k] for k in ha)
