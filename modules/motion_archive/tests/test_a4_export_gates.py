"""A4 tests that need no Blender: the gate logic on fabricated measurements, the rev 1 intermediate file,
object and usage failures, the lock modes and the process/lock count with a stand-in Blender."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")

import a4_synth as S  # noqa: E402
from conftest import gate, make_env, open_archive  # noqa: E402
from motion_archive import cli, exportcmd, intermediate  # noqa: E402
from motion_archive.errors import EXIT_FAIL, EXIT_IO, EXIT_LOCK, EXIT_OK, EXIT_USAGE  # noqa: E402
from motion_archive.timebase import Fps  # noqa: E402

FPS = Fps.parse("30000/1001")


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for k in ("RENDER_QA_GPU_LOCK", "STUDIO_GPU_LOCK_HELD", exportcmd.FAULT_ENV):
        monkeypatch.delenv(k, raising=False)


# ------------------------------------------------------------------------------------------ fabricated measurements
def good_meas(n=18, labels=("m_x",), hinges=("a", "b"), take=False):
    fps_base = float(np.float32(1 * 1001 / 1000 * 1.0)) if False else float(np.float32(30 * 1001 / 30000))
    scene = {"fps": 30, "fps_base": fps_base, "frame_start": 0, "frame_end": n - 1}
    chars = []
    arms = []
    for lab in labels:
        chars.append({"label": lab, "plan": {"frames": n}, "snapshot": {"scene": dict(scene)},
                      "pose": {"fcurve": {"max_ulp": 0.5, "max_abs": 1e-8}, "basis": {"max_eps32": 0.4},
                               "post": {"max_eps32": 1.9, "worst": None}, "clamp": {"max_eps32": 0.1},
                               "key_counts": {"min": n, "max": n}},
                      "export": {"samples": n, "finish": [], "transfer": []}})
        arms.append({"object": lab + ".rig", "label": lab, "bones": sorted(["root", *hinges])})
    final = {"scene": dict(scene), "markers": [{"name": "takeoff", "frame": 3}],
             "ids": {"armatures": len(labels), "objects": 5, "meshes": 3, "actions": 1, "collections": 0, "scenes": 1,
                     "screens": 11, "workspaces": 11, "window_managers": 1, "materials": 0, "lights": 0, "all_ids": 40},
             "armatures": arms, "has_ball": take}
    return {"blender": "5.3.0", "characters": chars, "final": final}


def preps(labels=("m_x",), hinges=("a", "b"), n=18, events=1, clamped=None):
    return [{"label": lab, "dir": Path("nowhere"), "n": n, "hinges": list(hinges), "events_total": events,
             "events_dropped": 0, "markers": [{"name": "takeoff", "frame": 3}] if events else [],
             "source_out_of_range": clamped or {}, "site": None, "model_path": Path("x"), "qpos": np.zeros((n, 3))}
            for lab in labels]


def ev(meas, p=None, **kw):
    kw.setdefault("rc", 0)
    kw.setdefault("timed_out", False)
    kw.setdefault("stderr", "")
    kw.setdefault("take", False)
    # no read-back clips on disk: AR29 and AR31 are NOTM here, never PASS
    g, rb = exportcmd.evaluate(meas, p or preps(), FPS, **kw)
    return {x["id"]: x for x in g}


def test_fabricated_good_measurement_passes_every_blender_gate_it_can_measure():
    g = ev(good_meas())
    for k in ("AR20", "AR21", "AR22", "AR23", "AR24", "AR25", "AR26", "AR28"):
        assert g[k]["status"] == "PASS", (k, g[k])
    assert g["AR29"]["status"] == "NOTM" and g["AR31"]["status"] == "NOTM"      # no read-back clip: not a pass


@pytest.mark.parametrize("mutate,gid", [
    (lambda m: m["final"]["ids"].update(lights=1), "AR24"),
    (lambda m: m["final"]["ids"].update(materials=2), "AR24"),
    (lambda m: m["final"]["ids"].update(images=1), "AR24"),
    (lambda m: m["final"]["ids"].update(node_groups=1), "AR24"),
    (lambda m: m["final"]["ids"].update(worlds=1), "AR24"),
    (lambda m: m["final"]["ids"].update(textures=1), "AR24"),
    (lambda m: m["final"]["armatures"][0]["bones"].remove("a"), "AR25"),
    (lambda m: m["final"]["armatures"][0]["bones"].append("zz"), "AR25"),
    (lambda m: m["final"]["armatures"].pop(), "AR25"),
    (lambda m: m["final"]["markers"].clear(), "AR26"),
    (lambda m: m["final"]["markers"].append({"name": "x", "frame": 9}), "AR26"),
    (lambda m: m["final"]["markers"][0].update(frame=4), "AR26"),
    (lambda m: m["characters"][0]["snapshot"]["scene"].update(fps_base=1.0), "AR21"),
    (lambda m: m["characters"][0]["snapshot"]["scene"].update(fps=24), "AR21"),
    (lambda m: m["characters"][0]["snapshot"]["scene"].update(frame_end=16), "AR22"),
    (lambda m: m["characters"][0]["pose"]["key_counts"].update(min=17), "AR22"),
    (lambda m: m["characters"][0]["export"].update(samples=17), "AR22"),
    (lambda m: m["characters"][0]["pose"]["fcurve"].update(max_ulp=4.5), "AR23"),
    (lambda m: m["characters"][0]["pose"]["basis"].update(max_eps32=9.0), "AR23"),
    (lambda m: m["characters"][0]["pose"]["post"].update(max_eps32=500.0), "AR23"),
    (lambda m: m["characters"][0]["snapshot"]["scene"].update(fps_base=1.0, fps=30), "AR28"),
])
def test_gate_mutations_fail(mutate, gid):
    m = good_meas()
    mutate(m)
    assert ev(m)[gid]["status"] == "FAIL"


def test_gate_boundaries_are_inclusive_at_the_budget():
    m = good_meas()
    m["characters"][0]["pose"]["fcurve"]["max_ulp"] = exportcmd.ULP_BUDGET
    assert ev(m)["AR23"]["status"] == "PASS"
    m["characters"][0]["pose"]["fcurve"]["max_ulp"] = exportcmd.ULP_BUDGET + 1e-9
    assert ev(m)["AR23"]["status"] == "FAIL"


def test_events_gate_skip_pass_warn():
    assert ev(good_meas(), preps(events=0))["AR26"]["status"] == "SKIP"
    p = preps()
    p[0]["events_dropped"] = 1
    assert ev(good_meas(), p)["AR26"]["status"] == "WARN"


def test_blender_failure_and_timeout_are_not_passes():
    g = ev(None, rc=1, stderr="Traceback in " + "C" + ":" + chr(92) + "Users" + chr(92) + "someone" + chr(92) + "x.py line 3 \u00e9")
    assert g["AR20"]["status"] == "FAIL" and "someone" not in json.dumps(g["AR20"]) and "C:" not in json.dumps(g["AR20"])
    assert all(g[k]["status"] == "NOTM" for k in ("AR21", "AR22", "AR23", "AR24", "AR25", "AR26", "AR28", "AR29", "AR31"))
    g = ev(None, rc=None, timed_out=True)
    assert g["AR20"]["status"] == "NOTM" and all(v["status"] == "NOTM" for v in g.values())
    g = ev(None, rc=0)                                    # exit 0 but no measurements
    assert g["AR20"]["status"] == "FAIL"


def test_take_needs_a_ball_and_one_armature_per_character():
    m = good_meas(labels=("A", "B"), take=True)
    p = preps(labels=("A", "B"))
    for q in p:
        q["markers"] = []
        q["events_total"] = 0
    g = ev(m, p, take=True)
    assert g["AR25"]["status"] == "PASS" and g["AR25"]["detail"]["characters"] == 2
    m["final"]["has_ball"] = False
    assert ev(m, p, take=True)["AR25"]["status"] == "FAIL"


# ------------------------------------------------------------------------------------------ the rev 1 intermediate
def test_a4_16_intermediate_is_physanim_clip_rev1(tmp_path):
    from motion_archive.l1 import load_l1
    from motion_archive.timebase import resample
    from physanim.clip import load_clip, validate
    env = make_env(tmp_path)
    d = S.make_files(env, "i")
    info = load_l1(d / "clip.npz")
    rig = json.loads((d / "rig.json").read_text(encoding="utf-8"))
    for rate in ("30000/1001", "30", "24000/1001"):
        fps = Fps.parse(rate)
        rs = resample(info, fps)
        l, r, named = intermediate.foot_flags(rs.contact_flags, rs.contact_names, rs.frame_count)
        assert named and l.any() and r.any()
        arr = intermediate.build_arrays(rs, rig, flags=(l, r))
        intermediate.write(tmp_path / rate.replace("/", "_") / "c.npz", arr, name="c", site=None, markers=[])
        clip = load_clip(tmp_path / rate.replace("/", "_") / "c.npz")
        assert validate({k: v for k, v in clip.items() if not k.startswith("_")}) == []
        assert clip["_meta"]["rev"] == 1 and clip["_meta"]["format"] == "physanim-clip"
        assert float(clip["fps"]) == fps.num / fps.den and len(clip["t"]) == rs.frame_count
    assert not list((tmp_path).rglob("*.partial"))


def test_events_to_markers_exact_and_never_silent():
    ev = [{"kind": "a", "t_tick": 100}, {"kind": "b", "t_tick": 100 + 20}, {"kind": "c", "t_tick": 5000},
          {"kind": "d", "t_tick": 99}]
    marks, dropped = intermediate.events_to_markers(ev, 100, Fps.parse("30"), 10)
    assert [m["name"] for m in marks] == ["a", "b"] and marks[1]["frame"] == 1 and dropped == 2
    marks, dropped = intermediate.events_to_markers([{"kind": "n", "t_tick": 114}], 0, Fps.parse("30"), 10)
    assert marks == [{"frame": 6, "name": "n"}] and dropped == 0               # 5.7 frames rounds to 6, not floor 5


# ------------------------------------------------------------------------------------------ objects, usage, exit codes
def _tools(monkeypatch):
    monkeypatch.setenv("RENDER_QA_BLENDER", str(Path(__file__)))        # any existing file: never started below
    monkeypatch.setenv("MJBX_BLENDER_BIN", str(Path(__file__)))


def test_missing_pointer_deferred_objects(tmp_path, monkeypatch):
    _tools(monkeypatch)
    env = make_env(tmp_path)
    mid = S.add_entry(env, "o")
    arc = open_archive(env)
    d = arc.fold().entries[mid].latest["entry"]["layers"]
    l1 = arc.store.find_ref(d["L1"]["object"])
    saved = l1.read_bytes()
    out = tmp_path / "o.blend"
    # pointer (not pulled) -> AR05 NOTM, exit 1, nothing started
    l1.write_bytes(b"version https://git-lfs.github.com/spec/v1\noid sha256:" + b"0" * 64 + b"\nsize 123\n")
    r = exportcmd.export_blender(arc, mid, out)
    assert r.exit_code == EXIT_FAIL and gate(r.doc, "AR05")["status"] == "NOTM" and r.blender_runs == 0
    # changed content under the right name -> AR04 FAIL
    l1.write_bytes(saved + b"x")
    r = exportcmd.export_blender(arc, mid, out)
    assert gate(r.doc, "AR04")["status"] == "FAIL" and r.exit_code == EXIT_FAIL
    # missing -> AR04 FAIL
    l1.unlink()
    r = exportcmd.export_blender(arc, mid, out)
    assert gate(r.doc, "AR04")["status"] == "FAIL"
    assert not out.exists() and not list(tmp_path.glob("*.partial"))
    # deferred -> NOTM
    d2 = S.make_files(env, "d2", amp=0.5)
    assert env.run(*S.add_args(d2), "--deferred-objects", "--deferred-reason", "lfs budget").code == 0
    arc = open_archive(env)
    mid2 = [i for i in arc.fold().entries if i != mid][0]
    r = exportcmd.export_blender(arc, mid2, out)
    assert gate(r.doc, "AR04")["status"] == "NOTM" and r.exit_code == EXIT_FAIL


def test_usage_errors_exit_2(tmp_path, monkeypatch):
    _tools(monkeypatch)
    env = make_env(tmp_path)
    mid = S.add_entry(env, "u")
    base = ["--archive", str(env.base), "export", mid, "--blender", "--out", str(tmp_path / "o.blend")]
    assert cli.main(base + ["--fps", "29.97"]) == EXIT_USAGE            # a decimal rate is refused
    assert cli.main(base + ["--for-video", "v"]) == EXIT_USAGE          # needs --slot
    assert cli.main(base + ["--obs", "zzzz"]) == EXIT_USAGE
    assert cli.main(["--archive", str(env.base), "export", mid, "--out", str(tmp_path / "o.blend")]) == EXIT_USAGE
    assert cli.main(["--archive", str(env.base), "export", "m_" + "0" * 24, "--blender"]) == EXIT_FAIL     # no such entry
    assert cli.main(base + ["--for-video", "v", "--slot", "s"]) == EXIT_FAIL          # AR39: no recorded select
    with pytest.raises(Exception) as ei:
        exportcmd.export_blender(open_archive(env), mid, tmp_path / "o.blend", faults={"post": {}})
    assert getattr(ei.value, "code", None) == EXIT_USAGE                # faults need the environment switch


def test_tools_missing_exit_3(tmp_path, monkeypatch):
    env = make_env(tmp_path)
    mid = S.add_entry(env, "t")
    base = ["--archive", str(env.base), "export", mid, "--blender", "--out", str(tmp_path / "o.blend")]
    monkeypatch.setenv("RENDER_QA_BLENDER", str(tmp_path / "missing.exe"))
    monkeypatch.setenv("MJBX_BLENDER_BIN", str(Path(__file__)))
    assert cli.main(base) == EXIT_IO
    monkeypatch.setenv("RENDER_QA_BLENDER", str(Path(__file__)))
    monkeypatch.setenv("MJBX_BLENDER_BIN", str(tmp_path / "missing-bin.exe"))
    assert cli.main(base) == EXIT_IO
    monkeypatch.delenv("MJBX_BLENDER_BIN")
    assert cli.main(base) == EXIT_IO
    monkeypatch.setenv("MJBX_BLENDER_BIN", str(Path(__file__)))
    monkeypatch.setenv(exportcmd.SCRIPTS_ENV, str(tmp_path))
    assert cli.main(base) == EXIT_IO
    assert not (tmp_path / "o.blend").exists()


# ------------------------------------------------------------------------------------------ lock with a stand-in
class _Stub:
    """A Blender that fails at once (exit 1): the lock and the process count can be tested without a real run."""
    def __init__(self, observe=None):
        self.calls, self.observe, self.locks = 0, observe, []

    def __call__(self, args, **kw):
        from render_qa.blender_run import BlenderResult
        self.calls += 1
        self.locks.append(kw.get("lock"))
        if self.observe:
            self.observe()
        return BlenderResult(["stub"], 1, False, "", "boom", 0.0, {})


def test_lock_modes_with_a_stand_in(tmp_path, monkeypatch):
    from render_qa import blender_run
    _tools(monkeypatch)
    env = make_env(tmp_path)
    mid = S.add_entry(env, "l")
    arc = open_archive(env)
    stub = _Stub()
    monkeypatch.setattr(blender_run, "run_blender", stub)
    r = exportcmd.export_blender(arc, mid, tmp_path / "o.blend")                 # nothing configured: unlocked
    assert (r.lock_mode, r.lock_acquisitions, stub.calls, stub.locks[-1]) == ("off", 0, 1, None)
    lockdir = tmp_path / "gl"
    seen = []
    stub2 = _Stub(observe=lambda: seen.append((lockdir / "owner.json").is_file()))
    monkeypatch.setattr(blender_run, "run_blender", stub2)
    r = exportcmd.export_blender(arc, mid, tmp_path / "o.blend", lock=str(lockdir))      # opted in: held once
    assert (r.lock_mode, r.lock_acquisitions, stub2.calls, seen) == ("held", 1, 1, [True])
    assert stub2.locks[-1] is not None and not lockdir.exists()                  # run_blender got the lock, then released
    monkeypatch.setenv("RENDER_QA_GPU_LOCK", str(lockdir))                       # configured by the environment
    r = exportcmd.export_blender(arc, mid, tmp_path / "o.blend")
    assert r.lock_mode == "held" and r.blender_runs == 1
    assert gate(r.doc, "AR20")["status"] == "FAIL" and r.exit_code == EXIT_FAIL


def test_configured_lock_failures(tmp_path, monkeypatch):
    from render_qa import blender_run
    _tools(monkeypatch)
    env = make_env(tmp_path)
    mid = S.add_entry(env, "lf")
    stub = _Stub()
    monkeypatch.setattr(blender_run, "run_blender", stub)
    base = ["--archive", str(env.base), "export", mid, "--blender", "--out", str(tmp_path / "o.blend")]
    f = tmp_path / "afile"
    f.write_text("x")
    assert cli.main(base + ["--lock", str(f)]) == EXIT_IO and stub.calls == 0
    from render_qa.gpu_lock import gpu_lock
    held = tmp_path / "held"
    with gpu_lock("other", wait_s=0.1, max_s=3, lock=held):
        assert cli.main(base + ["--lock", str(held), "--lock-max-wait", "1"]) == EXIT_LOCK and stub.calls == 0


def test_inherited_lock_is_not_taken_again(tmp_path, monkeypatch):
    from render_qa import blender_run
    from render_qa import gpu_lock as gl
    _tools(monkeypatch)
    env = make_env(tmp_path)
    mid = S.add_entry(env, "inh")
    arc = open_archive(env)
    stub = _Stub()
    monkeypatch.setattr(blender_run, "run_blender", stub)
    lockdir = tmp_path / "gl"
    monkeypatch.setattr(gl, "held_by_ancestor", lambda lock=None, **k: True)
    r = exportcmd.export_blender(arc, mid, tmp_path / "o.blend", lock=str(lockdir))
    assert (r.lock_mode, r.lock_acquisitions, stub.locks[-1]) == ("inherited", 0, None)
    assert not lockdir.exists()


# ------------------------------------------------------------------------------------------ audit round 1
def test_array_hash_covers_the_bytes():
    import hashlib
    a = np.arange(6, dtype=np.float64).reshape(2, 3)
    b = a.copy()
    b[1, 2] += 1e-9
    assert exportcmd._array_sha(a) != exportcmd._array_sha(b)
    assert exportcmd._array_sha(a) == hashlib.sha256(f"{a.dtype.str}|{a.shape}|".encode("ascii") + a.tobytes()).hexdigest()


def test_sibling_process_with_a_copied_environment_does_not_inherit_the_lock(tmp_path, monkeypatch):
    """Audit mutant X04: a process that is not a descendant of the holder must wait for the lock, even when it has
    the holder's environment variable (a copied environment is not inheritance)."""
    import subprocess
    import sys
    from render_qa import blender_run
    from render_qa.gpu_lock import HELD_ENV
    _tools(monkeypatch)
    env = make_env(tmp_path)
    mid = S.add_entry(env, "sib")
    stub = _Stub()
    monkeypatch.setattr(blender_run, "run_blender", stub)
    lockdir = tmp_path / "gl"
    child = ("import sys\nimport render_qa.gpu_lock as gl\n"
             "nonce = 'abc123def456'\n"
             "with gl.gpu_lock('holder', wait_s=0.2, max_s=30, lock=sys.argv[1]) as lk:\n"
             "    o = dict(gl.read_lock_owner(__import__('pathlib').Path(sys.argv[1])), owner='holder [' + nonce + ']')\n"
             "    lk.record = o\n    gl._write_owner(__import__('pathlib').Path(sys.argv[1]), o)\n"
             "    print('ready', flush=True)\n    sys.stdin.read()\n")
    e = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
    p = subprocess.Popen([sys.executable, "-c", child, str(lockdir)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         text=True, env=e)
    try:
        assert p.stdout.readline().strip() == "ready"
        monkeypatch.setenv(HELD_ENV, f"{os.path.abspath(lockdir)}|abc123def456")
        code = cli.main(["--archive", str(env.base), "export", mid, "--blender", "--out", str(tmp_path / "o.blend"),
                         "--lock", str(lockdir), "--lock-max-wait", "1"])
        assert code == EXIT_LOCK and stub.calls == 0
    finally:
        p.stdin.close()
        p.wait(timeout=30)


def test_an_earlier_output_is_stale_on_every_failing_path(tmp_path, monkeypatch):
    _tools(monkeypatch)
    env = make_env(tmp_path)
    mid = S.add_entry(env, "st")
    out = tmp_path / "o.blend"

    def seed():
        out.write_bytes(b"old")
        Path(str(out) + ".stale").unlink(missing_ok=True)

    seed()                                                                  # AR39: no recorded choice
    assert cli.main(["--archive", str(env.base), "export", mid, "--blender", "--out", str(out), "--for-video", "v",
                     "--slot", "s"]) == EXIT_FAIL
    assert not out.exists() and Path(str(out) + ".stale").read_bytes() == b"old"
    seed()                                                                  # usage error
    assert cli.main(["--archive", str(env.base), "export", mid, "--blender", "--out", str(out), "--obs", "zzzz"]) == EXIT_USAGE
    assert not out.exists() and Path(str(out) + ".stale").is_file()
    seed()                                                                  # tool missing (exit 3)
    monkeypatch.setenv("RENDER_QA_BLENDER", str(tmp_path / "missing.exe"))
    assert cli.main(["--archive", str(env.base), "export", mid, "--blender", "--out", str(out)]) == EXIT_IO
    assert not out.exists() and Path(str(out) + ".stale").is_file()
