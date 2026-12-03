"""Package D7: adaptive key reduction (R11), the shutter-sample gate, the glTF preview and the Decimate comparison,
against a real Blender.

Needs RENDER_QA_BLENDER and MJBX_BLENDER_BIN (see conftest.py) and MuJoCo (toy model). The real-data tests also need
``MJBX_REAL_REC_ROOT`` (a folder of ``<name>/rec.npz`` + ``model.xml``) and ``mjbx`` next to ``mjbx-blender``;
without it they are skipped with that reason (a skip is not a pass). Numbers go to ``$D5_MEASURE_DIR``.

Rule under test: what was not measured is NOTM or an error, never a pass.
"""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from conftest import BRIDGE, PROBES, REPO, record

mujoco = pytest.importorskip("mujoco")
import toy_model  # noqa: E402
from helpers import pose_table  # noqa: E402
from physanim.clip import save_clip  # noqa: E402
from physanim.model import clip_from_qpos, dump_rig, load_model  # noqa: E402

if str(BRIDGE) not in sys.path:
    sys.path.insert(0, str(BRIDGE))
from mjbx_blender import bridge, transfer  # noqa: E402

TICKS_PER_FRAME = 20     # a 600 Hz clip on a 30 fps scene
FRAMES = 24


def _exe(name="mjbx-blender"):
    p = os.environ["MJBX_BLENDER_BIN"]
    return str(Path(p).with_name(name + (".exe" if os.name == "nt" else "")))


def _motion600(m, n=FRAMES * TICKS_PER_FRAME):
    """The toy motion of ``test_bridge`` at 600 Hz (the same 0.8 s, 20 ticks per scene frame)."""
    t = np.arange(n) / 600.0
    Q = pose_table(m, n, shoulder=np.linspace(-1.2, 1.4, n), spine=0.3 * np.sin(4 * t),
                   hip_pitch_r=0.5 * np.sin(5 * t), hip_roll_r=0.2 * t, knee_r=0.8 * t, ankle_l=-0.3 * t)
    Q[:, 0] = 0.4 * t
    Q[:, 2] += 0.05 * np.sin(6 * t)
    yaw = 1.5 * t
    Q[:, 3], Q[:, 4], Q[:, 6] = np.cos(yaw / 2), 0.05 * np.sin(yaw), np.sin(yaw / 2)
    Q[:, 3:7] /= np.linalg.norm(Q[:, 3:7], axis=1, keepdims=True)
    return Q


def _make600(tmp_path, *, contact_frame=None, fps=600.0):
    xml = toy_model.xml()
    m = load_model(xml)
    Q = _motion600(m)
    rig = tmp_path / "rig.json"
    desc = dump_rig(m, source="toy")
    rig.write_text(json.dumps(desc), encoding="utf-8")
    kw = {} if contact_frame is None else {"contact_frame": contact_frame}
    src, _ = save_clip(tmp_path / "in" / "probe.npz", clip_from_qpos(m, Q, fps, site="tip", **kw), {"site": "tip"})
    return m, desc, rig, src, Q


def _gates(path):
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    return {g["id"]: g for g in d["gates"]}


def _apply(bl, apply_script, rig, src, blend, *extra, check=True):
    return bl("-P", apply_script, "--", str(rig), str(src), str(blend), "--scene-fps", "30", *extra, check=check)


def _plan(rig, clip, out, *extra, mode="adaptive"):
    r = subprocess.run([_exe(), "plan", "--rig", str(rig), "--clip", str(clip), "--out-dir", str(out), "--scene-fps", "30",
                        "--mode", mode, "--overwrite", *extra], capture_output=True, text=True)
    return r, (json.loads(r.stdout) if r.stdout.strip() else None)


def _reduction(out):
    head = json.loads((Path(out) / "plan.json").read_text(encoding="utf-8"))
    return head, head["report"].get("reduction")


# --- the error-vs-keys curve ---------------------------------------------------------------------------------------

def test_error_vs_keys_curve_on_the_toy_rig(bl, tmp_path):
    _, _, rig, src, _ = _make600(tmp_path)
    rows = []
    for eps in (1.0, 0.5, 0.1, 0.05):
        r, doc = _plan(rig, src, tmp_path / f"p{eps}", "--eps-mm", str(eps))
        assert r.returncode == 0, r.stderr
        head, red = _reduction(tmp_path / f"p{eps}")
        assert head["schema"] == "mjbx-blender-plan/2"
        rows.append((eps, red["keys_final"], red["final_max_mm_f32_sim"], red["keys_dense"]))
    record("d7_curve_toy_600hz", {"rows": rows, "blender": bl.version})
    for eps, keys, err, dense in rows:
        assert err <= eps, rows
        assert keys < dense, rows
    assert [r[1] for r in rows] == sorted(r[1] for r in rows), f"keys must not shrink as the bound tightens: {rows}"


def test_dense_stays_the_default_and_its_gates_do_not_change(bl, tmp_path, apply_script):
    """K7: no ``--mode`` is the dense plan, DT01-DT03 as before (WARN above 0.02 mm, FAIL above 1.0 mm)."""
    _, _, rig, src, _ = _make600(tmp_path)
    blend = tmp_path / "dense.blend"
    out = _apply(bl, apply_script, rig, src, blend).stdout
    assert re.search(r"DT01=(PASS|WARN)\(\d+\.\d+mm\) DT02=(PASS|WARN)\(\d+\.\d+mm\) DT03=", out), out
    dt = _gates(blend.with_name("dense.blend.mjbx") / "transfer_gates.json")
    assert set(dt) == {"DT01", "DT02", "DT03"}
    assert dt["DT01"]["status"] == "PASS" and dt["DT01"]["value"] <= 0.02, dt["DT01"]
    head = json.loads((blend.with_name("dense.blend.mjbx") / "plan.json").read_text(encoding="utf-8"))
    assert head["schema"] == "mjbx-blender-plan/1"
    assert "AT01" not in dt
    record("d7_k7_dense_default", {"DT01_mm": dt["DT01"]["value"], "blender": bl.version})


# --- adaptive apply, measured in Blender ---------------------------------------------------------------------------

def test_adaptive_apply_measures_render_frames_in_blender(bl, tmp_path, apply_script):
    _, _, rig, src, _ = _make600(tmp_path)
    blend = tmp_path / "ad.blend"
    out = _apply(bl, apply_script, rig, src, blend, "--mode", "adaptive", "--eps-mm", "1.0",
                 "--allow-unknown-contacts").stdout
    line = next(l for l in out.splitlines() if l.startswith("transfer "))
    assert "AT01=PASS(" in line and "[fail>1.0mm, no warn band]" in line, line
    g = _gates(blend.with_name("ad.blend.mjbx") / "adaptive_gates.json")
    assert g["AT01"]["status"] == "PASS" and g["AT01"]["value"] <= 1.0
    assert g["AT03"]["status"] == "INFO"
    assert g["MB01"]["status"] == "SKIP" and g["MB01"]["detail"]["reason"]
    va = _gates(blend.with_name("ad.blend.mjbx") / "verify_apply.json")
    for gid in ("W01", "W02", "W03", "W04", "W05", "W11", "W12", "W13"):
        assert va[gid]["status"] == "PASS", (gid, va[gid])
    record("d7_toy_apply", {"AT01_mm": g["AT01"]["value"], "AT03_mm": g["AT03"]["value"], "blender": bl.version})


def test_a_clip_with_known_flags_and_no_contact_is_skipped_with_a_reason(bl, tmp_path, apply_script):
    """The toy clip carries measured foot flags and no contact frame: nothing to pin, AT02 is SKIP and says why. A clip
    whose flags were never measured is refused instead (``test_real_clip_without_a_contact_source_...``)."""
    _, _, rig, src, _ = _make600(tmp_path)
    blend = tmp_path / "x.blend"
    _apply(bl, apply_script, rig, src, blend, "--mode", "adaptive")
    g = _gates(blend.with_name("x.blend.mjbx") / "adaptive_gates.json")
    assert g["AT02"]["status"] == "SKIP" and g["AT02"]["detail"]["reason"]
    assert g["AT02"]["detail"]["foot_flags_known"] is True


def test_contact_frame_is_pinned_and_measured(bl, tmp_path, apply_script):
    _, _, rig, src, _ = _make600(tmp_path, contact_frame=240)
    blend = tmp_path / "c.blend"
    _apply(bl, apply_script, rig, src, blend, "--mode", "adaptive", "--eps-mm", "1.0")
    work = blend.with_name("c.blend.mjbx")
    g = _gates(work / "adaptive_gates.json")
    assert g["AT02"]["status"] == "PASS" and g["AT02"]["value"] <= 1.0, g["AT02"]
    assert g["AT02"]["detail"]["contact_pins"] >= 1
    head = json.loads((work / "plan.json").read_text(encoding="utf-8"))
    assert 240 in head["pinned_ticks"]
    z = np.load(work / "plan.npz")
    f0 = head["scene"]["frame_start"] + 240 / TICKS_PER_FRAME
    for c in head["curves"]:
        frames = z[f"c{c['column']}_frames"]
        assert np.any(np.isclose(frames, f0, atol=1e-4)), f"{c['path']}[{c['index']}] has no key on the contact tick"
    assert _gates(work / "verify_apply.json")["W13"]["status"] == "PASS"
    record("d7_toy_contact_pin", {"AT02_mm": g["AT02"]["value"]})


# --- motion blur ---------------------------------------------------------------------------------------------------

def _blur(bl, tmp_path, case, *extra):
    _, _, rig, src, _ = _make600(tmp_path)
    out = tmp_path / f"blur_{case}.json"
    bl("-P", str(PROBES / "blur_probe.py"), "--", str(BRIDGE), str(rig), str(src), str(tmp_path / "w"), str(out), case, *extra)
    return json.loads(out.read_text(encoding="utf-8"))


@pytest.mark.parametrize("shutter,position", [("0.5", "CENTER"), ("1.0", "END"), ("4.0", "START")])
def test_motion_blur_on_measures_the_shutter_samples(bl, tmp_path, shutter, position):
    d = _blur(bl, tmp_path, "ok", "--shutter", shutter, "--position", position)
    assert d["raised"] is None, d["raised"]
    mb = d["gates"]["MB01"]
    assert mb["status"] == "PASS" and mb["value"] <= 1.0 and mb["detail"]["position"] == position
    assert mb["detail"]["compared"] == mb["detail"]["total"] > 0
    record(f"d7_blur_{position}_{shutter}", {"MB01_mm": mb["value"], "samples": mb["detail"]["samples"]})


def test_motion_blur_unmeasured_states_are_notm_and_stop_the_run(bl, tmp_path):
    sub = tmp_path / "off"
    sub.mkdir()
    off = _blur(bl, sub, "off")
    assert off["raised"] is None and off["gates"]["MB01"]["status"] == "SKIP"
    for case in ("no_samples", "unreadable", "bad_shutter"):
        sub = tmp_path / case
        sub.mkdir()
        d = _blur(bl, sub, case)
        assert d["gates"]["MB01"]["status"] == "NOTM", (case, d["gates"]["MB01"])
        assert d["raised"] and "MB01=NOTM" in d["raised"], (case, d["raised"])


# --- the glTF preview ----------------------------------------------------------------------------------------------

def test_gltf_preview_round_trips_and_blenders_importer_agrees(bl, tmp_path):
    _, _, rig, src, _ = _make600(tmp_path)
    r, _ = _plan(rig, src, tmp_path / "p", "--eps-mm", "1.0")
    assert r.returncode == 0, r.stderr
    glb, exp = tmp_path / "preview.glb", tmp_path / "fk.npz"
    r = subprocess.run([_exe(), "export-gltf", "--rig", str(rig), "--plan-dir", str(tmp_path / "p"), "--out", str(glb),
                        "--expected-out", str(exp)], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-1500:] + r.stderr
    g = {x["id"]: x for x in json.loads(r.stdout)["gates"]}
    assert g["GT01"]["status"] == "PASS" and g["GT01"]["value"] <= 1e-5 and g["GT02"]["status"] == "PASS"
    out_dir = tmp_path / "imp"
    out_dir.mkdir()
    bl("-P", str(BRIDGE / "mjbx_blender" / "gltf_import_check.py"), "--", str(glb), str(exp), str(out_dir), "--bin",
       _exe())
    gt4 = next(p for p in out_dir.iterdir() if p.suffix == ".json")
    d = {x["id"]: x for x in json.loads(gt4.read_text(encoding="utf-8"))["gates"]}
    assert d["GT04"]["status"] == "PASS" and d["GT04"]["value"] <= 1e-5, d["GT04"]
    record("d7_gltf_toy", {"GT01_m": g["GT01"]["value"], "GT04_m": d["GT04"]["value"], "bytes": glb.stat().st_size})


def test_rust_fk_equals_the_numpy_fk_truth(bl, tmp_path):
    """K8: the glTF expected positions of a dense plan (every 20th tick) equal ``transfer.fk_truth`` to 1e-12 m."""
    m, desc, rig, src, Q = _make600(tmp_path)
    r = subprocess.run([_exe(), "plan", "--rig", str(rig), "--clip", str(src), "--out-dir", str(tmp_path / "d"),
                        "--scene-fps", "30", "--stride", str(TICKS_PER_FRAME), "--overwrite"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    exp = tmp_path / "fk.npz"
    r = subprocess.run([_exe(), "export-gltf", "--rig", str(rig), "--plan-dir", str(tmp_path / "d"), "--out",
                        str(tmp_path / "d.glb"), "--expected-out", str(exp)], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-1500:] + r.stderr
    z = np.load(exp)
    names = [str(n) for n in z["names"]]
    with np.load(src, allow_pickle=False) as c:
        rp, rq, hinge = transfer.qpos_from_clip(c, desc, clamp=True)
    sel = np.arange(0, len(rp), TICKS_PER_FRAME)
    want = transfer.fk_truth(desc, rp[sel], rq[sel], {k: v[sel] for k, v in hinge.items()}, names)
    got = np.asarray(z["pos"], float)
    assert got.shape == want.shape, (got.shape, want.shape)
    worst = float(np.abs(got - want).max())
    record("d7_k8_rust_fk_vs_numpy", {"max_abs_m": worst, "objects": len(names), "samples": len(sel)})
    assert worst <= 1e-12, worst


# --- export round trip and file size (K7) --------------------------------------------------------------------------

def test_adaptive_blend_exports_and_is_smaller_than_the_dense_blend(bl, tmp_path, apply_script, export_script):
    _, _, rig, src, Q = _make600(tmp_path)
    ad, de = tmp_path / "ad.blend", tmp_path / "de.blend"
    _apply(bl, apply_script, rig, src, ad, "--mode", "adaptive", "--eps-mm", "1.0", "--allow-unknown-contacts")
    _apply(bl, apply_script, rig, src, de)
    sizes = {"adaptive": ad.stat().st_size, "dense": de.stat().st_size}
    out = bl("-P", export_script, "--", str(tmp_path / "out"), "probe", "--density", str(TICKS_PER_FRAME),
             blend=ad).stdout
    assert "exported probe" in out, out[-800:]
    from physanim.clip import load_clip, validate
    clip = load_clip(tmp_path / "out" / "probe.npz")
    assert validate({k: v for k, v in clip.items() if not k.startswith("_")}) == []
    record("d7_k7_export_roundtrip", {"blend_bytes": sizes, "exported_frames": len(clip["t"])})
    assert sizes["adaptive"] < sizes["dense"], sizes


# --- Blender's Decimate, measured the same way ---------------------------------------------------------------------

def test_decimate_bench_runs_and_r11_is_within_bound(bl, tmp_path):
    _, _, rig, src, _ = _make600(tmp_path)
    out = tmp_path / "dec.json"
    bl("-P", str(BRIDGE / "mjbx_blender" / "decimate_bench.py"), "--", str(rig), str(src), str(tmp_path / "w"), str(out),
       "--ratios", "0.9,0.97", "--margins", "0.0005,0.003", "--allow-unknown-contacts")
    d = json.loads(out.read_text(encoding="utf-8"))
    rows = {r["method"]: r for r in d["rows"]}
    r11 = rows["R11 eps=1.0"]
    assert r11["max_render_mm"] <= 1.0 and r11["keys"] < d["dense_keys"]
    dec = [r for r in d["rows"] if r["method"].startswith("Decimate")]
    assert len(dec) == 4 and all(r["keys"] < r["keys_before"] for r in dec)
    record("d7_decimate_toy", {"rows": [(r["method"], r["keys"], r["max_all_mm"]) for r in d["rows"]]})


# --- real data (held-out clips, other motions) ---------------------------------------------------------------------

ROOT = os.environ.get("MJBX_REAL_REC_ROOT")
CLIPS = [("P2", "A", 853), ("P3", "A", 852), ("P1", "A", 853), ("TRK_forehand_open", "T", None)]


@pytest.fixture(scope="module")
def real_clip(request, tmp_path_factory):
    if not ROOT:
        pytest.skip("MJBX_REAL_REC_ROOT not set (needs <name>/rec.npz and model.xml)")
    name, label, contact = request.param
    rec = Path(ROOT) / name
    if not (rec / "rec.npz").exists():
        pytest.skip(f"{rec} has no rec.npz")
    w = tmp_path_factory.mktemp(name)
    m = load_model((rec / "model.xml").read_text(encoding="utf-8"))
    desc = dump_rig(m, source=name)
    (w / "rig.json").write_text(json.dumps(desc), encoding="utf-8")
    clip = w / "clip.npz"
    subprocess.run([_exe("mjbx"), "import-rec", "--rec", str(rec / "rec.npz"), "--label", label, "--model",
                    str(rec / "model.xml"), "--foot-flags", "none", "--out", str(clip), "--stride", "1", "--overwrite"],
                   check=True, capture_output=True)
    if contact is not None:
        arr = dict(np.load(clip))
        arr["contact_frame"] = np.array(contact, dtype="<i8")
        np.savez(w / "clip_c.npz", **arr)
        side = json.loads(clip.with_suffix(".json").read_text(encoding="utf-8"))
        side["contact_frame"], side["site"] = contact, desc["sites"][0]["name"]
        (w / "clip_c.json").write_text(json.dumps(side), encoding="utf-8")
        clip = w / "clip_c.npz"
    return {"name": name, "w": w, "clip": clip, "rig": w / "rig.json", "contact": contact}


@pytest.mark.parametrize("real_clip", CLIPS, indirect=True, ids=[c[0] for c in CLIPS])
def test_real_clip_curve_and_blender_measurement(bl, real_clip, apply_script):
    w, rows = real_clip["w"], []
    for eps in (1.0, 0.5, 0.1, 0.05):
        r, _ = _plan(real_clip["rig"], real_clip["clip"], w / f"p{eps}", "--eps-mm", str(eps))
        assert r.returncode == 0, r.stderr
        _, red = _reduction(w / f"p{eps}")
        rows.append((eps, red["keys_final"], red["final_max_mm_f32_sim"], red["keys_dense"]))
        assert red["final_max_mm_f32_sim"] <= eps, rows
    assert [r[1] for r in rows] == sorted(r[1] for r in rows), rows
    extra = ["--allow-unknown-contacts"] if real_clip["contact"] is None else []
    blend = w / "ap.blend"
    _apply(bl, apply_script, real_clip["rig"], real_clip["clip"], blend, "--mode", "adaptive", "--eps-mm", "1.0", *extra)
    g = _gates(blend.with_name("ap.blend.mjbx") / "adaptive_gates.json")
    assert g["AT01"]["status"] == "PASS" and g["AT01"]["value"] <= 1.0
    if real_clip["contact"] is None:
        assert g["AT02"]["status"] == "SKIP"
    else:
        assert g["AT02"]["status"] == "PASS" and g["AT02"]["value"] <= 1.0
    record(f"d7_real_{real_clip['name']}", {"curve": rows, "AT01_mm": g["AT01"]["value"], "AT03_mm": g["AT03"]["value"],
                                            "AT02": [g["AT02"]["status"], g["AT02"].get("value")], "blender": bl.version})


def test_real_clip_without_a_contact_source_is_refused_unless_accepted(bl, tmp_path_factory, apply_script):
    if not ROOT:
        pytest.skip("MJBX_REAL_REC_ROOT not set")
    rec = Path(ROOT) / "TRK_forehand_open"
    if not (rec / "rec.npz").exists():
        pytest.skip("no TRK_forehand_open record")
    w = tmp_path_factory.mktemp("noc")
    m = load_model((rec / "model.xml").read_text(encoding="utf-8"))
    (w / "rig.json").write_text(json.dumps(dump_rig(m, source="trk")), encoding="utf-8")
    subprocess.run([_exe("mjbx"), "import-rec", "--rec", str(rec / "rec.npz"), "--label", "T", "--model",
                    str(rec / "model.xml"), "--foot-flags", "none", "--out", str(w / "c.npz"), "--stride", "1",
                    "--overwrite"], check=True, capture_output=True)
    r = _apply(bl, apply_script, w / "rig.json", w / "c.npz", w / "x.blend", "--mode", "adaptive", check=False)
    assert r.exit_code != 0 and "AT02=NOTM" in (r.stdout + r.stderr), (r.stdout + r.stderr)[-1500:]
    assert not (w / "x.blend").exists()


# --- the Python glue refuses what was not measured (no Blender needed) ---------------------------------------------

def _doc(**status):
    base = {"AT01": ("PASS", 0.5), "AT02": ("SKIP", None), "AT03": ("INFO", 0.6), "MB01": ("SKIP", None)}
    base.update(status)
    gates = []
    for gid, (st, val) in base.items():
        g = {"id": gid, "name": gid, "status": st}
        if val is not None:
            g["value"] = val
        if st == "SKIP":
            g["detail"] = {"reason": "stated"}
        gates.append(g)
    return {"schema": "gate-result/1", "gates": gates}


def test_require_measured_adaptive_refuses_every_gate_that_was_not_measured():
    transfer.require_measured_adaptive(_doc())
    transfer.require_measured_adaptive(_doc(MB01=("PASS", 0.9), AT02=("PASS", 0.1)))
    for bad in ({"AT01": ("NOTM", None)}, {"AT01": ("FAIL", 1.2)}, {"AT01": ("WARN", 0.5)}, {"AT02": ("NOTM", None)},
                {"AT02": ("FAIL", 2.0)}, {"MB01": ("NOTM", None)}, {"MB01": ("FAIL", 3.0)}, {"AT03": ("NOTM", None)}):
        with pytest.raises(bridge.BridgeError):
            transfer.require_measured_adaptive(_doc(**bad))
    doc = _doc()
    for g in doc["gates"]:
        if g["id"] == "MB01":
            g["detail"] = {}
    with pytest.raises(bridge.BridgeError):
        transfer.require_measured_adaptive(doc)        # a SKIP without a stated reason
