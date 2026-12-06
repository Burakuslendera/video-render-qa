#![allow(missing_docs)]
mod common;

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use common::*;
use mjbx_blender::bake::sample_frames;
use mjbx_io::clipfile::write_clip;
use mjbx_io::npy::NpyArray;
use mjbx_io::npz::write_npz;
use serde_json::{Value, json};

fn scratch(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("mjbx-blender-cli-{}-{tag}", std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

fn run(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_mjbx-blender")).args(args).output().unwrap()
}

fn code(o: &Output) -> i32 {
    o.status.code().unwrap()
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

fn fixtures(d: &Path) -> (PathBuf, PathBuf) {
    let rig = d.join("rig.json");
    fs::write(&rig, rig_value().to_string()).unwrap();
    let (npz, side) = write_clip(&clip(12, REV2, false)).unwrap();
    let clip_p = d.join("clip.npz");
    fs::write(&clip_p, npz).unwrap();
    fs::write(d.join("clip.json"), side).unwrap();
    (rig, clip_p)
}

fn doc(o: &Output) -> Value {
    serde_json::from_slice(&o.stdout)
        .unwrap_or_else(|e| panic!("stdout is not json ({e}): {}", String::from_utf8_lossy(&o.stdout)))
}

#[test]
fn plan_writes_two_files_and_a_gate_result_and_refuses_to_overwrite() {
    let d = scratch("plan");
    let (rig, clip_p) = fixtures(&d);
    let out = d.join("plan");
    let a = ["plan", "--rig", s(&rig), "--clip", s(&clip_p), "--out-dir", s(&out)];
    let o = run(&a);
    assert_eq!(code(&o), 0, "{}", String::from_utf8_lossy(&o.stderr));
    assert_eq!(doc(&o)["schema"], "gate-result/1");
    assert!(out.join("plan.json").is_file() && out.join("plan.npz").is_file());
    // the scene rate defaulted to the clip's 30 Hz
    let head: Value = serde_json::from_str(&fs::read_to_string(out.join("plan.json")).unwrap()).unwrap();
    assert_eq!(head["scene"]["fps"], 30);
    // a second run without --overwrite is an I/O error, nothing is replaced
    let before = fs::read(out.join("plan.npz")).unwrap();
    assert_eq!(code(&run(&a)), 3);
    assert_eq!(fs::read(out.join("plan.npz")).unwrap(), before);
    let mut b = a.to_vec();
    b.push("--overwrite");
    assert_eq!(code(&run(&b)), 0);
}

fn out_of_range_fixtures(d: &Path) -> (PathBuf, PathBuf) {
    let rig = d.join("rig.json");
    fs::write(&rig, rig_value().to_string()).unwrap();
    let mut c = clip(12, REV2, false);
    c.clip.joints.get_mut("hip").unwrap()[3] = 3.5; // the hip range is +-2
    c.clip.joints.get_mut("hip").unwrap()[4] = -9.0;
    let (npz, side) = write_clip(&c).unwrap();
    let clip_p = d.join("clip.npz");
    fs::write(&clip_p, npz).unwrap();
    fs::write(d.join("clip.json"), side).unwrap();
    (rig, clip_p)
}

fn gate_of<'a>(d: &'a Value, id: &str) -> &'a Value {
    d["gates"].as_array().unwrap().iter().find(|g| g["id"] == id).unwrap_or_else(|| panic!("no gate {id}"))
}

#[test]
fn joint_range_default_is_clamp_and_its_files_do_not_change_with_the_flag() {
    let d = scratch("jr-default");
    let (rig, clip_p) = out_of_range_fixtures(&d);
    let (a_dir, b_dir) = (d.join("a"), d.join("b"));
    let base = ["plan", "--rig", s(&rig), "--clip", s(&clip_p)];
    let oa = run(&[&base[..], &["--out-dir", s(&a_dir)]].concat());
    let ob = run(&[&base[..], &["--out-dir", s(&b_dir), "--joint-range", "clamp"]].concat());
    assert_eq!((code(&oa), code(&ob)), (0, 0));
    for f in ["plan.json", "plan.npz"] {
        assert_eq!(fs::read(a_dir.join(f)).unwrap(), fs::read(b_dir.join(f)).unwrap(), "{f}");
    }
    let head = fs::read_to_string(a_dir.join("plan.json")).unwrap();
    assert!(!head.contains("joint_range") && !head.contains("kept_"), "a default plan does not mention the option");
    let g = gate_of(&doc(&oa), "IP03").clone();
    assert_eq!(g["name"], "joint range clamp");
    assert_eq!(g["status"], "WARN");
    assert_eq!(g["detail"]["clamped"]["hip"], 2);
}

#[test]
fn joint_range_keep_is_recorded_in_the_plan_and_ip03_reports_the_excess() {
    let d = scratch("jr-keep");
    let (rig, clip_p) = out_of_range_fixtures(&d);
    let out = d.join("k");
    let o = run(&["plan", "--rig", s(&rig), "--clip", s(&clip_p), "--out-dir", s(&out), "--joint-range", "keep"]);
    assert_eq!(code(&o), 0, "{}", String::from_utf8_lossy(&o.stderr));
    let head: Value = serde_json::from_str(&fs::read_to_string(out.join("plan.json")).unwrap()).unwrap();
    assert_eq!(head["props"]["joint_range"], "keep");
    assert_eq!(head["props"]["kept_out_of_range"]["hip"], 2);
    assert_eq!(head["props"]["clamped_at_import"], json!({}));
    assert_eq!(head["report"]["joint_range"], "keep");
    let g = gate_of(&doc(&o), "IP03").clone();
    assert_eq!(g["name"], "joint range kept out-of-range");
    assert_eq!(g["status"], "WARN", "the excess is still reported, never silently accepted");
    assert_eq!(g["detail"]["joint_range"], "keep");
    assert_eq!(g["detail"]["kept_out_of_range"]["hip"], 2);
    assert_eq!(g["detail"]["max_excess_rad"]["hip"], 7.0);
    // the other plan files differ only by the stored values
    let clamp_dir = d.join("c");
    assert_eq!(code(&run(&["plan", "--rig", s(&rig), "--clip", s(&clip_p), "--out-dir", s(&clamp_dir)])), 0);
    assert_ne!(fs::read(out.join("plan.npz")).unwrap(), fs::read(clamp_dir.join("plan.npz")).unwrap());
}

#[test]
fn joint_range_rejects_an_unknown_value_and_adaptive_mode() {
    let d = scratch("jr-bad");
    let (rig, clip_p) = out_of_range_fixtures(&d);
    let out = d.join("o");
    let base = ["plan", "--rig", s(&rig), "--clip", s(&clip_p), "--out-dir", s(&out)];
    for extra in [&["--joint-range", "none"][..], &["--joint-range", "keep", "--mode", "adaptive"][..]] {
        let o = run(&[&base[..], extra].concat());
        assert_eq!(code(&o), 2, "{extra:?}: {}", String::from_utf8_lossy(&o.stderr));
        assert!(!out.join("plan.json").exists(), "nothing was written");
    }
    // clamp with adaptive stays valid
    let o = run(&[&base[..], &["--joint-range", "clamp", "--mode", "adaptive"]].concat());
    assert_ne!(code(&o), 2, "{}", String::from_utf8_lossy(&o.stderr));
}

#[test]
fn an_output_is_never_an_input() {
    let d = scratch("same");
    let (rig, clip_p) = fixtures(&d);
    let before = fs::read(&rig).unwrap();
    let out = d.join("plan");
    for report in [rig.clone(), d.join(".").join("rig.json"), d.join("sub").join("..").join("rig.json")] {
        fs::create_dir_all(d.join("sub")).unwrap();
        let o = run(&[
            "plan",
            "--rig",
            s(&rig),
            "--clip",
            s(&clip_p),
            "--out-dir",
            s(&out),
            "--report",
            s(&report),
            "--overwrite",
        ]);
        assert_eq!(code(&o), 2, "{}", String::from_utf8_lossy(&o.stderr));
        assert_eq!(fs::read(&rig).unwrap(), before, "the input survived");
    }
    // the sidecar of the clip too
    let o = run(&[
        "plan",
        "--rig",
        s(&rig),
        "--clip",
        s(&clip_p),
        "--out-dir",
        s(&out),
        "--report",
        s(&d.join("clip.json")),
        "--overwrite",
    ]);
    assert_eq!(code(&o), 2);
}

#[test]
fn usage_errors_exit_2() {
    let d = scratch("usage");
    let (rig, clip_p) = fixtures(&d);
    assert_eq!(code(&run(&[])), 2);
    assert_eq!(code(&run(&["nonsense"])), 2);
    assert_eq!(code(&run(&["plan", "--rig", s(&rig)])), 2, "missing --clip");
    assert_eq!(
        code(&run(&["plan", "--rig", s(&rig), "--clip", s(&clip_p), "--out-dir", s(&d.join("o")), "--bogus", "1"])),
        2
    );
    assert_eq!(
        code(&run(&["plan", "--rig", s(&rig), "--clip", s(&clip_p), "--out-dir", s(&d.join("o")), "--stride", "0"])),
        1,
        "stride 0 is rejected input"
    );
}

#[test]
fn a_malformed_rig_is_a_rejected_input_not_a_crash() {
    let d = scratch("badrig");
    let (rig, clip_p) = fixtures(&d);
    let mut v = rig_value();
    v["surprise"] = json!(1);
    fs::write(&rig, v.to_string()).unwrap();
    let o = run(&["plan", "--rig", s(&rig), "--clip", s(&clip_p), "--out-dir", s(&d.join("o"))]);
    assert_eq!(code(&o), 1);
    assert!(!d.join("o").join("plan.json").exists());
}

#[test]
fn verify_apply_reads_the_files_and_the_exit_code_follows_the_gates() {
    let d = scratch("verify");
    let (rig, clip_p) = fixtures(&d);
    let pd = d.join("plan");
    assert_eq!(code(&run(&["plan", "--rig", s(&rig), "--clip", s(&clip_p), "--out-dir", s(&pd)])), 0);
    let plan = {
        let head = fs::read_to_string(pd.join("plan.json")).unwrap();
        let arrays =
            mjbx_io::npz::read_npz(&fs::read(pd.join("plan.npz")).unwrap(), &mjbx_io::limits::Limits::default())
                .unwrap();
        mjbx_blender::plan::Plan::from_parts(&head, &arrays).unwrap()
    };
    let (rb, arrays) = perfect_readback(&plan);
    let rd = d.join("rb");
    fs::create_dir_all(&rd).unwrap();
    fs::write(rd.join("readback.json"), rb.to_string()).unwrap();
    fs::write(rd.join("readback.npz"), write_npz(&arrays).unwrap()).unwrap();
    let o = run(&["verify-apply", "--plan-dir", s(&pd), "--readback-dir", s(&rd)]);
    assert_eq!(code(&o), 0, "{}", String::from_utf8_lossy(&o.stdout));
    // a damaged read-back: one curve lost its arrays
    let mut bad: std::collections::BTreeMap<String, NpyArray> = arrays.clone();
    bad.remove("c2_co");
    fs::write(rd.join("readback.npz"), write_npz(&bad).unwrap()).unwrap();
    let o = run(&["verify-apply", "--plan-dir", s(&pd), "--readback-dir", s(&rd)]);
    assert_eq!(code(&o), 1);
    // a missing file is an I/O error
    fs::remove_file(rd.join("readback.json")).unwrap();
    assert_eq!(code(&run(&["verify-apply", "--plan-dir", s(&pd), "--readback-dir", s(&rd)])), 3);
}

#[test]
fn export_plan_then_finish_makes_a_clip_and_never_writes_over_its_inputs() {
    let d = scratch("export");
    let (rig, _) = fixtures(&d);
    let scene = d.join("scene.json");
    fs::write(&scene, json!({"fps": 30, "fps_base": 1.0, "frame_start": 0, "frame_end": 10}).to_string()).unwrap();
    let samples = d.join("samples.json");
    let o = run(&["export-plan", "--scene", s(&scene), "--density", "2", "--rig", s(&rig), "--out", s(&samples)]);
    assert_eq!(code(&o), 0, "{}", String::from_utf8_lossy(&o.stderr));
    let sv: Value = serde_json::from_str(&fs::read_to_string(&samples).unwrap()).unwrap();
    assert_eq!(sv["n"], 21);
    assert_eq!(sv["joint_order"], json!(["elbow", "hip", "knee"]));
    assert_eq!(
        code(&run(&["export-plan", "--scene", s(&scene), "--density", "2", "--out", s(&scene), "--overwrite"])),
        2,
        "output is the scene input"
    );

    // a raw dump of a still pose
    let sc = mjbx_blender::bake::SceneRaw { fps: 30, fps_base: 1.0, frame_start: 0, frame_end: 10 };
    let frames = sample_frames(&sc, 2).unwrap();
    let n = frames.len();
    let mut m = std::collections::BTreeMap::new();
    m.insert("frames".to_string(), NpyArray::from_f64(&[n], &frames).unwrap());
    m.insert("root_pos".into(), NpyArray::from_f64(&[n, 3], &vec![0.0; 3 * n]).unwrap());
    m.insert("root_quat".into(), NpyArray::from_f64(&[n, 4], &[1.0, 0.0, 0.0, 0.0].repeat(n)).unwrap());
    m.insert("hinge".into(), NpyArray::from_f64(&[n, 3], &vec![0.0; 3 * n]).unwrap());
    let rd = d.join("raw");
    fs::create_dir_all(&rd).unwrap();
    fs::write(rd.join("raw.npz"), write_npz(&m).unwrap()).unwrap();
    let raw = json!({"schema": "mjbx-blender-raw/1", "blender": "5.3.0", "scene": {"fps": 30, "fps_base": 1.0, "frame_start": 0, "frame_end": 10},
        "density": 2, "rig_source": "t", "props": {"clip_name": "still", "site": null, "contact_frame_blender": null,
        "foot_runs_left": [], "foot_runs_right": [], "foot_span": [0.0, 11.0], "clamped_at_import": {}, "missing_joints": []},
        "markers": [], "joint_order": ["elbow", "hip", "knee"], "site": null});
    fs::write(rd.join("raw.json"), raw.to_string()).unwrap();
    let out = d.join("still.npz");
    let o = run(&["finish", "--rig", s(&rig), "--raw-dir", s(&rd), "--out", s(&out)]);
    assert_eq!(code(&o), 0, "{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr));
    assert!(out.is_file() && d.join("still.json").is_file());
    let o = run(&["finish", "--rig", s(&rig), "--raw-dir", s(&rd), "--out", s(&rd.join("raw.npz")), "--overwrite"]);
    assert_eq!(code(&o), 2, "the output is the raw input");
    // exported by finish, read back by the one reader
    let back = mjbx_io::clipfile::read_clip(
        &fs::read(&out).unwrap(),
        Some(&fs::read(d.join("still.json")).unwrap()),
        &mjbx_io::limits::Limits::default(),
    )
    .unwrap();
    assert_eq!(back.clip.n(), 21);
    // the sidecar states the hash of the .npz next to it (what gate X02 of `mjbx check` compares)
    let side: Value = serde_json::from_str(&fs::read_to_string(d.join("still.json")).unwrap()).unwrap();
    assert_eq!(side["clip_npz_sha256"], json!(mjbx_io::npz::sha256_hex(&fs::read(&out).unwrap())));
}

#[test]
fn an_i64_extreme_scene_is_exit_1_with_no_panic_and_no_101() {
    let d = scratch("ovf");
    let scene = d.join("scene.json");
    fs::write(
        &scene,
        r#"{"fps":30,"fps_base":1.0,"frame_start":-9000000000000000000,"frame_end":9000000000000000000}"#,
    )
    .unwrap();
    let o = run(&["export-plan", "--scene", s(&scene), "--density", "1", "--out", s(&d.join("o.json"))]);
    assert_eq!(code(&o), 1, "{}", String::from_utf8_lossy(&o.stderr));
    assert!(!String::from_utf8_lossy(&o.stderr).contains("panicked"));
    assert!(!d.join("o.json").exists());
}

#[test]
fn finish_writes_no_clip_when_a_gate_fails_but_keeps_the_report() {
    let d = scratch("failfinish");
    let (rig, _) = fixtures(&d);
    let sc = mjbx_blender::bake::SceneRaw { fps: 30, fps_base: 1.0, frame_start: 0, frame_end: 10 };
    let frames = sample_frames(&sc, 1).unwrap();
    let n = frames.len();
    let mut m = std::collections::BTreeMap::new();
    m.insert("frames".to_string(), NpyArray::from_f64(&[n], &frames).unwrap());
    m.insert("root_pos".into(), NpyArray::from_f64(&[n, 3], &vec![0.0; 3 * n]).unwrap());
    // a root quaternion 5 percent off unit length: E02 FAIL
    m.insert("root_quat".into(), NpyArray::from_f64(&[n, 4], &[1.05, 0.0, 0.0, 0.0].repeat(n)).unwrap());
    m.insert("hinge".into(), NpyArray::from_f64(&[n, 3], &vec![0.0; 3 * n]).unwrap());
    let rd = d.join("raw");
    fs::create_dir_all(&rd).unwrap();
    fs::write(rd.join("raw.npz"), write_npz(&m).unwrap()).unwrap();
    let raw = json!({"schema": "mjbx-blender-raw/1", "blender": "5.3.0", "scene": {"fps": 30, "fps_base": 1.0, "frame_start": 0, "frame_end": 10},
        "density": 1, "rig_source": "t", "props": {"clip_name": "bad", "site": null, "contact_frame_blender": null,
        "foot_runs_left": [], "foot_runs_right": [], "foot_span": [0.0, 11.0], "clamped_at_import": {}, "missing_joints": []},
        "markers": [], "joint_order": ["elbow", "hip", "knee"], "site": null});
    fs::write(rd.join("raw.json"), raw.to_string()).unwrap();
    let out = d.join("bad.npz");
    let report = d.join("bad_gates.json");
    let o = run(&["finish", "--rig", s(&rig), "--raw-dir", s(&rd), "--out", s(&out), "--report", s(&report)]);
    assert_eq!(code(&o), 1, "{}", String::from_utf8_lossy(&o.stderr));
    let dj = doc(&o);
    let e02 = dj["gates"].as_array().unwrap().iter().find(|g| g["id"] == "E02").unwrap();
    assert_eq!(e02["status"], "FAIL");
    assert!(!out.exists(), "a failed export leaves no clip");
    assert!(!d.join("bad.json").exists(), "and no sidecar");
    assert!(report.is_file(), "the report of the failure is kept");
}

#[test]
fn the_plan_clamp_is_a_p03_warn_with_exit_0() {
    let d = scratch("clamp");
    let (rig, clip_p) = fixtures(&d);
    let mut v = rig_value();
    for j in v["joints"].as_array_mut().unwrap() {
        if j["name"] == "hip" {
            j["range"] = json!([-1e-4, 1e-4]);
        }
    }
    fs::write(&rig, v.to_string()).unwrap();
    let o = run(&["plan", "--rig", s(&rig), "--clip", s(&clip_p), "--out-dir", s(&d.join("p"))]);
    assert_eq!(code(&o), 0, "{}", String::from_utf8_lossy(&o.stderr));
    let dj = doc(&o);
    let p03 = dj["gates"].as_array().unwrap().iter().find(|g| g["id"] == "IP03").unwrap();
    assert_eq!(p03["status"], "WARN");
    // the size of the clamp is reported, not only the count: hip is clamped to +-1e-4, the clip goes further
    let ex = p03["detail"]["max_excess_rad"]["hip"].as_f64().expect("a per-joint maximum excess");
    assert!(ex > 1e-3, "{ex}");
    let ranges = [("hip", 1e-4)];
    assert_eq!(p03["detail"]["max_excess_rad"].as_object().unwrap().len(), ranges.len(), "{p03}");
}

#[test]
fn a_failed_finish_marks_the_clip_of_an_earlier_run_stale() {
    let d = scratch("stale");
    let (rig, _) = fixtures(&d);
    let sc = mjbx_blender::bake::SceneRaw { fps: 30, fps_base: 1.0, frame_start: 0, frame_end: 10 };
    let frames = sample_frames(&sc, 1).unwrap();
    let n = frames.len();
    let mut m = std::collections::BTreeMap::new();
    m.insert("frames".to_string(), NpyArray::from_f64(&[n], &frames).unwrap());
    m.insert("root_pos".into(), NpyArray::from_f64(&[n, 3], &vec![0.0; 3 * n]).unwrap());
    m.insert("root_quat".into(), NpyArray::from_f64(&[n, 4], &[1.05, 0.0, 0.0, 0.0].repeat(n)).unwrap());
    m.insert("hinge".into(), NpyArray::from_f64(&[n, 3], &vec![0.0; 3 * n]).unwrap());
    let rd = d.join("raw");
    fs::create_dir_all(&rd).unwrap();
    fs::write(rd.join("raw.npz"), write_npz(&m).unwrap()).unwrap();
    let raw = json!({"schema": "mjbx-blender-raw/1", "blender": "5.3.0", "scene": {"fps": 30, "fps_base": 1.0, "frame_start": 0, "frame_end": 10},
        "density": 1, "rig_source": "t", "props": {"clip_name": "bad", "site": null, "contact_frame_blender": null,
        "foot_runs_left": [], "foot_runs_right": [], "foot_span": [0.0, 11.0], "clamped_at_import": {}, "missing_joints": []},
        "markers": [], "joint_order": ["elbow", "hip", "knee"], "site": null});
    fs::write(rd.join("raw.json"), raw.to_string()).unwrap();
    let out = d.join("bad.npz");
    fs::write(&out, b"earlier clip").unwrap();
    fs::write(d.join("bad.json"), b"earlier sidecar").unwrap();
    let o = run(&["finish", "--rig", s(&rig), "--raw-dir", s(&rd), "--out", s(&out), "--overwrite"]);
    assert_eq!(code(&o), 1);
    assert!(!out.exists() && !d.join("bad.json").exists(), "the earlier clip no longer looks current");
    assert_eq!(fs::read(d.join("bad.npz.stale")).unwrap(), b"earlier clip");
    assert_eq!(fs::read(d.join("bad.json.stale")).unwrap(), b"earlier sidecar");
}

#[test]
fn a_panic_is_exit_4_the_internal_error_code_never_101() {
    let o = run(&["selftest-panic"]);
    assert_eq!(code(&o), 4);
    assert!(String::from_utf8_lossy(&o.stderr).contains("internal error"));
}
