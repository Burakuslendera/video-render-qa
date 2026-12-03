#![allow(missing_docs)]
//! Package D7 command line: `plan --mode adaptive`, `check-adaptive`, `shutter-plan`, `export-gltf`, `check-gltf`.

mod common;

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use common::{chain_rig_value, wiggly_clip};
use mjbx_io::clipfile::write_clip;
use mjbx_io::npz::sha256_hex;
use serde_json::{Value, json};

fn scratch(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("mjbx-blender-adaptive-{}-{tag}", std::process::id()));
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

fn doc(o: &Output) -> Value {
    serde_json::from_slice(&o.stdout)
        .unwrap_or_else(|e| panic!("stdout is not json ({e}): {}", String::from_utf8_lossy(&o.stdout)))
}

fn gate<'a>(d: &'a Value, id: &str) -> &'a Value {
    d["gates"].as_array().unwrap().iter().find(|g| g["id"] == id).unwrap_or_else(|| panic!("no gate {id} in {d}"))
}

fn fixtures(d: &Path, n: usize) -> (PathBuf, PathBuf) {
    let rig = d.join("rig.json");
    fs::write(&rig, chain_rig_value().to_string()).unwrap();
    let (npz, side) = write_clip(&wiggly_clip(n)).unwrap();
    let clip = d.join("clip.npz");
    fs::write(&clip, npz).unwrap();
    fs::write(d.join("clip.json"), side).unwrap();
    (rig, clip)
}

fn plan_adaptive(d: &Path, rig: &Path, clip: &Path, out: &str, extra: &[&str]) -> (Output, PathBuf) {
    let od = d.join(out);
    let mut a =
        vec!["plan", "--rig", s(rig), "--clip", s(clip), "--out-dir", s(&od), "--mode", "adaptive", "--overwrite"];
    a.extend_from_slice(extra);
    (run(&a), od)
}

#[test]
fn adaptive_plan_is_v2_deterministic_and_dense_stays_the_default() {
    let d = scratch("plan");
    let (rig, clip) = fixtures(&d, 600);
    let (o, a) = plan_adaptive(&d, &rig, &clip, "a", &[]);
    assert_eq!(code(&o), 0, "{}", String::from_utf8_lossy(&o.stderr));
    let g = doc(&o);
    assert_eq!(gate(&g, "RD01")["status"], "PASS", "{g}");
    assert!(gate(&g, "RD01")["value"].as_f64().unwrap() <= 0.975, "the reducer's closed loop is within eps_safe");
    assert_eq!(gate(&g, "RD02")["status"], "INFO");
    assert_eq!(gate(&g, "RD03")["status"], "INFO");
    assert!(
        gate(&g, "RD02")["detail"]["keys"].as_u64().unwrap()
            < gate(&g, "RD02")["detail"]["dense_keys"].as_u64().unwrap()
    );
    let head: Value = serde_json::from_str(&fs::read_to_string(a.join("plan.json")).unwrap()).unwrap();
    assert_eq!(head["schema"], "mjbx-blender-plan/2");
    let (o2, b) = plan_adaptive(&d, &rig, &clip, "b", &[]);
    assert_eq!(code(&o2), 0);
    for f in ["plan.json", "plan.npz"] {
        assert_eq!(sha256_hex(&fs::read(a.join(f)).unwrap()), sha256_hex(&fs::read(b.join(f)).unwrap()), "{f}");
    }
    // without --mode the plan is the dense schema
    let c = d.join("c");
    let o = run(&["plan", "--rig", s(&rig), "--clip", s(&clip), "--out-dir", s(&c)]);
    assert_eq!(code(&o), 0);
    let head: Value = serde_json::from_str(&fs::read_to_string(c.join("plan.json")).unwrap()).unwrap();
    assert_eq!(head["schema"], "mjbx-blender-plan/1");
}

#[test]
fn bad_adaptive_options_are_usage_or_data_errors() {
    let d = scratch("opts");
    let (rig, clip) = fixtures(&d, 90);
    for extra in [
        vec!["--eps-mm", "0"],
        vec!["--eps-mm", "2"],
        vec!["--eps-mm", "x"],
        vec!["--alpha", "0"],
        vec!["--dp-window", "1"],
    ] {
        let (o, _) = plan_adaptive(&d, &rig, &clip, "x", &extra);
        assert!(matches!(code(&o), 1 | 2), "{extra:?}: {}", code(&o));
    }
    let od = d.join("y");
    let o = run(&["plan", "--rig", s(&rig), "--clip", s(&clip), "--out-dir", s(&od), "--mode", "sparse"]);
    assert_eq!(code(&o), 2, "an unknown mode is a usage error");
    let o = run(&["plan", "--rig", s(&rig), "--clip", s(&clip), "--out-dir", s(&od), "--eps-mm", "0.5"]);
    assert_eq!(code(&o), 2, "reducer options without --mode adaptive are a usage error");
}

#[test]
fn glb_export_and_check_round_trip_and_a_damaged_file_is_not_a_pass() {
    let d = scratch("gltf");
    let (rig, clip) = fixtures(&d, 600);
    let (o, plan) = plan_adaptive(&d, &rig, &clip, "p", &[]);
    assert_eq!(code(&o), 0);
    let glb = d.join("preview.glb");
    let exp = d.join("fk.npz");
    let o =
        run(&["export-gltf", "--rig", s(&rig), "--plan-dir", s(&plan), "--out", s(&glb), "--expected-out", s(&exp)]);
    assert_eq!(code(&o), 0, "{}", String::from_utf8_lossy(&o.stderr));
    let g = doc(&o);
    assert_eq!(gate(&g, "GT01")["status"], "PASS");
    assert_eq!(gate(&g, "GT02")["status"], "PASS");
    assert!(gate(&g, "GT01")["value"].as_f64().unwrap() <= 1e-5);
    assert!(exp.is_file());
    // an existing output needs --overwrite
    let o = run(&["export-gltf", "--rig", s(&rig), "--plan-dir", s(&plan), "--out", s(&glb)]);
    assert_eq!(code(&o), 3);
    // an independent re-read passes
    let o = run(&["check-gltf", "--rig", s(&rig), "--plan-dir", s(&plan), "--glb", s(&glb)]);
    assert_eq!(code(&o), 0);
    // a truncated file is rejected, a file with a flipped body byte is not a pass
    let bytes = fs::read(&glb).unwrap();
    let cut = d.join("cut.glb");
    fs::write(&cut, &bytes[..bytes.len() - 9]).unwrap();
    let o = run(&["check-gltf", "--rig", s(&rig), "--plan-dir", s(&plan), "--glb", s(&cut)]);
    assert_eq!(code(&o), 1);
    let mut bent = bytes.clone();
    let at = bent.len() - 2; // the exponent byte of the last float of the animation data
    bent[at] ^= 0x40;
    let bent_p = d.join("bent.glb");
    fs::write(&bent_p, &bent).unwrap();
    let o = run(&["check-gltf", "--rig", s(&rig), "--plan-dir", s(&plan), "--glb", s(&bent_p)]);
    assert_eq!(code(&o), 1, "a damaged animation must not pass GT01");
}

#[test]
fn a_failed_gltf_export_does_not_leave_a_preview() {
    let d = scratch("gltf-none");
    let (rig, clip) = fixtures(&d, 90);
    let (o, plan) = plan_adaptive(&d, &rig, &clip, "p", &[]);
    assert_eq!(code(&o), 0);
    // the rig of the plan is not the rig given: no preview may appear
    let mut other = chain_rig_value();
    other["geoms"] = json!([]);
    other["sites"] = json!([]);
    let rig2 = d.join("rig2.json");
    fs::write(&rig2, other.to_string()).unwrap();
    let glb = d.join("never.glb");
    let o = run(&["export-gltf", "--rig", s(&rig2), "--plan-dir", s(&plan), "--out", s(&glb)]);
    assert_ne!(code(&o), 0);
    assert!(!glb.exists());
}

#[test]
fn shutter_plan_defines_times_and_refuses_what_it_cannot_define() {
    let d = scratch("shutter");
    let mb = d.join("mb.json");
    let out = d.join("samples.json");
    fs::write(&mb, json!({"use_motion_blur": true, "shutter": 0.5, "position": "CENTER", "steps": 3}).to_string())
        .unwrap();
    let o = run(&["shutter-plan", "--motion-blur", s(&mb), "--frame-start", "1", "--frame-end", "2", "--out", s(&out)]);
    assert_eq!(code(&o), 0, "{}", String::from_utf8_lossy(&o.stderr));
    let v: Value = serde_json::from_str(&fs::read_to_string(&out).unwrap()).unwrap();
    assert_eq!(v["frames"].as_array().unwrap().len(), 6, "{v}");
    for bad in [
        json!({"use_motion_blur": true, "shutter": 0.0, "position": "CENTER", "steps": 3}),
        json!({"use_motion_blur": true, "shutter": 0.5, "position": "MIDDLE", "steps": 3}),
        json!({"use_motion_blur": true, "shutter": 0.5, "position": "CENTER"}),
        json!({"use_motion_blur": null}),
    ] {
        fs::write(&mb, bad.to_string()).unwrap();
        let o = run(&[
            "shutter-plan",
            "--motion-blur",
            s(&mb),
            "--frame-start",
            "1",
            "--frame-end",
            "2",
            "--out",
            s(&out),
            "--overwrite",
        ]);
        assert_ne!(code(&o), 0, "{bad}");
    }
    // blur off needs no sample times
    fs::write(&mb, json!({"use_motion_blur": false}).to_string()).unwrap();
    let o = run(&[
        "shutter-plan",
        "--motion-blur",
        s(&mb),
        "--frame-start",
        "1",
        "--frame-end",
        "2",
        "--out",
        s(&out),
        "--overwrite",
    ]);
    assert!(matches!(code(&o), 0 | 1), "{}", code(&o));
}
