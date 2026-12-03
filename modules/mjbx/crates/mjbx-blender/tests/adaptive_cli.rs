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

// --- check-adaptive: the clip's hits, the plan's grid, stale plans, blur sub-samples ----------------------------------

use std::collections::BTreeMap;

use mjbx_blender::fk::Fk;
use mjbx_blender::plan::{ImportOpts, plan_import};
use mjbx_blender::reduce::truth_positions;
use mjbx_core::clipdata::Event;
use mjbx_core::time::Fps;
use mjbx_io::clipfile::ClipFile;
use mjbx_io::npy::NpyArray;
use mjbx_io::npz::write_npz;

/// A clip with a contact frame and `hits` as events (kind `kontakt`) on the 30 Hz grid of the synthetic clip.
fn clip_with_events(n: usize, hits: &[usize]) -> ClipFile {
    let mut cf = wiggly_clip(n);
    cf.clip.events = hits
        .iter()
        .map(|&h| {
            let t = h as f64 / 30.0;
            Event { kind: "kontakt".into(), t_sim: t, frame_sub: mjbx_core::time::frame_sub_of(t, 0.0).unwrap() }
        })
        .collect();
    cf
}

fn save_clip(d: &Path, name: &str, cf: &ClipFile) -> PathBuf {
    let (npz, side) = write_clip(cf).unwrap();
    let p = d.join(format!("{name}.npz"));
    fs::write(&p, npz).unwrap();
    fs::write(d.join(format!("{name}.json")), side).unwrap();
    p
}

/// Blender and truth archives of a clip: Blender equals the truth plus `bump_mm` on object 0 at `bump_tick`.
fn archives(d: &Path, cf: &ClipFile, bump: Option<(usize, f64)>) -> (PathBuf, PathBuf) {
    let rig = mjbx_blender::rig::RigDesc::from_json(&chain_rig_value().to_string()).unwrap();
    let dense =
        plan_import(cf, &rig, &ImportOpts { scene_fps: Fps::F30, frame_start: 0, stride: 1, name: None }).unwrap();
    let fk = Fk::new(&rig).unwrap();
    let n = dense.frames.len();
    let pos = truth_positions(&fk, &dense.values, n).unwrap();
    let k = fk.keys().len();
    let flat: Vec<f64> = pos.iter().flatten().copied().collect();
    let mut b = flat.clone();
    if let Some((t, mm)) = bump {
        b[t * k * 3] += mm / 1000.0;
    }
    let names = NpyArray::from_strings(&fk.keys()).unwrap();
    let frames: Vec<f64> = (0..n).map(|t| t as f64).collect();
    let arch = |p: &[f64]| -> Vec<u8> {
        let mut m = BTreeMap::new();
        m.insert("names".to_string(), names.clone());
        m.insert("pos".to_string(), NpyArray::from_f64(&[n, k, 3], p).unwrap());
        m.insert("frames".to_string(), NpyArray::from_f64(&[n], &frames).unwrap());
        write_npz(&m).unwrap()
    };
    let (bp, tp) = (d.join("blender.npz"), d.join("truth.npz"));
    fs::write(&bp, arch(&b)).unwrap();
    fs::write(&tp, arch(&flat)).unwrap();
    (bp, tp)
}

fn check_adaptive(d: &Path, plan: &Path, extra: &[&str]) -> Output {
    let (bp, tp) = (d.join("blender.npz"), d.join("truth.npz"));
    let mut a = vec!["check-adaptive", "--plan-dir", s(plan), "--blender", s(&bp), "--truth", s(&tp), "--stride", "1"];
    a.extend_from_slice(extra);
    run(&a)
}

#[test]
fn check_adaptive_verifies_every_hit_of_the_clip_against_the_plans_pins() {
    let d = scratch("events");
    let rig = d.join("rig.json");
    fs::write(&rig, chain_rig_value().to_string()).unwrap();
    let with = clip_with_events(300, &[120, 250]);
    let clip = save_clip(&d, "clip", &with);
    let (o, plan) = plan_adaptive(&d, &rig, &clip, "p", &[]);
    assert_eq!(code(&o), 0, "{}", String::from_utf8_lossy(&o.stderr));
    archives(&d, &with, None);
    let g = doc(&check_adaptive(&d, &plan, &["--clip", s(&clip)]));
    assert_eq!(gate(&g, "AT01")["status"], "PASS", "{g}");
    assert_eq!(gate(&g, "AT02")["status"], "PASS", "{g}");
    assert_eq!(gate(&g, "AT02")["detail"]["expected_event_ticks"], 3, "contact frame and two hits");
    // a sidecar of the same length with the events dropped is not the clip the plan was made from: refused, never
    // a PASS of AT02 (the plan pins what the full clip says, the thinner clip would ask for less)
    let bare = wiggly_clip(300);
    let bare_clip = save_clip(&d, "bare", &bare);
    let (o, bare_plan) = plan_adaptive(&d, &rig, &bare_clip, "pb", &[]);
    assert_eq!(code(&o), 0);
    let o = check_adaptive(&d, &bare_plan, &["--clip", s(&clip)]);
    assert_ne!(code(&o), 0, "the clip given is not the one the bare plan was made from");
    assert!(String::from_utf8_lossy(&o.stderr).contains("not the one the plan was made from"));
    let o = check_adaptive(&d, &plan, &["--clip", s(&bare_clip)]);
    assert_ne!(code(&o), 0, "and the clip with fewer events is not the one the full plan was made from");
    // same npz, other sidecar (fewer events): refused too
    let thin = clip_with_events(300, &[120]);
    let thin_clip = save_clip(&d, "thin", &thin);
    let thin_json = d.join("thin.json");
    let o = check_adaptive(&d, &plan, &["--clip", s(&clip), "--sidecar", s(&thin_json)]);
    assert_ne!(code(&o), 0, "the same npz with a sidecar that lists fewer events is not the plan's clip");
    let _ = thin_clip;
    // an error at a hit tick fails AT02 even where AT01 (a render frame) is the same tick
    archives(&d, &with, Some((250, 1.5)));
    let g = doc(&check_adaptive(&d, &plan, &["--clip", s(&clip)]));
    assert_eq!(gate(&g, "AT02")["status"], "FAIL");
    // a clip whose tick count is not the plan's is not the plan's clip
    let other = save_clip(&d, "other", &clip_with_events(299, &[120]));
    let o = check_adaptive(&d, &plan, &["--clip", s(&other)]);
    assert_ne!(code(&o), 0);
}

#[test]
fn check_adaptive_without_the_events_is_notm_and_the_allow_flag_is_a_warn() {
    let d = scratch("noevents");
    let rig = d.join("rig.json");
    fs::write(&rig, chain_rig_value().to_string()).unwrap();
    let mut cf = clip_with_events(300, &[120]);
    // what `import-rec` writes without --events: no events and a sidecar that says so
    cf.meta_extra
        .insert("import".into(), json!({"source": "match-rec", "events": "none", "foot_contact_flags": "none"}));
    let clip = save_clip(&d, "clip", &cf);
    let (o, plan) = plan_adaptive(&d, &rig, &clip, "p", &[]);
    assert_eq!(code(&o), 0);
    archives(&d, &cf, None);
    let g = doc(&check_adaptive(&d, &plan, &["--clip", s(&clip)]));
    assert_eq!(gate(&g, "AT02")["status"], "NOTM", "{g}");
    assert!(gate(&g, "AT02")["detail"]["reason"].as_str().unwrap().contains("not available"));
    let g = doc(&check_adaptive(&d, &plan, &["--clip", s(&clip), "--allow-unknown-contacts"]));
    assert_eq!(gate(&g, "AT02")["status"], "WARN", "{g}");
    assert!(gate(&g, "AT02")["detail"]["reason"].as_str().unwrap().contains("NOT pinned"));
    assert_eq!(gate(&g, "AT02")["detail"]["hits_pinned"], false);
    // no clip given: nothing is known about the hits either
    let g = doc(&check_adaptive(&d, &plan, &[]));
    assert_eq!(gate(&g, "AT02")["status"], "NOTM");
    let g = doc(&check_adaptive(&d, &plan, &["--allow-unknown-contacts"]));
    assert_eq!(gate(&g, "AT02")["status"], "WARN");
}

#[test]
fn check_adaptive_stride_and_frames_must_be_the_plans() {
    let d = scratch("grid");
    let rig = d.join("rig.json");
    fs::write(&rig, chain_rig_value().to_string()).unwrap();
    let cf = clip_with_events(300, &[120]);
    let clip = save_clip(&d, "clip", &cf);
    let (o, plan) = plan_adaptive(&d, &rig, &clip, "p", &[]);
    assert_eq!(code(&o), 0);
    archives(&d, &cf, None);
    let (bp, tp) = (d.join("blender.npz"), d.join("truth.npz"));
    // stride 2 on a plan with one tick per frame: AT01 would judge other ticks
    let o = run(&[
        "check-adaptive",
        "--plan-dir",
        s(&plan),
        "--blender",
        s(&bp),
        "--truth",
        s(&tp),
        "--stride",
        "2",
        "--clip",
        s(&clip),
    ]);
    let g = doc(&o);
    assert_eq!(gate(&g, "AT01")["status"], "NOTM", "{g}");
    // frames recorded on one side only: the archives do not describe the same ticks
    let mut m = mjbx_io::npz::read_npz(&fs::read(&bp).unwrap(), &mjbx_io::limits::Limits::default()).unwrap();
    m.remove("frames");
    fs::write(&bp, write_npz(&m).unwrap()).unwrap();
    let o = check_adaptive(&d, &plan, &["--clip", s(&clip)]);
    assert_eq!(code(&o), 1);
    assert!(o.stdout.is_empty(), "an inconsistent pair of archives is an error, not a gate document");
    // frames recorded on neither side: the render frame set is unverified -> NOTM
    let mut m = mjbx_io::npz::read_npz(&fs::read(&tp).unwrap(), &mjbx_io::limits::Limits::default()).unwrap();
    m.remove("frames");
    fs::write(&tp, write_npz(&m).unwrap()).unwrap();
    let g = doc(&check_adaptive(&d, &plan, &["--clip", s(&clip)]));
    assert_eq!(gate(&g, "AT01")["status"], "NOTM", "{g}");
    assert!(gate(&g, "AT01")["detail"]["reason"].as_str().unwrap().contains("not recorded"));
}

#[test]
fn a_failed_adaptive_plan_removes_the_plan_of_an_earlier_run() {
    let d = scratch("stale");
    let (rig, clip) = fixtures(&d, 300);
    let (o, plan) = plan_adaptive(&d, &rig, &clip, "p", &[]);
    assert_eq!(code(&o), 0);
    assert!(plan.join("plan.json").exists());
    // a reduction that cannot converge: eps 0.001 mm with one repair round is not reachable by the splitter alone;
    // --no-dense-fallback turns the non-convergence into a failed command
    let o = run(&[
        "plan",
        "--rig",
        s(&rig),
        "--clip",
        s(&clip),
        "--out-dir",
        s(&plan),
        "--mode",
        "adaptive",
        "--eps-mm",
        "0.0000001",
        "--dp-window",
        "2",
        "--no-dense-fallback",
        "--overwrite",
    ]);
    assert_eq!(code(&o), 1, "{}", String::from_utf8_lossy(&o.stdout));
    assert!(!plan.join("plan.json").exists(), "the stale plan.json must not survive a failed reduction");
    assert!(!plan.join("plan.npz").exists());
    // without --overwrite a stale plan is refused instead of removed
    let (o, plan2) = plan_adaptive(&d, &rig, &clip, "p2", &[]);
    assert_eq!(code(&o), 0);
    let o = run(&[
        "plan",
        "--rig",
        s(&rig),
        "--clip",
        s(&clip),
        "--out-dir",
        s(&plan2),
        "--mode",
        "adaptive",
        "--eps-mm",
        "0.0000001",
        "--dp-window",
        "2",
        "--no-dense-fallback",
    ]);
    assert_ne!(code(&o), 0);
    assert!(plan2.join("plan.json").exists(), "nothing was removed without --overwrite");
}

#[test]
fn blur_subsamples_are_recorded_and_need_adaptive_mode() {
    let d = scratch("blur");
    let (rig, clip) = fixtures(&d, 200);
    let (o, plan) = plan_adaptive(&d, &rig, &clip, "p", &["--blur-subsamples", "4"]);
    assert_eq!(code(&o), 0, "{}", String::from_utf8_lossy(&o.stderr));
    let head: Value = serde_json::from_str(&fs::read_to_string(plan.join("plan.json")).unwrap()).unwrap();
    assert_eq!(head["report"]["reduction"]["subticks"], 4);
    assert!(head["report"]["reduction"]["final_sub_max_mm_f32_sim"].as_f64().unwrap() <= 0.975);
    // the error between ticks is bounded by default, whatever the blur: 0 has to be asked for
    let (o, pland) = plan_adaptive(&d, &rig, &clip, "pd", &[]);
    assert_eq!(code(&o), 0);
    let head: Value = serde_json::from_str(&fs::read_to_string(pland.join("plan.json")).unwrap()).unwrap();
    assert_eq!(head["report"]["reduction"]["subticks"], 4, "the CLI default bounds the interval");
    let (o, plan0) = plan_adaptive(&d, &rig, &clip, "p0", &["--blur-subsamples", "0"]);
    assert_eq!(code(&o), 0);
    let head: Value = serde_json::from_str(&fs::read_to_string(plan0.join("plan.json")).unwrap()).unwrap();
    assert_eq!(head["report"]["reduction"]["subticks"], 0);
    let (o, _) = plan_adaptive(&d, &rig, &clip, "p17", &["--blur-subsamples", "17"]);
    assert_ne!(code(&o), 0, "more than 16 interior points is out of range");
    let od = d.join("dense");
    let o = run(&["plan", "--rig", s(&rig), "--clip", s(&clip), "--out-dir", s(&od), "--blur-subsamples", "4"]);
    assert_eq!(code(&o), 2, "--blur-subsamples without --mode adaptive is a usage error");
}

#[test]
fn the_ends_of_the_clip_are_not_a_contact_source() {
    // no contact frame, no events, foot flags that never change: the only pinned ticks are the two ends. The ends are
    // measured (end_ticks_max_mm) but they are not what AT02 is for: SKIP when the flags were measured, NOTM when not
    let d = scratch("ends");
    let rig = d.join("rig.json");
    fs::write(&rig, chain_rig_value().to_string()).unwrap();
    let mut cf = wiggly_clip(120);
    cf.clip.contact_frame = -1;
    cf.clip.events.clear();
    cf.clip.foot_contact_left = vec![false; 120];
    cf.clip.foot_contact_right = vec![false; 120];
    let clip = save_clip(&d, "clip", &cf);
    let (o, plan) = plan_adaptive(&d, &rig, &clip, "p", &[]);
    assert_eq!(code(&o), 0, "{}", String::from_utf8_lossy(&o.stderr));
    archives(&d, &cf, None);
    let g = doc(&check_adaptive(&d, &plan, &["--clip", s(&clip)]));
    assert_eq!(gate(&g, "AT02")["status"], "SKIP", "{g}");
    assert!(gate(&g, "AT02")["detail"]["reason"].as_str().unwrap().contains("no contact frame"));
    // the same clip written by import-rec with events.json but no hit in it: flags unknown, nothing to pin -> NOTM
    cf.meta_extra
        .insert("import".into(), json!({"source": "match-rec", "events": "imported", "foot_contact_flags": "none"}));
    let clip2 = save_clip(&d, "clip2", &cf);
    let (o, plan2) = plan_adaptive(&d, &rig, &clip2, "p2", &[]);
    assert_eq!(code(&o), 0);
    let g = doc(&check_adaptive(&d, &plan2, &["--clip", s(&clip2)]));
    assert_eq!(gate(&g, "AT02")["status"], "NOTM", "{g}");
    let g = doc(&check_adaptive(&d, &plan2, &["--clip", s(&clip2), "--allow-unknown-contacts"]));
    assert_eq!(gate(&g, "AT02")["status"], "WARN");
}

#[test]
fn the_expected_positions_file_carries_the_plans_scene_rate() {
    let d = scratch("gltf-fps");
    let (rig, clip) = fixtures(&d, 90);
    for (scene_fps, want) in [("15", 15.0), ("30", 30.0)] {
        let od = d.join(format!("p{want:.0}"));
        let o = run(&[
            "plan",
            "--rig",
            s(&rig),
            "--clip",
            s(&clip),
            "--out-dir",
            s(&od),
            "--mode",
            "adaptive",
            "--scene-fps",
            scene_fps,
        ]);
        assert_eq!(code(&o), 0, "{}", String::from_utf8_lossy(&o.stderr));
        let (glb, exp) = (od.join("p.glb"), od.join("fk.npz"));
        let o =
            run(&["export-gltf", "--rig", s(&rig), "--plan-dir", s(&od), "--out", s(&glb), "--expected-out", s(&exp)]);
        assert_eq!(code(&o), 0, "{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr));
        let m = mjbx_io::npz::read_npz(&fs::read(&exp).unwrap(), &mjbx_io::limits::Limits::default()).unwrap();
        let fps = m["fps"].f64s().unwrap();
        assert_eq!(fps.len(), 1);
        assert!((fps[0] - want).abs() < 1e-9, "{} against {want}", fps[0]);
    }
}

#[test]
fn the_plan_records_the_blur_it_assumed_and_mb01_holds_the_scene_against_it() {
    let d = scratch("blurdecl");
    let rig = d.join("rig.json");
    fs::write(&rig, chain_rig_value().to_string()).unwrap();
    let cf = clip_with_events(300, &[120]);
    let clip = save_clip(&d, "clip", &cf);
    archives(&d, &cf, None);
    let off = d.join("mb_off.json");
    fs::write(&off, r#"{"use_motion_blur": false, "source": "input"}"#).unwrap();
    let on = d.join("mb_on.json");
    fs::write(&on, r#"{"use_motion_blur": true, "shutter": 0.5, "position": "CENTER", "steps": 5, "source": "input"}"#)
        .unwrap();
    // a plan made declaring blur off still bounds the error between ticks (the default), and says what it assumed
    let (o, plan_off) = plan_adaptive(&d, &rig, &clip, "poff", &["--blur-declared", "off"]);
    assert_eq!(code(&o), 0, "{}", String::from_utf8_lossy(&o.stderr));
    let head: Value = serde_json::from_str(&fs::read_to_string(plan_off.join("plan.json")).unwrap()).unwrap();
    assert_eq!(head["report"]["blur_declared"], "off");
    assert_eq!(head["report"]["reduction"]["subticks"], 4);
    assert_eq!(head["report"]["identity"]["clip_sha256"].as_str().unwrap().len(), 64);
    let g = doc(&check_adaptive(&d, &plan_off, &["--clip", s(&clip), "--motion-blur", s(&off)]));
    assert_eq!(gate(&g, "MB01")["status"], "SKIP", "{g}");
    assert!(gate(&g, "MB01")["detail"]["reason"].as_str().unwrap().contains("caller stated"), "{g}");
    // the scene has blur, the plan said off: not covered, never a silent SKIP and not a PASS
    let g = doc(&check_adaptive(&d, &plan_off, &["--clip", s(&clip), "--motion-blur", s(&on)]));
    assert_eq!(gate(&g, "MB01")["status"], "NOTM", "{g}");
    assert_eq!(gate(&g, "MB01")["detail"]["plan_blur"], "off");
    // a plan that declares nothing is covered by nothing either
    let (o, plan_none) = plan_adaptive(&d, &rig, &clip, "pnone", &[]);
    assert_eq!(code(&o), 0);
    let g = doc(&check_adaptive(&d, &plan_none, &["--clip", s(&clip), "--motion-blur", s(&on)]));
    assert_eq!(gate(&g, "MB01")["status"], "NOTM", "{g}");
    // a plan reduced with no bound between ticks and a blurred scene
    let (o, plan_zero) = plan_adaptive(&d, &rig, &clip, "pzero", &["--blur-declared", "on", "--blur-subsamples", "0"]);
    assert_eq!(code(&o), 0);
    let g = doc(&check_adaptive(&d, &plan_zero, &["--clip", s(&clip), "--motion-blur", s(&on)]));
    assert_eq!(gate(&g, "MB01")["status"], "NOTM", "{g}");
    assert_eq!(gate(&g, "MB01")["detail"]["plan_subticks"], 0);
    // the declaration is on or off
    let (o, _) = plan_adaptive(&d, &rig, &clip, "pbad", &["--blur-declared", "maybe"]);
    assert_eq!(code(&o), 2);
    let od = d.join("dense");
    let o = run(&["plan", "--rig", s(&rig), "--clip", s(&clip), "--out-dir", s(&od), "--blur-declared", "on"]);
    assert_eq!(code(&o), 2, "--blur-declared without --mode adaptive is a usage error");
}

#[test]
fn an_event_without_a_player_makes_the_hits_unknown_not_absent() {
    let d = scratch("unattr");
    let rig = d.join("rig.json");
    fs::write(&rig, chain_rig_value().to_string()).unwrap();
    let mut cf = clip_with_events(300, &[120]);
    cf.meta_extra.insert(
        "import".into(),
        json!({"source": "match-rec", "events": "imported", "events_kept": 1, "events_unattributed": 1,
               "foot_contact_flags": "none"}),
    );
    let clip = save_clip(&d, "clip", &cf);
    let (o, plan) = plan_adaptive(&d, &rig, &clip, "p", &[]);
    assert_eq!(code(&o), 0);
    archives(&d, &cf, None);
    let g = doc(&check_adaptive(&d, &plan, &["--clip", s(&clip)]));
    assert_eq!(gate(&g, "AT02")["status"], "NOTM", "{g}");
    assert!(gate(&g, "AT02")["detail"]["reason"].as_str().unwrap().contains("name no player"), "{g}");
    let g = doc(&check_adaptive(&d, &plan, &["--clip", s(&clip), "--allow-unknown-contacts"]));
    assert_eq!(gate(&g, "AT02")["status"], "WARN", "{g}");
    assert_eq!(gate(&g, "AT02")["detail"]["hits_pinned"], false);
}

#[test]
fn a_plan_that_records_no_clip_identity_cannot_vouch_for_the_clip_given() {
    let d = scratch("noident");
    let rig = d.join("rig.json");
    fs::write(&rig, chain_rig_value().to_string()).unwrap();
    let cf = clip_with_events(300, &[120]);
    let clip = save_clip(&d, "clip", &cf);
    let (o, plan) = plan_adaptive(&d, &rig, &clip, "p", &[]);
    assert_eq!(code(&o), 0);
    archives(&d, &cf, None);
    // a plan of an older version: the same file without its identity record
    let mut head: Value = serde_json::from_str(&fs::read_to_string(plan.join("plan.json")).unwrap()).unwrap();
    head["report"].as_object_mut().unwrap().remove("identity").unwrap();
    fs::write(plan.join("plan.json"), head.to_string()).unwrap();
    let g = doc(&check_adaptive(&d, &plan, &["--clip", s(&clip)]));
    assert_eq!(gate(&g, "AT02")["status"], "NOTM", "{g}");
    assert!(gate(&g, "AT02")["detail"]["reason"].as_str().unwrap().contains("clip identity"), "{g}");
}
