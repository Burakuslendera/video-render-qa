//! Package A3 part 2 (#67 items 1, 4, 8; #116 item 1): the frame rate of the scene is classified by `classify_blender`
//! (not the legacy bool), a bad rate is FAIL or NOTM and never PASS, `--scene-frame-start`, the f32 range tolerance and
//! forward kinematics that overflow.

mod check_common;

use check_common::*;
use mjbx_core::clipdata::FlagMatrix;
use mjbx_core::time::Fps;
use mjbx_io::gate::{GateDoc, Status};
use mjbx_io::npy::NpyArray;
use serde_json::json;

/// Make the clip run at `f` and the scene at `scene_fps / base` (frame times and the 600 Hz flag rows follow the clip rate).
fn set_rate(fx: &mut Fx, f: Fps, scene_fps: u32, base: f64) {
    fx.cf.clip.fps = f;
    fx.cf.clip.fps_stored = f.as_f64();
    fx.cf.clip.t = (0..N as i64).map(|i| f.frame_to_seconds(i)).collect();
    let ticks: Vec<i64> = (0..N as i64).map(|i| f.frame_to_tick(i).unwrap().tick.0).collect();
    let rows = (ticks[N - 1] - ticks[0] + 1) as usize;
    fx.cf.clip.t_tick = Some(ticks);
    fx.cf.clip.contact_flags = Some(FlagMatrix { rows, cols: 2, data: vec![true; rows * 2] });
    info_mut(fx)["fps"] = json!(scene_fps);
    info_mut(fx)["fps_base"] = json!(base);
}

fn x09(fx: &Fx) -> GateDoc {
    fx.run(&["X09"]).unwrap()
}

#[test]
fn x09_exact_ntsc_rates_pass_and_only_a_non_ntsc_fraction_warns() {
    // (scene fps, base, clip rate): 25, 48, 50/1.001 were WARN ("not one of the standard rates") through the legacy bool
    let b = 1.001;
    for (scene_fps, clip) in [
        (24u32, Fps::NTSC24),
        (30, Fps::NTSC30),
        (60, Fps::NTSC60),
        (25, Fps::new(25000, 1001).unwrap()),
        (48, Fps::new(48000, 1001).unwrap()),
        (50, Fps::new(50000, 1001).unwrap()),
        (120, Fps::new(120000, 1001).unwrap()),
        (7, Fps::new(7000, 1001).unwrap()),
    ] {
        let mut fx = Fx::good();
        set_rate(&mut fx, clip, scene_fps, b);
        let d = x09(&fx);
        assert_eq!(st(&d, "X09"), Status::Pass, "{scene_fps}/1.001: {:?}", gate(&d, "X09").detail);
        assert_eq!(gate(&d, "X09").detail["scene_rate_spelling"], "Ntsc");
        // the scene as Blender stores the base (float32)
        info_mut(&mut fx)["fps_base"] = json!(f64::from(1.001f32));
        assert_eq!(st(&x09(&fx), "X09"), Status::Pass, "{scene_fps}/f32(1.001)");
    }
    // whole rates pass
    let mut fx = Fx::good();
    set_rate(&mut fx, Fps::F25, 25, 1.0);
    let d = x09(&fx);
    assert_eq!(
        (st(&d, "X09"), gate(&d, "X09").detail["scene_rate_spelling"].clone()),
        (Status::Pass, json!("Integer"))
    );
    // 10 / 3 fps is neither: WARN, exit 0 (unchanged)
    let mut fx = Fx::good();
    set_rate(&mut fx, Fps::new(10, 3).unwrap(), 10, 3.0);
    let d = x09(&fx);
    assert_eq!(st(&d, "X09"), Status::Warn, "{:?}", gate(&d, "X09").detail);
    assert_eq!(gate(&d, "X09").detail["scene_rate_spelling"], "Approx");
    // the reason names the scene rate, not the clip's decimal spelling (the clip of an odd scene rate is a decimal too)
    let w = gate(&d, "X09").detail["warnings"].to_string();
    assert!(w.contains("neither a whole number") && !w.contains("clip stores its rate"), "{w}");
    assert_eq!(d.exit_code(), 0);
    // 30 / 1.002: the clip matches the scene, still a rate nobody uses: WARN
    let mut fx = Fx::good();
    let odd = Fps::new(30000, 1002).unwrap();
    set_rate(&mut fx, odd, 30, 1.002);
    assert_eq!(st(&x09(&fx), "X09"), Status::Warn);
}

#[test]
fn x09_a_scene_rate_blender_cannot_give_is_fail_never_pass() {
    // the pair is refused by classify_blender (base under 1e-4, base over 1e6): FAIL naming the base
    for base in [5.0e-5, 7.0e-5, 9.0e-5, 1.0e-5, 2.0e6] {
        for sidecar_density in [false, true] {
            let mut fx = Fx::good();
            info_mut(&mut fx)["fps_base"] = json!(base);
            if sidecar_density {
                fx.cf.meta_extra.insert("scene_density".into(), json!(1));
            }
            let d = x09(&fx);
            assert_eq!(st(&d, "X09"), Status::Fail, "base {base}: {:?}", gate(&d, "X09").detail);
            assert!(gate(&d, "X09").detail["failed"].to_string().contains("fps_base"), "{base}");
            assert_eq!(d.exit_code(), 1);
        }
    }
    // a pair whose rate overflows u32 (fps 4e9 / base 1/10000 is 4e13 fps, fps 3e9 / 0.5 is 6e9 fps)
    for (fps, base) in [(4_000_000_000u32, 1.0e-4), (3_000_000_000, 0.5)] {
        let mut fx = Fx::good();
        info_mut(&mut fx)["fps"] = json!(fps);
        info_mut(&mut fx)["fps_base"] = json!(base);
        let d = x09(&fx);
        assert_eq!(st(&d, "X09"), Status::Fail, "fps {fps} base {base}: {:?}", gate(&d, "X09").detail);
    }
}

#[test]
fn x04_a_scene_rate_blender_cannot_give_is_not_measured_never_pass() {
    // density_of cannot tell the scene frames per clip step: the frame count is not compared, the gap names the base
    for base in [5.0e-5, 7.0e-5, 9.0e-5] {
        let mut fx = Fx::good();
        info_mut(&mut fx)["fps_base"] = json!(base);
        let d = fx.run(&["X04"]).unwrap();
        assert_eq!(st(&d, "X04"), Status::Notm, "base {base}: {:?}", gate(&d, "X04").detail);
        assert!(gate(&d, "X04").detail["not_measured"].to_string().contains("fps_base"), "{base}");
        assert_eq!(d.exit_code(), 1);
    }
}

#[test]
fn x04_an_ntsc_scene_rate_equal_to_the_clip_rate_is_density_one() {
    // 25/1.001 matched the clip rate through the legacy path too; the frame count is compared (not a gap)
    let mut fx = Fx::good();
    set_rate(&mut fx, Fps::new(25000, 1001).unwrap(), 25, f64::from(1.001f32));
    fx.cf.meta_extra.remove("scene_density");
    let d = fx.run(&["X04"]).unwrap();
    assert_eq!(gate(&d, "X04").detail["scene_density"], 1, "{:?}", gate(&d, "X04").detail);
    // the clip at another rate than the scene and no density in the sidecar: a gap, not a guess
    let mut fx = Fx::good();
    set_rate(&mut fx, Fps::F60, 25, f64::from(1.001f32));
    let d = fx.run(&["X04"]).unwrap();
    assert_eq!(st(&d, "X04"), Status::Notm);
    assert!(gate(&d, "X04").detail["not_measured"].to_string().contains("no scene_density"));
}

// ---------------------------------------------------------------------------------------------- #67 item 1

fn sim_clip() -> Fx {
    let mut fx = Fx::good();
    fx.cf.meta_extra.remove("scene_frame_start");
    fx.cf.meta_extra.remove("scene_density");
    fx
}

fn start_gap(d: &GateDoc) -> bool {
    gate(d, "X04").detail.get("not_measured").is_some_and(|v| v.to_string().contains("scene start was not compared"))
}

#[test]
fn x04_scene_frame_start_option_compares_the_start_of_a_sim_clip() {
    let mut fx = sim_clip();
    // not given: the start is a gap (as before)
    let d = fx.run(&["X04"]).unwrap();
    assert!(start_gap(&d), "{:?}", gate(&d, "X04").detail);
    assert_eq!(gate(&d, "X04").detail["scene_frame_start_source"], "none");
    let before = cov(&d, "X04");
    // given and equal to the scene start (1): the gap is gone, one more unit is compared, the gate is still not a PASS
    fx.frame_start_arg = Some(1);
    let d = fx.run(&["X04"]).unwrap();
    assert!(!start_gap(&d), "{:?}", gate(&d, "X04").detail);
    assert_eq!(cov(&d, "X04").0, before.0 + 1);
    assert_eq!(cov(&d, "X04").1, before.1, "the extent is the same, only the compared part grows");
    assert_eq!(st(&d, "X04"), Status::Notm, "the stance flags have no independent reader");
    assert_eq!(gate(&d, "X04").detail["scene_frame_start_source"], "--scene-frame-start");
    // given and different: FAIL, naming both numbers
    for wrong in [0, 2, -1, i64::MAX, i64::MIN] {
        fx.frame_start_arg = Some(wrong);
        let d = fx.run(&["X04"]).unwrap();
        assert_eq!(st(&d, "X04"), Status::Fail, "{wrong}: {:?}", gate(&d, "X04").detail);
        let f = gate(&d, "X04").detail["failed"].to_string();
        assert!(f.contains(&wrong.to_string()) && f.contains("starts at 1"), "{f}");
    }
}

#[test]
fn x04_the_sidecar_start_and_the_option_must_agree() {
    let mut fx = Fx::good(); // sidecar says 1
    fx.frame_start_arg = Some(1);
    let d = fx.run(&["X04"]).unwrap();
    assert_ne!(st(&d, "X04"), Status::Fail, "{:?}", gate(&d, "X04").detail);
    assert_eq!(gate(&d, "X04").detail["scene_frame_start_source"], "sidecar");
    // they differ: FAIL even though the sidecar value equals the scene start (one of the two statements is wrong)
    fx.frame_start_arg = Some(5);
    let d = fx.run(&["X04"]).unwrap();
    assert_eq!(st(&d, "X04"), Status::Fail, "{:?}", gate(&d, "X04").detail);
    assert!(gate(&d, "X04").detail["failed"].to_string().contains("--scene-frame-start says 5"));
    // the sidecar value is not an integer: FAIL whatever the option says
    let mut fx = Fx::good();
    fx.cf.meta_extra.insert("scene_frame_start".into(), json!("one"));
    fx.frame_start_arg = Some(1);
    assert_eq!(st(&fx.run(&["X04"]).unwrap(), "X04"), Status::Fail);
}

// ---------------------------------------------------------------------------------------------- #67 item 4

/// What a `float32` store (a Blender LIMIT_ROTATION limit, `range - qpos0` read back plus `qpos0`) does to a range.
fn through_f32(r: [f64; 2], q0: f64) -> [f64; 2] {
    [f64::from((r[0] - q0) as f32) + q0, f64::from((r[1] - q0) as f32) + q0]
}

#[test]
fn x01_the_float32_storage_of_a_scene_range_is_inside_the_tolerance_and_a_real_difference_is_not() {
    // measured over 2e6 random values per band: the worst float32 error of a range value of magnitude below 8 rad is 2.4e-7 (half an ulp
    // of [4, 8)), a quarter of RANGE_TOL; at 32 rad it would be 1.9e-6, which X01 reports as a FAIL, never hides
    let worst = (0..2000)
        .map(|i| {
            let r = [-(0.001 + f64::from(i) * 0.0037) - 0.123456789, 0.002 + f64::from(i) * 0.0031 + 0.987654321];
            let s = through_f32(r, 0.1234);
            (s[0] - r[0]).abs().max((s[1] - r[1]).abs())
        })
        .fold(0.0f64, f64::max);
    assert!(worst < 0.5 * mjbx_io::check::RANGE_TOL, "{worst:e}");
    let mut fx = Fx::good();
    fx.drop.push("model"); // judge the scene against the sidecar only
    let exact = [-1.2345678912345, 1.0987654321987];
    fx.cf.meta_extra.insert(
        "joints".into(),
        json!({"elbow": {"qposadr": 7, "range_rad": [-1.5, 1.5]}, "hip": {"qposadr": 8, "range_rad": exact},
               "knee": {"qposadr": 9, "range_rad": [-1.0, 1.0]}, "wrist": {"qposadr": 10, "range_rad": [-1.2, 1.2]}}),
    );
    set_bone(&mut fx, "hip", "range_rad", json!(through_f32(exact, 0.0)));
    let d = fx.run(&["X01"]).unwrap();
    assert_eq!(st(&d, "X01"), Status::Pass, "a float32 stored scene range must pass: {:?}", gate(&d, "X01").detail);
    // 1.5e-6 away (an exporter that kept five decimals, say) is outside the tolerance
    set_bone(&mut fx, "hip", "range_rad", json!([exact[0] + 1.5e-6, exact[1]]));
    let d = fx.run(&["X01"]).unwrap();
    assert_eq!(st(&d, "X01"), Status::Fail, "{:?}", gate(&d, "X01").detail);
    // 0.5e-6 is inside it
    set_bone(&mut fx, "hip", "range_rad", json!([exact[0] + 0.5e-6, exact[1] - 0.5e-6]));
    assert_eq!(st(&fx.run(&["X01"]).unwrap(), "X01"), Status::Pass);
}

// ---------------------------------------------------------------------------------------------- #67 item 8

/// The golden model with the offset of body `body_pos` (an attribute text of the model) replaced by `to`.
fn fk_model(fx: &Fx, body_pos: &str, to: &str) -> String {
    let m = fx.model.replace(&format!("pos=\"{body_pos}\""), &format!("pos=\"{to}\""));
    assert_ne!(m, fx.model, "the model has no body at {body_pos:?}");
    m
}

fn x05_text(d: &GateDoc, key: &str) -> String {
    gate(d, "X05").detail.get(key).map(ToString::to_string).unwrap_or_default()
}

#[test]
fn x05_forward_kinematics_that_overflow_to_nan_are_not_measured_never_pass() {
    // The clip is finite (the reader refuses anything else), the model is finite (1.7e308 is a finite number) and the
    // forward kinematics are not: three offsets of 1.7e308 rotated by a body quaternion give NaN. Measured over the 31
    // frames: the hip anchor "0 0 0.02" and the elbow anchor "0.01 0 0" at
    // 1.7e308 x3 give NaN at all 31 frames. A NaN error is "not measured" for that frame, never "within 1 mm"
    // (mutant R12: dropping the unmeasured counter turned this into a PASS).
    for anchor in ["0 0 0.02", "0.01 0 0"] {
        let mut fx = Fx::good();
        fx.model = fk_model(&fx, anchor, "1.7e308 1.7e308 1.7e308");
        let d = fx.run(&["X05"]).unwrap();
        assert_ne!(st(&d, "X05"), Status::Pass, "{anchor}: {:?}", gate(&d, "X05").detail);
        assert_eq!(st(&d, "X05"), Status::Notm, "{anchor}: {:?}", gate(&d, "X05").detail);
        assert!(
            x05_text(&d, "not_measured").contains("not finite at 31 of 31 frames"),
            "{}",
            x05_text(&d, "not_measured")
        );
        // 4 qpos0 hinges compared, none of the 31 site_world frames: the extent is not covered
        assert_eq!(cov(&d, "X05"), (4, 4 + N as u64), "{anchor}");
        assert_eq!(
            gate(&d, "X05").detail["site_world_err_max_mm"],
            json!(null),
            "no finite error at all is null, never 0.0"
        );
        assert!(gate(&d, "X05").detail.get("failed").is_none(), "{anchor}");
        assert_eq!(d.exit_code(), 1);
    }
}

#[test]
fn x05_frames_that_overflow_do_not_hide_in_a_mixed_run() {
    // thigh offset 1.7e308 x3: 29 frames NaN, 1 frame +-inf, 1 frame finite (measured): the infinite and the finite
    // frame differ from the clip by more than 1 mm (FAIL, 2 frames compared), the 29 NaN frames are not measured and
    // are not counted as compared
    let mut fx = Fx::good();
    fx.model = fk_model(&fx, "0.05 0.02 -0.1", "1.7e308 1.7e308 1.7e308");
    let d = fx.run(&["X05"]).unwrap();
    assert_eq!(st(&d, "X05"), Status::Fail, "{:?}", gate(&d, "X05").detail);
    assert!(x05_text(&d, "not_measured").contains("not finite at 29 of 31 frames"), "{}", x05_text(&d, "not_measured"));
    assert!(x05_text(&d, "failed").contains("at 2 of 31 frames"), "{}", x05_text(&d, "failed"));
    assert_eq!(cov(&d, "X05"), (4 + 2, 4 + N as u64));
}

#[test]
fn x05_forward_kinematics_that_overflow_to_inf_or_a_huge_pose_fail() {
    // +-inf (not NaN) in the model side is a difference of infinite size: FAIL, with the frames counted as compared
    let mut fx = Fx::good();
    fx.model = fk_model(&fx, "0.05 0.02 -0.1", "1.7e308 0 0");
    fx.cf.clip.root_pos[3] = [1.7e308, 1.7e308, 1.7e308];
    let d = fx.run(&["X05"]).unwrap();
    assert_eq!(st(&d, "X05"), Status::Fail, "{:?}", gate(&d, "X05").detail);
    // a finite but enormous root offset in the clip against a site_world that does not follow it: FAIL too
    let mut fx = Fx::good();
    fx.cf.clip.root_pos[5] = [1.0e300, -1.0e300, 1.0e300];
    let d = fx.run(&["X05"]).unwrap();
    assert_eq!(st(&d, "X05"), Status::Fail, "{:?}", gate(&d, "X05").detail);
    assert!(x05_text(&d, "failed").contains("of 31 frames"), "{}", x05_text(&d, "failed"));
}

#[test]
fn x05_a_clip_whose_own_site_world_is_huge_and_a_model_that_overflows_is_never_a_pass() {
    // every combination of {finite, huge finite, NaN-making model} must be FAIL or NOTM
    let sw_huge: Vec<f64> = vec![1.7e308; N * 3];
    for model_huge in [false, true] {
        for site_huge in [false, true] {
            for root_huge in [false, true] {
                if !(model_huge || site_huge || root_huge) {
                    continue;
                }
                let mut fx = Fx::good();
                if model_huge {
                    fx.model = fk_model(&fx, "0.05 0.02 -0.1", "1.7e308 1.7e308 1.7e308");
                }
                if site_huge {
                    fx.cf.arrays_extra.insert("site_world".into(), NpyArray::from_f64(&[N, 3], &sw_huge).unwrap());
                }
                if root_huge {
                    for p in &mut fx.cf.clip.root_pos {
                        *p = [1.7e308, -1.7e308, 1.7e308];
                    }
                }
                let d = fx.run(&["X05"]).unwrap();
                let s = st(&d, "X05");
                assert!(
                    matches!(s, Status::Fail | Status::Notm),
                    "model {model_huge} site {site_huge} root {root_huge}: {s:?} {:?}",
                    gate(&d, "X05").detail
                );
                assert_eq!(d.exit_code(), 1);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------- #67 item 5

#[test]
fn import_ranges_from_a_model_are_exact_and_what_cannot_be_read_is_recorded_not_guessed() {
    use mjbx_io::rec::add_joint_ranges_from_mjcf;
    let fx = Fx::good();
    let mut cf = fx.cf.clone();
    cf.meta_extra.remove("joint_ranges");
    cf.meta_extra.insert("import".into(), json!({"source": "match-rec"}));
    add_joint_ranges_from_mjcf(&mut cf, &fx.model);
    let r = &cf.meta_extra["joint_ranges"];
    assert_eq!(r["elbow"], json!([-1.5, 1.5]));
    assert_eq!(r["hip"], json!([-1.0, 1.0]));
    assert_eq!(r["wrist"], json!([-1.2, 1.2]));
    assert_eq!(cf.meta_extra["import"]["joint_ranges"]["source"], "model");
    assert_eq!(cf.meta_extra["import"]["joint_ranges"]["missing"], json!([]));
    // a clip hinge the model does not define is listed, no range is invented for it
    let mut cf = fx.cf.clone();
    cf.meta_extra.remove("joint_ranges");
    cf.meta_extra.insert("import".into(), json!({}));
    cf.clip.joints.insert("tail".into(), vec![0.0; N]);
    add_joint_ranges_from_mjcf(&mut cf, &fx.model);
    assert_eq!(cf.meta_extra["import"]["joint_ranges"]["missing"], json!(["tail"]));
    assert!(cf.meta_extra["joint_ranges"].get("tail").is_none());
    // a model the range reader cannot read: nothing is written, the reason is recorded
    let mut cf = fx.cf.clone();
    cf.meta_extra.remove("joint_ranges");
    cf.meta_extra.insert("import".into(), json!({}));
    add_joint_ranges_from_mjcf(
        &mut cf,
        "<mujoco><worldbody><body><joint name='knee' range='1 2 3'/></body></worldbody></mujoco>",
    );
    assert!(!cf.meta_extra.contains_key("joint_ranges"));
    assert!(cf.meta_extra["import"]["joint_ranges"]["error"].is_string(), "{:?}", cf.meta_extra["import"]);
    // a decreasing range is an error too, not a swapped one
    let mut cf = fx.cf.clone();
    cf.meta_extra.remove("joint_ranges");
    cf.meta_extra.insert("import".into(), json!({}));
    add_joint_ranges_from_mjcf(
        &mut cf,
        "<mujoco><worldbody><body><joint name='knee' range='2 1'/></body></worldbody></mujoco>",
    );
    assert!(!cf.meta_extra.contains_key("joint_ranges"));
}

// ---------------------------------------------------------------------------------------------- round 1 of the audit

/// A fixture whose sidecar ranges were copied from `fx.model` by import-rec (the note carries the model hash).
fn imported_from_model() -> Fx {
    let mut fx = Fx::good();
    fx.cf.meta_extra.insert("import".into(), json!({"source": "match-rec"}));
    mjbx_io::rec::add_joint_ranges_from_mjcf(&mut fx.cf, &fx.model.clone());
    fx
}

fn x01_gap(d: &GateDoc) -> String {
    gate(d, "X01").detail.get("not_measured").map(ToString::to_string).unwrap_or_default()
}

#[test]
fn x01_ranges_copied_from_the_model_are_no_evidence_when_that_model_or_a_copy_of_it_agrees() {
    // BLOCKER-1 (round 1) and MAJOR-R2-1: import-rec copies the model's ranges into the sidecar; the same model, a commented
    // copy, a CRLF copy or a copy with a trailing space can only agree, so the agreement is a gap, never a PASS
    type Variant = (&'static str, fn(&str) -> String);
    let variants: [Variant; 4] = [
        ("same bytes", |m| m.to_string()),
        ("commented copy", |m| format!("<!-- another file -->{m}")),
        ("CRLF copy", |m| m.replace('\n', "\r\n")),
        ("trailing space", |m| format!("{m} ")),
    ];
    for (what, f) in variants {
        let mut fx = imported_from_model();
        fx.drop.push("scene");
        fx.model = f(&fx.model);
        let d = fx.run(&["X01"]).unwrap();
        assert_eq!((st(&d, "X01"), cov(&d, "X01")), (Status::Notm, (0, 4)), "{what}: {:?}", gate(&d, "X01").detail);
        assert!(x01_gap(&d).contains("copied from an MJCF model"), "{what}: {}", x01_gap(&d));
        assert_eq!(d.exit_code(), 1);
        // the hash is informational: missing, or of some other file, changes nothing
        for hash in [None, Some(json!("0".repeat(64)))] {
            let mut fx = imported_from_model();
            fx.drop.push("scene");
            fx.model = f(&fx.model);
            let note = fx.cf.meta_extra.get_mut("import").unwrap()["joint_ranges"].as_object_mut().unwrap();
            match hash.clone() {
                None => drop(note.remove("model_sha256")),
                Some(h) => drop(note.insert("model_sha256".into(), h)),
            }
            let d = fx.run(&["X01"]).unwrap();
            assert_eq!(
                (st(&d, "X01"), cov(&d, "X01")),
                (Status::Notm, (0, 4)),
                "{what} {hash:?}: {:?}",
                gate(&d, "X01").detail
            );
        }
    }
    // an agreeing scene is a real leg: PASS from the scene
    let fx = imported_from_model();
    let d = fx.run(&["X01"]).unwrap();
    assert_eq!((st(&d, "X01"), cov(&d, "X01")), (Status::Pass, (4, 4)), "{:?}", gate(&d, "X01").detail);
    // ...and it can FAIL
    let mut fx = imported_from_model();
    set_bone(&mut fx, "hip", "range_rad", json!([-1.0, 1.1]));
    let d = fx.run(&["X01"]).unwrap();
    assert_eq!(st(&d, "X01"), Status::Fail, "{:?}", gate(&d, "X01").detail);
}

#[test]
fn x01_an_import_clip_with_a_disagreeing_model_is_a_fail_whatever_the_hash_says() {
    for hash in [None, Some(json!("0".repeat(64)))] {
        for with_scene in [false, true] {
            let mut fx = imported_from_model();
            if !with_scene {
                fx.drop.push("scene");
            }
            fx.model = fx.model.replace("name=\"elbow\" range=\"-1.5 1.5\"", "name=\"elbow\" range=\"-1.5 1.6\"");
            if let Some(h) = &hash {
                fx.cf.meta_extra.get_mut("import").unwrap()["joint_ranges"]["model_sha256"] = h.clone();
            } else {
                fx.cf.meta_extra.get_mut("import").unwrap()["joint_ranges"]
                    .as_object_mut()
                    .unwrap()
                    .remove("model_sha256");
            }
            let d = fx.run(&["X01"]).unwrap();
            assert_eq!(st(&d, "X01"), Status::Fail, "{hash:?} scene={with_scene}: {:?}", gate(&d, "X01").detail);
        }
    }
}

#[test]
fn x01_an_import_clip_checked_against_a_model_where_the_joint_is_unlimited_is_a_fail() {
    let mut fx = imported_from_model();
    fx.drop.push("scene");
    let unlimited = fx.model.replace("name=\"elbow\" range=\"-1.5 1.5\"", "name=\"elbow\"");
    assert_ne!(unlimited, fx.model);
    fx.model = unlimited;
    let d = fx.run(&["X01"]).unwrap();
    assert_eq!(st(&d, "X01"), Status::Fail, "{:?}", gate(&d, "X01").detail);
}

/// An import-rec clip that Blender exported: the sidecar carries the rig's ranges (hip [-0.9, 1.0] here) and, copied from the
/// source clip, the import note that says the ranges came from the MJCF (whose hip is [-1.0, 1.0]).
fn exported_of_import(rig_hip: [f64; 2]) -> Fx {
    let mut fx = imported_from_model();
    fx.cf.meta_extra.insert("exporter".into(), json!("mjbx-blender"));
    fx.cf.meta_extra.get_mut("joint_ranges").unwrap()["hip"] = json!(rig_hip);
    set_bone(&mut fx, "hip", "range_rad", json!(rig_hip));
    fx
}

#[test]
fn x01_an_exported_clip_that_carries_an_import_note_still_compares_the_model() {
    // BLOCKER-R2-1: the rig limit is wrong against the MJCF; the scene is that same rig, so only the model leg can see it
    for with_scene in [true, false] {
        let mut fx = exported_of_import([-0.9, 1.0]);
        if !with_scene {
            fx.drop.push("scene");
        }
        let d = fx.run(&["X01"]).unwrap();
        assert_eq!(st(&d, "X01"), Status::Fail, "scene={with_scene}: {:?}", gate(&d, "X01").detail);
        assert!(format!("{:?}", gate(&d, "X01").detail).contains("differ"), "{:?}", gate(&d, "X01").detail);
    }
    // the rig agrees with the MJCF: the model leg is a real comparison of the rig, with or without a scene
    for with_scene in [true, false] {
        let mut fx = exported_of_import([-1.0, 1.0]);
        if !with_scene {
            fx.drop.push("scene");
        }
        let d = fx.run(&["X01"]).unwrap();
        assert_eq!(
            (st(&d, "X01"), cov(&d, "X01")),
            (Status::Pass, (4, 4)),
            "scene={with_scene}: {:?}",
            gate(&d, "X01").detail
        );
    }
    // a model joint that is unlimited while the exported clip carries a range is a FAIL, copy note or not
    let mut fx = exported_of_import([-1.0, 1.0]);
    fx.drop.push("scene");
    let unlimited = fx.model.replace("name=\"elbow\" range=\"-1.5 1.5\"", "name=\"elbow\"");
    assert_ne!(unlimited, fx.model);
    fx.model = unlimited;
    let d = fx.run(&["X01"]).unwrap();
    assert_eq!(st(&d, "X01"), Status::Fail, "{:?}", gate(&d, "X01").detail);
    // without the exporter key the same sidecar is an import copy: the model agreeing is a gap again
    let mut fx = exported_of_import([-1.0, 1.0]);
    fx.cf.meta_extra.remove("exporter");
    fx.drop.push("scene");
    let d = fx.run(&["X01"]).unwrap();
    assert_eq!((st(&d, "X01"), cov(&d, "X01")), (Status::Notm, (0, 4)), "{:?}", gate(&d, "X01").detail);
}

#[test]
fn x01_a_scene_range_beyond_32_rad_is_a_fail_not_hidden_by_float32() {
    let exact = [-37.123456789, 36.987654321];
    let s = through_f32(exact, 0.0);
    assert!((s[0] - exact[0]).abs() > mjbx_io::check::RANGE_TOL, "the case must really exceed the tolerance");
    let mut fx = Fx::good();
    fx.drop.push("model");
    fx.cf.meta_extra.insert(
        "joints".into(),
        json!({"elbow": {"qposadr": 7, "range_rad": [-1.5, 1.5]}, "hip": {"qposadr": 8, "range_rad": exact},
               "knee": {"qposadr": 9, "range_rad": [-1.0, 1.0]}, "wrist": {"qposadr": 10, "range_rad": [-1.2, 1.2]}}),
    );
    set_bone(&mut fx, "hip", "range_rad", json!(s));
    let d = fx.run(&["X01"]).unwrap();
    assert_eq!(st(&d, "X01"), Status::Fail, "{:?}", gate(&d, "X01").detail);
}

#[test]
fn x04_records_the_claimed_start_even_when_it_matches() {
    let mut fx = sim_clip();
    fx.frame_start_arg = Some(1);
    let d = fx.run(&["X04"]).unwrap();
    assert_eq!(gate(&d, "X04").detail["scene_frame_start_claimed"], 1);
    fx.frame_start_arg = Some(7);
    let d = fx.run(&["X04"]).unwrap();
    assert_eq!(gate(&d, "X04").detail["scene_frame_start_claimed"], 7);
}

#[test]
fn x09_a_decimal_clip_rate_on_an_ntsc_scene_is_a_warning_never_a_silent_pass() {
    // the clip stores 29.97 (Snapped, 1e-6 relative from 30000/1001), the scene is 30 / 1.001
    for (stored, scene_fps, clip) in
        [(29.97, 30u32, Fps::NTSC30), (23.976, 24, Fps::NTSC24), (24.975, 25, Fps::new(25000, 1001).unwrap())]
    {
        let mut fx = Fx::good();
        set_rate(&mut fx, clip, scene_fps, 1.001);
        fx.cf.clip.fps_stored = stored;
        fx.cf.clip.t = (0..N).map(|i| i as f64 / stored).collect();
        let d = x09(&fx);
        assert_eq!(st(&d, "X09"), Status::Warn, "{stored}: {:?}", gate(&d, "X09").detail);
        assert_eq!(gate(&d, "X09").detail["clip_rate_spelling"], "Snapped");
        assert!(gate(&d, "X09").detail["warnings"].to_string().contains("decimal"));
        assert_eq!(d.exit_code(), 0);
    }
    // the exact f64 of the fraction is Ntsc and passes
    let mut fx = Fx::good();
    set_rate(&mut fx, Fps::NTSC30, 30, 1.001);
    let d = x09(&fx);
    assert_eq!((st(&d, "X09"), gate(&d, "X09").detail["clip_rate_spelling"].clone()), (Status::Pass, json!("Ntsc")));
    // a different rate is still a FAIL/NOTM, whatever the spelling
    let mut fx = Fx::good();
    set_rate(&mut fx, Fps::NTSC30, 25, 1.001);
    assert_ne!(st(&x09(&fx), "X09"), Status::Pass);
}
