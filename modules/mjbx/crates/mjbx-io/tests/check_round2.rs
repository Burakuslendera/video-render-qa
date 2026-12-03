//! Round 2 fixes of the independent review of D4 (`mjbx check`): the dense bake of the Blender exporter
//! (`scene_density`, the clip runs at density times the scene rate), the `joint_ranges` key of the exporter,
//! X07 curves that do not drive the hinge, and a non-finite `site_world` row in the clip.

mod check_common;

use check_common::*;
use mjbx_io::gate::{GateDoc, Status};
use serde_json::{Value, json};

fn failed_text(d: &GateDoc, id: &str) -> String {
    gate(d, id).detail.get("failed").map(Value::to_string).unwrap_or_default()
}

fn gap_text(d: &GateDoc, id: &str) -> String {
    gate(d, id).detail.get("not_measured").map(Value::to_string).unwrap_or_default()
}

/// The fixture clip (30 Hz, 31 frames) baked at density 2: the scene runs at 15 fps and holds 16 frames; its
/// stance flags are the clip flags on every second clip frame.
fn dense2(fx: &mut Fx) {
    fx.cf.meta_extra.insert("scene_density".into(), json!(2));
    let info = info_mut(fx);
    info["fps"] = json!(15);
    info["frame_start"] = json!(1);
    info["frame_end"] = json!(16);
    let pick = |v: &[bool]| v.iter().step_by(2).copied().collect::<Vec<_>>();
    let (l, r) = (pick(&fx.cf.clip.foot_contact_left), pick(&fx.cf.clip.foot_contact_right));
    fx.scene["scene"]["flags"] = json!({"foot_contact_left": l, "foot_contact_right": r, "origin": "independent",
                                        "source_sha256": mjbx_io::npz::sha256_hex(SOURCE)});
}

// ------------------------------------------------------------------------------------- MAJOR-1: scene_density

#[test]
fn the_exporter_key_scene_density_is_a_known_sidecar_key() {
    let mut fx = Fx::good();
    fx.cf.meta_extra.insert("scene_density".into(), json!(1));
    assert!(fx.run(&[]).is_ok());
}

#[test]
fn a_misspelt_density_key_is_still_an_error() {
    for key in ["scene_densty", "scene_dens", "scene_density_x", "scene_denisty"] {
        let mut fx = Fx::good();
        fx.cf.meta_extra.insert(key.into(), json!(2));
        let e = fx.run(&[]).unwrap_err();
        assert!(e.msg.contains(key) && e.msg.contains("not known"), "{key}: {e}");
    }
}

#[test]
fn a_density_that_is_not_a_whole_number_of_at_least_one_is_an_error() {
    for bad in [json!(0), json!(-2), json!(1.5), json!("2"), json!(true)] {
        let mut fx = Fx::good();
        fx.cf.meta_extra.insert("scene_density".into(), bad.clone());
        let e = fx.run(&[]).unwrap_err();
        assert!(e.msg.contains("scene_density"), "{bad}: {e}");
    }
}

#[test]
fn real_sidecars_of_the_exporter_are_read_not_refused() {
    // two sidecars of the Blender exporter (Blender 5.3, density 20, 600 Hz clips of 7501 frames)
    for text in [include_str!("fixtures/d5_dense_sidecar.json"), include_str!("fixtures/d5_contact_sidecar.json")] {
        // the keys of the exporter on top of the sidecar of the fixture clip; the clip's own rate, size and markers
        // stay those of the fixture
        let mut g = Fx::good();
        let (npz, side) = mjbx_io::clipfile::write_clip(&g.cf).unwrap();
        let mut sc: Value = serde_json::from_str(&side).unwrap();
        let real: Value = serde_json::from_str(text).unwrap();
        for (k, v) in real.as_object().unwrap() {
            let own =
                ["fps", "frames", "format", "rev", "name", "markers", "site", "contact_frame", "site_pos_root_local"];
            if !own.contains(&k.as_str()) && !k.starts_with("contact_frame") {
                sc[k] = v.clone();
            }
        }
        assert_eq!(sc["scene_density"], json!(20));
        assert!(sc["joint_ranges"].as_object().unwrap().len() == 31);
        g.npz_override = Some(npz);
        g.sidecar_override = Some(sc.to_string());
        let d = g.run(&["X01", "X04", "X09"]).expect("a sidecar of the exporter must not be a data error");
        // density 20 on a 30 Hz scene and a 30 Hz clip: the rate does not fit, and it is a verdict, not a refusal
        assert_eq!(st(&d, "X09"), Status::Fail, "{:?}", gate(&d, "X09").detail);
        assert_eq!(gate(&d, "X09").detail["scene_density"], json!(20));
    }
}

// ---------------------------------------------------------------------------------------- MAJOR-2: X04 / X09

#[test]
fn x04_a_dense_bake_passes_with_the_frame_count_of_the_scene_grid() {
    let mut fx = Fx::good();
    dense2(&mut fx);
    let d = fx.run(&["X04"]).unwrap();
    assert_eq!(st(&d, "X04"), Status::Pass, "{:?}", gate(&d, "X04").detail);
    // frame count, start, and 16 flags per foot
    assert_eq!(cov(&d, "X04"), (2 + 2 * 16, 2 + 2 * 16));
    assert_eq!(gate(&d, "X04").detail["scene_density"], json!(2));
}

#[test]
fn x04_a_dense_clip_against_a_scene_of_clip_frame_count_fails() {
    let mut fx = Fx::good();
    dense2(&mut fx);
    info_mut(&mut fx)["frame_end"] = json!(N);
    let d = fx.run(&["X04"]).unwrap();
    assert_eq!(st(&d, "X04"), Status::Fail, "{:?}", gate(&d, "X04").detail);
    let f = failed_text(&d, "X04");
    assert!(f.contains("31 frames") && f.contains("needs 16"), "{f}");
    // one frame too many or too few on the dense grid
    for end in [15, 17] {
        let mut fx = Fx::good();
        dense2(&mut fx);
        info_mut(&mut fx)["frame_end"] = json!(end);
        let d = fx.run(&["X04"]).unwrap();
        assert_eq!(st(&d, "X04"), Status::Fail, "end {end}: {:?}", gate(&d, "X04").detail);
    }
}

#[test]
fn x04_a_clip_whose_steps_are_not_a_whole_number_of_scene_frames_fails() {
    // 30 steps at density 4: 7.5 scene frames
    let mut fx = Fx::good();
    fx.cf.meta_extra.insert("scene_density".into(), json!(4));
    let d = fx.run(&["X04"]).unwrap();
    assert_eq!(st(&d, "X04"), Status::Fail, "{:?}", gate(&d, "X04").detail);
    assert!(failed_text(&d, "X04").contains("not a whole number of scene frames at density 4"));
    // the flags are not compared on a grid that does not exist
    assert!(gap_text(&d, "X04").contains("not known"));
}

#[test]
fn x04_dense_flags_are_compared_on_the_scene_frames_only() {
    // the full 30 Hz flags of the clip against a 16 frame scene: the lengths differ
    let mut fx = Fx::good();
    dense2(&mut fx);
    let (l, r) = (fx.cf.clip.foot_contact_left.clone(), fx.cf.clip.foot_contact_right.clone());
    fx.scene["scene"]["flags"] = json!({"foot_contact_left": l, "foot_contact_right": r, "origin": "independent",
                                        "source_sha256": mjbx_io::npz::sha256_hex(SOURCE)});
    let d = fx.run(&["X04"]).unwrap();
    assert_eq!(st(&d, "X04"), Status::Fail, "{:?}", gate(&d, "X04").detail);
    assert!(failed_text(&d, "X04").contains("foot_contact_left"));
    // one wrong flag on the scene grid
    let mut fx = Fx::good();
    dense2(&mut fx);
    let flip = !fx.cf.clip.foot_contact_right.iter().step_by(2).nth(7).unwrap();
    fx.scene["scene"]["flags"]["foot_contact_right"][7] = json!(flip);
    let d = fx.run(&["X04"]).unwrap();
    assert_eq!(st(&d, "X04"), Status::Fail, "{:?}", gate(&d, "X04").detail);
    assert!(failed_text(&d, "X04").contains("foot_contact_right: 1 of 16 flags differ"), "{}", failed_text(&d, "X04"));
}

#[test]
fn x04_without_a_density_and_with_different_rates_is_not_measured_never_pass() {
    let mut fx = Fx::good();
    dense2(&mut fx);
    fx.cf.meta_extra.remove("scene_density");
    let d = fx.run(&["X04"]).unwrap();
    assert_eq!(st(&d, "X04"), Status::Notm, "{:?}", gate(&d, "X04").detail);
    assert!(gap_text(&d, "X04").contains("no scene_density"));
    assert_eq!(d.exit_code(), 1);
    // the flags are unplaced as well: nothing of the 32 flag units counts as compared
    assert_eq!(cov(&d, "X04").0, 1);
}

#[test]
fn x09_a_dense_bake_passes_and_a_wrong_density_fails() {
    let mut fx = Fx::good();
    dense2(&mut fx);
    let d = fx.run(&["X09"]).unwrap();
    assert_eq!(st(&d, "X09"), Status::Pass, "{:?}", gate(&d, "X09").detail);
    for bad in [1, 3, 4] {
        let mut fx = Fx::good();
        dense2(&mut fx);
        fx.cf.meta_extra.insert("scene_density".into(), json!(bad));
        let d = fx.run(&["X09"]).unwrap();
        assert_eq!(st(&d, "X09"), Status::Fail, "density {bad}: {:?}", gate(&d, "X09").detail);
    }
    // a scene at the clip rate with density 2 is wrong too
    let mut fx = Fx::good();
    fx.cf.meta_extra.insert("scene_density".into(), json!(2));
    let d = fx.run(&["X09"]).unwrap();
    assert_eq!(st(&d, "X09"), Status::Fail, "{:?}", gate(&d, "X09").detail);
}

#[test]
fn x09_without_a_density_and_with_different_rates_is_not_measured_never_pass() {
    let mut fx = Fx::good();
    dense2(&mut fx);
    fx.cf.meta_extra.remove("scene_density");
    let d = fx.run(&["X09"]).unwrap();
    assert_eq!(st(&d, "X09"), Status::Notm, "{:?}", gate(&d, "X09").detail);
    assert!(gap_text(&d, "X09").contains("no scene_density"));
    // equal rates need no density
    let d = Fx::good().run(&["X09"]).unwrap();
    assert_eq!(st(&d, "X09"), Status::Pass, "{:?}", gate(&d, "X09").detail);
}

// ----------------------------------------------------------------------------------- r2-m1: X07 driving curves

fn x07_with(keys: &[&str], edit: impl Fn(&mut Value)) -> GateDoc {
    let mut fx = Fx::good();
    set_keys(&mut fx, "knee", keys);
    for c in curves_mut(&mut fx).iter_mut() {
        if c["data_path"].as_str().unwrap().contains("\"knee\"") {
            edit(c);
        }
    }
    fx.run(&["X07"]).unwrap()
}

#[test]
fn x07_a_hinge_whose_bone_has_only_scale_keys_is_not_measured() {
    let d = x07_with(&["pose.bones[\"knee\"].scale"], |_| {});
    assert_eq!(st(&d, "X07"), Status::Notm, "{:?}", gate(&d, "X07").detail);
    assert_eq!(cov(&d, "X07"), (3, 4));
    assert!(gap_text(&d, "X07").contains("knee"), "{}", gap_text(&d, "X07"));
}

#[test]
fn x07_a_hinge_whose_bone_has_only_location_keys_is_not_measured() {
    let d = x07_with(&["pose.bones[\"knee\"].location"], |_| {});
    assert_eq!(st(&d, "X07"), Status::Notm, "{:?}", gate(&d, "X07").detail);
    assert_eq!(cov(&d, "X07"), (3, 4));
    assert!(gap_text(&d, "X07").contains("knee"));
}

#[test]
fn x07_a_hinge_whose_rotation_curves_are_all_muted_is_not_measured() {
    let d = x07_with(&["pose.bones[\"knee\"].rotation_euler"], |c| c["mute"] = json!(true));
    assert_eq!(st(&d, "X07"), Status::Notm, "{:?}", gate(&d, "X07").detail);
    assert_eq!(cov(&d, "X07"), (3, 4));
    assert!(gap_text(&d, "X07").contains("knee"));
}

#[test]
fn x07_a_hinge_whose_rotation_curves_have_no_keys_is_not_measured() {
    let d = x07_with(&["pose.bones[\"knee\"].rotation_euler"], |c| c["n_keys"] = json!(0));
    assert_eq!(st(&d, "X07"), Status::Notm, "{:?}", gate(&d, "X07").detail);
    assert_eq!(cov(&d, "X07"), (3, 4));
    assert!(gap_text(&d, "X07").contains("knee"));
}

#[test]
fn x07_one_live_rotation_curve_among_dead_ones_drives_the_hinge() {
    let mut fx = Fx::good();
    set_keys(&mut fx, "knee", &["pose.bones[\"knee\"].rotation_euler", "pose.bones[\"knee\"].scale"]);
    for c in curves_mut(&mut fx).iter_mut() {
        if c["data_path"].as_str().unwrap().ends_with(".scale") {
            c["mute"] = json!(true);
        }
    }
    let d = fx.run(&["X07"]).unwrap();
    assert_eq!(st(&d, "X07"), Status::Pass, "{:?}", gate(&d, "X07").detail);
    assert_eq!(cov(&d, "X07"), (4, 4));
}

// ------------------------------------------------------------------------------------- r2-m2: X01 joint_ranges

fn joint_ranges(fx: &mut Fx, v: Value) {
    fx.cf.meta_extra.insert("joint_ranges".into(), v);
}

fn drop_range_rad(fx: &mut Fx) {
    for n in ["elbow", "hip", "knee", "wrist"] {
        fx.cf.meta_extra.get_mut("joints").unwrap()[n].as_object_mut().unwrap().remove("range_rad");
    }
}

fn exporter_ranges() -> Value {
    json!({"elbow": [-1.5, 1.5], "hip": [-1.0, 1.0], "knee": [-1.0, 1.0], "wrist": [-1.2, 1.2]})
}

#[test]
fn x01_reads_joint_ranges_when_that_is_all_the_sidecar_has() {
    let mut fx = Fx::good();
    drop_range_rad(&mut fx);
    joint_ranges(&mut fx, exporter_ranges());
    let d = fx.run(&["X01"]).unwrap();
    assert_eq!(st(&d, "X01"), Status::Pass, "{:?}", gate(&d, "X01").detail);
    assert_eq!(cov(&d, "X01"), (4, 4));
    // and it is compared with the rig: a wrong exporter range fails
    let mut fx = Fx::good();
    drop_range_rad(&mut fx);
    let mut r = exporter_ranges();
    r["hip"] = json!([-1.0, 0.9]);
    joint_ranges(&mut fx, r);
    let d = fx.run(&["X01"]).unwrap();
    assert_eq!(st(&d, "X01"), Status::Fail, "{:?}", gate(&d, "X01").detail);
    assert!(failed_text(&d, "X01").contains("hip"));
}

#[test]
fn x01_both_forms_of_the_range_must_agree() {
    let mut fx = Fx::good();
    joint_ranges(&mut fx, exporter_ranges());
    let d = fx.run(&["X01"]).unwrap();
    assert_eq!(st(&d, "X01"), Status::Pass, "{:?}", gate(&d, "X01").detail);
    // within the tolerance of the 6 digit exporter rounding
    let mut fx = Fx::good();
    joint_ranges(
        &mut fx,
        json!({"elbow": [-1.5000004, 1.5], "hip": [-1.0, 1.0], "knee": [-1.0, 1.0], "wrist": [-1.2, 1.2]}),
    );
    let d = fx.run(&["X01"]).unwrap();
    assert_eq!(st(&d, "X01"), Status::Pass, "{:?}", gate(&d, "X01").detail);
    // disagreement: both agree with the rig on their own terms but not with each other, and the rig is fine with range_rad
    let mut fx = Fx::good();
    let mut r = exporter_ranges();
    r["knee"] = json!([-1.0, 1.1]);
    joint_ranges(&mut fx, r);
    let d = fx.run(&["X01"]).unwrap();
    assert_eq!(st(&d, "X01"), Status::Fail, "{:?}", gate(&d, "X01").detail);
    let f = failed_text(&d, "X01");
    assert!(f.contains("knee") && f.contains("differ"), "{f}");
}

#[test]
fn x01_a_malformed_joint_ranges_is_a_failure() {
    for bad in [
        json!([1, 2]),
        json!("x"),
        json!({"elbow": [1.0]}),
        json!({"elbow": [2.0, -2.0]}),
        json!({"elbow": [1.0, 1.0]}),
        json!({"elbow": "a"}),
    ] {
        let mut fx = Fx::good();
        joint_ranges(&mut fx, bad.clone());
        let d = fx.run(&["X01"]).unwrap();
        assert_eq!(st(&d, "X01"), Status::Fail, "{bad}: {:?}", gate(&d, "X01").detail);
        let f = failed_text(&d, "X01");
        assert!(
            f.contains("not a pair") || f.contains("not an increasing pair") || f.contains("not an object"),
            "{bad}: {f}"
        );
    }
}

#[test]
fn x01_joint_ranges_without_the_hinge_says_nothing_about_it() {
    let mut fx = Fx::good();
    drop_range_rad(&mut fx);
    joint_ranges(&mut fx, json!({"elbow": [-1.5, 1.5]}));
    let d = fx.run(&["X01"]).unwrap();
    assert_eq!(st(&d, "X01"), Status::Notm, "{:?}", gate(&d, "X01").detail);
    assert_eq!(cov(&d, "X01"), (1, 4));
}
