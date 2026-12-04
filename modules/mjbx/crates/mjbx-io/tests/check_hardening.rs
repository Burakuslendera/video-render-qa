//! Round 1 fixes of the independent review of D4 (`mjbx check`): the rule "unmeasurable never passes" applied
//! to the places where it was still broken (X07 key paths, the X10 `.bin` JSON, X04 sidecar keys, X05 NaN rows,
//! hinges the clip does not carry), the single `mjbx-scene/1` shape, and boundary tests for the checks that
//! stayed green under mutation.

mod check_common;

use check_common::*;
use mjbx_core::clipdata::FlagMatrix;
use mjbx_core::quat::Quat;
use mjbx_core::time::Fps;
use mjbx_io::check::mjcf::Model;
use mjbx_io::check::scene::Scene;
use mjbx_io::gate::Status;
use mjbx_io::npy::NpyArray;
use serde_json::{Value, json};

fn x07_doc(fx: &Fx) -> mjbx_io::gate::GateDoc {
    fx.run(&["X07"]).unwrap()
}

fn failed_text(d: &mjbx_io::gate::GateDoc, id: &str) -> String {
    gate(d, id).detail.get("failed").map(Value::to_string).unwrap_or_default()
}

fn gap_text(d: &mjbx_io::gate::GateDoc, id: &str) -> String {
    gate(d, id).detail.get("not_measured").map(Value::to_string).unwrap_or_default()
}

// ------------------------------------------------------------------------------------------------ X07 (B1)

#[test]
fn x07_a_quaternion_data_path_on_an_xyz_bone_fails() {
    let mut fx = Fx::good();
    set_keys(&mut fx, "elbow", &["pose.bones[\"elbow\"].rotation_quaternion"]);
    let d = x07_doc(&fx);
    assert_eq!(st(&d, "X07"), Status::Fail, "{:?}", gate(&d, "X07").detail);
    assert!(failed_text(&d, "X07").contains("rotation_quaternion"), "{}", failed_text(&d, "X07"));
    assert_eq!(cov(&d, "X07"), (4, 4));
    assert_eq!(d.exit_code(), 1);
}

#[test]
fn x07_a_location_data_path_on_a_connected_bone_fails() {
    let mut fx = Fx::good();
    set_bone(&mut fx, "knee", "use_connect", json!(true));
    set_keys(&mut fx, "knee", &["pose.bones[\"knee\"].rotation_euler", "pose.bones[\"knee\"].location"]);
    let d = x07_doc(&fx);
    assert_eq!(st(&d, "X07"), Status::Fail, "{:?}", gate(&d, "X07").detail);
    assert!(failed_text(&d, "X07").contains("position keys on a connected bone"));
    // the same keys on a bone that is not connected are fine
    set_bone(&mut fx, "knee", "use_connect", json!(false));
    assert_eq!(st(&x07_doc(&fx), "X07"), Status::Pass);
}

#[test]
fn x07_each_rotation_mode_accepts_its_own_path_only() {
    for (mode, ok, bad) in [
        ("QUATERNION", "rotation_quaternion", ["rotation_euler", "rotation_axis_angle"]),
        ("AXIS_ANGLE", "rotation_axis_angle", ["rotation_euler", "rotation_quaternion"]),
        ("XZY", "rotation_euler", ["rotation_quaternion", "rotation_axis_angle"]),
    ] {
        let mut fx = Fx::good();
        set_bone(&mut fx, "elbow", "rotation_mode", json!(mode));
        set_keys(&mut fx, "elbow", &[&format!("pose.bones[\"elbow\"].{ok}")]);
        let d = x07_doc(&fx);
        assert_eq!(st(&d, "X07"), Status::Pass, "{mode}: {:?}", gate(&d, "X07").detail);
        for b in bad {
            set_keys(&mut fx, "elbow", &[&format!("pose.bones[\"elbow\"].{b}")]);
            let d = x07_doc(&fx);
            assert_eq!(st(&d, "X07"), Status::Fail, "{mode} with {b}: {:?}", gate(&d, "X07").detail);
        }
    }
}

#[test]
fn x07_a_key_path_it_does_not_know_is_not_measured_and_named() {
    for path in [
        "pose.bones[\"elbow\"].rotation_eulr",
        "pose.bones[\"elbow\"].delta_rotation_euler",
        "pose.bones[\"elbow\"][\"ik_fk\"]",
    ] {
        let mut fx = Fx::good();
        set_keys(&mut fx, "elbow", &["pose.bones[\"elbow\"].rotation_euler", path]);
        let d = x07_doc(&fx);
        assert_eq!(st(&d, "X07"), Status::Notm, "{path}: {:?}", gate(&d, "X07").detail);
        assert!(gap_text(&d, "X07").contains(&path.replace('"', "\\\"")), "{path}: {}", gap_text(&d, "X07"));
        assert_eq!(cov(&d, "X07"), (3, 4));
        assert_eq!(d.exit_code(), 1);
    }
}

#[test]
fn x07_a_data_path_it_cannot_read_is_not_measured_and_named() {
    for path in
        ["rotation_eulr", "bones[\"elbow\"].rotation_euler", "pose.bones[\"elbow\"].", "pose.bones['elbow'].location"]
    {
        let mut fx = Fx::good();
        curves_mut(&mut fx).push(curve(path, 0));
        let d = x07_doc(&fx);
        assert_eq!(st(&d, "X07"), Status::Notm, "{path}: {:?}", gate(&d, "X07").detail);
        assert!(gap_text(&d, "X07").contains("can read"), "{path}");
        assert!(gap_text(&d, "X07").contains(&path.replace('"', "\\\"")), "{path}: {}", gap_text(&d, "X07"));
    }
}

#[test]
fn x07_a_curve_for_a_bone_the_armature_does_not_have_fails() {
    let mut fx = Fx::good();
    curves_mut(&mut fx).push(curve("pose.bones[\"ghost\"].rotation_euler", 0));
    let d = x07_doc(&fx);
    assert_eq!(st(&d, "X07"), Status::Fail, "{:?}", gate(&d, "X07").detail);
    assert!(failed_text(&d, "X07").contains("ghost"));
}

#[test]
fn x07_object_level_transform_curves_are_listed_not_judged() {
    let mut fx = Fx::good();
    curves_mut(&mut fx).push(curve("location", 0));
    let d = x07_doc(&fx);
    assert_eq!(st(&d, "X07"), Status::Pass, "{:?}", gate(&d, "X07").detail);
    assert_eq!(gate(&d, "X07").detail["object_curves_ignored_rig"], json!(1));
}

#[test]
fn x07_without_a_readable_action_binding_nothing_is_compared() {
    // no animation_data entry for the armature
    let mut fx = Fx::good();
    fx.scene["animation_data"] = json!([]);
    let d = x07_doc(&fx);
    assert_eq!(st(&d, "X07"), Status::Notm, "{:?}", gate(&d, "X07").detail);
    assert_eq!(cov(&d, "X07"), (0, 4));
    assert!(gap_text(&d, "X07").contains("animation_data has no entry"));
    // an action bound without a slot
    let mut fx = Fx::good();
    fx.scene["animation_data"][0]["slot"] = Value::Null;
    let d = x07_doc(&fx);
    assert_eq!(st(&d, "X07"), Status::Notm, "{:?}", gate(&d, "X07").detail);
    assert!(gap_text(&d, "X07").contains("without a slot"));
    // no action at all: the clip animates the hinges and the scene keys nothing
    let mut fx = Fx::good();
    fx.scene["animation_data"][0]["action"] = Value::Null;
    fx.scene["animation_data"][0]["slot"] = Value::Null;
    let d = x07_doc(&fx);
    assert_eq!(st(&d, "X07"), Status::Notm, "{:?}", gate(&d, "X07").detail);
    assert!(gap_text(&d, "X07").contains("no unmuted rotation curve with keys"));
    assert_eq!(cov(&d, "X07"), (0, 4));
}

#[test]
fn x07_a_clip_hinge_without_a_curve_is_not_measured() {
    let mut fx = Fx::good();
    set_keys(&mut fx, "hip", &[]);
    let d = x07_doc(&fx);
    assert_eq!(st(&d, "X07"), Status::Notm, "{:?}", gate(&d, "X07").detail);
    assert_eq!(cov(&d, "X07"), (3, 4));
}

// ------------------------------------------------------------------------------------- scene reader (M1)

#[test]
fn the_scene_document_has_one_shape_and_refuses_the_old_flat_one() {
    let flat = r#"{"schema": "mjbx-scene/1", "fps": 30, "fps_base": 1.0, "frame_start": 1, "frame_end": 8,
        "frame_map_old": 1, "frame_map_new": 1, "bones": []}"#;
    let e = Scene::parse(flat).unwrap_err();
    assert!(e.msg.contains("unknown field"), "{e}");
    let fx = Fx::good();
    let s = Scene::parse(&fx.scene.to_string()).unwrap();
    assert_eq!(s.bones().count(), 4);
    assert_eq!(s.frame_count(), N as i128);
}

#[test]
fn a_scene_document_with_an_inconsistent_animation_binding_is_an_error() {
    for edit in [
        |s: &mut Value| s["animation_data"][0]["action"] = json!("Nope"),
        |s: &mut Value| s["animation_data"][0]["slot"] = json!("OBnope"),
        |s: &mut Value| {
            s["animation_data"].as_array_mut().unwrap().push(json!({"object": "rig", "action": null, "slot": null}))
        },
        |s: &mut Value| {
            s["armatures"]
                .as_array_mut()
                .unwrap()
                .push(json!({"name": "rig2", "properties": {}, "bones": [{"name": "hip"}]}))
        },
        |s: &mut Value| s["armatures"][0]["bones"][0]["range_rad"] = json!([1.0, -1.0]),
        |s: &mut Value| s["actions"].as_array_mut().unwrap().push(json!({"name": "Act", "slots": []})),
        |s: &mut Value| s["armatures"][0]["bones"][0]["use_connectt"] = json!(true),
        |s: &mut Value| s["actions"][0]["slots"][0]["curves"][0]["n_keyz"] = json!(1),
    ] {
        let mut fx = Fx::good();
        edit(&mut fx.scene);
        assert!(Scene::parse(&fx.scene.to_string()).is_err(), "{}", fx.scene);
    }
}

#[test]
fn the_scene_reader_reads_the_document_of_the_blender_probe() {
    // a trimmed copy of a real `scene_to_dict` output (Blender 5.3, a 31 hinge rig, 38 curves)
    let text = include_str!("fixtures/scene_probe_real.json");
    let s = Scene::parse(text).expect("the real probe document is read");
    assert_eq!(s.armatures.len(), 1);
    assert_eq!(s.bones().count(), 32);
    assert_eq!(s.scene.frame_map_old, Some(100));
    let mut fx = Fx::good();
    fx.scene_override = Some(text.to_string());
    let d = fx.run(&["X09", "X07"]).unwrap();
    // the rig is not the fixture's: X07 measures the 32 bones of the scene and reports the 4 hinges of the clip
    assert_eq!(st(&d, "X09"), Status::Pass, "{:?}", gate(&d, "X09").detail);
    assert_eq!(st(&d, "X07"), Status::Notm, "{:?}", gate(&d, "X07").detail);
    assert_eq!(cov(&d, "X07"), (32, 36));
    // the probe writes no qpos0 and no range_rad, so the gates that need them say so
    let d = fx.run(&["X05"]).unwrap();
    assert_eq!(st(&d, "X05"), Status::Fail, "the fixture hinges are not bones of that rig");
}

// ------------------------------------------------------------------------------------------- X10 .bin JSON

fn bin_json_with(arrays: Value, bin_len: usize) -> Fx {
    let mut fx = Fx::good();
    fx.bin = vec![0u8; bin_len];
    fx.bin_json["arrays"] = arrays;
    fx
}

fn x10_fail_text(fx: &Fx) -> String {
    let d = fx.run(&["X10"]).unwrap();
    assert_eq!(st(&d, "X10"), Status::Fail, "{:?}", gate(&d, "X10").detail);
    assert_eq!(d.exit_code(), 1);
    failed_text(&d, "X10")
}

#[test]
fn x10_bin_arrays_that_overlap_fail() {
    let fx = bin_json_with(json!({"a": {"offset": 0, "shape": [1, 3]}, "b": {"offset": 0, "shape": [1, 3]}}), 24);
    assert!(x10_fail_text(&fx).contains("overlaps"));
}

#[test]
fn x10_bin_arrays_with_a_gap_fail() {
    let fx = bin_json_with(json!({"a": {"offset": 0, "shape": [1, 3]}, "b": {"offset": 16, "shape": [1, 2]}}), 24);
    assert!(x10_fail_text(&fx).contains("gap"));
}

#[test]
fn x10_a_bin_array_ending_beyond_the_file_fails() {
    // a single 2x4 array (32 bytes) in a 24 byte file; the tiling is intact, only the end is wrong
    let fx = bin_json_with(json!({"a": {"offset": 0, "shape": [2, 4]}}), 24);
    assert!(x10_fail_text(&fx).contains("beyond"));
}

#[test]
fn x10_a_shape_entry_that_is_not_a_whole_number_fails() {
    for shape in [json!([2, 3, "x"]), json!([2, -3]), json!([2, 3.0]), json!([2, null])] {
        let fx = bin_json_with(json!({"a": {"offset": 0, "shape": shape}}), 24);
        assert!(x10_fail_text(&fx).contains("not a non-negative integer"), "{shape}");
    }
}

#[test]
fn x10_an_offset_or_shape_that_overflows_is_a_finding_not_a_panic() {
    let mut fx = Fx::good();
    fx.bin_json_override = Some(
        r#"{"schema": "match-rec-bin", "rev": 1, "source_sha256": "SRC",
            "arrays": {"a": {"offset": 18446744073709551592, "shape": [2, 3]}}}"#
            .replace("SRC", &mjbx_io::npz::sha256_hex(SOURCE)),
    );
    assert!(x10_fail_text(&fx).contains("overflow"));
    fx.bin_json_override = Some(
        r#"{"schema": "match-rec-bin", "rev": 1, "source_sha256": "SRC",
            "arrays": {"a": {"offset": 0, "shape": [4611686018427387904, 4]}}}"#
            .replace("SRC", &mjbx_io::npz::sha256_hex(SOURCE)),
    );
    assert!(x10_fail_text(&fx).contains("overflow"));
}

#[test]
fn x10_a_source_hash_that_is_not_ascii_hex_is_a_finding_not_a_panic() {
    for bad in ["a\u{20ac}\u{20ac}\u{20ac}\u{20ac}\u{20ac}", "\u{20ac}", "ABCDEF", &"A".repeat(64), ""] {
        let mut fx = Fx::good();
        fx.bin_json["source_sha256"] = json!(bad);
        assert!(x10_fail_text(&fx).contains("source_sha256"), "{bad:?}");
    }
}

#[test]
fn x10_the_bin_json_names_its_schema_and_revision() {
    let mut fx = Fx::good();
    fx.bin_json["schema"] = json!("something-else");
    assert!(x10_fail_text(&fx).contains("schema"));
    let mut fx = Fx::good();
    fx.bin_json["rev"] = json!(2);
    assert!(x10_fail_text(&fx).contains("rev"));
    let mut fx = Fx::good();
    fx.bin_json.as_object_mut().unwrap().remove("schema");
    assert!(x10_fail_text(&fx).contains("schema"));
}

#[test]
fn x10_contiguous_arrays_in_any_key_order_pass() {
    let fx = bin_json_with(json!({"z": {"offset": 0, "shape": [1, 3]}, "a": {"offset": 12, "shape": [3]}}), 24);
    let d = fx.run(&["X10"]).unwrap();
    assert_eq!(st(&d, "X10"), Status::Pass, "{:?}", gate(&d, "X10").detail);
}

// ----------------------------------------------------------------------------------------------- X04

#[test]
fn x04_a_misspelt_sidecar_key_is_an_error_not_a_dropped_comparison() {
    for key in ["scene_frame_strat", "scene_frame_end", "scene_start", "source_sha265", "clip_npz_sha25", "joint"] {
        let mut fx = Fx::good();
        fx.cf.meta_extra.insert(key.into(), json!(1));
        let e = fx.run(&[]).unwrap_err();
        assert!(e.msg.contains(key) && e.msg.contains("not known"), "{key}: {e}");
    }
    // keys of other tools are left alone
    let mut fx = Fx::good();
    fx.cf.meta_extra.insert("notes".into(), json!("x"));
    fx.cf.meta_extra.insert("import".into(), json!({"source": "match-rec"}));
    assert!(fx.run(&[]).is_ok());
}

#[test]
fn x04_a_sidecar_without_scene_frame_start_is_not_measured_and_says_so() {
    let mut fx = Fx::good();
    fx.cf.meta_extra.remove("scene_frame_start");
    let d = fx.doc();
    assert_eq!(st(&d, "X04"), Status::Notm, "{:?}", gate(&d, "X04").detail);
    assert_eq!(cov(&d, "X04"), (1, 2 + 2 * N as u64)); // the flags are never covered (no independent reader)
    assert!(gap_text(&d, "X04").contains("scene_frame_start"));
}

#[test]
fn x04_without_a_scene_the_whole_extent_is_a_gap() {
    let mut fx = Fx::good();
    fx.drop.push("scene");
    let d = fx.doc();
    assert_eq!(st(&d, "X04"), Status::Notm);
    assert_eq!(cov(&d, "X04"), (0, 2 + 2 * N as u64));
}

#[test]
fn x04_a_frame_range_wider_than_i64_does_not_overflow() {
    let mut fx = Fx::good();
    info_mut(&mut fx)["frame_start"] = json!(i64::MIN);
    info_mut(&mut fx)["frame_end"] = json!(i64::MAX);
    fx.cf.meta_extra.insert("scene_frame_start".into(), json!(i64::MIN));
    let d = fx.run(&["X04"]).unwrap();
    assert_eq!(st(&d, "X04"), Status::Fail, "{:?}", gate(&d, "X04").detail);
    assert_eq!(gate(&d, "X04").detail["scene_frames"], json!("18446744073709551616"));
}

// ----------------------------------------------------------------------------------------------- X05

fn set_site_world(fx: &mut Fx, f: impl Fn(usize, [f64; 3]) -> [f64; 3]) {
    let v = fx.cf.arrays_extra["site_world"].f64s().unwrap();
    let mut out = Vec::new();
    for i in 0..N {
        out.extend_from_slice(&f(i, [v[i * 3], v[i * 3 + 1], v[i * 3 + 2]]));
    }
    fx.cf.arrays_extra.insert("site_world".into(), NpyArray::from_f64(&[N, 3], &out).unwrap());
}

#[test]
fn x05_a_nan_site_world_row_in_the_clip_fails() {
    // data corruption of the clip itself, like physanim.verify: a failure, not a gap
    let mut fx = Fx::good();
    set_site_world(&mut fx, |i, p| if i == 7 { [f64::NAN; 3] } else { p });
    let d = fx.doc();
    assert_eq!(st(&d, "X05"), Status::Fail, "{:?}", gate(&d, "X05").detail);
    assert_eq!(cov(&d, "X05"), (4 + N as u64, 4 + N as u64));
    assert!(gate(&d, "X05").detail["site_world_err_max_mm"].as_f64().unwrap() < 1e-6);
    assert!(failed_text(&d, "X05").contains("1 not finite in the clip"));
    assert_eq!(d.exit_code(), 1);
}

#[test]
fn x05_all_nan_site_world_rows_report_null_never_zero() {
    let mut fx = Fx::good();
    set_site_world(&mut fx, |_, _| [f64::NAN; 3]);
    let d = fx.doc();
    assert_eq!(st(&d, "X05"), Status::Fail, "{:?}", gate(&d, "X05").detail);
    assert_eq!(gate(&d, "X05").detail["site_world_err_max_mm"], Value::Null);
    assert_eq!(cov(&d, "X05"), (4 + N as u64, 4 + N as u64));
}

#[test]
fn x05_a_nan_row_next_to_a_real_error_still_fails() {
    let mut fx = Fx::good();
    set_site_world(&mut fx, |i, p| match i {
        3 => [f64::NAN; 3],
        5 => [p[0] + 0.01, p[1], p[2]],
        _ => p,
    });
    let d = fx.doc();
    assert_eq!(st(&d, "X05"), Status::Fail, "{:?}", gate(&d, "X05").detail);
    assert!((gate(&d, "X05").detail["site_world_err_max_mm"].as_f64().unwrap() - 10.0).abs() < 1e-6);
}

#[test]
fn x05_a_model_hinge_the_clip_does_not_carry_is_reported() {
    let mut fx = Fx::good();
    fx.model = fx.model.replace(
        "<joint name=\"wrist\"",
        "<joint name=\"extra\" range=\"-1 1\" axis=\"1 0 0\"/>\n            <joint name=\"wrist\"",
    );
    assert!(fx.model.contains("extra"));
    let d = fx.doc();
    assert_eq!(st(&d, "X05"), Status::Notm, "{:?}", gate(&d, "X05").detail);
    assert!(gap_text(&d, "X05").contains("extra") && gap_text(&d, "X05").contains("holds it at ref"));
    assert_eq!(cov(&d, "X05"), (4 + N as u64, 5 + N as u64));
    assert_eq!(d.exit_code(), 1);
    // the positive fixture carries every hinge of its model
    assert_eq!(st(&Fx::good().doc(), "X05"), Status::Pass);
}

// ----------------------------------------------------------------------------------------------- X02

#[test]
fn x02_reads_the_import_rec_sha256_of_import_rec_clips() {
    let mut fx = Fx::good();
    fx.cf.meta_extra.remove("source_sha256");
    fx.cf
        .meta_extra
        .insert("import".into(), json!({"source": "match-rec", "rec_sha256": mjbx_io::npz::sha256_hex(SOURCE)}));
    let d = fx.run(&["X02"]).unwrap();
    assert_eq!(st(&d, "X02"), Status::Pass, "{:?}", gate(&d, "X02").detail);
    assert_eq!(cov(&d, "X02"), (2, 2));
    // another source record fails
    fx.source = b"another record".to_vec();
    let d = fx.run(&["X02"]).unwrap();
    assert_eq!(st(&d, "X02"), Status::Fail, "{:?}", gate(&d, "X02").detail);
    // two hashes in one sidecar that disagree fail
    let mut fx = Fx::good();
    fx.cf.meta_extra.insert("import".into(), json!({"rec_sha256": "0".repeat(64)}));
    let d = fx.run(&["X02"]).unwrap();
    assert_eq!(st(&d, "X02"), Status::Fail, "{:?}", gate(&d, "X02").detail);
    assert!(failed_text(&d, "X02").contains("differ"));
    // a malformed one fails
    let mut fx = Fx::good();
    fx.cf.meta_extra.remove("source_sha256");
    fx.cf.meta_extra.insert("import".into(), json!({"rec_sha256": "xyz"}));
    let d = fx.run(&["X02"]).unwrap();
    assert_eq!(st(&d, "X02"), Status::Fail, "{:?}", gate(&d, "X02").detail);
}

// ------------------------------------------------------------------------------------ X06, X09, X10 bounds

#[test]
fn x06_the_flip_margin_is_a_tenth_of_a_radian() {
    // knee ref is 0.5: an upper limit at ref + pi - 0.09 flips, ref + pi - 0.11 does not
    for (upper, want) in
        [(0.5 + std::f64::consts::PI - 0.09, Status::Fail), (0.5 + std::f64::consts::PI - 0.11, Status::Pass)]
    {
        let mut fx = Fx::good();
        let up = format!("{upper:.9}");
        set_bone(&mut fx, "knee", "range_rad", json!([-1.0, up.parse::<f64>().unwrap()]));
        let mut side: Value = serde_json::from_str(&mjbx_io::clipfile::write_clip(&fx.cf).unwrap().1).unwrap();
        side["joints"]["knee"]["range_rad"] = json!([-1.0, up.parse::<f64>().unwrap()]);
        fx.sidecar_override = Some(side.to_string());
        fx.model = fx.model.replace("range=\"-1 1\" ref=\"0.5\"", &format!("range=\"-1 {up}\" ref=\"0.5\""));
        let d = fx.doc();
        assert_eq!(st(&d, "X06"), want, "{up}: {:?}", gate(&d, "X06").detail);
    }
}

#[test]
fn x06_a_small_overshoot_is_printed_with_its_magnitude() {
    let mut fx = Fx::good();
    let v = 1.0 + 3.4e-6;
    fx.cf.clip.joints.get_mut("hip").unwrap()[5] = v;
    let mut q = fx.cf.arrays_extra["qpos"].f64s().unwrap();
    q[5 * 11 + 8] = v;
    fx.cf.arrays_extra.insert("qpos".into(), NpyArray::from_f64(&[N, 11], &q).unwrap());
    let d = fx.doc();
    assert_eq!(st(&d, "X06"), Status::Fail, "{:?}", gate(&d, "X06").detail);
    assert!(failed_text(&d, "X06").contains("e-6"), "{}", failed_text(&d, "X06"));
    assert!(!failed_text(&d, "X06").contains("0.0000"));
}

#[test]
fn x09_a_rate_that_matches_but_is_not_a_standard_one_is_a_warning() {
    let mut fx = Fx::good();
    // 10 / 3 fps: not a standard rate, and a frame is a whole number (180) of 600 Hz ticks
    let (f, approx) = Fps::from_blender(10, 3.0).unwrap();
    assert!(approx);
    fx.cf.clip.fps = f;
    fx.cf.clip.fps_stored = 10.0 / 3.0;
    fx.cf.clip.t = (0..N).map(|i| i as f64 * 0.3).collect();
    fx.cf.clip.t_tick = Some((0..N as i64).map(|i| i * 180).collect());
    fx.cf.clip.contact_flags = Some(FlagMatrix { rows: 5401, cols: 2, data: vec![true; 5401 * 2] });
    info_mut(&mut fx)["fps"] = json!(10);
    info_mut(&mut fx)["fps_base"] = json!(3.0);
    let d = fx.run(&["X09"]).unwrap();
    assert_eq!(st(&d, "X09"), Status::Warn, "{:?}", gate(&d, "X09").detail);
    assert_eq!(d.exit_code(), 0);
}

#[test]
fn x10_the_axis_limit_is_one_pixel() {
    for (w, want) in [(1.0, Status::Pass), (1.01, Status::Fail)] {
        let mut fx = Fx::good();
        fx.axis["worst_px"] = json!(w);
        let d = fx.run(&["X10"]).unwrap();
        assert_eq!(st(&d, "X10"), want, "{w}: {:?}", gate(&d, "X10").detail);
    }
}

#[test]
fn x10_the_f32_frame_quantisation_limit_is_half_a_600_hz_tick() {
    // 30 fps: the bound is half a ulp of the largest frame number in seconds; 2^19 is the first power of two over it
    for (top, want) in [(262_144i64, Status::Pass), (524_287, Status::Pass), (524_288, Status::Fail)] {
        let start = top - (N as i64 - 1);
        let mut fx = Fx::good();
        info_mut(&mut fx)["frame_start"] = json!(start);
        info_mut(&mut fx)["frame_end"] = json!(start + N as i64 - 1);
        fx.cf.meta_extra.insert("scene_frame_start".into(), json!(start));
        let d = fx.run(&["X10"]).unwrap();
        assert_eq!(st(&d, "X10"), want, "{top}: {:?}", gate(&d, "X10").detail);
    }
}

// -------------------------------------------------------------------------- MJCF reader against MuJoCo

#[test]
fn forward_kinematics_matches_mujoco_on_random_models() {
    let g: Value = serde_json::from_str(include_str!("golden/fk_random_golden.json")).unwrap();
    let v3 = |v: &Value| [v[0].as_f64().unwrap(), v[1].as_f64().unwrap(), v[2].as_f64().unwrap()];
    let (mut worst, mut n) = (0.0f64, 0usize);
    for (ci, case) in g["fk"].as_array().unwrap().iter().enumerate() {
        let m = Model::parse(case["xml"].as_str().unwrap()).unwrap_or_else(|e| panic!("case {ci}: {e}"));
        assert_eq!(m.hinges().len(), case["hinges"].as_object().unwrap().len(), "case {ci}: hinge count");
        for (h, info) in case["hinges"].as_object().unwrap() {
            let mh = m.hinge(h).unwrap_or_else(|| panic!("case {ci}: hinge {h} missing"));
            assert!((mh.reference - info["ref"].as_f64().unwrap()).abs() < 1e-12, "case {ci} {h} ref");
            match (&mh.range, info["range"].as_array()) {
                (Some(r), Some(w)) => {
                    assert!(
                        (r[0] - w[0].as_f64().unwrap()).abs() < 1e-12 && (r[1] - w[1].as_f64().unwrap()).abs() < 1e-12
                    )
                }
                (None, None) => {}
                (a, b) => panic!("case {ci} hinge {h}: limited differs, rust {a:?} mujoco {b:?}"),
            }
        }
        for pose in case["poses"].as_array().unwrap() {
            let rp = v3(&pose["root_pos"]);
            let rq = &pose["root_quat"];
            let rq = Quat::new(
                rq[0].as_f64().unwrap(),
                rq[1].as_f64().unwrap(),
                rq[2].as_f64().unwrap(),
                rq[3].as_f64().unwrap(),
            );
            let hs = pose["hinges"].as_object().unwrap();
            let q = |name: &str| hs.get(name).and_then(Value::as_f64);
            for (site, want) in pose["site_world"].as_object().unwrap() {
                let p = m.site_world(site, rp, rq, &q).unwrap_or_else(|e| panic!("case {ci} site {site}: {e}"));
                let w = v3(want);
                let e = (0..3).map(|k| (p[k] - w[k]).powi(2)).sum::<f64>().sqrt();
                worst = worst.max(e);
                n += 1;
            }
        }
    }
    assert!(n > 400, "{n} site positions compared");
    assert!(worst < 1e-9, "worst FK error {worst:e} m over {n} site positions");
}
