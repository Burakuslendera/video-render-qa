//! Mutation-killing integration tests for `mjbx check` gates X04 and X05.

mod check_common;

use check_common::*;
use mjbx_io::gate::Status;
use mjbx_io::npy::NpyArray;
use mjbx_io::{Class, Stage};
use serde_json::json;

// ---------------------------------------------------------------------------------------------- X04

#[test]
fn x04_cropped_frame_end_with_full_flags_fails() {
    let mut fx = Fx::good();
    fx.scene["frame_end"] = json!(N - 1);
    let d = fx.doc();
    only_fails(&d, "X04");
    let detail = &gate(&d, "X04").detail;
    assert_eq!(detail["scene_frames"], json!(N - 1));
    assert_eq!(detail["clip_frames"], json!(N));
}

#[test]
fn x04_missing_scene_flags_is_not_measured() {
    let mut fx = Fx::good();
    fx.scene.as_object_mut().unwrap().remove("flags");
    let d = fx.doc();
    assert_eq!(st(&d, "X04"), Status::Notm, "{:?}", gate(&d, "X04").detail);
    assert_eq!(cov(&d, "X04"), (2, 2 + 2 * N as u64));
    assert!(gate(&d, "X04").detail["not_measured"].to_string().contains("no stance flags"));
    assert_eq!(d.exit_code(), 1);
}

#[test]
fn x04_short_scene_flags_with_matching_frame_end_fails() {
    let mut fx = Fx::good();
    // Both arrays must have equal length so Scene::parse passes and X04 checks them against the clip.
    fx.scene["flags"]["foot_contact_left"].as_array_mut().unwrap().pop();
    fx.scene["flags"]["foot_contact_right"].as_array_mut().unwrap().pop();
    let d = fx.doc();
    only_fails(&d, "X04");
    let failed = gate(&d, "X04").detail["failed"].to_string();
    assert!(failed.contains("foot_contact_left"), "{failed}");
    assert!(failed.contains("foot_contact_right"), "{failed}");
}

// ---------------------------------------------------------------------------------------------- X05

#[test]
fn x05_missing_bone_qpos0_is_not_measured() {
    let mut fx = Fx::good();
    for b in fx.scene["bones"].as_array_mut().unwrap() {
        if b["name"] == "hip" {
            b.as_object_mut().unwrap().remove("qpos0");
        }
    }
    let d = fx.doc();
    assert_eq!(st(&d, "X05"), Status::Notm, "{:?}", gate(&d, "X05").detail);
    assert_eq!(cov(&d, "X05"), (2 + N as u64, 3 + N as u64));
    assert!(gate(&d, "X05").detail["not_measured"].to_string().contains("no qpos0"));
    assert_eq!(d.exit_code(), 1);
}

#[test]
fn x05_clip_hinge_unknown_to_model_fails() {
    let mut fx = Fx::good();
    fx.model = fx.model.replace("name=\"elbow\"", "name=\"elbow_other\"");
    // Drop site_world so an FK discrepancy cannot mask the unknown-hinge check on X05.
    fx.cf.arrays_extra.remove("site_world");
    let d = fx.doc();
    assert_eq!(st(&d, "X05"), Status::Fail, "{:?}", gate(&d, "X05").detail);
    assert_eq!(cov(&d, "X05"), (3, 3));
    assert!(gate(&d, "X05").detail["failed"].to_string().contains("model does not have"));
    assert_eq!(d.exit_code(), 1);
}

#[test]
fn x05_site_world_without_sidecar_site_is_not_measured() {
    let mut fx = Fx::good();
    fx.cf.site = None;
    fx.cf.clip.site_pos = None;
    let d = fx.doc();
    assert_eq!(st(&d, "X05"), Status::Notm, "{:?}", gate(&d, "X05").detail);
    assert_eq!(cov(&d, "X05"), (3, 3 + N as u64));
    assert!(gate(&d, "X05").detail["not_measured"].to_string().contains("names no site"));
    assert_eq!(d.exit_code(), 1);
}

#[test]
fn x05_site_world_wrong_shape_rejected_at_clip_load() {
    // Note: Ctx::build calls read_clip -> clip_from_parts, which already rejects site_world
    // with shape != [n, 3] or descr != "<f8" at Stage::Optional before X05 runs.
    let mut fx = Fx::good();
    let a = fx.cf.arrays_extra.get("site_world").unwrap().clone();
    let mut v = a.f64s().unwrap();
    v.extend_from_slice(&[0.0, 0.0, 0.0]);
    fx.cf.arrays_extra.insert("site_world".into(), NpyArray::from_f64(&[N + 1, 3], &v).unwrap());
    let err = fx.run(&["X05"]).unwrap_err();
    assert_eq!(err.class, Class::Data);
    assert_eq!(err.stage, Stage::Optional);
    assert!(err.msg.contains("site_world"), "{err}");
}

#[test]
fn x05_site_world_z_only_perturbation_fails() {
    let mut fx = Fx::good();
    let a = fx.cf.arrays_extra.get("site_world").unwrap().clone();
    let mut v = a.f64s().unwrap();
    for i in 0..N {
        v[i * 3 + 2] += 0.005;
    }
    fx.cf.arrays_extra.insert("site_world".into(), NpyArray::from_f64(&[N, 3], &v).unwrap());
    let d = fx.doc();
    only_fails(&d, "X05");
    let err = gate(&d, "X05").detail["site_world_err_max_mm"].as_f64().unwrap();
    assert!((err - 5.0).abs() < 1e-6, "{err}");
    assert_eq!(cov(&d, "X05"), (3 + N as u64, 3 + N as u64));
}

#[test]
fn x05_clip_hinge_missing_from_scene_bones_fails() {
    let mut fx = Fx::good();
    fx.scene["bones"].as_array_mut().unwrap().retain(|b| b["name"] != "elbow");
    let d = fx.doc();
    assert_eq!(st(&d, "X05"), Status::Fail, "{:?}", gate(&d, "X05").detail);
    assert_eq!(cov(&d, "X05"), (3 + N as u64, 3 + N as u64));
    assert!(gate(&d, "X05").detail["failed"].to_string().contains("no such bone"));
    assert_eq!(d.exit_code(), 1);
}
