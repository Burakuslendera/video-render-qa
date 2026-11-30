//! Integration tests for `mjbx check` gates X06 (range and flip checks) and X07 (rotation mode and
//! connected-bone key checks), covering unmeasured-gap accounting and range boundary enforcement.

mod check_common;

use check_common::*;
use mjbx_io::gate::Status;
use mjbx_io::npy::NpyArray;
use serde_json::json;

fn remove_bone_field(fx: &mut Fx, name: &str, key: &str) {
    let mut removed = false;
    for b in fx.scene["bones"].as_array_mut().unwrap() {
        if b["name"] == name {
            assert!(b.as_object_mut().unwrap().remove(key).is_some(), "bone {name} had no field {key}");
            removed = true;
        }
    }
    assert!(removed, "scene had no bone {name}");
}

// ---------------------------------------------------------------------------------------------- X06

#[test]
fn x06_missing_range_from_all_sources_records_sample_and_flip_gaps() {
    let mut fx = Fx::good();
    fx.drop.push("model");
    fx.cf
        .meta_extra
        .get_mut("joints")
        .unwrap()
        .as_object_mut()
        .unwrap()
        .get_mut("hip")
        .unwrap()
        .as_object_mut()
        .unwrap()
        .remove("range_rad");
    remove_bone_field(&mut fx, "hip", "range_rad");

    let d = fx.doc();
    assert_eq!(st(&d, "X06"), Status::Notm, "{:?}", gate(&d, "X06").detail);
    // Three hinges each contribute N sample checks plus 1 flip-margin check.
    // With hip missing every range source, both its N sample checks and its 1 flip check are gaps.
    let (comp, tot) = cov(&d, "X06");
    assert_eq!(tot, 3 * (N as u64 + 1));
    assert_eq!(tot - comp, N as u64 + 1, "expected N+1 gaps for hip, got compared={comp} total={tot}");
    assert_eq!(d.exit_code(), 1);
}

#[test]
fn x06_small_range_overshoot_above_tolerance_fails() {
    let mut fx = Fx::good();
    let sample = 1.0 + 1e-3;
    fx.cf.clip.joints.get_mut("hip").unwrap()[5] = sample;
    let mut q = fx.cf.arrays_extra["qpos"].f64s().unwrap();
    q[5 * 10 + 8] = sample;
    fx.cf.arrays_extra.insert("qpos".into(), NpyArray::from_f64(&[N, 10], &q).unwrap());

    let d = fx.doc();
    assert_eq!(st(&d, "X06"), Status::Fail, "{:?}", gate(&d, "X06").detail);
    let worst = gate(&d, "X06").value.as_ref().unwrap().as_f64().unwrap();
    assert!(worst > 5e-4 && worst < 1e-2, "unexpected worst overshoot: {worst}");
    assert_eq!(d.exit_code(), 1);
}

#[test]
fn x06_checks_every_range_source_not_only_first() {
    let mut fx = Fx::good();
    // Sidecar and model keep hip in [-1.0, 1.0], while scene narrows hip to [-0.1, 0.1].
    // The synthetic clip drives hip up to ~0.194 rad, inside [-1.0, 1.0] but outside [-0.1, 0.1].
    set_bone(&mut fx, "hip", "range_rad", json!([-0.1, 0.1]));

    let d = fx.doc();
    assert_eq!(st(&d, "X06"), Status::Fail, "{:?}", gate(&d, "X06").detail);
    assert!(gate(&d, "X06").detail["failed"].to_string().contains("hip"));
    assert_eq!(d.exit_code(), 1);
}

// ---------------------------------------------------------------------------------------------- X07

#[test]
fn x07_missing_scene_bone_is_not_measured() {
    let mut fx = Fx::good();
    fx.scene["bones"].as_array_mut().unwrap().retain(|b| b["name"] != "elbow");

    let d = fx.doc();
    assert_eq!(st(&d, "X07"), Status::Notm, "{:?}", gate(&d, "X07").detail);
    assert_eq!(cov(&d, "X07"), (2, 3));
    assert_eq!(d.exit_code(), 1);
}

#[test]
fn x07_missing_rotation_mode_or_key_paths_is_not_measured() {
    let mut fx = Fx::good();
    remove_bone_field(&mut fx, "elbow", "rotation_mode");
    let d = fx.doc();
    assert_eq!(st(&d, "X07"), Status::Notm, "{:?}", gate(&d, "X07").detail);
    assert_eq!(cov(&d, "X07"), (2, 3));
    assert_eq!(d.exit_code(), 1);

    let mut fx = Fx::good();
    remove_bone_field(&mut fx, "hip", "key_paths");
    let d = fx.doc();
    assert_eq!(st(&d, "X07"), Status::Notm, "{:?}", gate(&d, "X07").detail);
    assert_eq!(cov(&d, "X07"), (2, 3));
    assert_eq!(d.exit_code(), 1);
}

#[test]
fn x07_location_keyed_with_unknown_connected_flag_is_not_measured() {
    let mut fx = Fx::good();
    set_bone(&mut fx, "knee", "location_keyed", json!(true));
    remove_bone_field(&mut fx, "knee", "connected");

    let d = fx.doc();
    assert_eq!(st(&d, "X07"), Status::Notm, "{:?}", gate(&d, "X07").detail);
    assert_eq!(cov(&d, "X07"), (2, 3));
    assert_eq!(d.exit_code(), 1);
}
