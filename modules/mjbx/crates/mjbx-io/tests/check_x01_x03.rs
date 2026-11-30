//! Targeted integration tests for `mjbx check` gates X01, X02, and X03.

mod check_common;

use check_common::*;
use mjbx_io::check::digest::Digest3;
use mjbx_io::gate::Status;
use serde_json::json;

// ---------------------------------------------------------------------------------------------- X01

#[test]
fn x01_missing_sidecar_range_is_not_measured() {
    let mut fx = Fx::good();
    fx.cf.meta_extra.get_mut("joints").unwrap()["hip"].as_object_mut().unwrap().remove("range_rad");
    let d = fx.doc();
    assert_eq!(st(&d, "X01"), Status::Notm, "{:?}", gate(&d, "X01").detail);
    assert_eq!(cov(&d, "X01"), (2, 3));
}

#[test]
fn x01_unknown_hinge_in_rig_fails() {
    // Missing bone in scene.
    let mut fx = Fx::good();
    fx.scene["bones"].as_array_mut().unwrap().retain(|b| b["name"] != "hip");
    let d = fx.doc();
    assert_eq!(st(&d, "X01"), Status::Fail, "{:?}", gate(&d, "X01").detail);
    assert!(gate(&d, "X01").detail["failed"].to_string().contains("scene has no such joint"));

    // Renamed hinge in model.
    let mut fx = Fx::good();
    fx.model = fx.model.replace("name=\"hip\"", "name=\"hip_other\"");
    let d = fx.run(&["X01"]).unwrap();
    assert_eq!(st(&d, "X01"), Status::Fail, "{:?}", gate(&d, "X01").detail);
    assert!(gate(&d, "X01").detail["failed"].to_string().contains("model has no such joint"));
}

#[test]
fn x01_non_increasing_sidecar_range_fails() {
    let mut fx = Fx::good();
    fx.cf.meta_extra.get_mut("joints").unwrap()["hip"]["range_rad"] = json!([1.0, -1.0]);
    let d = fx.doc();
    assert_eq!(st(&d, "X01"), Status::Fail, "{:?}", gate(&d, "X01").detail);
    assert_eq!(cov(&d, "X01"), (3, 3));
    assert!(gate(&d, "X01").detail["failed"].to_string().contains("increasing"));
}

// ---------------------------------------------------------------------------------------------- X02

#[test]
fn x02_malformed_source_sha256_fails_without_source_arg() {
    let mut fx = Fx::good();
    fx.drop.push("source");
    fx.cf.meta_extra.insert("source_sha256".into(), json!("abc"));
    let d = fx.doc();
    assert_eq!(st(&d, "X02"), Status::Fail, "{:?}", gate(&d, "X02").detail);
    assert!(
        gate(&d, "X02").detail["failed"].to_string().contains("64 lowercase hex"),
        "detail: {:?}",
        gate(&d, "X02").detail
    );
}

#[test]
fn x02_missing_sidecar_source_sha256_with_source_is_not_measured() {
    let mut fx = Fx::good();
    fx.cf.meta_extra.remove("source_sha256");
    let d = fx.doc();
    assert_eq!(st(&d, "X02"), Status::Notm, "{:?}", gate(&d, "X02").detail);
    assert_eq!(cov(&d, "X02"), (1, 2));
}

// ---------------------------------------------------------------------------------------------- X03

#[test]
fn x03_negative_zero_in_digest_hashes_identically_to_positive_zero() {
    let pos_text = golden()["digest"]["digest"].to_string();
    let neg_text = pos_text.replacen("\"body_ipos\":{\"data\":[0.0,", "\"body_ipos\":{\"data\":[-0.0,", 1);
    assert_ne!(pos_text, neg_text, "expected to replace a positive zero float in body_ipos");
    let neg_val: serde_json::Value = serde_json::from_str(&neg_text).unwrap();
    assert!(
        neg_val["floats"]["body_ipos"]["data"][0].as_f64().unwrap().is_sign_negative(),
        "parsed JSON value must preserve -0.0 sign bit"
    );

    let pos = Digest3::parse(&pos_text).unwrap();
    let neg = Digest3::parse(&neg_text).unwrap();
    assert_eq!(pos.hash(), neg.hash(), "-0.0 must normalize to +0.0 before hashing");

    let mut fx = Fx::good();
    fx.digest_override = Some(neg_text);
    fx.digest_hash_arg = Some(pos.hash());
    let d = fx.run(&["X03"]).unwrap();
    assert_eq!(st(&d, "X03"), Status::Pass, "{:?}", gate(&d, "X03").detail);
}

#[test]
fn x03_negated_quaternion_row_agrees_in_digest_compare() {
    let orig_val = golden()["digest"]["digest"].clone();
    let mut neg_val = orig_val.clone();
    let q = neg_val["floats"]["body_quat"]["data"].as_array_mut().unwrap();
    for v in &mut q[8..12] {
        let x = v.as_f64().unwrap();
        *v = json!(-x);
    }

    let orig = Digest3::parse(&orig_val.to_string()).unwrap();
    let neg = Digest3::parse(&neg_val.to_string()).unwrap();
    assert_ne!(orig.hash(), neg.hash(), "negated quaternion row changes the raw digest hash");
    assert!(orig.compare(&neg).is_empty(), "compare failed: {:?}", orig.compare(&neg));
    assert!(neg.compare(&orig).is_empty(), "reverse compare failed: {:?}", neg.compare(&orig));

    // Full digests on both sides enter Digest3::compare inside X03: hash differs, values agree -> Warn.
    let mut fx = Fx::good();
    fx.cf.clip.model_digest.as_mut().unwrap().json = Some(orig_val);
    fx.digest = neg_val;
    let d = fx.run(&["X03"]).unwrap();
    assert_eq!(st(&d, "X03"), Status::Warn, "{:?}", gate(&d, "X03").detail);
    assert_eq!(cov(&d, "X03"), (1, 1));
}

#[test]
fn x03_mismatched_digest_hash_arg_errors() {
    let mut fx = Fx::good();
    fx.digest_hash_arg = Some("0".repeat(64));
    let err = fx.run(&[]).expect_err("mismatched --model-digest-hash must error");
    assert!(err.to_string().contains("differs from the hash"), "unexpected error: {err}");
}
