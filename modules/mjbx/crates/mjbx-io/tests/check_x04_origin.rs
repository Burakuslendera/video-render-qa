//! `mjbx check` gate X04 on a clip the Blender exporter made: two readers of the same stored stance runs agree by
//! construction, so agreement is not a PASS (package B6, item 3 of issue 71). A difference is still a FAIL.
//!
//! Fail safe (B6 audit round 1): the flags count as a check only with positive evidence of independence. Editing or
//! respelling statements in the unhashed sidecar must never turn NOTM into PASS.

mod check_common;

use check_common::*;
use mjbx_io::gate::Status;
use mjbx_io::npz::sha256_hex;
use serde_json::{Value, json};

/// A scene whose flags are the rig's stored runs, as `scene_probe` writes them.
fn stored(fx: &mut Fx) {
    flags_mut(fx)["origin"] = json!("stored_runs");
    flags_mut(fx).as_object_mut().unwrap().remove("source_sha256");
}

fn exporter(fx: &mut Fx, v: Value) {
    fx.cf.meta_extra.insert("exporter".into(), v);
}

fn not_measured(fx: &Fx, why: &str) {
    let d = fx.doc();
    assert_eq!(st(&d, "X04"), Status::Notm, "{why}: {:?}", gate(&d, "X04").detail);
    let (compared, total) = cov(&d, "X04");
    assert!(compared < total, "{why}: the flag part must be uncovered: {compared}/{total}");
    assert!(gate(&d, "X04").detail["not_measured"].to_string().contains("not an independent check"), "{why}");
    assert_eq!(d.exit_code(), 1, "{why}");
}

#[test]
fn x04_on_an_exported_clip_with_agreeing_flags_is_not_measured_never_pass() {
    let mut fx = Fx::good();
    exporter(&mut fx, json!("mjbx-blender"));
    stored(&mut fx);
    not_measured(&fx, "exported + stored_runs");
    assert_eq!(gate(&fx.doc(), "X04").detail["flags_origin"], json!("stored_runs"));
}

#[test]
fn x04_a_stored_runs_scene_is_not_measured_whatever_the_sidecar_says() {
    // the auditor's variants: the exporter key removed, respelled, wrapped, or another program
    let variants: [(&str, Option<Value>); 5] = [
        ("exporter removed", None),
        ("MJBX-Blender", Some(json!("MJBX-Blender"))),
        ("trailing space", Some(json!("mjbx-blender "))),
        ("list", Some(json!(["mjbx-blender"]))),
        ("physanim", Some(json!("physanim"))),
    ];
    for (why, v) in variants {
        let mut fx = Fx::good();
        stored(&mut fx);
        fx.cf.meta_extra.remove("exporter");
        if let Some(v) = v {
            exporter(&mut fx, v);
        }
        not_measured(&fx, why);
    }
}

#[test]
fn x04_a_clip_with_the_exporters_own_keys_is_not_measured_without_independent_evidence() {
    // origin missing or null, exporter key absent, only scene_frame_start / scene_density say it is an export
    for drop_origin in [true, false] {
        let mut fx = Fx::good();
        let f = flags_mut(&mut fx).as_object_mut().unwrap();
        f.remove("source_sha256");
        if drop_origin {
            f.remove("origin");
        } else {
            f.insert("origin".into(), Value::Null);
        }
        not_measured(&fx, "no origin, scene_frame_start present");
    }
    let mut fx = Fx::good();
    fx.cf.meta_extra.remove("scene_frame_start");
    fx.cf.meta_extra.insert("scene_density".into(), json!(1));
    let f = flags_mut(&mut fx).as_object_mut().unwrap();
    f.remove("origin");
    f.remove("source_sha256");
    not_measured(&fx, "scene_density only");
}

#[test]
fn x04_origin_independent_is_never_a_pass_with_or_without_the_hash_and_the_source() {
    // Option B (audit round 2): X04 has no reader of an independent flag source, so a declaration, even one that names
    // the hash of the given `--source`, only binds a claim to a file, not the flags to that file. NOTM in every case.
    for (hash, with_source) in [
        (Some(sha256_hex(SOURCE)), true),
        (Some(sha256_hex(SOURCE)), false),
        (Some(sha256_hex(b"another source")), true),
        (None, true),
        (None, false),
    ] {
        let mut fx = Fx::good();
        let f = flags_mut(&mut fx).as_object_mut().unwrap();
        f.insert("origin".into(), json!("independent"));
        let why = format!("independent, hash {hash:?}, source {with_source}");
        match hash {
            Some(h) => drop(f.insert("source_sha256".into(), json!(h))),
            None => drop(f.remove("source_sha256")),
        }
        if !with_source {
            fx.drop = vec!["source"];
        }
        not_measured(&fx, &why);
    }
    let mut fx = Fx::good();
    exporter(&mut fx, json!("mjbx-blender"));
    flags_mut(&mut fx)["origin"] = json!("independent");
    flags_mut(&mut fx)["source_sha256"] = json!(sha256_hex(SOURCE));
    not_measured(&fx, "independent with the right hash on an export");
}

#[test]
fn x04_agreeing_flags_on_a_plain_scene_are_not_a_pass_either() {
    // no origin at all, no export key but the start the gate needs: the agreement itself is a gap
    let d = Fx::good().doc();
    assert_eq!(st(&d, "X04"), Status::Notm, "{:?}", gate(&d, "X04").detail);
    assert_eq!(d.exit_code(), 1);
}

#[test]
fn x04_a_non_text_origin_is_a_data_error() {
    let mut fx = Fx::good();
    flags_mut(&mut fx)["origin"] = json!(5);
    assert!(fx.run(&["X04"]).is_err());
}

#[test]
fn x04_on_an_exported_clip_with_differing_flags_still_fails() {
    let mut fx = Fx::good();
    exporter(&mut fx, json!("mjbx-blender"));
    stored(&mut fx);
    let f = flags_mut(&mut fx)["foot_contact_left"].as_array_mut().unwrap();
    f[3] = json!(!f[3].as_bool().unwrap());
    let d = fx.doc();
    only_fails(&d, "X04");
}

#[test]
fn x04_on_an_exported_clip_with_a_missing_flag_still_fails() {
    // a flag-count mismatch is evidence of a bug even when agreement would not be: it stays FAIL, not NOTM
    let mut fx = Fx::good();
    exporter(&mut fx, json!("mjbx-blender"));
    stored(&mut fx);
    flags_mut(&mut fx)["foot_contact_left"].as_array_mut().unwrap().pop();
    flags_mut(&mut fx)["foot_contact_right"].as_array_mut().unwrap().pop();
    let d = fx.doc();
    only_fails(&d, "X04");
    assert!(gate(&d, "X04").detail["failed"].to_string().contains("foot_contact_left"));
}

#[test]
fn x04_a_clip_with_no_export_keys_at_all_is_not_measured_unless_the_flags_are_independent() {
    // an `apply_clip` import compared with its source clip, a hand-made scene: nothing says "export", and still no PASS
    // without positive evidence (mutant: a self-comparison needs an export key)
    for origin in [Some("stored_runs"), None] {
        let mut fx = Fx::good();
        fx.cf.meta_extra.remove("scene_frame_start");
        let f = flags_mut(&mut fx).as_object_mut().unwrap();
        f.remove("source_sha256");
        match origin {
            Some(o) => drop(f.insert("origin".into(), json!(o))),
            None => drop(f.remove("origin")),
        }
        let d = fx.doc();
        assert_eq!(st(&d, "X04"), Status::Notm, "{origin:?}: {:?}", gate(&d, "X04").detail);
        // the flags are reported as a self-comparison too, not only the missing scene start
        let why = gate(&d, "X04").detail["not_measured"].to_string();
        assert!(why.contains("not an independent check"), "{origin:?}: {why}");
    }
}
