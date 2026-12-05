#![allow(missing_docs)]
mod common;

use common::*;
use mjbx_blender::plan::{ImportOpts, JointRange, Plan, plan_import, plan_import_with};
use mjbx_blender::rig::RigDesc;
use mjbx_core::time::Fps;
use serde_json::json;

#[test]
fn keys_values_and_scene_follow_the_clip_and_the_rig() {
    let p = plan(12);
    assert_eq!(p.curves.len(), 3 + 4 + 3);
    assert_eq!(p.curves[0].path, "pose.bones[\"root\"].location");
    assert_eq!(p.curves[7].path, "pose.bones[\"elbow\"].rotation_euler");
    // 30 fps clip on a 30 fps scene starting at frame 2: key i sits on frame 2 + i, exactly
    assert_eq!(p.frames, (0..12).map(|i| f64::from(2 + i)).collect::<Vec<_>>());
    assert_eq!((p.scene.fps, p.scene.fps_base, p.scene.frame_start, p.scene.frame_end), (30, 1.0, 2, 13));
    // the elbow rests at 0.2: the bone angle is the joint value minus qpos0 (a hinge with ref != 0)
    let c = clip(12, REV2, false);
    let nc = p.curves.len();
    for i in 0..12 {
        let q = c.clip.joints["elbow"][i];
        assert!((p.values[i * nc + 7] - (q - 0.2)).abs() < 1e-15, "elbow {i}");
        assert!((p.values[i * nc + 8] - c.clip.joints["hip"][i]).abs() < 1e-15, "hip has qpos0 0");
    }
}

#[test]
fn ntsc_scene_rate_is_exact_and_frames_use_the_rational() {
    let o = ImportOpts { scene_fps: Fps::NTSC30, frame_start: 0, stride: 1, name: None };
    let p = plan_import(&clip(12, REV2, false), &rig(), &o).unwrap();
    assert_eq!((p.scene.fps, p.scene.fps_num, p.scene.fps_den), (30, 30000, 1001));
    assert!((p.scene.fps_base - 1.001).abs() < 1e-15);
    // a 30 fps clip on a 29.97 scene: frame = i * (30000/1001) / 30 = i * 1000/1001
    assert!((p.frames[11] - 11.0 * 1000.0 / 1001.0).abs() < 1e-12);
}

#[test]
fn clamp_writes_the_range_edge_and_counts_it() {
    let mut c = clip(12, REV2, false);
    c.clip.joints.get_mut("hip").unwrap()[3] = 3.5; // the hip range is +-2
    c.clip.joints.get_mut("hip").unwrap()[4] = -9.0;
    let p = plan_import(&c, &rig(), &opts()).unwrap();
    let nc = p.curves.len();
    assert_eq!(p.values[3 * nc + 8], 2.0);
    assert_eq!(p.values[4 * nc + 8], -2.0);
    assert_eq!(p.props.clamped_at_import["hip"], 2);
    assert_eq!(p.report["clamped_samples_total"], 2);
}

#[test]
fn a_hemisphere_flipped_rev1_clip_is_made_continuous() {
    let p = plan_import(&clip(12, REV1, true), &rig(), &opts()).unwrap();
    let nc = p.curves.len();
    for i in 1..12 {
        let dot: f64 = (0..4).map(|k| p.values[i * nc + 3 + k] * p.values[(i - 1) * nc + 3 + k]).sum();
        assert!(dot >= 0.0, "dot at {i} is {dot}");
    }
    assert!(p.report["quaternion_sign_flips"].as_u64().unwrap() > 0);
}

#[test]
fn stride_keeps_every_kth_frame_and_reports_the_tail_it_drops() {
    let o = ImportOpts { scene_fps: Fps::F30, frame_start: 0, stride: 4, name: Some("x".into()) };
    let p = plan_import(&clip(12, REV2, false), &rig(), &o).unwrap();
    assert_eq!(p.frames, vec![0.0, 4.0, 8.0]);
    assert_eq!(p.report["dropped_tail_frames"], 3);
    assert_eq!(p.name, "x");
}

#[test]
fn contact_frame_flags_markers_and_events() {
    let p = plan(12); // contact frame 6, left stance on frames 0,1,4,5,8,9
    assert_eq!(p.props.contact_frame_blender, Some(8.0));
    assert!(p.markers.iter().any(|m| m.name == "contact" && m.frame == 8));
    assert!(p.markers.iter().any(|m| m.name == "touchdown:left" && m.frame == 5), "{:?}", p.markers);
    assert_eq!(p.props.foot_runs_left[0], [2.0, 4.0]);
    assert_eq!(p.props.foot_span, [2.0, 14.0]);
}

#[test]
fn a_clip_joint_the_rig_does_not_have_is_an_error() {
    let mut c = clip(12, REV2, false);
    let v = c.clip.joints["knee"].clone();
    c.clip.joints.insert("wrist".into(), v);
    let e = plan_import(&c, &rig(), &opts()).unwrap_err();
    assert!(e.msg.contains("wrist"), "{e}");
}

#[test]
fn a_missing_hinge_keeps_its_rest_value_and_is_listed() {
    let mut c = clip(12, REV2, false);
    c.clip.joints.remove("elbow");
    let p = plan_import(&c, &rig(), &opts()).unwrap();
    let nc = p.curves.len();
    assert!((0..12).all(|i| p.values[i * nc + 7] == 0.0), "bone angle 0 = qpos0");
    assert_eq!(p.props.missing_joints, vec!["elbow".to_string()]);
}

#[test]
fn keys_that_collapse_in_float32_are_refused() {
    // 600 Hz keys on a 30 fps scene starting at frame 1e7: float32 spacing there is 1, the keys are 0.05 apart
    let o = ImportOpts { scene_fps: Fps::F30, frame_start: 10_000_000, stride: 1, name: None };
    let mut c = clip(12, REV2, false);
    c.clip.fps_stored = 600.0;
    c.clip.fps = Fps::new(600, 1).unwrap();
    c.clip.t = (0..12).map(|i| f64::from(i) / 600.0).collect();
    c.clip.t_tick = Some((0..12).collect());
    c.clip.qvel = None;
    c.clip.contact_flags = None;
    c.clip.contact_names.clear();
    c.clip.events.clear();
    c.clip.contact_frame = 5;
    let e = plan_import(&c, &rig(), &o).unwrap_err();
    assert!(e.msg.contains("collapse in float32"), "{e}");
}

#[test]
fn the_plan_round_trips_through_its_two_files_and_is_strict() {
    let p = plan(12);
    let head = p.header_text().unwrap();
    let arrays = p.arrays().unwrap();
    let back = Plan::from_parts(&head, &arrays).unwrap();
    assert_eq!(back, p);
    // an unknown header key is an error, not ignored
    let mut v: serde_json::Value = serde_json::from_str(&head).unwrap();
    v["surprise"] = json!(1);
    assert!(Plan::from_parts(&v.to_string(), &arrays).is_err());
    // an extra array is an error
    let mut more = arrays.clone();
    more.insert("extra".into(), more["frames"].clone());
    assert!(Plan::from_parts(&head, &more).is_err());
    // frames that are not strictly increasing are an error
    let mut bad = p.clone();
    bad.frames.swap(2, 3);
    assert!(bad.validate().is_err());
    // non-finite values are an error
    let mut nan = p;
    nan.values[5] = f64::NAN;
    assert!(nan.validate().is_err());
}

#[test]
fn the_plan_text_is_deterministic() {
    assert_eq!(plan(12).header_text().unwrap(), plan(12).header_text().unwrap());
}

#[test]
fn the_rig_is_read_strictly() {
    let mut v = rig_value();
    v["surprise"] = json!(true);
    assert!(RigDesc::from_json(&v.to_string()).is_err(), "unknown top-level field");
    let mut v = rig_value();
    v["joints"][1]["colour"] = json!("red");
    assert!(RigDesc::from_json(&v.to_string()).is_err(), "unknown joint field");
    let mut v = rig_value();
    v["joints"][2]["qposadr"] = json!(7);
    assert!(RigDesc::from_json(&v.to_string()).is_err(), "two hinges at one address");
    let mut v = rig_value();
    v["joints"][0]["type"] = json!("hinge");
    assert!(RigDesc::from_json(&v.to_string()).is_err(), "no free joint");
    let mut v = rig_value();
    v["joints"][1]["range"] = json!([1.0, -1.0]);
    assert!(RigDesc::from_json(&v.to_string()).is_err(), "lo >= hi");
    let dup = r#"{"format": "physanim-rig", "format": "physanim-rig"}"#;
    assert!(RigDesc::from_json(dup).is_err(), "duplicate key");
}

#[test]
fn the_import_block_and_unknown_foot_flags_are_carried_into_the_plan_props() {
    let mut c = clip(12, REV2, false);
    let imp = json!({"source": "match-rec", "rec_sha256": "cd".repeat(32), "foot_contact_flags": "none"});
    c.meta_extra.insert("import".to_string(), imp.clone());
    let p = plan_import(&c, &rig(), &opts()).unwrap();
    assert!(!p.props.foot_flags_known);
    assert_eq!(p.props.import, Some(imp));
    // a clip with no import block, or one that measured its flags, is "known"
    let q = plan(12);
    assert!(q.props.foot_flags_known && q.props.import.is_none());
    let mut c2 = clip(12, REV2, false);
    c2.meta_extra.insert("import".to_string(), json!({"foot_contact_flags": "measured"}));
    assert!(plan_import(&c2, &rig(), &opts()).unwrap().props.foot_flags_known);
}

fn out_of_range_clip() -> mjbx_io::clipfile::ClipFile {
    let mut c = clip(12, REV2, false);
    c.clip.joints.get_mut("hip").unwrap()[3] = 3.5; // the hip range is +-2
    c.clip.joints.get_mut("hip").unwrap()[4] = -9.0;
    c
}

#[test]
fn keep_writes_the_recorded_value_and_counts_the_excess() {
    let c = out_of_range_clip();
    let p = plan_import_with(&c, &rig(), &opts(), JointRange::Keep).unwrap();
    let nc = p.curves.len();
    for i in 0..12 {
        // bitwise equal to value minus rest, inside the range or not
        assert_eq!(p.values[i * nc + 8].to_bits(), c.clip.joints["hip"][i].to_bits(), "hip {i}");
        assert_eq!(p.values[i * nc + 7].to_bits(), (c.clip.joints["elbow"][i] - 0.2).to_bits(), "elbow {i}");
    }
    assert_eq!(p.values[3 * nc + 8], 3.5);
    assert_eq!(p.values[4 * nc + 8], -9.0);
    assert_eq!(p.props.joint_range, JointRange::Keep);
    assert_eq!(p.props.kept_out_of_range["hip"], 2);
    assert!(p.props.clamped_at_import.is_empty());
    assert_eq!(p.report["joint_range"], "keep");
    assert_eq!(p.report["kept_out_of_range_samples_total"], 2);
    assert_eq!(p.report["clamped_samples_total"], 0);
    assert_eq!(p.report["kept_max_excess_rad"]["hip"], 7.0);
    // the choice survives the files
    let back = Plan::from_parts(&p.header_text().unwrap(), &p.arrays().unwrap()).unwrap();
    assert_eq!(back, p);
}

#[test]
fn clamp_is_the_default_and_still_clamps_when_asked_for() {
    let c = out_of_range_clip();
    let d = plan_import(&c, &rig(), &opts()).unwrap();
    let k = plan_import_with(&c, &rig(), &opts(), JointRange::Clamp).unwrap();
    assert_eq!(d, k);
    let nc = d.curves.len();
    assert_eq!(d.values[3 * nc + 8], 2.0);
    assert_eq!(d.values[4 * nc + 8], -2.0);
    assert_eq!(d.props.joint_range, JointRange::Clamp);
    assert!(d.props.kept_out_of_range.is_empty());
    // a default plan never mentions the option: its header is what it was before the option existed
    let text = d.header_text().unwrap();
    assert!(!text.contains("joint_range") && !text.contains("kept_"), "{text}");
    assert!(d.report.get("joint_range").is_none());
    // a plan that has nothing out of range is the same under both settings, except for the recorded choice
    let inside = clip(12, REV2, false);
    let a = plan_import(&inside, &rig(), &opts()).unwrap();
    let b = plan_import_with(&inside, &rig(), &opts(), JointRange::Keep).unwrap();
    assert_eq!(a.values, b.values);
    assert_eq!(b.report["kept_out_of_range_samples_total"], 0);
}
