#![allow(missing_docs)]
mod common;

use std::collections::BTreeMap;

use common::*;
use mjbx_blender::bake::{ExportOpts, Raw, SceneRaw, finish_export, parse_raw, sample_frames};
use mjbx_io::gate::Status;
use mjbx_io::npy::NpyArray;
use serde_json::{Value, json};

const N_FRAMES: i64 = 11; // scene frames 0..=10

fn scene() -> SceneRaw {
    SceneRaw { fps: 30, fps_base: 1.0, frame_start: 0, frame_end: N_FRAMES - 1 }
}

fn raw_json(density: u32) -> Value {
    json!({"schema": "mjbx-blender-raw/1", "blender": "5.3.0",
           "scene": {"fps": 30, "fps_base": 1.0, "frame_start": 0, "frame_end": N_FRAMES - 1},
           "density": density, "rig_source": "test",
           "props": {"clip_name": "probe", "site": null, "contact_frame_blender": 4.0,
                     "foot_runs_left": [[0.0, 5.0]], "foot_runs_right": [[5.0, 11.0]], "foot_span": [0.0, 11.0],
                     "clamped_at_import": {}, "missing_joints": []},
           "markers": [{"name": "contact", "frame": 4}, {"name": "late", "frame": 99}],
           "joint_order": ["elbow", "hip", "knee"], "site": null})
}

/// Sampled arrays of a pose that moves slowly: hinge angles are the bone angles (elbow rests at 0.2).
fn arrays(density: u32) -> BTreeMap<String, NpyArray> {
    let frames = sample_frames(&scene(), density).unwrap();
    let n = frames.len();
    let mut pos = Vec::new();
    let mut quat = Vec::new();
    let mut hinge = Vec::new();
    for (i, f) in frames.iter().enumerate() {
        pos.extend_from_slice(&[0.01 * f, 0.0, 0.9]);
        let a = 0.02 * i as f64;
        quat.extend_from_slice(&[a.cos(), 0.0, 0.0, a.sin()]);
        hinge.extend_from_slice(&[0.1 * f - 0.2, 0.05 * f, -0.05 * f]);
    }
    let mut m = BTreeMap::new();
    m.insert("frames".into(), NpyArray::from_f64(&[n], &frames).unwrap());
    m.insert("root_pos".into(), NpyArray::from_f64(&[n, 3], &pos).unwrap());
    m.insert("root_quat".into(), NpyArray::from_f64(&[n, 4], &quat).unwrap());
    m.insert("hinge".into(), NpyArray::from_f64(&[n, 3], &hinge).unwrap());
    m
}

fn export(raw: &Raw, a: &BTreeMap<String, NpyArray>) -> mjbx_io::error::Result<mjbx_blender::bake::Exported> {
    finish_export(raw, a, &rig(), &ExportOpts { name: None })
}

fn ok(density: u32) -> mjbx_blender::bake::Exported {
    export(&parse_raw(&raw_json(density).to_string()).unwrap(), &arrays(density)).unwrap()
}

#[test]
fn sample_frames_are_the_scene_range_times_the_density() {
    let f = sample_frames(&scene(), 20).unwrap();
    assert_eq!(f.len(), 201);
    assert_eq!((f[0], f[1], f[20], f[200]), (0.0, 0.05, 1.0, 10.0));
    let s = SceneRaw { frame_start: 2, ..scene() };
    assert_eq!(sample_frames(&s, 1).unwrap().first(), Some(&2.0));
    assert!(sample_frames(&scene(), 0).is_err());
    assert!(sample_frames(&SceneRaw { frame_end: -1, ..scene() }, 1).is_err());
    assert!(sample_frames(&SceneRaw { frame_end: 100_000_000, ..scene() }, 20).is_err(), "sample limit");
}

#[test]
fn the_export_is_a_valid_rev2_clip_on_the_600hz_grid() {
    let e = ok(20);
    let c = &e.clip.clip;
    c.validate().unwrap();
    assert_eq!((c.n(), c.fps_stored), (201, 600.0));
    assert_eq!(c.t_tick.as_ref().unwrap()[..3], [0, 1, 2]);
    assert!(e.gates.iter().all(|g| !matches!(g.status, Status::Fail | Status::Notm)), "{:?}", e.gates);
    assert_eq!(e.report["tick_exact"], true);
}

#[test]
fn rest_offset_is_added_back_and_qpos_agrees_with_the_named_arrays() {
    let e = ok(1);
    let c = &e.clip.clip;
    // elbow bone angle 0.1 f - 0.2, rest 0.2 -> joint value 0.1 f
    for (i, v) in c.joints["elbow"].iter().enumerate() {
        assert!((v - 0.1 * i as f64).abs() < 1e-12);
    }
    let q = e.clip.arrays_extra["qpos"].f64s().unwrap();
    assert!((q[7 + 10 * 3] - c.joints["elbow"][3]).abs() < 1e-15);
    assert_eq!(&q[3 * 10..3 * 10 + 3], &c.root_pos[3]);
}

#[test]
fn values_outside_the_range_are_clamped_and_counted() {
    let mut a = arrays(1);
    let mut h = a["hinge"].f64s().unwrap();
    h[3 * 3 + 1] = 3.5; // hip, range +-2
    a.insert("hinge".into(), NpyArray::from_f64(&[11, 3], &h).unwrap());
    let e = export(&parse_raw(&raw_json(1).to_string()).unwrap(), &a).unwrap();
    assert_eq!(e.clip.clip.joints["hip"][3], 2.0);
    assert_eq!(e.report["clamped_samples"]["hip"], 1);
    assert_eq!(e.gates.iter().find(|g| g.id == "E03").unwrap().status, Status::Warn);
}

#[test]
fn a_sign_flipped_pose_quaternion_is_made_continuous_and_unit() {
    let mut a = arrays(1);
    let mut q = a["root_quat"].f64s().unwrap();
    for k in 0..4 {
        q[4 * 5 + k] = -q[4 * 5 + k] * 1.0005; // flipped and slightly off unit length, as an interpolated key is
    }
    a.insert("root_quat".into(), NpyArray::from_f64(&[11, 4], &q).unwrap());
    let e = export(&parse_raw(&raw_json(1).to_string()).unwrap(), &a).unwrap();
    e.clip.clip.validate().unwrap();
    assert!(e.report["quaternion_sign_flips"].as_u64().unwrap() >= 1);
    assert!(e.report["quaternion_norm_dev_max"].as_f64().unwrap() > 4e-4);
    assert_eq!(e.gates.iter().find(|g| g.id == "E02").unwrap().status, Status::Pass);
}

#[test]
fn foot_flags_contact_frame_and_markers_follow_the_stored_properties() {
    let e = ok(1);
    let c = &e.clip.clip;
    assert_eq!(c.foot_contact_left, (0..11).map(|i| i < 5).collect::<Vec<_>>());
    assert_eq!(c.foot_contact_right, (0..11).map(|i| i >= 5).collect::<Vec<_>>());
    assert_eq!(c.contact_frame, 4);
    assert_eq!(e.report["markers_kept"], 1);
    assert_eq!(e.report["markers_dropped"], 1, "the marker at frame 99 is outside the range");
    assert_eq!(e.gates.iter().find(|g| g.id == "E07").unwrap().status, Status::Warn);
}

#[test]
fn unknown_foot_flags_stay_unknown_and_the_source_provenance_survives() {
    let mut r = raw_json(1);
    r["props"]["foot_runs_left"] = json!([]);
    r["props"]["foot_runs_right"] = json!([]);
    r["props"]["foot_flags_known"] = json!(false);
    r["props"]["import"] = json!({"source": "match-rec", "rec_sha256": "ab".repeat(32), "foot_contact_flags": "none"});
    let e = export(&parse_raw(&r.to_string()).unwrap(), &arrays(1)).unwrap();
    let m = &e.clip.meta_extra;
    assert_eq!(m["foot_contact_known"], json!(false), "all-False arrays mean unknown here, not no contact");
    assert_eq!(m["import"]["rec_sha256"], json!("ab".repeat(32)));
    assert_eq!(m["import"]["foot_contact_flags"], json!("none"));
    let e05 = e.gates.iter().find(|g| g.id == "E05").unwrap();
    assert_eq!(e05.status, Status::Warn);
    assert_eq!(e05.detail["foot_flags_known"], json!(false));
    // a rig whose flags were measured says so
    let k = ok(1);
    assert_eq!(k.clip.meta_extra["foot_contact_known"], json!(true));
    assert!(!k.clip.meta_extra.contains_key("import"));
}

#[test]
fn samples_outside_the_stored_flag_span_are_counted_not_guessed() {
    let mut r = raw_json(1);
    r["props"]["foot_span"] = json!([0.0, 8.0]);
    let e = export(&parse_raw(&r.to_string()).unwrap(), &arrays(1)).unwrap();
    assert_eq!(e.report["foot_contact_padded"], 3);
    assert_eq!(e.gates.iter().find(|g| g.id == "E05").unwrap().status, Status::Warn);
    assert!(!e.clip.clip.foot_contact_right[9], "a padded sample is False");
}

#[test]
fn a_contact_frame_off_the_sample_grid_or_outside_the_range_is_minus_one_and_says_why() {
    let mut r = raw_json(1);
    r["props"]["contact_frame_blender"] = json!(4.5);
    let e = export(&parse_raw(&r.to_string()).unwrap(), &arrays(1)).unwrap();
    assert_eq!((e.clip.clip.contact_frame, e.report["contact_frame_off_sample_grid"].clone()), (-1, json!(true)));
    let mut r = raw_json(1);
    r["props"]["contact_frame_blender"] = json!(40.0);
    let e = export(&parse_raw(&r.to_string()).unwrap(), &arrays(1)).unwrap();
    assert_eq!((e.clip.clip.contact_frame, e.report["contact_frame_outside_range"].clone()), (-1, json!(true)));
}

#[test]
fn the_site_is_expressed_in_the_root_frame_at_the_contact_frame() {
    let mut r = raw_json(1);
    r["site"] = json!("tip");
    let mut a = arrays(1);
    let pos = a["root_pos"].f64s().unwrap();
    let quat = a["root_quat"].f64s().unwrap();
    // world site = root + R * (0.1, 0.2, 0.3); the root turns about z by angle 2 a
    let mut sw = Vec::new();
    for i in 0..11 {
        let ang = 2.0 * (quat[4 * i + 3]).atan2(quat[4 * i]);
        let (s, c) = ang.sin_cos();
        sw.extend_from_slice(&[
            pos[3 * i] + c * 0.1 - s * 0.2,
            pos[3 * i + 1] + s * 0.1 + c * 0.2,
            pos[3 * i + 2] + 0.3,
        ]);
    }
    a.insert("site_world".into(), NpyArray::from_f64(&[11, 3], &sw).unwrap());
    let e = export(&parse_raw(&r.to_string()).unwrap(), &a).unwrap();
    let sp = e.clip.clip.site_pos.unwrap();
    assert!((sp[0] - 0.1).abs() < 1e-12 && (sp[1] - 0.2).abs() < 1e-12 && (sp[2] - 0.3).abs() < 1e-12, "{sp:?}");
    assert!(e.clip.arrays_extra.contains_key("site_world"));
}

#[test]
fn inputs_are_strict() {
    let raw = parse_raw(&raw_json(1).to_string()).unwrap();
    // unknown raw.json field
    let mut r = raw_json(1);
    r["surprise"] = json!(1);
    assert!(parse_raw(&r.to_string()).is_err());
    // unknown array
    let mut a = arrays(1);
    a.insert("extra".into(), a["frames"].clone());
    assert!(export(&raw, &a).is_err());
    // site_world without a site
    let mut a = arrays(1);
    a.insert("site_world".into(), NpyArray::from_f64(&[11, 3], &[0.0; 33]).unwrap());
    assert!(export(&raw, &a).is_err());
    // joint order that differs from the rig
    let mut r = raw_json(1);
    r["joint_order"] = json!(["hip", "elbow", "knee"]);
    assert!(export(&parse_raw(&r.to_string()).unwrap(), &arrays(1)).is_err());
    // sampled frames that are not the requested ones
    let mut a = arrays(1);
    let mut f = a["frames"].f64s().unwrap();
    f[4] += 1e-9;
    a.insert("frames".into(), NpyArray::from_f64(&[11], &f).unwrap());
    assert!(export(&raw, &a).is_err());
    // non-finite sample
    let mut a = arrays(1);
    let mut h = a["hinge"].f64s().unwrap();
    h[7] = f64::NAN;
    a.insert("hinge".into(), NpyArray::from_f64(&[11, 3], &h).unwrap());
    assert!(export(&raw, &a).is_err());
    // wrong shape
    let mut a = arrays(1);
    a.insert("hinge".into(), NpyArray::from_f64(&[11, 2], &[0.0; 22]).unwrap());
    assert!(export(&raw, &a).is_err());
    // a one-sample range cannot make a clip
    let mut r = raw_json(1);
    r["scene"]["frame_end"] = json!(0);
    assert!(export(&parse_raw(&r.to_string()).unwrap(), &arrays(1)).is_err());
    // a zero quaternion is refused, not normalised
    let mut a = arrays(1);
    let mut q = a["root_quat"].f64s().unwrap();
    q[8..12].copy_from_slice(&[0.0; 4]);
    a.insert("root_quat".into(), NpyArray::from_f64(&[11, 4], &q).unwrap());
    assert!(export(&raw, &a).is_err());
}

#[test]
fn the_export_is_written_by_the_one_clip_writer_and_read_back_identically() {
    let e = ok(20);
    let (npz, side) = mjbx_io::clipfile::write_clip(&e.clip).unwrap();
    let back = mjbx_io::clipfile::read_clip(&npz, Some(side.as_bytes()), &mjbx_io::limits::Limits::default()).unwrap();
    assert_eq!(back.clip, e.clip.clip);
    let (npz2, side2) = mjbx_io::clipfile::write_clip(&e.clip).unwrap();
    assert_eq!((npz, side), (npz2, side2), "deterministic bytes");
}

#[test]
fn joint_names_follow_qposadr_order_even_when_not_alphabetical() {
    let hinge = |name: &str, adr: usize, q0: f64| {
        json!({"name": name, "body": "torso", "type": "hinge", "qposadr": adr, "qpos0": q0, "range": [-2.0, 2.0],
               "pos": [0.0, 0.0, 0.0], "axis": [1.0, 0.0, 0.0], "rest_anchor": [0.0, 0.0, 0.0],
               "rest_axis": [1.0, 0.0, 0.0]})
    };
    let rig_json = json!({
        "format": "physanim-rig", "rev": 1, "source": "test", "nq": 10,
        "qpos0": [0.0, 0.0, 0.9, 1.0, 0.0, 0.0, 0.0, 0.15, -0.1, 0.05],
        "root_body": "torso", "root_z_qpos0": 0.9,
        "bodies": [{"name": "torso", "parent": null, "pos": [0.0, 0.0, 0.9], "quat": [1.0, 0.0, 0.0, 0.0],
                    "joints": ["root", "z_hinge", "a_hinge", "m_hinge"]}],
        "joints": [
            {"name": "root", "body": "torso", "type": "free", "qposadr": 0, "qpos0": null, "range": [-12.0, 12.0],
             "pos": [0.0, 0.0, 0.0], "axis": [0.0, 0.0, 1.0], "rest_anchor": [0.0, 0.0, 0.0], "rest_axis": [0.0, 0.0, 1.0]},
            hinge("z_hinge", 7, 0.15),
            hinge("a_hinge", 8, -0.1),
            hinge("m_hinge", 9, 0.05)
        ],
        "geoms": [], "sites": []
    });
    let rig = mjbx_blender::rig::RigDesc::from_json(&rig_json.to_string()).unwrap();
    let mut r = raw_json(1);
    r["joint_order"] = json!(["z_hinge", "a_hinge", "m_hinge"]);
    let e = finish_export(&parse_raw(&r.to_string()).unwrap(), &arrays(1), &rig, &ExportOpts { name: None }).unwrap();
    assert_eq!(e.clip.arrays_extra["joint_names"].strings().unwrap(), vec!["z_hinge", "a_hinge", "m_hinge"]);
    match mjbx_io::clipfile::check_qpos(&e.clip) {
        Some(mjbx_io::clipfile::Check::Pass(worst)) => assert!(worst < 1e-12, "worst diff {worst}"),
        other => panic!("expected check_qpos Pass, got {other:?}"),
    }
    let (npz, side) = mjbx_io::clipfile::write_clip(&e.clip).unwrap();
    let doc = mjbx_io::verify::verify(
        &mjbx_io::verify::VerifyInput {
            npz_name: "probe.npz",
            npz: &npz,
            sidecar_name: Some("probe.json"),
            sidecar: Some(side.as_bytes()),
        },
        &mjbx_io::limits::Limits::default(),
    );
    assert_eq!(doc.gates.iter().find(|g| g.id == "V06").unwrap().status, Status::Pass, "{:?}", doc.gates);
    assert!(doc.gates.iter().all(|g| !matches!(g.status, Status::Fail | Status::Notm)), "{:?}", doc.gates);
}

fn gate_status(e: &mjbx_blender::bake::Exported, id: &str) -> Status {
    e.gates.iter().find(|g| g.id == id).unwrap().status
}

#[test]
fn quaternion_norm_bands_are_pass_warn_fail_e02() {
    // the exporter normalises the quaternion, so the only trace of a bad pose is E02: 1e-3 WARN, 1e-2 FAIL
    for (scale, want) in [(1.0005, Status::Pass), (1.005, Status::Warn), (1.02, Status::Fail), (0.97, Status::Fail)] {
        let mut a = arrays(1);
        let mut q = a["root_quat"].f64s().unwrap();
        for k in 0..4 {
            q[4 * 5 + k] *= scale;
        }
        a.insert("root_quat".into(), NpyArray::from_f64(&[11, 4], &q).unwrap());
        let e = export(&parse_raw(&raw_json(1).to_string()).unwrap(), &a).unwrap();
        assert_eq!(gate_status(&e, "E02"), want, "scale {scale}");
    }
}

#[test]
fn samples_off_the_600hz_grid_warn_e04_and_say_how_far() {
    // 30 fps x 7 = 210 Hz: most samples fall between two 600 Hz ticks
    let e = export(&parse_raw(&raw_json(7).to_string()).unwrap(), &arrays(7)).unwrap();
    assert_eq!(gate_status(&e, "E04"), Status::Warn);
    assert_eq!(e.report["tick_exact"], false);
    assert!(e.report["tick_deviation_s"].as_f64().unwrap() > 0.0);
    // and on the grid it is a PASS (density 20 = 600 Hz)
    assert_eq!(gate_status(&ok(20), "E04"), Status::Pass);
}

#[test]
fn a_frame_range_that_does_not_fit_in_i64_is_a_limit_error_not_a_panic() {
    let s = SceneRaw { fps: 30, fps_base: 1.0, frame_start: i64::MIN / 2 - 1, frame_end: i64::MAX / 2 + 1 };
    let e = sample_frames(&s, 1).expect_err("far over the sample limit");
    assert!(e.msg.contains("exceed the limit"), "{}", e.msg);
    let s = SceneRaw {
        fps: 30,
        fps_base: 1.0,
        frame_start: -9_000_000_000_000_000_000,
        frame_end: 9_000_000_000_000_000_000,
    };
    assert!(sample_frames(&s, 1).is_err());
}
