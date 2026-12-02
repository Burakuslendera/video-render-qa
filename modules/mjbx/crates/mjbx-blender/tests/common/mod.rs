//! Shared fixtures: a small rig, a synthetic clip, a perfect read-back.
#![allow(dead_code)]

use std::collections::BTreeMap;

use mjbx_blender::plan::{ImportOpts, Plan, plan_import};
use mjbx_blender::readback::{Readback, parse_readback};
use mjbx_blender::rig::RigDesc;
use mjbx_core::clipdata::{REV_1, REV_2};
use mjbx_core::time::Fps;
use mjbx_io::clipfile::ClipFile;
use mjbx_io::npy::NpyArray;
use mjbx_io::synth::synthetic_clip;
use serde_json::{Value, json};

/// A rig whose hinges are the synthetic clip's joints (`elbow` rests at 0.2, range [-1, 1]).
pub fn rig_value() -> Value {
    let joint = |name: &str, adr: usize, q0: f64, lo: f64, hi: f64| {
        json!({"name": name, "body": "torso", "type": "hinge", "qposadr": adr, "qpos0": q0, "range": [lo, hi],
               "pos": [0.0, 0.0, 0.0], "axis": [1.0, 0.0, 0.0], "rest_anchor": [0.0, 0.0, 0.0],
               "rest_axis": [1.0, 0.0, 0.0]})
    };
    json!({"format": "physanim-rig", "rev": 1, "source": "test", "nq": 10, "qpos0": [0.0, 0.0, 0.9, 1.0, 0.0, 0.0, 0.0, 0.2, 0.0, 0.0],
           "root_body": "torso", "root_z_qpos0": 0.9,
           "bodies": [{"name": "torso", "parent": null, "pos": [0.0, 0.0, 0.9], "quat": [1.0, 0.0, 0.0, 0.0],
                       "joints": ["root", "elbow", "hip", "knee"]}],
           "joints": [
               {"name": "root", "body": "torso", "type": "free", "qposadr": 0, "qpos0": null, "range": [-12.0, 12.0],
                "pos": [0.0, 0.0, 0.0], "axis": [0.0, 0.0, 1.0], "rest_anchor": [0.0, 0.0, 0.0], "rest_axis": [0.0, 0.0, 1.0]},
               joint("elbow", 7, 0.2, -1.0, 1.0), joint("hip", 8, 0.0, -2.0, 2.0), joint("knee", 9, 0.0, -2.0, 2.0)],
           "geoms": [], "sites": []})
}

pub fn rig() -> RigDesc {
    RigDesc::from_json(&rig_value().to_string()).unwrap()
}

pub fn clip(n: usize, rev: u32, flips: bool) -> ClipFile {
    synthetic_clip(n, rev, flips, false).unwrap()
}

pub fn opts() -> ImportOpts {
    ImportOpts { scene_fps: Fps::F30, frame_start: 2, stride: 1, name: None }
}

pub fn plan(n: usize) -> Plan {
    plan_import(&clip(n, REV_2, false), &rig(), &opts()).unwrap()
}

pub fn f32_array(shape: &[usize], v: &[f32]) -> NpyArray {
    let mut data = Vec::new();
    for x in v {
        data.extend_from_slice(&x.to_le_bytes());
    }
    NpyArray { descr: "<f4".into(), shape: shape.to_vec(), data }
}

pub fn u8_array(v: &[u8]) -> NpyArray {
    NpyArray { descr: "|u1".into(), shape: vec![v.len()], data: v.to_vec() }
}

/// What a correct Blender would report after writing `plan`.
pub fn perfect_readback(plan: &Plan) -> (Value, BTreeMap<String, NpyArray>) {
    let n = plan.frames.len();
    let nc = plan.curves.len();
    let mut arrays = BTreeMap::new();
    for c in 0..nc {
        let mut co = Vec::with_capacity(2 * n);
        for i in 0..n {
            co.push(plan.frames[i] as f32);
            co.push(plan.values[i * nc + c] as f32);
        }
        arrays.insert(format!("c{c}_co"), f32_array(&[n, 2], &co));
        arrays.insert(format!("c{c}_interp"), u8_array(&vec![1u8; n]));
    }
    let tables = json!({
        "interpolation": [["CONSTANT",0],["LINEAR",1],["BEZIER",2],["BACK",3],["BOUNCE",4],["CIRC",5],["CUBIC",6],["ELASTIC",7],["EXPO",8],["QUAD",9],["QUART",10],["QUINT",11],["SINE",12]],
        "handle_type": [["FREE",0],["AUTO",1],["VECTOR",2],["ALIGNED",3],["AUTO_CLAMPED",4]],
        "easing": [["AUTO",0],["EASE_IN",1],["EASE_OUT",2],["EASE_IN_OUT",3]],
    });
    let curves: Vec<Value> =
        plan.curves.iter().map(|c| json!({"path": c.path, "index": c.index, "n_keys": n})).collect();
    let markers: Vec<Value> = plan.markers.iter().map(|m| json!({"name": m.name, "frame": m.frame})).collect();
    let rb = json!({
        "schema": "mjbx-blender-readback/1", "blender": "5.3.0", "enum_tables": tables,
        "scene": {"fps": plan.scene.fps, "fps_base": plan.scene.fps_base, "frame_start": plan.scene.frame_start, "frame_end": plan.scene.frame_end},
        "curves": curves, "markers": markers, "write_seconds": 0.01,
        "write_order": ["co", "interpolation", "handle_types", "handles", "update", "readback"],
    });
    (rb, arrays)
}

pub fn parse_rb(v: &Value) -> Readback {
    parse_readback(&v.to_string()).unwrap()
}

pub const REV1: u32 = REV_1;
pub const REV2: u32 = REV_2;

// --- package D7: a rig with geoms and sites, and a wiggly signal -------------------------------------------------

/// A three body chain: torso (root, elbow), thigh (hip), shin (knee). Geoms and a site hang on every body.
pub fn chain_rig_value() -> Value {
    let hinge = |name: &str, body: &str, adr: usize, q0: f64, lo: f64, hi: f64, anchor: [f64; 3], axis: [f64; 3]| {
        json!({"name": name, "body": body, "type": "hinge", "qposadr": adr, "qpos0": q0, "range": [lo, hi],
               "pos": anchor, "axis": axis, "rest_anchor": anchor, "rest_axis": axis})
    };
    let geom = |name: &str, body: &str, pos: [f64; 3]| {
        json!({"name": name, "body": body, "type": "sphere", "size": [0.05], "rgba": [1.0, 1.0, 1.0, 1.0], "pos": pos,
               "quat": [1.0, 0.0, 0.0, 0.0], "local_pos": pos, "local_quat": [1.0, 0.0, 0.0, 0.0]})
    };
    json!({"format": "physanim-rig", "rev": 1, "source": "test", "nq": 10,
           "qpos0": [0.0, 0.0, 0.9, 1.0, 0.0, 0.0, 0.0, 0.2, 0.0, 0.0],
           "root_body": "torso", "root_z_qpos0": 0.9,
           "bodies": [
               {"name": "torso", "parent": null, "pos": [0.0, 0.0, 0.9], "quat": [1.0, 0.0, 0.0, 0.0], "joints": ["root", "elbow"]},
               {"name": "thigh", "parent": "torso", "pos": [0.0, 0.1, 0.0], "quat": [1.0, 0.0, 0.0, 0.0], "joints": ["hip"]},
               {"name": "shin", "parent": "thigh", "pos": [0.0, 0.0, -0.4], "quat": [1.0, 0.0, 0.0, 0.0], "joints": ["knee"]}],
           "joints": [
               {"name": "root", "body": "torso", "type": "free", "qposadr": 0, "qpos0": null, "range": [-12.0, 12.0],
                "pos": [0.0, 0.0, 0.0], "axis": [0.0, 0.0, 1.0], "rest_anchor": [0.0, 0.0, 0.0], "rest_axis": [0.0, 0.0, 1.0]},
               hinge("elbow", "torso", 7, 0.2, -1.0, 1.0, [0.2, 0.0, 0.3], [0.0, 1.0, 0.0]),
               hinge("hip", "thigh", 8, 0.0, -2.0, 2.0, [0.0, 0.1, 0.0], [1.0, 0.0, 0.0]),
               hinge("knee", "shin", 9, 0.0, -2.0, 2.0, [0.0, 0.1, -0.4], [1.0, 0.0, 0.0])],
           "geoms": [geom("torso_g", "torso", [0.0, 0.0, 0.3]), geom("thigh_g", "thigh", [0.0, 0.1, -0.2]),
                     geom("shin_g", "shin", [0.0, 0.1, -0.6])],
           "sites": [{"name": "tip", "body": "shin", "pos": [0.0, 0.1, -0.9], "quat": [1.0, 0.0, 0.0, 0.0],
                      "local_pos": [0.0, 0.1, -0.9], "local_quat": [1.0, 0.0, 0.0, 0.0]}]})
}

pub fn chain_rig() -> RigDesc {
    RigDesc::from_json(&chain_rig_value().to_string()).unwrap()
}

/// A wiggly dense signal: `n x 10` values (7 root + elbow, hip, knee), continuous quaternions.
pub fn wiggle(n: usize) -> Vec<f64> {
    let mut v = Vec::with_capacity(n * 10);
    for i in 0..n {
        let t = i as f64 / 600.0;
        let yaw = 2.0 * t + 0.2 * (9.0 * t).sin();
        let pitch = 0.15 * (5.0 * t).sin();
        let (cy, sy, cp, sp) = ((yaw / 2.0).cos(), (yaw / 2.0).sin(), (pitch / 2.0).cos(), (pitch / 2.0).sin());
        // yaw about z, then pitch about y: q = qz * qy
        let q = [cy * cp, -sy * sp, cy * sp, sy * cp];
        v.extend_from_slice(&[0.8 * t + 0.02 * (7.0 * t).sin(), 0.3 * (3.0 * t).sin(), 0.9 + 0.05 * (11.0 * t).sin()]);
        v.extend_from_slice(&q);
        v.extend_from_slice(&[0.2 + 0.5 * (4.0 * t).sin(), 0.8 * (6.0 * t).sin(), 0.9 * (8.0 * t + 1.0).sin().abs()]);
    }
    v
}

pub fn frames(n: usize) -> Vec<f64> {
    (0..n).map(|i| 2.0 + i as f64 * 0.05).collect()
}

pub fn wiggly_clip(n: usize) -> mjbx_io::clipfile::ClipFile {
    let mut cf = synthetic_clip(n, REV_2, false, false).unwrap();
    // the synthetic foot flags toggle every two ticks, which pins every tick; one stance and one flight edge instead
    cf.clip.foot_contact_left = (0..n).map(|i| i < n / 3).collect();
    cf.clip.foot_contact_right = (0..n).map(|i| i >= 2 * n / 3).collect();
    for i in 0..n {
        let t = i as f64 / 600.0;
        cf.clip.root_pos[i][0] = 0.8 * t + 0.02 * (7.0 * t).sin();
        for (k, name) in ["elbow", "hip", "knee"].iter().enumerate() {
            cf.clip.joints.get_mut(*name).unwrap()[i] = 0.7 * ((12.0 + 5.0 * k as f64) * t).sin();
        }
    }
    cf
}
