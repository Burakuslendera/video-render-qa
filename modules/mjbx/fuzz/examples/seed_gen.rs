//! Writes seed inputs made by the real writers of the repository (a synthetic clip, a plan, a rig, a read-back, a
//! sample request) into `<out>/<target>/`. `seed_corpus.py` adds the fixture files of the repository.
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use mjbx_blender::plan::{ImportOpts, plan_import};
use mjbx_blender::rig::RigDesc;
use mjbx_core::clipdata::REV_2;
use mjbx_core::time::Fps;
use mjbx_io::clipfile::{sidecar_of, write_clip};
use mjbx_io::npz::write_npz;
use mjbx_io::synth::synthetic_clip;
use serde_json::{Value, json};

fn put(dir: &Path, target: &str, name: &str, bytes: &[u8]) {
    let d = dir.join(target);
    fs::create_dir_all(&d).expect("mkdir");
    fs::write(d.join(name), bytes).expect("write seed");
}

fn framed(head: &[u8], body: &[u8]) -> Vec<u8> {
    let mut v = u16::try_from(head.len()).expect("header fits u16").to_be_bytes().to_vec();
    v.extend_from_slice(head);
    v.extend_from_slice(body);
    v
}

fn rig_value() -> Value {
    let joint = |name: &str, adr: usize, q0: f64, lo: f64, hi: f64| {
        json!({"name": name, "body": "torso", "type": "hinge", "qposadr": adr, "qpos0": q0, "range": [lo, hi],
               "pos": [0.0, 0.0, 0.0], "axis": [1.0, 0.0, 0.0], "rest_anchor": [0.0, 0.0, 0.0], "rest_axis": [1.0, 0.0, 0.0]})
    };
    json!({"format": "physanim-rig", "rev": 1, "source": "seed", "nq": 10, "qpos0": [0.0, 0.0, 0.9, 1.0, 0.0, 0.0, 0.0, 0.2, 0.0, 0.0],
           "root_body": "torso", "root_z_qpos0": 0.9,
           "bodies": [{"name": "torso", "parent": null, "pos": [0.0, 0.0, 0.9], "quat": [1.0, 0.0, 0.0, 0.0], "joints": ["root", "elbow", "hip", "knee"]}],
           "joints": [
               {"name": "root", "body": "torso", "type": "free", "qposadr": 0, "qpos0": null, "range": [-12.0, 12.0],
                "pos": [0.0, 0.0, 0.0], "axis": [0.0, 0.0, 1.0], "rest_anchor": [0.0, 0.0, 0.0], "rest_axis": [0.0, 0.0, 1.0]},
               joint("elbow", 7, 0.2, -1.0, 1.0), joint("hip", 8, 0.0, -2.0, 2.0), joint("knee", 9, 0.0, -2.0, 2.0)],
           "geoms": [], "sites": []})
}

fn sample_request() -> Value {
    let n = 31usize; // 0.05 s at 600 Hz
    let row = |i: usize| vec![0.1 * i as f64, 0.0, 0.9, 1.0, 0.0, 0.0, 0.0, 0.3 * (i as f64).sin()];
    let key_q: Vec<f64> = (0..3).flat_map(row).collect();
    json!({"t0": 0.0, "n": n, "key_t": [0.0, 0.025, 0.05], "key_q": {"rows": 3, "cols": 8, "data": key_q},
           "tangent": "bessel", "qvel_fc_limit": true,
           "contact_flags": {"rows": n, "cols": 1, "data": vec![true; n]}, "contact_names": ["foot"],
           "joint_range": [[-1.0, 1.0]], "strict_spans": [], "events": [],
           "meta": {"joint_names": ["a"], "model_profile": {"legs": "unknown", "ranges": "unknown"}, "model_digest": null,
                    "clip_sha256": null, "pad_s": {"pre": 0.0, "post": 0.0}, "sim_time_of_clip_zero_s": 0.0}})
}

fn main() {
    let out = std::env::args().nth(1).expect("usage: seed_gen <out-dir>");
    let out = Path::new(&out);
    let clip = synthetic_clip(40, REV_2, false, false).expect("synthetic clip");
    let (npz, _sha) = write_clip(&clip).expect("write clip");
    let sidecar = serde_json::to_vec(&sidecar_of(&clip).expect("sidecar")).expect("json");
    put(out, "fuzz_npz_clip", "synthetic_rev2.bin", &framed(&sidecar, &npz));
    let rig_text = rig_value().to_string();
    put(out, "fuzz_blender_schemas", "rig.json", rig_text.as_bytes());
    let rig = RigDesc::from_json(&rig_text).expect("rig");
    let opts = ImportOpts { scene_fps: Fps::F30, frame_start: 2, stride: 1, name: None };
    let plan = plan_import(&clip, &rig, &opts).expect("plan");
    let arrays: BTreeMap<_, _> = plan.arrays().expect("plan arrays");
    let plan_npz = write_npz(&arrays).expect("plan npz");
    put(out, "fuzz_blender_schemas", "plan.bin", &framed(plan.header_text().expect("header").as_bytes(), &plan_npz));
    let nc = plan.curves.len();
    let n = plan.frames.len();
    let curves: Vec<Value> = plan.curves.iter().map(|c| json!({"path": c.path, "index": c.index, "n_keys": n})).collect();
    let rb = json!({"schema": "mjbx-blender-readback/1", "blender": "5.3.0",
        "enum_tables": {"interpolation": [["CONSTANT", 0], ["LINEAR", 1], ["BEZIER", 2]], "handle_type": [["FREE", 0], ["AUTO", 1]],
                        "easing": [["AUTO", 0], ["EASE_IN", 1]]},
        "scene": {"fps": plan.scene.fps, "fps_base": plan.scene.fps_base, "frame_start": plan.scene.frame_start, "frame_end": plan.scene.frame_end},
        "curves": curves, "markers": [], "write_seconds": 0.01,
        "write_order": ["co", "interpolation", "handle_types", "handles", "update", "readback"]});
    put(out, "fuzz_blender_schemas", "readback.json", rb.to_string().as_bytes());
    let _ = nc;
    put(out, "fuzz_sample_request", "request_bessel.json", sample_request().to_string().as_bytes());
    let mut r2 = sample_request();
    r2["tangent"] = json!("pchip");
    r2.as_object_mut().expect("object").remove("joint_range");
    put(out, "fuzz_sample_request", "request_pchip.json", r2.to_string().as_bytes());
    // a request with a strict span (ordinary values: three samples of the first three grid indices)
    let mut r3 = sample_request();
    let row = vec![0.0, 0.0, 0.9, 1.0, 0.0, 0.0, 0.0, 0.1];
    let three = [row.clone(), row.clone(), row].concat();
    r3["strict_spans"] = json!([{"label": "hold", "k0": 0, "q": {"rows": 3, "cols": 8, "data": three}}]);
    put(out, "fuzz_sample_request", "request_strict_span.json", r3.to_string().as_bytes());
    // an ordinary MJCF-shaped document nested a few thousand levels deep (the fuzzer has to find the depth that breaks)
    let deep = format!("<mujoco>{}{}</mujoco>", "<body>".repeat(3000), "</body>".repeat(3000));
    put(out, "fuzz_mjcf_xml", "nested_3000.xml", deep.as_bytes());
}
