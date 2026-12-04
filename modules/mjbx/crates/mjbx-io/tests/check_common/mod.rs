//! Shared fixture and helper utilities for `mjbx check` integration tests.

#![allow(dead_code)]

use mjbx_core::clipdata::{FlagMatrix, Matrix, ModelDigest};
use mjbx_core::quat::Quat;
use mjbx_io::IoError;
use mjbx_io::check::mjcf::Model;
use mjbx_io::check::{CheckInput, NamedBytes, check};
use mjbx_io::clipfile::{ClipFile, write_clip};
use mjbx_io::gate::{Gate, GateDoc, Status};
use mjbx_io::limits::Limits;
use mjbx_io::npy::{NpyArray, write_npy};
use mjbx_io::npz::sha256_hex;
use mjbx_io::synth::synthetic_clip;
use serde_json::{Value, json};

/// Embedded golden data for `mjbx check` (FK and model digest).
pub const GOLDEN: &str = include_str!("../golden/check_golden.json");
/// Embedded golden data for physanim CoM kink detection.
pub const KINKS_GOLDEN: &str = include_str!("../../../../../physanim/tests/golden/kinks_golden.json");
/// Frame count of the positive fixture clip (30 Hz).
pub const N: usize = 31;
/// Sample count on the 600 Hz physics grid (`(N - 1) * 20 + 1`).
pub const ROWS: usize = (N - 1) * 20 + 1;
/// Source record bytes used by the positive fixture.
pub const SOURCE: &[u8] = b"a source record, any bytes";

/// Parse [`GOLDEN`] into a JSON [`Value`].
pub fn golden() -> Value {
    serde_json::from_str(GOLDEN).unwrap()
}

/// Every input of one consistent check, as owned data a test can edit before it is encoded.
pub struct Fx {
    pub cf: ClipFile,
    pub model: String,
    pub digest: Value,
    pub scene: Value,
    pub com: Vec<[f64; 3]>,
    pub source: Vec<u8>,
    pub bin_name: String,
    pub bin: Vec<u8>,
    pub bin_json: Value,
    pub axis: Value,
    pub sidecar_override: Option<String>,
    pub npz_override: Option<Vec<u8>>,
    pub digest_override: Option<String>,
    pub scene_override: Option<String>,
    pub bin_json_override: Option<String>,
    pub axis_override: Option<String>,
    pub com_override: Option<Vec<u8>>,
    pub digest_hash_arg: Option<String>,
    pub keep_orphan_bin_json: bool,
    pub drop: Vec<&'static str>,
    pub allow_synthetic: bool,
    /// `--scene-frame-start`
    pub frame_start_arg: Option<i64>,
}

/// CoM track of a clean hop: stance, a ballistic flight of 220 samples, stance.
pub fn clean_com() -> Vec<[f64; 3]> {
    (0..ROWS)
        .map(|k| {
            let t = (k.clamp(200, 419) - 200) as f64 / 600.0;
            [0.0, 0.0, 0.9 + 2.0 * t - 0.5 * 9.81 * t * t]
        })
        .collect()
}

/// Two-foot contact flags matching [`clean_com`]: airborne on samples `200..420`.
pub fn hop_flags() -> FlagMatrix {
    let data: Vec<bool> = (0..ROWS).flat_map(|k| [!(200..420).contains(&k); 2]).collect();
    FlagMatrix { rows: ROWS, cols: 2, data }
}

impl Fx {
    /// Build a fully consistent positive fixture that passes all ten gates X01..X10.
    pub fn good() -> Fx {
        let g = golden();
        let model = g["fk"]["xml"].as_str().unwrap().to_string();
        let m = Model::parse(&model).unwrap();
        let mut cf = synthetic_clip(N, 2, false, true).unwrap();
        cf.clip.synthetic = false;
        add_wrist(&mut cf);
        cf.clip.contact_flags = Some(hop_flags());
        cf.clip.model_digest = Some(ModelDigest {
            format: "physanim-model-digest".into(),
            rev: 1,
            hash: g["digest"]["hash"].as_str().unwrap().into(),
            json: None,
        });
        // site_world from the model for every frame, site_pos from the contact frame
        let c = cf.clip.contact_frame as usize;
        let mut sw = Vec::new();
        for i in 0..N {
            let q = |n: &str| cf.clip.joints.get(n).map(|v| v[i]);
            let p = m.site_world("tip", cf.clip.root_pos[i], cf.clip.root_quat[i], &q).unwrap();
            if i == c {
                let (rq, rp) = (cf.clip.root_quat[i], cf.clip.root_pos[i]);
                let d = Quat::new(0.0, p[0] - rp[0], p[1] - rp[1], p[2] - rp[2]);
                let l = rq.conj().mul(d).mul(rq);
                cf.clip.site_pos = Some([l.0[1], l.0[2], l.0[3]]);
            }
            sw.extend_from_slice(&p);
        }
        cf.arrays_extra.insert("site_world".into(), NpyArray::from_f64(&[N, 3], &sw).unwrap());
        cf.meta_extra.insert(
            "joints".into(),
            json!({"elbow": {"qposadr": 7, "range_rad": [-1.5, 1.5]}, "hip": {"qposadr": 8, "range_rad": [-1.0, 1.0]},
                   "knee": {"qposadr": 9, "range_rad": [-1.0, 1.0]}, "wrist": {"qposadr": 10, "range_rad": [-1.2, 1.2]}}),
        );
        cf.meta_extra.insert("scene_frame_start".into(), json!(1));
        cf.meta_extra.insert("source_sha256".into(), json!(sha256_hex(SOURCE)));
        let (npz, _) = write_clip(&cf).unwrap();
        cf.meta_extra.insert("clip_npz_sha256".into(), json!(sha256_hex(&npz)));
        let scene = scene_doc(&cf);
        let sha8 = &sha256_hex(SOURCE)[..8];
        let bin_name = format!("scene.{sha8}.bin");
        let bin_json = json!({"schema": "match-rec-bin", "rev": 1, "source_sha256": sha256_hex(SOURCE),
                              "arrays": {"a": {"offset": 0, "shape": [2, 3]}}});
        Fx {
            cf,
            model,
            digest: g["digest"]["digest"].clone(),
            scene,
            com: clean_com(),
            source: SOURCE.to_vec(),
            bin_name,
            bin: vec![0u8; 24],
            bin_json,
            axis: json!({"tool": "axis-test", "criterion": "marker centroid vs independent projection <= 1 px",
                         "data": {}, "worst_px": 0.4, "result": "PASS"}),
            sidecar_override: None,
            npz_override: None,
            digest_override: None,
            scene_override: None,
            bin_json_override: None,
            axis_override: None,
            com_override: None,
            digest_hash_arg: None,
            keep_orphan_bin_json: false,
            drop: vec![],
            allow_synthetic: false,
            frame_start_arg: None,
        }
    }

    /// Encode this fixture and run `mjbx_io::check::check` with default limits.
    pub fn run(&self, checks: &[&str]) -> Result<GateDoc, IoError> {
        self.run_with_limits(checks, &Limits::default())
    }

    /// Encode this fixture and run `mjbx_io::check::check` with explicit `limits`.
    pub fn run_with_limits(&self, checks: &[&str], limits: &Limits) -> Result<GateDoc, IoError> {
        let has = |k: &str| !self.drop.contains(&k);
        let (npz, side) = if !has("npz") && !has("sidecar") {
            (Vec::new(), String::new())
        } else {
            match (&self.npz_override, &self.sidecar_override) {
                (Some(n), Some(s)) => (n.clone(), s.clone()),
                (n, s) => {
                    // the sidecar hash follows the npz unless a test keeps an older sidecar on purpose
                    let mut cf = self.cf.clone();
                    let (n0, _) = write_clip(&cf).unwrap();
                    cf.meta_extra.insert("clip_npz_sha256".into(), json!(sha256_hex(&n0)));
                    let (wn, ws) = write_clip(&cf).unwrap();
                    (n.clone().unwrap_or(wn), s.clone().unwrap_or(ws))
                }
            }
        };
        let com_npy = if has("com") {
            Some(match &self.com_override {
                Some(raw) => raw.clone(),
                None => write_npy(&NpyArray::from_f64(&[self.com.len(), 3], &self.com.concat()).unwrap()).unwrap(),
            })
        } else {
            None
        };
        let digest = self.digest_override.clone().unwrap_or_else(|| self.digest.to_string());
        let scene = self.scene_override.clone().unwrap_or_else(|| self.scene.to_string());
        let bin_json = self.bin_json_override.clone().unwrap_or_else(|| self.bin_json.to_string());
        let axis = self.axis_override.clone().unwrap_or_else(|| self.axis.to_string());
        let has_bin_json = has("bin_json") && (has("bin") || self.keep_orphan_bin_json);
        let input = CheckInput {
            npz: has("npz").then_some(NamedBytes { name: "clip.npz", bytes: &npz }),
            sidecar: has("sidecar").then_some(NamedBytes { name: "clip.json", bytes: side.as_bytes() }),
            model: has("model").then_some(NamedBytes { name: "model.xml", bytes: self.model.as_bytes() }),
            model_digest: has("digest").then_some(NamedBytes { name: "digest.json", bytes: digest.as_bytes() }),
            model_digest_hash: self.digest_hash_arg.as_deref(),
            scene: has("scene").then_some(NamedBytes { name: "scene.json", bytes: scene.as_bytes() }),
            com: com_npy.as_deref().map(|bytes| NamedBytes { name: "com.npy", bytes }),
            source: has("source").then_some(NamedBytes { name: "rec.npz", bytes: &self.source }),
            bin: has("bin").then_some(NamedBytes { name: &self.bin_name, bytes: &self.bin }),
            bin_json: has_bin_json.then_some(NamedBytes { name: "scene.bin.json", bytes: bin_json.as_bytes() }),
            axis_test: has("axis").then_some(NamedBytes { name: "axis.json", bytes: axis.as_bytes() }),
            scene_frame_start: self.frame_start_arg,
            allow_synthetic: self.allow_synthetic,
            checks: checks.iter().map(|s| (*s).to_string()).collect(),
        };
        check(&input, limits)
    }

    /// Run all ten gates and unwrap the resulting [`GateDoc`].
    pub fn doc(&self) -> GateDoc {
        self.run(&[]).expect("check runs")
    }
}

/// Find gate `id` in `d`, panicking if missing.
pub fn gate<'a>(d: &'a GateDoc, id: &str) -> &'a Gate {
    d.gates.iter().find(|g| g.id == id).unwrap_or_else(|| panic!("no gate {id}"))
}

/// Return the [`Status`] of gate `id` in `d`.
pub fn st(d: &GateDoc, id: &str) -> Status {
    gate(d, id).status
}

/// Return `(compared, total)` coverage counts of gate `id` in `d`.
pub fn cov(d: &GateDoc, id: &str) -> (u64, u64) {
    let c = &gate(d, id).detail["coverage"];
    (c["compared"].as_u64().unwrap(), c["total"].as_u64().unwrap())
}

/// Assert that gate `id` is `Status::Fail`, no other gate fails, and `d.exit_code() == 1`.
pub fn only_fails(d: &GateDoc, id: &str) {
    assert_eq!(st(d, id), Status::Fail, "{id}: {:?}", gate(d, id).detail);
    for g in &d.gates {
        if g.id != id {
            assert_ne!(g.status, Status::Fail, "{} should not fail: {:?}", g.id, g.detail);
        }
    }
    assert_eq!(d.exit_code(), 1);
}

/// Mutate field `key` on the bone named `name` of the fixture scene.
pub fn set_bone(fx: &mut Fx, name: &str, key: &str, v: Value) {
    let mut found = false;
    for b in bones_mut(fx) {
        if b["name"] == name {
            b[key] = v.clone();
            found = true;
        }
    }
    assert!(found, "scene had no bone {name}");
}

/// Remove field `key` from the bone named `name` of the fixture scene.
pub fn remove_bone_field(fx: &mut Fx, name: &str, key: &str) {
    let mut removed = false;
    for b in bones_mut(fx) {
        if b["name"] == name {
            assert!(b.as_object_mut().unwrap().remove(key).is_some(), "bone {name} had no field {key}");
            removed = true;
        }
    }
    assert!(removed, "scene had no bone {name}");
}

/// The pose bones of the fixture armature.
pub fn bones_mut(fx: &mut Fx) -> &mut Vec<Value> {
    fx.scene["armatures"][0]["bones"].as_array_mut().unwrap()
}

/// The scene settings object of the fixture scene.
pub fn info_mut(fx: &mut Fx) -> &mut Value {
    &mut fx.scene["scene"]
}

/// The stance flag object of the fixture scene.
pub fn flags_mut(fx: &mut Fx) -> &mut Value {
    &mut fx.scene["scene"]["flags"]
}

/// The curves of the fixture action slot.
pub fn curves_mut(fx: &mut Fx) -> &mut Vec<Value> {
    fx.scene["actions"][0]["slots"][0]["curves"].as_array_mut().unwrap()
}

/// One F-curve as the Blender reader writes it.
pub fn curve(data_path: &str, array_index: i64) -> Value {
    json!({"data_path": data_path, "array_index": array_index, "n_keys": N, "interpolation": ["BEZIER"],
           "extrapolation": "CONSTANT", "mute": false, "frame_range": [1.0, N as f64]})
}

/// Replace every curve of bone `name` by one curve per data path given.
pub fn set_keys(fx: &mut Fx, name: &str, paths: &[&str]) {
    let own = format!("pose.bones[\"{name}\"].");
    let cv = curves_mut(fx);
    cv.retain(|c| !c["data_path"].as_str().unwrap().starts_with(&own));
    for p in paths {
        cv.push(curve(p, 0));
    }
}

/// Remove bone `name` and its curves from the fixture scene.
pub fn drop_bone(fx: &mut Fx, name: &str) {
    set_keys(fx, name, &[]);
    bones_mut(fx).retain(|b| b["name"] != name);
}

/// Put `wrist` (a fourth hinge of the golden model) into the clip, with `qpos` and `joint_names`.
fn add_wrist(cf: &mut ClipFile) {
    cf.clip.joints.insert("wrist".into(), (0..N).map(|i| 0.4 * i as f64 / N as f64).collect());
    let names: Vec<String> = cf.clip.joints.keys().cloned().collect();
    let nq = 7 + names.len();
    let mut qpos = Vec::with_capacity(N * nq);
    for i in 0..N {
        qpos.extend_from_slice(&cf.clip.root_pos[i]);
        qpos.extend_from_slice(&cf.clip.root_quat[i].0);
        for nm in &names {
            qpos.push(cf.clip.joints[nm][i]);
        }
    }
    cf.arrays_extra.insert("qpos".into(), NpyArray::from_f64(&[N, nq], &qpos).unwrap());
    let nv = 6 + names.len();
    cf.clip.qvel = Some(Matrix { rows: N, cols: nv, data: (0..N * nv).map(|i| 0.001 * i as f64).collect() });
    cf.arrays_extra.insert("joint_names".into(), NpyArray::from_strings(&names).unwrap());
}

/// The positive fixture scene in the `mjbx-scene/1` shape: one armature `rig` with the four hinges of the
/// golden model, one action with Euler curves for every bone, bound to the armature.
pub fn scene_doc(cf: &ClipFile) -> Value {
    let bone = |n: &str, lo: f64, hi: f64, q0: f64| {
        json!({"name": n, "parent": null, "rotation_mode": "XYZ", "use_connect": false,
               "lock_location": [false, false, false], "lock_rotation": [false, false, false],
               "constraints": [], "range_rad": [lo, hi], "qpos0": q0})
    };
    let mut curves = Vec::new();
    for n in ["elbow", "hip", "knee", "wrist"] {
        for i in 0..3 {
            curves.push(curve(&format!("pose.bones[\"{n}\"].rotation_euler"), i));
        }
    }
    json!({"schema": "mjbx-scene/1", "blender": "5.0.0",
           "scene": {"name": "Scene", "fps": 30, "fps_base": 1.0, "frame_start": 1, "frame_end": N, "frame_current": 1,
                     "frame_map_old": 1, "frame_map_new": 1,
                     "flags": {"foot_contact_left": cf.clip.foot_contact_left, "foot_contact_right": cf.clip.foot_contact_right}},
           "markers": [],
           "armatures": [{"name": "rig", "properties": {}, "bones": [bone("elbow", -1.5, 1.5, 0.0),
               bone("hip", -1.0, 1.0, 0.0), bone("knee", -1.0, 1.0, 0.5), bone("wrist", -1.2, 1.2, 0.0)]}],
           "empties": [],
           "animation_data": [{"object": "rig", "action": "Act", "slot": "OBrig"}],
           "actions": [{"name": "Act", "slots": [{"identifier": "OBrig", "name_display": "rig", "curves": curves}]}]})
}
