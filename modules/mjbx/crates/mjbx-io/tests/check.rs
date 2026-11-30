//! Acceptance tests of `mjbx check` (package D4): one positive fixture, one negative fixture per gate
//! X01 to X10 that must FAIL, the "never PASS when not measured" cases, golden comparisons with MuJoCo and
//! physanim, and strict-input tests. Each test names the guard it protects; the mutation record of the D4
//! report shows that removing the guard turns a test red.

use std::collections::BTreeMap;

use mjbx_core::clipdata::{FlagMatrix, ModelDigest};
use mjbx_core::quat::Quat;
use mjbx_io::check::digest::Digest3;
use mjbx_io::check::kink::{self, KinkStatus};
use mjbx_io::check::mjcf::Model;
use mjbx_io::check::scene::Scene;
use mjbx_io::check::{CheckInput, NamedBytes, check};
use mjbx_io::clipfile::{ClipFile, write_clip};
use mjbx_io::gate::{GateDoc, Status};
use mjbx_io::limits::Limits;
use mjbx_io::npy::{NpyArray, write_npy};
use mjbx_io::npz::sha256_hex;
use mjbx_io::synth::synthetic_clip;
use mjbx_io::{Class, IoError};
use serde_json::{Value, json};

const GOLDEN: &str = include_str!("golden/check_golden.json");
const KINKS_GOLDEN: &str = include_str!("../../../../physanim/tests/golden/kinks_golden.json");
const N: usize = 31;
const ROWS: usize = (N - 1) * 20 + 1;
const SOURCE: &[u8] = b"a source record, any bytes";

fn golden() -> Value {
    serde_json::from_str(GOLDEN).unwrap()
}

/// Every input of one consistent check, as owned data a test can edit before it is encoded.
struct Fx {
    cf: ClipFile,
    model: String,
    digest: Value,
    scene: Value,
    com: Vec<[f64; 3]>,
    source: Vec<u8>,
    bin_name: String,
    bin: Vec<u8>,
    bin_json: Value,
    axis: Value,
    sidecar_override: Option<String>,
    npz_override: Option<Vec<u8>>,
    drop: Vec<&'static str>,
    allow_synthetic: bool,
}

/// CoM track of a clean hop: stance, a ballistic flight of 220 samples, stance.
fn clean_com() -> Vec<[f64; 3]> {
    (0..ROWS)
        .map(|k| {
            let t = (k.clamp(200, 419) - 200) as f64 / 600.0;
            [0.0, 0.0, 0.9 + 2.0 * t - 0.5 * 9.81 * t * t]
        })
        .collect()
}

fn hop_flags() -> FlagMatrix {
    let data: Vec<bool> = (0..ROWS).flat_map(|k| [!(200..420).contains(&k); 2]).collect();
    FlagMatrix { rows: ROWS, cols: 2, data }
}

impl Fx {
    fn good() -> Fx {
        let g = golden();
        let model = g["fk"]["xml"].as_str().unwrap().to_string();
        let m = Model::parse(&model).unwrap();
        let mut cf = synthetic_clip(N, 2, false, true).unwrap();
        cf.clip.synthetic = false;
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
                   "knee": {"qposadr": 9, "range_rad": [-1.0, 1.0]}}),
        );
        cf.meta_extra.insert("scene_frame_start".into(), json!(1));
        cf.meta_extra.insert("source_sha256".into(), json!(sha256_hex(SOURCE)));
        let (npz, _) = write_clip(&cf).unwrap();
        cf.meta_extra.insert("clip_npz_sha256".into(), json!(sha256_hex(&npz)));
        let bone = |n: &str, lo: f64, hi: f64, q0: f64| {
            json!({"name": n, "range_rad": [lo, hi], "qpos0": q0, "rotation_mode": "XYZ", "key_paths": ["rotation_euler"],
                   "connected": false, "location_keyed": false})
        };
        let scene = json!({"schema": "mjbx-scene/1", "fps": 30, "fps_base": 1.0, "frame_start": 1, "frame_end": N,
            "frame_map_old": 1, "frame_map_new": 1,
            "flags": {"foot_contact_left": cf.clip.foot_contact_left, "foot_contact_right": cf.clip.foot_contact_right},
            "bones": [bone("elbow", -1.5, 1.5, 0.0), bone("hip", -1.0, 1.0, 0.0), bone("knee", -1.0, 1.0, 0.5)]});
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
            drop: vec![],
            allow_synthetic: false,
        }
    }

    fn run(&self, checks: &[&str]) -> Result<GateDoc, IoError> {
        let (npz, side) = match (&self.npz_override, &self.sidecar_override) {
            (Some(n), Some(s)) => (n.clone(), s.clone()),
            (n, s) => {
                // the sidecar hash follows the npz unless a test keeps an older sidecar on purpose
                let mut cf = self.cf.clone();
                let (n0, _) = write_clip(&cf).unwrap();
                cf.meta_extra.insert("clip_npz_sha256".into(), json!(sha256_hex(&n0)));
                let (wn, ws) = write_clip(&cf).unwrap();
                (n.clone().unwrap_or(wn), s.clone().unwrap_or(ws))
            }
        };
        let com_npy = write_npy(&NpyArray::from_f64(&[self.com.len(), 3], &self.com.concat()).unwrap()).unwrap();
        let digest = self.digest.to_string();
        let scene = self.scene.to_string();
        let bin_json = self.bin_json.to_string();
        let axis = self.axis.to_string();
        let has = |k: &str| !self.drop.contains(&k);
        let has_bin_json = has("bin_json") && has("bin");
        let nb =
            |name: &'static str, bytes: &[u8]| NamedBytes { name, bytes: Box::leak(bytes.to_vec().into_boxed_slice()) };
        let bin_name: &'static str = Box::leak(self.bin_name.clone().into_boxed_str());
        let input = CheckInput {
            npz: Some(nb("clip.npz", &npz)),
            sidecar: has("sidecar").then(|| nb("clip.json", side.as_bytes())),
            model: has("model").then(|| nb("model.xml", self.model.as_bytes())),
            model_digest: has("digest").then(|| nb("digest.json", digest.as_bytes())),
            model_digest_hash: None,
            scene: has("scene").then(|| nb("scene.json", scene.as_bytes())),
            com: has("com").then(|| nb("com.npy", &com_npy)),
            source: has("source").then(|| nb("rec.npz", &self.source)),
            bin: has("bin").then(|| nb(bin_name, &self.bin)),
            bin_json: has_bin_json.then(|| nb("scene.bin.json", bin_json.as_bytes())),
            axis_test: has("axis").then(|| nb("axis.json", axis.as_bytes())),
            allow_synthetic: self.allow_synthetic,
            checks: checks.iter().map(|s| (*s).to_string()).collect(),
        };
        check(&input, &Limits::default())
    }

    fn doc(&self) -> GateDoc {
        self.run(&[]).expect("check runs")
    }
}

fn gate<'a>(d: &'a GateDoc, id: &str) -> &'a mjbx_io::gate::Gate {
    d.gates.iter().find(|g| g.id == id).unwrap_or_else(|| panic!("no gate {id}"))
}

fn st(d: &GateDoc, id: &str) -> Status {
    gate(d, id).status
}

fn cov(d: &GateDoc, id: &str) -> (u64, u64) {
    let c = &gate(d, id).detail["coverage"];
    (c["compared"].as_u64().unwrap(), c["total"].as_u64().unwrap())
}

fn only_fails(d: &GateDoc, id: &str) {
    assert_eq!(st(d, id), Status::Fail, "{id}: {:?}", gate(d, id).detail);
    for g in &d.gates {
        if g.id != id {
            assert_ne!(g.status, Status::Fail, "{} should not fail: {:?}", g.id, g.detail);
        }
    }
    assert_eq!(d.exit_code(), 1);
}

fn set_bone(fx: &mut Fx, name: &str, key: &str, v: Value) {
    for b in fx.scene["bones"].as_array_mut().unwrap() {
        if b["name"] == name {
            b[key] = v.clone();
        }
    }
}

// ------------------------------------------------------------------------------------------ positive

#[test]
fn the_consistent_fixture_passes_every_gate_over_its_full_extent() {
    let d = Fx::good().doc();
    assert_eq!(d.gates.len(), 10);
    for g in &d.gates {
        let (c, t) = cov(&d, &g.id);
        assert_eq!(g.status, Status::Pass, "{}: {:?}", g.id, g.detail);
        assert!(t > 0 && c == t, "{} coverage {c} of {t}", g.id);
        assert!(g.lesson.is_some() && g.threshold.is_some());
    }
    assert_eq!(d.overall(), Status::Pass);
    assert_eq!(d.exit_code(), 0);
    assert_eq!(d.tool, "mjbx check");
    let text = d.to_text().unwrap();
    assert!(text.contains("\"schema\": \"gate-result/1\"") && text.contains("\"lesson\": \"R7,B12\""));
    // site_world was compared at every frame, X08 saw the whole flight
    assert_eq!(cov(&d, "X05").1, 3 + N as u64);
    assert_eq!(gate(&d, "X08").detail["flights"][0]["measured"], json!(194));
}

#[test]
fn requested_gates_only_are_run() {
    let d = Fx::good().run(&["X04", "X02"]).unwrap();
    assert_eq!(d.gates.iter().map(|g| g.id.as_str()).collect::<Vec<_>>(), ["X02", "X04"]);
    assert!(Fx::good().run(&["X11"]).is_err());
    assert!(Fx::good().run(&["X01", "X01"]).is_err());
}

// ------------------------------------------------------------------------------------------ negatives

#[test]
fn x01_a_narrowed_rig_range_fails() {
    let mut fx = Fx::good();
    set_bone(&mut fx, "hip", "range_rad", json!([-0.7, 1.0]));
    let d = fx.doc();
    only_fails(&d, "X01");
    assert!(gate(&d, "X01").value.as_ref().unwrap().as_f64().unwrap() > 0.29);
}

#[test]
fn x01_a_model_range_that_differs_from_the_clip_fails() {
    let mut fx = Fx::good();
    fx.model = fx.model.replace("range=\"-1.5 1.5\"", "range=\"-1.2 1.5\"");
    only_fails(&fx.doc(), "X01");
}

#[test]
fn x02_a_replaced_npz_fails_the_hash() {
    let mut fx = Fx::good();
    let (_, side) = write_clip(&fx.cf).unwrap();
    fx.cf.clip.joints.get_mut("hip").unwrap()[3] += 1e-3;
    // the sidecar of the original clip stays; the npz is the edited one
    fx.sidecar_override = Some(side);
    let d = fx.doc();
    assert_eq!(st(&d, "X02"), Status::Fail, "{:?}", gate(&d, "X02").detail);
    assert_eq!(d.exit_code(), 1);
}

#[test]
fn x02_a_changed_source_record_fails() {
    let mut fx = Fx::good();
    fx.source[0] ^= 1;
    let d = fx.doc();
    assert_eq!(st(&d, "X02"), Status::Fail);
    // the .bin name now also disagrees with the source: X10 fails too, for its own reason
    assert_eq!(st(&d, "X10"), Status::Fail);
}

#[test]
fn x03_a_model_with_a_mass_moved_by_1e6_fails() {
    let mut fx = Fx::good();
    fx.digest = golden()["digest"]["digest_moved"].clone();
    // with the full digest on both sides the findings name the field
    fx.cf.clip.model_digest.as_mut().unwrap().json = Some(golden()["digest"]["digest"].clone());
    let d = fx.doc();
    only_fails(&d, "X03");
    assert!(gate(&d, "X03").detail["fields"].to_string().contains("body_mass"));
}

#[test]
fn x04_a_cropped_frame_end_fails() {
    let mut fx = Fx::good();
    fx.scene["frame_end"] = json!(N - 1);
    fx.scene["flags"]["foot_contact_left"].as_array_mut().unwrap().pop();
    fx.scene["flags"]["foot_contact_right"].as_array_mut().unwrap().pop();
    only_fails(&fx.doc(), "X04");
}

#[test]
fn x04_a_stance_flag_shifted_by_one_frame_fails_and_reports_the_shift() {
    let mut fx = Fx::good();
    let l = fx.scene["flags"]["foot_contact_left"].as_array_mut().unwrap();
    l.rotate_right(1);
    let d = fx.doc();
    only_fails(&d, "X04");
    assert!(gate(&d, "X04").detail.get("foot_contact_left_shift_frames").is_some());
}

#[test]
fn x05_a_hinge_with_ref_not_zero_and_a_scene_qpos0_of_zero_fails() {
    let mut fx = Fx::good();
    set_bone(&mut fx, "knee", "qpos0", json!(0.0));
    let d = fx.doc();
    only_fails(&d, "X05");
    assert!(gate(&d, "X05").detail["failed"].to_string().contains("knee"));
}

#[test]
fn x05_site_world_is_checked_at_every_frame_not_only_at_the_contact_frame() {
    let mut fx = Fx::good();
    let a = fx.cf.arrays_extra.get("site_world").unwrap().clone();
    let mut v = a.f64s().unwrap();
    let c = fx.cf.clip.contact_frame as usize;
    let bad = if c == 3 { 4 } else { 3 };
    v[bad * 3] += 0.005; // 5 mm at a frame that is not the contact frame
    fx.cf.arrays_extra.insert("site_world".into(), NpyArray::from_f64(&[N, 3], &v).unwrap());
    let d = fx.doc();
    only_fails(&d, "X05");
    let err = gate(&d, "X05").detail["site_world_err_max_mm"].as_f64().unwrap();
    assert!((err - 5.0).abs() < 1e-6, "{err}");
    assert_eq!(cov(&d, "X05"), (3 + N as u64, 3 + N as u64));
}

#[test]
fn x05_site_world_without_a_model_is_not_measured_never_pass() {
    let mut fx = Fx::good();
    fx.drop = vec!["model"];
    let d = fx.doc();
    assert_eq!(st(&d, "X05"), Status::Notm);
    let (c, t) = cov(&d, "X05");
    assert!(c < t, "partial coverage {c} of {t}");
    assert!(gate(&d, "X05").detail["not_measured"].to_string().contains("site_world"));
    assert_eq!(d.exit_code(), 1);
}

#[test]
fn x06_a_value_beyond_the_range_fails() {
    let mut fx = Fx::good();
    fx.cf.clip.joints.get_mut("hip").unwrap()[5] = 3.5;
    // keep the clip arrays consistent with the carried qpos so only the range gate has a finding
    let mut q = fx.cf.arrays_extra["qpos"].f64s().unwrap();
    q[5 * 10 + 8] = 3.5;
    fx.cf.arrays_extra.insert("qpos".into(), NpyArray::from_f64(&[N, 10], &q).unwrap());
    let d = fx.doc();
    assert_eq!(st(&d, "X06"), Status::Fail, "{:?}", gate(&d, "X06").detail);
    assert!(gate(&d, "X06").value.as_ref().unwrap().as_f64().unwrap() > 2.4);
}

#[test]
fn x06_a_limit_near_a_half_turn_from_qpos0_fails() {
    let mut fx = Fx::good();
    set_bone(&mut fx, "knee", "range_rad", json!([-1.0, 3.6]));
    let mut side: Value = serde_json::from_str(&write_clip(&fx.cf).unwrap().1).unwrap();
    side["joints"]["knee"]["range_rad"] = json!([-1.0, 3.6]);
    fx.sidecar_override = Some(side.to_string());
    fx.model = fx.model.replace("range=\"-1 1\" ref=\"0.5\"", "range=\"-1 3.6\" ref=\"0.5\"");
    assert!(fx.model.contains("3.6"));
    let d = fx.doc();
    assert_eq!(st(&d, "X06"), Status::Fail, "{:?}", gate(&d, "X06").detail);
    assert!(gate(&d, "X06").detail["failed"].to_string().contains("half turn"));
}

#[test]
fn x07_a_key_path_that_does_not_match_the_rotation_mode_fails() {
    let mut fx = Fx::good();
    set_bone(&mut fx, "elbow", "key_paths", json!(["rotation_quaternion"]));
    only_fails(&fx.doc(), "X07");
}

#[test]
fn x07_position_keys_on_a_connected_bone_fail() {
    let mut fx = Fx::good();
    set_bone(&mut fx, "knee", "connected", json!(true));
    set_bone(&mut fx, "knee", "location_keyed", json!(true));
    only_fails(&fx.doc(), "X07");
}

#[test]
fn x08_a_velocity_step_in_flight_fails() {
    let mut fx = Fx::good();
    for (k, p) in fx.com.iter_mut().enumerate() {
        p[0] += 3.0 * (k.max(300) - 300) as f64 / 600.0;
    }
    let d = fx.doc();
    only_fails(&d, "X08");
    assert!(gate(&d, "X08").detail["failed"].to_string().contains("dv"));
}

#[test]
fn x09_a_retimed_frame_map_fails() {
    let mut fx = Fx::good();
    fx.scene["frame_map_new"] = json!(2);
    only_fails(&fx.doc(), "X09");
}

#[test]
fn x09_a_scene_at_another_rate_fails() {
    let mut fx = Fx::good();
    fx.scene["fps"] = json!(24);
    only_fails(&fx.doc(), "X09");
    let mut fx = Fx::good();
    fx.scene["fps_base"] = json!(1.001);
    only_fails(&fx.doc(), "X09");
}

#[test]
fn x10_a_synthetic_clip_fails_unless_allowed() {
    let mut fx = Fx::good();
    fx.cf.clip.synthetic = true;
    only_fails(&fx.doc(), "X10");
    fx.allow_synthetic = true;
    let d = fx.doc();
    assert_eq!(st(&d, "X10"), Status::Warn);
    assert_eq!(d.exit_code(), 0);
}

#[test]
fn x10_a_bin_whose_name_carries_another_sha8_fails() {
    let mut fx = Fx::good();
    fx.bin_name = "scene.deadbeef.bin".into();
    only_fails(&fx.doc(), "X10");
}

#[test]
fn x10_a_bin_json_that_names_another_source_or_size_fails() {
    let mut fx = Fx::good();
    fx.bin_json["source_sha256"] = json!("0".repeat(64));
    only_fails(&fx.doc(), "X10");
    let mut fx = Fx::good();
    fx.bin = vec![0u8; 20];
    only_fails(&fx.doc(), "X10");
}

#[test]
fn x10_an_axis_error_above_one_pixel_fails_even_if_the_tool_said_pass() {
    let mut fx = Fx::good();
    fx.axis["worst_px"] = json!(3.2);
    only_fails(&fx.doc(), "X10");
}

#[test]
fn x10_f32_frame_numbers_too_large_for_the_600hz_grid_fail() {
    let mut fx = Fx::good();
    fx.scene["frame_start"] = json!(2_000_000);
    fx.scene["frame_end"] = json!(2_000_000 + N as i64 - 1);
    fx.cf.meta_extra.insert("scene_frame_start".into(), json!(2_000_000));
    let d = fx.doc();
    assert_eq!(st(&d, "X10"), Status::Fail, "{:?}", gate(&d, "X10").detail);
    assert!(gate(&d, "X10").detail["quantisation_bound_s"].as_f64().unwrap() > 1.0 / 1200.0);
}

// ------------------------------------------------------------------------------------------ not measured is never a pass

#[test]
fn every_missing_companion_is_not_measured_and_never_pass() {
    // input dropped -> gates that must say NOTM because of it
    let cases: [(&'static str, &[&str]); 7] = [
        ("digest", &["X03"]),
        ("scene", &["X04", "X07", "X09", "X10"]),
        ("com", &["X08"]),
        ("source", &["X02", "X10"]),
        ("bin", &["X10"]),
        ("axis", &["X10"]),
        ("bin_json", &["X10"]),
    ];
    for (drop, gates) in cases {
        let mut fx = Fx::good();
        fx.drop = vec![drop];
        let d = fx.doc();
        for id in gates {
            assert_eq!(st(&d, id), Status::Notm, "dropping {drop}: {id} {:?}", gate(&d, id).detail);
            let (c, t) = cov(&d, id);
            assert!(c < t, "dropping {drop}: {id} coverage {c} of {t}");
        }
        assert_eq!(d.exit_code(), 1, "dropping {drop}");
        assert_ne!(d.overall(), Status::Pass);
    }
}

#[test]
fn without_a_model_and_a_scene_the_range_gates_have_nothing_to_compare() {
    let mut fx = Fx::good();
    fx.drop = vec!["model", "scene"];
    let d = fx.doc();
    for id in ["X01", "X05", "X07", "X09"] {
        assert_eq!(st(&d, id), Status::Notm, "{id}");
    }
    // the samples are still compared against the sidecar ranges, but qpos0 is unknown: not a pass
    assert_eq!(st(&d, "X06"), Status::Notm);
    assert_eq!(d.exit_code(), 1);
}

#[test]
fn a_clip_without_flights_skips_x08_and_the_verdict_stays_defined() {
    let mut fx = Fx::good();
    fx.cf.clip.contact_flags = Some(FlagMatrix { rows: ROWS, cols: 2, data: vec![true; ROWS * 2] });
    let d = fx.doc();
    assert_eq!(st(&d, "X08"), Status::Skip);
    assert_eq!(cov(&d, "X08"), (0, 0));
    assert_eq!(d.exit_code(), 0);
}

#[test]
fn a_flight_too_short_to_judge_is_not_measured() {
    let mut fx = Fx::good();
    fx.cf.clip.contact_flags =
        Some(FlagMatrix { rows: ROWS, cols: 2, data: (0..ROWS).flat_map(|k| [!(200..221).contains(&k); 2]).collect() });
    let d = fx.doc();
    assert_eq!(st(&d, "X08"), Status::Notm, "{:?}", gate(&d, "X08").detail);
    assert_eq!(d.exit_code(), 1);
}

#[test]
fn a_clip_without_contact_flags_gives_no_x08_verdict() {
    let mut fx = Fx::good();
    fx.cf.clip.contact_flags = None;
    fx.cf.clip.contact_names = vec![];
    fx.cf.clip.qvel = None;
    fx.cf.clip.t_tick = None;
    fx.cf.clip.rev = 1;
    fx.cf.clip.events = vec![];
    fx.cf.clip.model_digest = None;
    fx.cf.clip.sim_time_of_clip_zero_s = None;
    let (npz, side) = {
        let (n, s) = mjbx_io::synth::fixture_bytes(&fx.cf).unwrap();
        (n, s)
    };
    fx.npz_override = Some(npz);
    fx.sidecar_override = Some(side);
    let d = fx.doc();
    assert_eq!(st(&d, "X08"), Status::Notm);
    assert_eq!(st(&d, "X03"), Status::Notm);
}

#[test]
fn a_digest_within_tolerance_but_with_another_hash_is_a_warning() {
    let mut fx = Fx::good();
    // clip: the full digest of the model; given: the same digest with one float moved by 1e-13
    let g = golden();
    let full = g["digest"]["digest"].clone();
    let h = Digest3::parse(&full.to_string()).unwrap().hash();
    assert_eq!(h, g["digest"]["hash"].as_str().unwrap());
    let mut nudged = full.clone();
    nudged["floats"]["body_mass"]["data"][1] =
        json!(nudged["floats"]["body_mass"]["data"][1].as_f64().unwrap() + 1e-13);
    let nh = Digest3::parse(&nudged.to_string()).unwrap().hash();
    assert_ne!(nh, h);
    fx.cf.clip.model_digest =
        Some(ModelDigest { format: "physanim-model-digest".into(), rev: 1, hash: h, json: Some(full) });
    fx.digest = nudged;
    let d = fx.doc();
    assert_eq!(st(&d, "X03"), Status::Warn, "{:?}", gate(&d, "X03").detail);
    assert_eq!(d.exit_code(), 0);
    // the same nudge beyond tolerance fails
    let mut fx = Fx::good();
    let mut moved = g["digest"]["digest"].clone();
    moved["floats"]["body_mass"]["data"][1] =
        json!(moved["floats"]["body_mass"]["data"][1].as_f64().unwrap() * (1.0 + 1e-6));
    fx.cf.clip.model_digest = Some(ModelDigest {
        format: "physanim-model-digest".into(),
        rev: 1,
        hash: g["digest"]["hash"].as_str().unwrap().into(),
        json: Some(g["digest"]["digest"].clone()),
    });
    fx.digest = moved;
    assert_eq!(st(&fx.doc(), "X03"), Status::Fail);
}

#[test]
fn a_clip_digest_whose_json_does_not_hash_to_its_hash_fails() {
    let mut fx = Fx::good();
    let g = golden();
    let mut tampered = g["digest"]["digest"].clone();
    tampered["floats"]["body_mass"]["data"][0] = json!(123.0);
    fx.cf.clip.model_digest = Some(ModelDigest {
        format: "physanim-model-digest".into(),
        rev: 1,
        hash: g["digest"]["hash"].as_str().unwrap().into(),
        json: Some(tampered),
    });
    assert_eq!(st(&fx.doc(), "X03"), Status::Fail);
}

#[test]
fn x04_a_scene_that_starts_elsewhere_than_the_sidecar_says_fails() {
    let mut fx = Fx::good();
    fx.cf.meta_extra.insert("scene_frame_start".into(), json!(5));
    only_fails(&fx.doc(), "X04");
}

#[test]
fn x02_a_malformed_hash_in_the_sidecar_fails() {
    for bad in [json!("abc"), json!("G".repeat(64)), json!(7), json!("A".repeat(64))] {
        let mut fx = Fx::good();
        fx.cf.meta_extra.insert("clip_npz_sha256".into(), bad);
        let (npz, _) = write_clip(&fx.cf).unwrap();
        let (_, side) = write_clip(&fx.cf).unwrap();
        fx.npz_override = Some(npz);
        fx.sidecar_override = Some(side);
        let d = fx.doc();
        assert_eq!(st(&d, "X02"), Status::Fail, "{:?}", gate(&d, "X02").detail);
    }
}

#[test]
fn x01_a_model_joint_without_a_range_cannot_match_a_clip_range() {
    let mut fx = Fx::good();
    fx.model = fx.model.replace("range=\"-1.5 1.5\" axis=\"1 0 0\"", "limited=\"false\" axis=\"1 0 0\"");
    only_fails(&fx.doc(), "X01");
}

// ------------------------------------------------------------------------------------------ strict inputs

#[test]
fn unknown_and_duplicate_json_keys_are_errors() {
    let mut fx = Fx::good();
    fx.scene["frame_stat"] = json!(1);
    assert!(fx.run(&[]).unwrap_err().msg.contains("unknown field"));
    let mut fx = Fx::good();
    fx.scene["bones"][0]["rotation_mod"] = json!("XYZ");
    assert!(fx.run(&[]).is_err());
    let mut fx = Fx::good();
    fx.axis["extra"] = json!(1);
    assert!(fx.run(&[]).unwrap_err().msg.contains("unknown key"));
    let mut fx = Fx::good();
    fx.digest["surprise"] = json!(1);
    assert!(fx.run(&[]).is_err());
    assert!(Scene::parse(r#"{"schema":"mjbx-scene/1","schema":"mjbx-scene/1"}"#).is_err());
    let mut fx = Fx::good();
    fx.scene["bones"][0]["rotation_mode"] = json!("BANANA");
    assert!(fx.run(&[]).is_err());
}

#[test]
fn scene_values_that_cannot_be_a_scene_are_errors() {
    for (k, v) in
        [("schema", json!("mjbx-scene/2")), ("fps", json!(0)), ("fps_base", json!(-1.0)), ("frame_end", json!(0))]
    {
        let mut fx = Fx::good();
        fx.scene[k] = v;
        assert!(fx.run(&[]).is_err(), "{k}");
    }
    let mut fx = Fx::good();
    fx.scene["frame_map_new"] = Value::Null;
    fx.scene.as_object_mut().unwrap().remove("frame_map_new");
    assert!(fx.run(&[]).is_err(), "frame_map_old without frame_map_new");
}

#[test]
fn a_model_the_reader_cannot_follow_is_an_error_not_an_approximation() {
    for bad in [
        ("<body name=\"thigh\"", "<body euler=\"0 0 1\" name=\"thigh\""),
        ("<geom name=\"g1\"/>", "<geom name=\"g1\"/><include file=\"x.xml\"/>"),
        ("axis=\"1 0 0\" pos=\"0.01 0 0\"", "axis=\"1 0 0\" pos=\"0.01 0 0\" type=\"slide\""),
    ] {
        let mut fx = Fx::good();
        assert!(fx.model.contains(bad.0), "{}", bad.0);
        fx.model = fx.model.replace(bad.0, bad.1);
        let e = fx.run(&[]).unwrap_err();
        assert_eq!(e.class, Class::Unsupported, "{}", e.msg);
    }
    let mut fx = Fx::good();
    fx.model = "<mujoco><worldbody/></mujoco>".into();
    assert!(fx.run(&[]).is_err());
}

#[test]
fn a_clip_that_cannot_be_read_is_an_error() {
    let mut fx = Fx::good();
    fx.npz_override = Some(b"not a zip".to_vec());
    assert_eq!(fx.run(&[]).unwrap_err().class, Class::Data);
}

#[test]
fn a_com_track_of_the_wrong_shape_is_an_error() {
    let fx = Fx::good();
    let (npz, side) = write_clip(&fx.cf).unwrap();
    let bad = write_npy(&NpyArray::from_f64(&[4, 2], &[0.0; 8]).unwrap()).unwrap();
    let input = CheckInput {
        npz: Some(NamedBytes { name: "c.npz", bytes: &npz }),
        sidecar: Some(NamedBytes { name: "c.json", bytes: side.as_bytes() }),
        com: Some(NamedBytes { name: "com.npy", bytes: &bad }),
        ..CheckInput::default()
    };
    assert!(check(&input, &Limits::default()).unwrap_err().msg.contains("(n, 3)"));
}

#[test]
fn the_com_track_must_have_the_rows_of_the_contact_flags() {
    let mut fx = Fx::good();
    fx.com.pop();
    let d = fx.doc();
    assert_eq!(st(&d, "X08"), Status::Notm);
}

#[test]
fn inputs_are_listed_with_their_hashes() {
    let d = Fx::good().doc();
    assert_eq!(d.inputs.len(), 10);
    assert_eq!(d.inputs["rec.npz"], sha256_hex(SOURCE));
    let mut names: BTreeMap<&str, usize> = BTreeMap::new();
    for k in d.inputs.keys() {
        *names.entry(k.as_str()).or_default() += 1;
    }
    assert!(names.values().all(|c| *c == 1));
}

// ------------------------------------------------------------------------------------------ golden data

#[test]
fn forward_kinematics_matches_mujoco_in_radians_and_in_degrees() {
    let g = golden();
    for key in ["fk", "fk_degrees"] {
        let m = Model::parse(g[key]["xml"].as_str().unwrap()).unwrap();
        let site = g[key]["site"].as_str().unwrap();
        let mut worst = 0.0f64;
        for (p, want) in g[key]["poses"].as_array().unwrap().iter().zip(g[key]["site_world"].as_array().unwrap()) {
            let v3 =
                |v: &Value| -> [f64; 3] { [v[0].as_f64().unwrap(), v[1].as_f64().unwrap(), v[2].as_f64().unwrap()] };
            let q = &p["root_quat"];
            let rq = Quat::new(
                q[0].as_f64().unwrap(),
                q[1].as_f64().unwrap(),
                q[2].as_f64().unwrap(),
                q[3].as_f64().unwrap(),
            );
            let hing = p["hinges"].as_object().unwrap();
            let f = |n: &str| hing.get(n).and_then(Value::as_f64);
            let got = m.site_world(site, v3(&p["root_pos"]), rq, &f).unwrap();
            let want = v3(want);
            for k in 0..3 {
                worst = worst.max((got[k] - want[k]).abs());
            }
        }
        assert!(worst < 1e-9, "{key}: worst {worst:e} m");
        // joints, ranges and ref are read in radians whatever the file's unit
        let knee = m.hinge("knee").unwrap();
        assert!((knee.reference - 0.5).abs() < 1e-12 && (knee.range.unwrap()[1] - 1.0).abs() < 1e-12, "{key}");
        assert!((m.hinge("hip").unwrap().range.unwrap()[0] + 1.0).abs() < 1e-12, "class default range, {key}");
        assert_eq!(m.hinges().iter().map(|h| h.name.as_str()).collect::<Vec<_>>(), ["hip", "knee", "elbow", "wrist"]);
    }
}

#[test]
fn the_digest_hash_is_recomputed_exactly_as_physanim_does() {
    let g = golden();
    for (d, h) in [("digest", "hash"), ("digest_moved", "hash_moved")] {
        let dg = Digest3::parse(&g["digest"][d].to_string()).unwrap();
        assert_eq!(dg.hash(), g["digest"][h].as_str().unwrap(), "{d}");
    }
    let a = Digest3::parse(&g["digest"]["digest"].to_string()).unwrap();
    let b = Digest3::parse(&g["digest"]["digest_moved"].to_string()).unwrap();
    assert!(a.compare(&a).is_empty());
    assert_eq!(g["digest"]["compare_moved_ok"], json!(false), "physanim itself calls the two digests different");
    assert!(!a.compare(&b).is_empty(), "a 1e-6 relative change is outside the 1e-9 tolerance");
    assert!(a.compare(&b).iter().any(|f| f.starts_with("body_mass")));
}

fn f(v: &Value) -> f64 {
    v.as_f64().unwrap_or(f64::NAN)
}

#[test]
fn the_kink_port_matches_the_physanim_golden_data_to_1e9() {
    let g: Value = serde_json::from_str(KINKS_GOLDEN).unwrap();
    let tol = f(&g["tolerance"]);
    assert_eq!(tol, 1e-9);
    let mut checked_samples = 0usize;
    for (name, case) in g["cases"].as_object().unwrap() {
        let com: Vec<[f64; 3]> =
            case["com"].as_array().unwrap().iter().map(|r| [f(&r[0]), f(&r[1]), f(&r[2])]).collect();
        let flags: Vec<bool> = case["stance_flags"]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(|row| row.as_array().unwrap().iter().map(|x| x.as_i64() == Some(1)))
            .collect();
        let ex = &case["expect"];
        // per-sample series: NaN is null in the file
        let s = kink::series(&com).unwrap();
        for (k, row) in case["a"].as_array().unwrap().iter().enumerate() {
            for c in 0..3 {
                let (want, got) = (f(&row[c]), s.a[k][c]);
                assert!(
                    want.is_nan() == got.is_nan() && (want.is_nan() || (want - got).abs() <= tol),
                    "{name} a[{k}][{c}]"
                );
            }
        }
        for (key, got) in [("r", &s.r), ("dv", &s.dv), ("spike", &s.spike)] {
            for (k, want) in case[key].as_array().unwrap().iter().enumerate() {
                let (want, got) = (f(want), got[k]);
                assert!(
                    want.is_nan() == got.is_nan() && (want.is_nan() || (want - got).abs() <= tol),
                    "{name} {key}[{k}]: {want} vs {got}"
                );
                checked_samples += 1;
            }
        }
        // the gated terms, status, frames and flights
        let feet = flags.len() / com.len();
        let r = kink::com_accel_kink(&com, &flags, feet);
        let status = ex["status"].as_str().unwrap();
        match (status, r) {
            (_, Err(e)) => assert_eq!(status, "NOTM", "{name}: {e}"),
            (st, Ok(r)) => {
                let want = match r.status {
                    KinkStatus::Pass => "PASS",
                    KinkStatus::Fail => "FAIL",
                    KinkStatus::Skip => "SKIP",
                    KinkStatus::Notm => "NOTM",
                };
                assert_eq!(want, st, "{name} {:?} {:?} {:?} {:?}", r.failed, r.accel, r.dv, r.spike);
                assert_eq!(r.unmeasured_flights as i64, ex["unmeasured_flights"].as_i64().unwrap(), "{name}");
                let failed: Vec<&str> = ex["failed"].as_array().unwrap().iter().map(|x| x.as_str().unwrap()).collect();
                assert_eq!(r.failed, failed, "{name}");
                for (key, t) in [("accel", &r.accel), ("dv", &r.dv), ("spike", &r.spike)] {
                    let w = &ex["terms"][key];
                    let t = t.as_ref().unwrap();
                    assert!((t.value - f(&w["value"])).abs() <= tol, "{name} {key}");
                    assert_eq!(t.frame as i64, w["frame"].as_i64().unwrap(), "{name} {key} frame");
                    assert_eq!(t.threshold, f(&w["threshold"]));
                }
                assert!((r.raw_value.unwrap() - f(&ex["raw_value"])).abs() <= tol, "{name} raw");
                let fl: Vec<(i64, i64, i64)> = ex["flights"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|x| {
                        (x["start"].as_i64().unwrap(), x["end"].as_i64().unwrap(), x["measured"].as_i64().unwrap())
                    })
                    .collect();
                let mine: Vec<(i64, i64, i64)> =
                    r.flights.iter().map(|x| (x.start as i64, x.end as i64, x.measured as i64)).collect();
                assert_eq!(mine, fl, "{name} flights");
            }
        }
    }
    assert!(checked_samples > 3000, "{checked_samples}");
}

// ------------------------------------------------------------------------------------------ acceptance

/// One negative fixture per gate, each breaking exactly the thing its gate guards.
fn negative(id: &str) -> Fx {
    let mut fx = Fx::good();
    match id {
        "X01" => set_bone(&mut fx, "hip", "range_rad", json!([-0.7, 1.0])),
        "X02" => {
            let (_, side) = write_clip(&fx.cf).unwrap();
            fx.cf.clip.joints.get_mut("hip").unwrap()[3] += 1e-3;
            fx.sidecar_override = Some(side);
        }
        "X03" => fx.digest = golden()["digest"]["digest_moved"].clone(),
        "X04" => {
            fx.scene["flags"]["foot_contact_left"].as_array_mut().unwrap().rotate_right(1);
        }
        "X05" => set_bone(&mut fx, "knee", "qpos0", json!(0.0)),
        "X06" => {
            fx.cf.clip.joints.get_mut("hip").unwrap()[5] = 3.5;
        }
        "X07" => set_bone(&mut fx, "elbow", "key_paths", json!(["rotation_quaternion"])),
        "X08" => {
            for (k, p) in fx.com.iter_mut().enumerate() {
                p[0] += 3.0 * (k.max(300) - 300) as f64 / 600.0;
            }
        }
        "X09" => fx.scene["frame_map_new"] = json!(2),
        "X10" => fx.cf.clip.synthetic = true,
        _ => unreachable!(),
    }
    fx
}

/// The acceptance criterion of package D4: the positive fixture passes and each of the ten negative
/// fixtures makes its own gate FAIL, in a `gate-result/1` document with exit code 1.
#[test]
fn ten_of_ten_negative_fixtures_fail_and_the_positive_fixture_passes() {
    let dump = std::env::var("MJBX_CHECK_DUMP").ok();
    let write = |name: &str, d: &GateDoc| {
        if let Some(dir) = &dump {
            std::fs::create_dir_all(dir).unwrap();
            std::fs::write(format!("{dir}/{name}.json"), d.to_text().unwrap()).unwrap();
            std::fs::write(format!("{dir}/{name}.exit"), d.exit_code().to_string()).unwrap();
        }
    };
    let good = Fx::good().doc();
    assert_eq!(good.exit_code(), 0);
    write("positive", &good);
    for n in 1..=10 {
        let id = format!("X{n:02}");
        let d = negative(&id).doc();
        assert_eq!(st(&d, &id), Status::Fail, "{id} must FAIL: {:?}", gate(&d, &id).detail);
        assert_eq!(d.overall(), Status::Fail, "{id}");
        assert_eq!(d.exit_code(), 1, "{id}");
        assert!(d.to_text().unwrap().contains("\"schema\": \"gate-result/1\""));
        write(&format!("negative_{id}"), &d);
    }
    // a document with a gate that was not measured
    let mut fx = Fx::good();
    fx.drop = vec!["model"];
    write("notm_model", &fx.doc());
}
