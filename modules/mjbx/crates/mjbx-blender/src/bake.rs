//! Export: what Blender sampled (`raw.json` + `raw.npz`) to a `physanim-clip` rev 2 file.
//!
//! The glue only samples. Which frames to sample is decided here ([`sample_frames`]); root continuity,
//! the rest offset (`+ qpos0`), the range clamp, the time axis, the foot flags, the contact frame and the
//! markers are all decided here ([`finish_export`]).

use std::collections::BTreeMap;

use mjbx_core::clipdata::{Clip, REV_2};
use mjbx_core::quat::{self, Quat};
use mjbx_core::time::Fps;
use mjbx_io::clipfile::ClipFile;
use mjbx_io::error::{IoError, Result, Stage};
use mjbx_io::gate::{Gate, GateDoc, Status};
use mjbx_io::json;
use mjbx_io::npy::NpyArray;
use serde::Deserialize;
use serde_json::{Value, json};

use crate::plan::{Marker, Props};
use crate::rig::RigDesc;

/// Schema string of `raw.json`.
pub const RAW_SCHEMA: &str = "mjbx-blender-raw/1";
/// An exported joint value farther outside its range than this is clamped and counted (Blender stores
/// `float32`, so a value written at the range edge reads back a few 1e-8 off).
// threshold-source: M (Blender float32 round-trip storage margin above ~1e-8 at range edges)
pub const EXPORT_CLAMP_TOL: f64 = 1e-6;
/// A sample frame matches a stored frame (contact, flag run edge) within this many frames.
// threshold-source: M (float64 frame-grid comparison tolerance for contact and stance-run edges)
pub const FRAME_MATCH_TOL: f64 = 1e-6;
/// Largest number of samples one export may take.
pub const MAX_SAMPLES: usize = 50_000_000;

/// Scene settings of the scene to export.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SceneRaw {
    /// `render.fps`.
    pub fps: u32,
    /// `render.fps_base` as read (`float32` in Blender).
    pub fps_base: f64,
    /// `frame_start`.
    pub frame_start: i64,
    /// `frame_end`.
    pub frame_end: i64,
}

impl SceneRaw {
    /// The exact scene rate (`fps / fps_base`, with the `float32` base matched to a simple fraction).
    pub fn rate(&self) -> Result<Fps> {
        Fps::from_blender(self.fps, self.fps_base).map(|(f, _)| f).map_err(|e| IoError::core(Stage::Rules, e))
    }
}

fn rules(msg: impl Into<String>) -> IoError {
    IoError::data(Stage::Rules, msg)
}

/// The frames to sample: `frame_start + i / density` up to `frame_end`, each one division.
pub fn sample_frames(scene: &SceneRaw, density: u32) -> Result<Vec<f64>> {
    if density == 0 {
        return Err(rules("density must be at least 1"));
    }
    if scene.frame_end < scene.frame_start {
        return Err(rules(format!("frame_end {} is before frame_start {}", scene.frame_end, scene.frame_start)));
    }
    let span = (i128::from(scene.frame_end) - i128::from(scene.frame_start)) as u128;
    let count = span * u128::from(density) + 1;
    if count > MAX_SAMPLES as u128 {
        return Err(IoError::limit(Stage::Rules, format!("{count} samples exceed the limit {MAX_SAMPLES}")));
    }
    let d = f64::from(density);
    let base = scene.frame_start as f64 * d;
    Ok((0..count as usize).map(|i| (base + i as f64) / d).collect())
}

/// `raw.json`.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Raw {
    /// Must be [`RAW_SCHEMA`].
    pub schema: String,
    /// Blender version string.
    pub blender: String,
    /// Scene at sampling time.
    pub scene: SceneRaw,
    /// Samples per scene frame.
    pub density: u32,
    /// `mujoco_source` of the rig object.
    pub rig_source: String,
    /// The rig's stored import properties, verbatim.
    pub props: Props,
    /// Timeline markers of the scene.
    pub markers: Vec<Marker>,
    /// Hinge names in the column order of the `hinge` array.
    pub joint_order: Vec<String>,
    /// Name of the site that was sampled, `None` when none was asked for.
    pub site: Option<String>,
}

/// Options of an export.
#[derive(Clone, Debug)]
pub struct ExportOpts {
    /// Clip name; the rig's stored clip name when `None`.
    pub name: Option<String>,
}

fn arr(a: &BTreeMap<String, NpyArray>, k: &str, shape: &[usize]) -> Result<Vec<f64>> {
    let x = a.get(k).ok_or_else(|| rules(format!("raw.npz has no array {k:?}")))?;
    if x.shape != shape {
        return Err(rules(format!("raw.npz {k}: shape {:?}, expected {shape:?}", x.shape)));
    }
    let v = x.f64s()?;
    if v.iter().any(|f| !f.is_finite()) {
        return Err(rules(format!("raw.npz {k} holds a non-finite number")));
    }
    Ok(v)
}

/// `R^T v`: a world vector in the frame of the unit quaternion `q`.
fn to_local(q: Quat, v: [f64; 3]) -> [f64; 3] {
    let p = q.conj().mul(Quat([0.0, v[0], v[1], v[2]])).mul(q);
    [p.0[1], p.0[2], p.0[3]]
}

/// The result of an export: the clip file and the measured report.
pub struct Exported {
    /// The clip, rev 2.
    pub clip: ClipFile,
    /// Measured facts (counts, deviations); numbers that were not measured are `null`.
    pub report: Value,
    /// The gates.
    pub gates: Vec<Gate>,
}

/// Turn the sampled data into a clip.
pub fn finish_export(
    raw: &Raw,
    arrays: &BTreeMap<String, NpyArray>,
    rig: &RigDesc,
    opt: &ExportOpts,
) -> Result<Exported> {
    if raw.schema != RAW_SCHEMA {
        return Err(rules(format!("raw schema {:?}, expected {RAW_SCHEMA:?}", raw.schema)));
    }
    let hinges = rig.hinges();
    let names: Vec<&str> = hinges.iter().map(|h| h.name.as_str()).collect();
    if raw.joint_order.iter().map(String::as_str).ne(names.iter().copied()) {
        return Err(rules("raw joint_order differs from the rig's hinges"));
    }
    let want_frames = sample_frames(&raw.scene, raw.density)?;
    let n = want_frames.len();
    if n < 2 {
        return Err(rules(format!("a clip needs at least 2 frames; the scene range gives {n} sample(s)")));
    }
    let jn = hinges.len();
    let frames = arr(arrays, "frames", &[n])?;
    let root_pos = arr(arrays, "root_pos", &[n, 3])?;
    let root_quat = arr(arrays, "root_quat", &[n, 4])?;
    let hinge = arr(arrays, "hinge", &[n, jn])?;
    let site_world = match &raw.site {
        Some(_) => Some(arr(arrays, "site_world", &[n, 3])?),
        None => {
            if arrays.contains_key("site_world") {
                return Err(rules("raw.npz has site_world but raw.json names no site"));
            }
            None
        }
    };
    let allowed = ["frames", "root_pos", "root_quat", "hinge", "site_world"];
    if let Some(k) = arrays.keys().find(|k| !allowed.contains(&k.as_str())) {
        return Err(rules(format!("raw.npz holds an unknown array {k:?}")));
    }
    // ---- E01 the sampled frames are the requested ones
    let frame_mismatch = frames.iter().zip(&want_frames).filter(|(a, b)| a != b).count();
    if frame_mismatch > 0 {
        return Err(rules(format!("{frame_mismatch} of {n} sampled frames differ from the requested ones")));
    }
    // ---- time axis
    let scene_rate = raw.scene.rate()?;
    let clip_rate =
        Fps::new(scene_rate.num().checked_mul(raw.density).ok_or_else(|| rules("rate overflows"))?, scene_rate.den())
            .map_err(|e| IoError::core(Stage::Rules, e))?;
    let fps_stored = clip_rate.as_f64();
    let t: Vec<f64> = (0..n).map(|i| i as f64 / fps_stored).collect();
    let mut ticks = Vec::with_capacity(n);
    let mut tick_exact = true;
    let mut tick_dev = 0.0f64;
    for i in 0..n {
        let s = clip_rate.frame_to_tick(i as i64).map_err(|e| IoError::core(Stage::Rules, e))?;
        tick_exact &= s.exact;
        tick_dev = tick_dev.max(s.deviation_s);
        ticks.push(s.tick.0);
    }
    // ---- root
    let mut quats = Vec::with_capacity(n);
    let mut norm_dev = 0.0f64;
    for i in 0..n {
        let q = Quat([root_quat[4 * i], root_quat[4 * i + 1], root_quat[4 * i + 2], root_quat[4 * i + 3]]);
        norm_dev = norm_dev.max((q.norm() - 1.0).abs());
        quats.push(q.normalized().map_err(|e| IoError::core(Stage::Rules, e))?);
    }
    let flips = quat::make_continuous(&mut quats).map_err(|e| IoError::core(Stage::Rules, e))?;
    quat::check_hemisphere(&quats).map_err(|e| IoError::core(Stage::Rules, e))?;
    // ---- joints
    let mut joints: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    let mut clamped: BTreeMap<String, usize> = BTreeMap::new();
    let mut ranges = serde_json::Map::new();
    for (hi, h) in hinges.iter().enumerate() {
        let rest = RigDesc::rest(h);
        let col: Vec<f64> = (0..n)
            .map(|i| {
                let v = hinge[i * jn + hi] + rest;
                if v < h.range[0] - EXPORT_CLAMP_TOL || v > h.range[1] + EXPORT_CLAMP_TOL {
                    *clamped.entry(h.name.clone()).or_insert(0) += 1;
                }
                v.clamp(h.range[0], h.range[1])
            })
            .collect();
        ranges.insert(h.name.clone(), json!([h.range[0], h.range[1]]));
        joints.insert(h.name.clone(), col);
    }
    let mut qpos = vec![0.0; n * rig.nq];
    for i in 0..n {
        let row = &mut qpos[i * rig.nq..(i + 1) * rig.nq];
        row.copy_from_slice(&rig.qpos0);
        row[0..3].copy_from_slice(&root_pos[3 * i..3 * i + 3]);
        row[3..7].copy_from_slice(&quats[i].0);
        for h in &hinges {
            row[h.qposadr] = joints[&h.name][i];
        }
    }
    // ---- flags (sample-and-hold runs) and their coverage
    let tol = FRAME_MATCH_TOL;
    let p = &raw.props;
    let covered: Vec<bool> = frames.iter().map(|&f| f >= p.foot_span[0] - tol && f < p.foot_span[1] - tol).collect();
    let padded = covered.iter().filter(|c| !**c).count();
    let flag = |runs: &[[f64; 2]]| -> Vec<bool> {
        frames
            .iter()
            .zip(&covered)
            .map(|(&f, &c)| c && runs.iter().any(|r| f >= r[0] - tol && f < r[1] - tol))
            .collect()
    };
    let (left, right) = (flag(&p.foot_runs_left), flag(&p.foot_runs_right));
    // ---- contact frame, site
    let mut contact_frame = -1i64;
    let mut contact_outside = false;
    let mut contact_off_grid = false;
    if let Some(cf) = p.contact_frame_blender {
        if cf < frames[0] - tol || cf > frames[n - 1] + tol {
            contact_outside = true;
        } else if let Some(i) = frames.iter().position(|&f| (f - cf).abs() <= tol) {
            contact_frame = i as i64;
        } else {
            contact_off_grid = true;
        }
    }
    let site_pos = match (&site_world, contact_frame) {
        (Some(sw), cf) if cf >= 0 => {
            let i = cf as usize;
            let d =
                [sw[3 * i] - root_pos[3 * i], sw[3 * i + 1] - root_pos[3 * i + 1], sw[3 * i + 2] - root_pos[3 * i + 2]];
            Some(to_local(quats[i], d))
        }
        _ => None,
    };
    // ---- markers
    let d = f64::from(raw.density);
    let mut markers = Vec::new();
    let mut markers_dropped = 0usize;
    let mut sorted_m: Vec<&Marker> = raw.markers.iter().collect();
    sorted_m.sort_by(|a, b| (a.frame, &a.name).cmp(&(b.frame, &b.name)));
    for m in sorted_m {
        let mf = m.frame as f64;
        if mf < frames[0] - tol || mf > frames[n - 1] + tol {
            markers_dropped += 1;
            continue;
        }
        let idx = (mf - frames[0]) * d;
        if (idx - idx.round()).abs() > 1e-6 {
            markers_dropped += 1;
            continue;
        }
        markers.push(json!({"frame": idx.round() as i64, "name": m.name}));
    }
    // ---- assemble
    let name = opt.name.clone().unwrap_or_else(|| p.clip_name.clone());
    let clip = Clip {
        rev: REV_2,
        fps_stored,
        fps: clip_rate,
        t,
        root_pos: (0..n).map(|i| [root_pos[3 * i], root_pos[3 * i + 1], root_pos[3 * i + 2]]).collect(),
        root_quat: quats,
        joints: joints.clone(),
        contact_frame,
        site_pos,
        foot_contact_left: left.clone(),
        foot_contact_right: right.clone(),
        t_tick: Some(ticks),
        qvel: None,
        contact_flags: None,
        contact_names: Vec::new(),
        events: Vec::new(),
        model_digest: None,
        synthetic: false,
        sim_time_of_clip_zero_s: None,
    };
    let mut arrays_extra = BTreeMap::new();
    arrays_extra.insert("qpos".to_string(), NpyArray::from_f64(&[n, rig.nq], &qpos)?);
    let mut hinges_by_adr = hinges;
    hinges_by_adr.sort_by_key(|h| h.qposadr);
    let joint_names: Vec<String> = hinges_by_adr.iter().map(|h| h.name.clone()).collect();
    arrays_extra.insert("joint_names".to_string(), NpyArray::from_strings(&joint_names)?);
    if let Some(sw) = &site_world {
        arrays_extra.insert("site_world".to_string(), NpyArray::from_f64(&[n, 3], sw)?);
    }
    let mut meta_extra = BTreeMap::new();
    meta_extra.insert("markers".to_string(), Value::Array(markers.clone()));
    meta_extra.insert("scene_frame_start".to_string(), json!(raw.scene.frame_start));
    meta_extra.insert("scene_density".to_string(), json!(raw.density));
    meta_extra.insert("clamped_samples".to_string(), json!(clamped));
    meta_extra.insert("clamped_at_import".to_string(), json!(p.clamped_at_import));
    meta_extra.insert("foot_contact_padded".to_string(), json!(padded));
    meta_extra.insert("contact_frame_outside_range".to_string(), json!(contact_outside));
    meta_extra.insert("contact_frame_off_sample_grid".to_string(), json!(contact_off_grid));
    meta_extra.insert("rig_source".to_string(), json!(raw.rig_source));
    // provenance of the source clip survives the round trip; unknown foot flags stay unknown (the arrays are False)
    meta_extra.insert("foot_contact_known".to_string(), json!(p.foot_flags_known));
    if let Some(i) = &p.import {
        meta_extra.insert("import".to_string(), import_for_export(i));
    }
    meta_extra.insert("joint_ranges".to_string(), Value::Object(ranges));
    meta_extra.insert("exporter".to_string(), json!("mjbx-blender"));
    meta_extra.insert("blender".to_string(), json!(raw.blender));
    if let Some(sp) = site_pos {
        meta_extra.insert("site_pos_root_local".to_string(), json!(sp));
    }
    let clip = ClipFile {
        clip,
        name: name.clone(),
        site: raw.site.clone(),
        meta_extra,
        arrays_extra,
        has_sidecar: true,
        sidecar_keys: Default::default(),
    };
    let clamp_total: usize = clamped.values().sum();
    let report = json!({
        "samples": n, "density": raw.density, "clip_fps": fps_stored,
        "quaternion_norm_dev_max": norm_dev, "quaternion_sign_flips": flips,
        "clamped_samples": clamped, "clamped_total": clamp_total,
        "tick_exact": tick_exact, "tick_deviation_s": tick_dev,
        "foot_contact_padded": padded, "contact_frame": contact_frame,
        "contact_frame_outside_range": contact_outside, "contact_frame_off_sample_grid": contact_off_grid,
        "markers_kept": markers.len(), "markers_dropped": markers_dropped,
        "site_present": site_world.is_some(),
    });
    let g = |id: &str, nm: &str, st: Status| Gate::new(id, nm, st);
    let gates = vec![
        g("E01", "sampled frames are the requested frames", Status::Pass)
            .rule("every sampled frame equals the frame that export-plan asked for")
            .with("compared", json!(n))
            .with("total", json!(n)),
        g("E02", "root quaternion norm", if norm_dev > 1e-2 { Status::Fail } else if norm_dev > 1e-3 { Status::Warn } else { Status::Pass })
            .rule("max | |q| - 1 | of the sampled pose quaternion: WARN above 1e-3, FAIL above 1e-2 [T]")
            .value(json!(norm_dev))
            .with("compared", json!(n))
            .with("total", json!(n)),
        g("E03", "joint values inside their range", if clamp_total > 0 { Status::Warn } else { Status::Pass })
            .rule("values outside the MuJoCo range are clamped and counted")
            .with("clamped", json!(clamped))
            .with("compared", json!(n * jn))
            .with("total", json!(n * jn)),
        g("E04", "time axis on the 600 Hz grid", if tick_exact { Status::Pass } else { Status::Warn })
            .rule("every sample lies exactly on a 600 Hz tick; otherwise t_tick is the nearest tick and the deviation is reported")
            .value(json!(tick_dev))
            .with("compared", json!(n))
            .with("total", json!(n)),
        g("E05", "foot flag coverage", if padded > 0 || !p.foot_flags_known { Status::Warn } else { Status::Pass })
            .rule("samples outside the stored flag span get False and are counted; flags the source never measured stay unknown (WARN)")
            .with("foot_flags_known", json!(p.foot_flags_known))
            .with("padded", json!(padded))
            .with("compared", json!(n - padded))
            .with("total", json!(n)),
        if p.contact_frame_blender.is_none() {
            g("E06", "contact frame", Status::Skip).with("reason", json!("the rig has no contact frame"))
        } else {
            g("E06", "contact frame", if contact_frame >= 0 { Status::Pass } else { Status::Warn })
                .rule("the stored contact frame lies on a sample of the exported range")
                .with("outside_range", json!(contact_outside))
                .with("off_sample_grid", json!(contact_off_grid))
        },
        g("E07", "markers", if markers_dropped > 0 { Status::Warn } else if raw.markers.is_empty() { Status::Skip } else { Status::Pass })
            .rule("markers inside the range and on a sample are kept; the others are counted")
            .with("kept", json!(markers.len()))
            .with("dropped", json!(markers_dropped))
            .with("compared", json!(raw.markers.len()))
            .with("total", json!(raw.markers.len())),
    ];
    Ok(Exported { clip, report, gates })
}

/// Parse `raw.json` strictly.
pub fn parse_raw(text: &str) -> Result<Raw> {
    json::parse_strict(text, Stage::Sidecar)?;
    serde_json::from_str(text).map_err(|e| rules(format!("raw.json: {e}")))
}

/// Wrap gates in a document.
pub fn gate_doc(inputs: BTreeMap<String, String>, gates: Vec<Gate>) -> Result<GateDoc> {
    let doc =
        GateDoc { tool: "mjbx-blender finish".into(), tool_version: env!("CARGO_PKG_VERSION").into(), inputs, gates };
    doc.validate()?;
    Ok(doc)
}

/// The `import` block of the source clip for the exported sidecar. Its `joint_ranges` note says import-rec copied the
/// ranges from an MJCF; the exporter writes the rig's own ranges over them, so the note is kept under another name
/// (`joint_ranges_at_import`) and no longer describes the sidecar's `joint_ranges`.
fn import_for_export(import: &Value) -> Value {
    let mut v = import.clone();
    if let Some(o) = v.as_object_mut()
        && let Some(n) = o.remove("joint_ranges")
    {
        o.insert("joint_ranges_at_import".to_string(), n);
    }
    v
}

#[cfg(test)]
mod import_note_tests {
    #[test]
    fn the_import_note_about_copied_ranges_is_renamed_on_export() {
        let v = super::import_for_export(&serde_json::json!({"source": "x", "joint_ranges": {"source": "model"}}));
        assert!(v.get("joint_ranges").is_none());
        assert_eq!(v["joint_ranges_at_import"]["source"], "model");
        assert_eq!(v["source"], "x");
    }
}
