//! Import plan: everything the Blender glue needs to key a clip onto a rig, computed here.
//!
//! A plan is two files. `plan.json` (`mjbx-blender-plan/1`) holds the scene rate, the curve list, markers,
//! rig properties and the report; `plan.npz` holds `frames` (`n`, `f64`) and `values` (`n x curves`, `f64`).
//! All curves share the key frames. The glue converts both arrays to `float32` (what Blender stores);
//! [`Plan::f32_stats`] reports what that costs, and [`crate::readback::verify_apply`] checks that
//! Blender holds exactly the `float32` values.

use std::collections::BTreeMap;

use mjbx_core::quat::{self, Quat};
use mjbx_core::time::Fps;
use mjbx_io::clipfile::ClipFile;
use mjbx_io::error::{IoError, Result, Stage};
use mjbx_io::json;
use mjbx_io::npy::NpyArray;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

pub use crate::joint_range::JointRange;
use crate::rig::RigDesc;

/// Schema string of `plan.json`.
pub const PLAN_SCHEMA: &str = "mjbx-blender-plan/1";
/// A joint value farther outside its range than this is counted as clamped.
// threshold-source: M (float64 rounding slack when counting joint-range clamps at import)
pub const CLAMP_COUNT_TOL: f64 = 1e-9;

/// Options of an import.
#[derive(Clone, Debug)]
pub struct ImportOpts {
    /// Scene frame rate (`render.fps / render.fps_base`).
    pub scene_fps: Fps,
    /// Blender frame of the first clip frame.
    pub frame_start: i64,
    /// Key every `stride`-th clip frame (1 keys all of them).
    pub stride: usize,
    /// Action and clip name; the clip's own name when `None`.
    pub name: Option<String>,
}

/// Scene settings the glue applies.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SceneSpec {
    /// `render.fps`.
    pub fps: u32,
    /// `render.fps_base`.
    pub fps_base: f64,
    /// Exact rate numerator.
    pub fps_num: u32,
    /// Exact rate denominator.
    pub fps_den: u32,
    /// `frame_start`.
    pub frame_start: i64,
    /// `frame_end` (the key frame of the last sample, rounded up).
    pub frame_end: i64,
}

/// One F-curve.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Curve {
    /// RNA data path.
    pub path: String,
    /// Array index.
    pub index: u32,
    /// Column of `values`.
    pub column: usize,
    /// `LINEAR` (every curve this crate plans).
    pub interpolation: String,
}

/// A timeline marker.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Marker {
    /// Marker name.
    pub name: String,
    /// Integer Blender frame.
    pub frame: i64,
}

/// Rig custom properties the exporter reads back.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Props {
    /// Clip name.
    pub clip_name: String,
    /// Contact site name.
    pub site: Option<String>,
    /// Blender frame of the key contact, `None` when the clip has none.
    pub contact_frame_blender: Option<f64>,
    /// Left foot stance as sample-and-hold runs `[start, end)` in Blender frames.
    pub foot_runs_left: Vec<[f64; 2]>,
    /// Right foot stance runs.
    pub foot_runs_right: Vec<[f64; 2]>,
    /// Frame span the flags describe; samples outside it have no flag.
    pub foot_span: [f64; 2],
    /// Samples clamped to the joint range while keying, per joint.
    pub clamped_at_import: BTreeMap<String, usize>,
    /// How out-of-range hinge values were treated. Written only for `keep` (absent means `clamp`).
    #[serde(default, skip_serializing_if = "JointRange::is_clamp")]
    pub joint_range: JointRange,
    /// Samples kept outside the joint range (`joint_range` `keep`), per joint. Absent when empty.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub kept_out_of_range: BTreeMap<String, usize>,
    /// Hinges the clip has no array for (they keep their rest value).
    pub missing_joints: Vec<String>,
    /// `false` when the source clip says its foot flags were never measured (`import.foot_contact_flags` is
    /// `"none"`): its flag arrays are all `false` and mean "unknown", not "no contact".
    #[serde(default = "flags_known_default")]
    pub foot_flags_known: bool,
    /// The source clip's sidecar `import` block (record hash, source), verbatim, so an export keeps its provenance.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub import: Option<Value>,
}

fn flags_known_default() -> bool {
    true
}

/// An import plan.
#[derive(Clone, Debug, PartialEq)]
pub struct Plan {
    /// Action name.
    pub name: String,
    /// Scene settings.
    pub scene: SceneSpec,
    /// Curves.
    pub curves: Vec<Curve>,
    /// Markers.
    pub markers: Vec<Marker>,
    /// Rig properties.
    pub props: Props,
    /// Measured facts about the plan (counts, quantisation).
    pub report: Value,
    /// Key frames, strictly increasing.
    pub frames: Vec<f64>,
    /// `frames.len() x curves.len()`, row-major.
    pub values: Vec<f64>,
}

fn rules(msg: impl Into<String>) -> IoError {
    IoError::data(Stage::Rules, msg)
}

/// `fps_int` and `fps_base` of a rate, the pair Blender stores.
pub fn blender_rate(f: Fps) -> (u32, f64) {
    let fps = f.as_f64().round().max(1.0) as u32;
    (fps, f64::from(fps) * f64::from(f.den()) / f64::from(f.num()))
}

/// Blender frame of clip frame `k`: `start + k * scene_fps / clip_fps`, one rounding.
pub fn key_frame(k: usize, clip_fps: Fps, scene: Fps, start: i64) -> f64 {
    let num = k as i128 * i128::from(scene.num()) * i128::from(clip_fps.den());
    let den = i128::from(scene.den()) * i128::from(clip_fps.num());
    (i128::from(start) * den + num) as f64 / den as f64
}

/// Runs `[start, end)` of `true` in a sample-and-hold flag track.
pub fn flag_runs(flags: &[bool], frames: &[f64]) -> Vec<[f64; 2]> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < flags.len() {
        if flags[i] {
            let mut j = i;
            while j + 1 < flags.len() && flags[j + 1] {
                j += 1;
            }
            let end = if j + 1 < frames.len() {
                frames[j + 1]
            } else if j > 0 {
                frames[j] + (frames[j] - frames[j - 1])
            } else {
                frames[j] + 1.0
            };
            out.push([frames[i], end]);
            i = j + 1;
        } else {
            i += 1;
        }
    }
    out
}

/// What `float32` storage costs.
#[derive(Clone, Debug, PartialEq)]
pub struct F32Stats {
    /// Largest `|f32(frame) - frame|`, in frames.
    pub frame_max_abs: f64,
    /// Largest `|f32(v) - v|` per curve family (`location`, `quaternion`, `hinge`).
    pub value_max_abs: BTreeMap<String, f64>,
}

impl Plan {
    /// Validate the plan's own invariants (also run on a plan read from files).
    pub fn validate(&self) -> Result<()> {
        let n = self.frames.len();
        if n == 0 || self.curves.is_empty() || self.values.len() != n * self.curves.len() {
            return Err(rules(format!("plan: {n} frames, {} curves, {} values", self.curves.len(), self.values.len())));
        }
        if self.frames.iter().chain(self.values.iter()).any(|v| !v.is_finite()) {
            return Err(rules("plan holds a non-finite number"));
        }
        for w in self.frames.windows(2) {
            if w[1] <= w[0] {
                return Err(rules("plan key frames are not strictly increasing"));
            }
        }
        // Blender stores float32: keys that collapse there would be deleted by update()
        let f32s: Vec<f32> = self.frames.iter().map(|&f| f as f32).collect();
        for (i, w) in f32s.windows(2).enumerate() {
            if w[1] <= w[0] {
                return Err(rules(format!("key frames {i} and {} collapse in float32", i + 1)));
            }
        }
        for (i, c) in self.curves.iter().enumerate() {
            if c.column != i || c.interpolation != "LINEAR" {
                return Err(rules(format!("curve {i}: column {} interpolation {:?}", c.column, c.interpolation)));
            }
        }
        if self.scene.frame_end < self.scene.frame_start {
            return Err(rules("frame_end is before frame_start"));
        }
        Ok(())
    }

    /// The `float32` cost of this plan.
    pub fn f32_stats(&self) -> F32Stats {
        let frame_max_abs = self.frames.iter().map(|&f| (f64::from(f as f32) - f).abs()).fold(0.0, f64::max);
        let nc = self.curves.len();
        let mut value_max_abs: BTreeMap<String, f64> = BTreeMap::new();
        for (c, cv) in self.curves.iter().enumerate() {
            let fam = if cv.path.ends_with("location") {
                "location"
            } else if cv.path.ends_with("rotation_quaternion") {
                "quaternion"
            } else {
                "hinge"
            };
            let m = (0..self.frames.len())
                .map(|i| {
                    let v = self.values[i * nc + c];
                    (f64::from(v as f32) - v).abs()
                })
                .fold(0.0, f64::max);
            let e = value_max_abs.entry(fam.to_string()).or_insert(0.0);
            *e = e.max(m);
        }
        F32Stats { frame_max_abs, value_max_abs }
    }

    /// `plan.json` text (deterministic ASCII).
    pub fn header_text(&self) -> Result<String> {
        let v = json!({
            "schema": PLAN_SCHEMA, "name": self.name,
            "scene": self.scene, "curves": self.curves, "markers": self.markers, "props": self.props,
            "n_keys": self.frames.len(), "report": self.report,
        });
        Ok(json::dumps(&v))
    }

    /// The arrays of `plan.npz`.
    pub fn arrays(&self) -> Result<BTreeMap<String, NpyArray>> {
        let mut m = BTreeMap::new();
        m.insert("frames".into(), NpyArray::from_f64(&[self.frames.len()], &self.frames)?);
        m.insert("values".into(), NpyArray::from_f64(&[self.frames.len(), self.curves.len()], &self.values)?);
        Ok(m)
    }

    /// Read a plan from its two files' contents. Strict: unknown header keys are errors.
    pub fn from_parts(header: &str, arrays: &BTreeMap<String, NpyArray>) -> Result<Plan> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Head {
            schema: String,
            name: String,
            scene: SceneSpec,
            curves: Vec<Curve>,
            markers: Vec<Marker>,
            props: Props,
            n_keys: usize,
            report: Value,
        }
        json::parse_strict(header, Stage::Sidecar)?;
        let h: Head = serde_json::from_str(header).map_err(|e| rules(format!("plan.json: {e}")))?;
        if h.schema != PLAN_SCHEMA {
            return Err(rules(format!("plan schema {:?}, expected {PLAN_SCHEMA:?}", h.schema)));
        }
        let get = |k: &str| arrays.get(k).ok_or_else(|| rules(format!("plan.npz has no array {k:?}")));
        let frames = get("frames")?.f64s()?;
        let values_a = get("values")?;
        if values_a.shape != [h.n_keys, h.curves.len()] || frames.len() != h.n_keys {
            return Err(rules(format!("plan arrays do not match n_keys {} / {} curves", h.n_keys, h.curves.len())));
        }
        if arrays.len() != 2 {
            return Err(rules("plan.npz holds an array other than frames and values"));
        }
        let p = Plan {
            name: h.name,
            scene: h.scene,
            curves: h.curves,
            markers: h.markers,
            props: h.props,
            report: h.report,
            frames,
            values: values_a.f64s()?,
        };
        p.validate()?;
        Ok(p)
    }
}

fn marker_frame(x: f64) -> Result<i64> {
    if !x.is_finite() || x.abs() > 1e9 {
        return Err(rules(format!("marker frame {x} is not usable")));
    }
    Ok(x.round() as i64)
}

/// Plan the import of `cf` onto `rig`, clamping hinge values to their range.
pub fn plan_import(cf: &ClipFile, rig: &RigDesc, opt: &ImportOpts) -> Result<Plan> {
    plan_import_with(cf, rig, opt, JointRange::Clamp)
}

/// Plan the import of `cf` onto `rig`; `joint_range` says whether a hinge value outside its range is clamped or kept.
pub fn plan_import_with(cf: &ClipFile, rig: &RigDesc, opt: &ImportOpts, joint_range: JointRange) -> Result<Plan> {
    let c = &cf.clip;
    c.validate().map_err(|e| IoError::core(Stage::Rules, e))?;
    let n = c.n();
    if opt.stride == 0 {
        return Err(rules("stride must be at least 1"));
    }
    let idx: Vec<usize> = (0..n).step_by(opt.stride).collect();
    let m = idx.len();
    let dropped_tail = n - 1 - idx[m - 1];
    let hinges = rig.hinges();
    for name in c.joints.keys() {
        if !hinges.iter().any(|h| &h.name == name) {
            return Err(rules(format!("the clip has joint {name:?}, the rig has no such hinge")));
        }
    }
    // ---- time
    let frames: Vec<f64> = idx.iter().map(|&k| key_frame(k, c.fps, opt.scene_fps, opt.frame_start)).collect();
    let (fps_int, fps_base) = blender_rate(opt.scene_fps);
    let frame_end = frames[m - 1].ceil() as i64;
    // ---- root
    let mut quats: Vec<Quat> = idx.iter().map(|&k| c.root_quat[k]).collect();
    let flips = quat::make_continuous(&mut quats).map_err(|e| IoError::core(Stage::Rules, e))?;
    quat::check_hemisphere(&quats).map_err(|e| IoError::core(Stage::Rules, e))?;
    // ---- columns
    let mut curves = Vec::new();
    let mut add = |path: String, index: u32| {
        let column = curves.len();
        curves.push(Curve { path, index, column, interpolation: "LINEAR".into() });
    };
    for k in 0..3 {
        add("pose.bones[\"root\"].location".into(), k);
    }
    for k in 0..4 {
        add("pose.bones[\"root\"].rotation_quaternion".into(), k);
    }
    for h in &hinges {
        add(format!("pose.bones[\"{}\"].rotation_euler", h.name), 0);
    }
    let nc = curves.len();
    let mut values = vec![0.0; m * nc];
    let mut clamped: BTreeMap<String, usize> = BTreeMap::new();
    let mut clamp_excess: BTreeMap<String, f64> = BTreeMap::new();
    let mut kept: BTreeMap<String, usize> = BTreeMap::new();
    let mut kept_excess: BTreeMap<String, f64> = BTreeMap::new();
    let mut missing = Vec::new();
    for (row, &k) in idx.iter().enumerate() {
        let r = &mut values[row * nc..(row + 1) * nc];
        r[..3].copy_from_slice(&c.root_pos[k]);
        r[3..7].copy_from_slice(&quats[row].0);
    }
    for (hi, h) in hinges.iter().enumerate() {
        let rest = RigDesc::rest(h);
        let src = c.joints.get(&h.name);
        if src.is_none() {
            missing.push(h.name.clone());
        }
        let (lo, hi_v) = (h.range[0], h.range[1]);
        for (row, &k) in idx.iter().enumerate() {
            let v = src.map_or(rest, |a| a[k]);
            let cl = v.clamp(lo, hi_v);
            let ex = (v - cl).abs();
            let (count, worst, written) = match joint_range {
                JointRange::Clamp => (&mut clamped, &mut clamp_excess, cl),
                JointRange::Keep => (&mut kept, &mut kept_excess, v),
            };
            if ex > CLAMP_COUNT_TOL {
                *count.entry(h.name.clone()).or_insert(0) += 1;
                let e = worst.entry(h.name.clone()).or_insert(0.0);
                *e = e.max(ex);
            }
            values[row * nc + 7 + hi] = written - rest;
        }
    }
    // ---- flags, contact, markers
    let left: Vec<bool> = idx.iter().map(|&k| c.foot_contact_left[k]).collect();
    let right: Vec<bool> = idx.iter().map(|&k| c.foot_contact_right[k]).collect();
    let span_end = if m > 1 { frames[m - 1] + (frames[m - 1] - frames[m - 2]) } else { frames[0] + 1.0 };
    let (contact_frame_blender, contact_snapped) = if c.contact_frame >= 0 {
        let k = c.contact_frame as usize;
        let kept = k / opt.stride * opt.stride;
        (Some(key_frame(kept, c.fps, opt.scene_fps, opt.frame_start)), kept != k)
    } else {
        (None, false)
    };
    let mut markers = Vec::new();
    if let Some(f) = contact_frame_blender {
        markers.push(Marker { name: "contact".into(), frame: marker_frame(f)? });
    }
    for e in &c.events {
        let f = opt.frame_start as f64 + opt.scene_fps.seconds_to_frame(e.t_sim - c.t[0]);
        markers.push(Marker { name: e.kind.clone(), frame: marker_frame(f)? });
    }
    if let Some(v) = cf.meta_extra.get("markers") {
        let arr = v.as_array().ok_or_else(|| rules("sidecar markers is not an array"))?;
        for (i, mk) in arr.iter().enumerate() {
            let o = mk
                .as_object()
                .filter(|o| o.len() == 2)
                .ok_or_else(|| rules(format!("marker {i}: expected exactly frame and name")))?;
            let name = o.get("name").and_then(Value::as_str).ok_or_else(|| rules(format!("marker {i}: no name")))?;
            if name == "contact" && contact_frame_blender.is_some() {
                continue; // an exported clip lists its own contact marker; the contact frame already made it
            }
            let fr = o
                .get("frame")
                .and_then(Value::as_f64)
                .filter(|x| x.fract() == 0.0 && *x >= 0.0 && (*x as usize) < n)
                .ok_or_else(|| rules(format!("marker {i}: frame is not a clip frame index")))?;
            markers.push(Marker {
                name: name.to_string(),
                frame: marker_frame(key_frame(fr as usize, c.fps, opt.scene_fps, opt.frame_start))?,
            });
        }
    }
    let props = Props {
        clip_name: opt.name.clone().unwrap_or_else(|| cf.name.clone()),
        site: cf.site.clone(),
        contact_frame_blender,
        foot_runs_left: flag_runs(&left, &frames),
        foot_runs_right: flag_runs(&right, &frames),
        foot_span: [frames[0], span_end],
        clamped_at_import: clamped,
        joint_range,
        kept_out_of_range: kept,
        missing_joints: missing,
        foot_flags_known: cf.meta_extra.get("import").and_then(|i| i.get("foot_contact_flags")).and_then(Value::as_str)
            != Some("none"),
        import: cf.meta_extra.get("import").cloned(),
    };
    let mut plan = Plan {
        name: props.clip_name.clone(),
        scene: SceneSpec {
            fps: fps_int,
            fps_base,
            fps_num: opt.scene_fps.num(),
            fps_den: opt.scene_fps.den(),
            frame_start: opt.frame_start,
            frame_end,
        },
        curves,
        markers,
        props,
        report: Value::Null,
        frames,
        values,
    };
    plan.validate()?;
    let st = plan.f32_stats();
    plan.report = json!({
        "clip_frames": n, "keys": m, "stride": opt.stride, "dropped_tail_frames": dropped_tail,
        "clip_fps": c.fps.as_f64(), "scene_fps": opt.scene_fps.as_f64(),
        "quaternion_sign_flips": flips,
        "clamped_samples_total": plan.props.clamped_at_import.values().sum::<usize>(),
        "clamp_max_excess_rad": clamp_excess,
        "contact_frame_snapped_to_key": contact_snapped,
        "f32_frame_max_abs_frames": st.frame_max_abs,
        "f32_frame_max_abs_seconds": st.frame_max_abs * f64::from(opt.scene_fps.den()) / f64::from(opt.scene_fps.num()),
        "f32_value_max_abs": st.value_max_abs,
    });
    if joint_range == JointRange::Keep {
        // only a `keep` plan carries these keys, so the report of a default plan is unchanged
        let total: usize = plan.props.kept_out_of_range.values().sum();
        if let Some(r) = plan.report.as_object_mut() {
            r.insert("joint_range".into(), json!(joint_range.as_str()));
            r.insert("kept_out_of_range_samples_total".into(), json!(total));
            r.insert("kept_max_excess_rad".into(), json!(kept_excess));
        }
    }
    Ok(plan)
}
