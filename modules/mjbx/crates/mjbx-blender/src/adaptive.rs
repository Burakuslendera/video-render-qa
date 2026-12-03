//! Adaptive import plan (`mjbx-blender-plan/2`, package D7) and its read-back check.
//!
//! A dense plan (`plan.rs`) keys every tick on shared frames with `LINEAR` curves. An adaptive plan keys every
//! channel on its own few frames with `BEZIER` curves and `FREE` handles ([`crate::reduce`]). It is opt-in: the
//! default import stays dense. The dense route is also the fallback: when the reducer does not converge the
//! caller gets the dense plan back with the reason in its report, never a silently weaker curve.
//!
//! Files: `plan.json` (schema `mjbx-blender-plan/2`, same scene, markers and rig properties as v1, plus the
//! per-curve key counts and the pinned ticks) and `plan.npz` with five arrays per curve `i`:
//! `c<i>_ticks` (`i64`), `c<i>_frames`, `c<i>_values`, `c<i>_hl`, `c<i>_hr` (`f64`, the last two `m x 2`).

use std::collections::{BTreeMap, BTreeSet};

use mjbx_core::blender_enum::EnumProp;
use mjbx_core::time::Fps;
use mjbx_io::clipfile::ClipFile;
use mjbx_io::error::{IoError, Result, Stage};
use mjbx_io::gate::{Gate, GateDoc, Status};
use mjbx_io::json;
use mjbx_io::npy::NpyArray;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::fk::Fk;
use crate::plan::{ImportOpts, Marker, Plan, Props, SceneSpec, plan_import};
use crate::readback::{
    Readback, gate_enum_tables, gate_markers, gate_scene, gate_write_order, nan_max, read_f32s, read_u8s,
};
use crate::reduce::{ChannelCurve, DenseSignals, ReduceOpts, Reduction, reduce};
use crate::rig::RigDesc;

/// Schema string of an adaptive `plan.json`.
pub const ADAPTIVE_SCHEMA: &str = "mjbx-blender-plan/2";

fn rules(msg: impl Into<String>) -> IoError {
    IoError::data(Stage::Rules, msg)
}

/// One planned curve of an adaptive plan.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AdaptiveCurve {
    /// RNA data path.
    pub path: String,
    /// Array index.
    pub index: u32,
    /// Channel number (position in the dense plan's columns).
    pub column: usize,
    /// `BEZIER`.
    pub interpolation: String,
    /// `FREE`.
    pub handle_type: String,
    /// Keys of this curve.
    pub n_keys: usize,
}

/// An adaptive import plan.
#[derive(Clone, Debug, PartialEq)]
pub struct AdaptivePlan {
    /// Action name.
    pub name: String,
    /// Scene settings.
    pub scene: SceneSpec,
    /// Curves in channel order.
    pub curves: Vec<AdaptiveCurve>,
    /// Markers.
    pub markers: Vec<Marker>,
    /// Rig properties.
    pub props: Props,
    /// Measured facts (reduction numbers, pins, float32 cost).
    pub report: Value,
    /// Ticks of the dense clip.
    pub n_ticks: usize,
    /// Ticks that hold a key in every curve.
    pub pinned_ticks: Vec<usize>,
    /// The keys and handles, one per curve.
    pub channels: Vec<ChannelCurve>,
}

/// Options of an adaptive import.
#[derive(Clone, Debug)]
pub struct AdaptiveOpts {
    /// Reducer options.
    pub reduce: ReduceOpts,
    /// Fall back to the dense plan when the reducer does not converge (`false`: report a failure instead).
    pub dense_fallback: bool,
}

/// What an adaptive import produced.
#[derive(Clone, Debug)]
pub enum AdaptiveOutcome {
    /// The adaptive plan.
    Adaptive(Box<AdaptivePlan>),
    /// The reducer did not converge; this is the dense plan, with the reason in its report.
    Dense {
        /// The dense plan.
        plan: Box<Plan>,
        /// Why.
        reason: String,
    },
    /// The reducer did not converge and the dense fallback was switched off.
    Failed {
        /// Why.
        reason: String,
        /// Largest world error reached, millimetres.
        max_mm: f64,
        /// Iterations spent.
        iters: usize,
    },
}

/// Where the pinned ticks came from.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct PinSources {
    /// The first and the last tick.
    pub ends: usize,
    /// The key contact frame (0 or 1).
    pub contact: usize,
    /// Events inside the clip.
    pub events: usize,
    /// Foot flag edges (both ticks around each edge), 0 when the flags were never measured.
    pub foot_edges: usize,
}

/// The ticks that must hold a key in every channel: ends, contact, events and foot flag edges.
pub fn pinned_ticks(cf: &ClipFile) -> (BTreeSet<usize>, PinSources) {
    let c = &cf.clip;
    let n = c.n();
    let mut set = BTreeSet::new();
    let mut src = PinSources::default();
    set.insert(0);
    set.insert(n - 1);
    src.ends = set.len();
    if c.contact_frame >= 0 && (c.contact_frame as usize) < n {
        set.insert(c.contact_frame as usize);
        src.contact = 1;
    }
    let before = set.len();
    for e in &c.events {
        let t = ((e.t_sim - c.t[0]) * c.fps.as_f64() + 1e-6).floor();
        if t.is_finite() && t >= 0.0 && (t as usize) < n {
            set.insert(t as usize);
        }
    }
    src.events = set.len() - before;
    let known =
        cf.meta_extra.get("import").and_then(|i| i.get("foot_contact_flags")).and_then(Value::as_str) != Some("none");
    if known {
        let before = set.len();
        for flags in [&c.foot_contact_left, &c.foot_contact_right] {
            for i in 1..n.min(flags.len()) {
                if flags[i] != flags[i - 1] {
                    set.insert(i - 1);
                    set.insert(i);
                }
            }
        }
        src.foot_edges = set.len() - before;
    }
    (set, src)
}

/// Plan an adaptive import of `cf` onto `rig`. The clip is keyed at every tick (stride 1) and reduced.
pub fn plan_adaptive(
    cf: &ClipFile,
    rig: &RigDesc,
    scene_fps: Fps,
    frame_start: i64,
    name: Option<String>,
    opt: &AdaptiveOpts,
) -> Result<AdaptiveOutcome> {
    let dense = plan_import(cf, rig, &ImportOpts { scene_fps, frame_start, stride: 1, name })?;
    let fk = Fk::new(rig)?;
    let n = dense.frames.len();
    if n < 2 {
        return Err(rules("an adaptive plan needs at least 2 clip frames"));
    }
    let (pins, src) = pinned_ticks(cf);
    let sig = DenseSignals { values: &dense.values, n, tick_frames: &dense.frames, pinned: &pins };
    match reduce(&fk, &sig, &opt.reduce)? {
        Reduction::Done(channels, rep) => {
            let curves: Vec<AdaptiveCurve> = dense
                .curves
                .iter()
                .zip(&channels)
                .map(|(c, ch)| AdaptiveCurve {
                    path: c.path.clone(),
                    index: c.index,
                    column: c.column,
                    interpolation: "BEZIER".into(),
                    handle_type: "FREE".into(),
                    n_keys: ch.ticks.len(),
                })
                .collect();
            let mut report = dense.report.clone();
            let obj = report.as_object_mut().ok_or_else(|| rules("dense plan report is not an object"))?;
            obj.insert("mode".into(), json!("adaptive"));
            obj.insert("reduction".into(), rep.to_json());
            obj.insert("pinned".into(), json!({"count": pins.len(), "sources": src}));
            obj.remove("f32_frame_max_abs_frames");
            obj.remove("f32_frame_max_abs_seconds");
            obj.remove("f32_value_max_abs");
            let mut plan = AdaptivePlan {
                name: dense.name.clone(),
                scene: dense.scene.clone(),
                curves,
                markers: dense.markers.clone(),
                props: dense.props.clone(),
                report,
                n_ticks: n,
                pinned_ticks: pins.iter().copied().collect(),
                channels,
            };
            plan.validate()?;
            let st = plan.f32_stats();
            let o = plan.report.as_object_mut().expect("object above");
            o.insert("f32_frame_max_abs_frames".into(), json!(st.0));
            o.insert("f32_value_max_abs".into(), json!(st.1));
            Ok(AdaptiveOutcome::Adaptive(Box::new(plan)))
        }
        Reduction::NoConverge { reason, max_mm, iters } => {
            if opt.dense_fallback {
                let mut plan = dense;
                if let Some(o) = plan.report.as_object_mut() {
                    o.insert("mode".into(), json!("dense"));
                    o.insert(
                        "adaptive".into(),
                        json!({"requested": true, "fallback_to_dense": true, "reason": reason, "max_mm": max_mm,
                               "iters": iters, "eps_mm": opt.reduce.eps_mm}),
                    );
                }
                Ok(AdaptiveOutcome::Dense { plan: Box::new(plan), reason })
            } else {
                Ok(AdaptiveOutcome::Failed { reason, max_mm, iters })
            }
        }
    }
}

impl AdaptivePlan {
    /// The `float32` cost: largest frame rounding (frames) and largest value rounding (per curve family).
    pub fn f32_stats(&self) -> (f64, BTreeMap<String, f64>) {
        let mut fr = 0.0f64;
        let mut fam: BTreeMap<String, f64> = BTreeMap::new();
        for (c, ch) in self.curves.iter().zip(&self.channels) {
            for &f in &ch.frames {
                fr = fr.max((f64::from(f as f32) - f).abs());
            }
            let m = ch.values.iter().map(|&v| (f64::from(v as f32) - v).abs()).fold(0.0, f64::max);
            let key = if c.path.ends_with("location") {
                "location"
            } else if c.path.ends_with("rotation_quaternion") {
                "quaternion"
            } else {
                "hinge"
            };
            let e = fam.entry(key.to_string()).or_insert(0.0);
            *e = e.max(m);
        }
        (fr, fam)
    }

    /// The plan's own invariants (also run on a plan read from files).
    pub fn validate(&self) -> Result<()> {
        if self.curves.is_empty() || self.curves.len() != self.channels.len() || self.n_ticks < 2 {
            return Err(rules(format!(
                "adaptive plan: {} curves, {} channels, {} ticks",
                self.curves.len(),
                self.channels.len(),
                self.n_ticks
            )));
        }
        if self.pinned_ticks.windows(2).any(|w| w[1] <= w[0])
            || self.pinned_ticks.first() != Some(&0)
            || self.pinned_ticks.last() != Some(&(self.n_ticks - 1))
        {
            return Err(rules("adaptive plan: the pinned ticks are not sorted, or lack the first or the last tick"));
        }
        for (i, (c, ch)) in self.curves.iter().zip(&self.channels).enumerate() {
            let m = ch.ticks.len();
            if c.column != i || c.interpolation != "BEZIER" || c.handle_type != "FREE" || c.n_keys != m || m < 2 {
                return Err(rules(format!(
                    "curve {i}: column {}, {} {}, {} keys declared, {m} held",
                    c.column, c.interpolation, c.handle_type, c.n_keys
                )));
            }
            if ch.frames.len() != m || ch.values.len() != m || ch.hl.len() != m || ch.hr.len() != m {
                return Err(rules(format!("curve {i}: array lengths differ")));
            }
            if ch.ticks.windows(2).any(|w| w[1] <= w[0]) || ch.ticks[0] != 0 || ch.ticks[m - 1] != self.n_ticks - 1 {
                return Err(rules(format!(
                    "curve {i}: ticks are not strictly increasing from the first to the last tick"
                )));
            }
            let all = ch.frames.iter().chain(&ch.values).chain(ch.hl.iter().flatten()).chain(ch.hr.iter().flatten());
            if all.clone().any(|v| !v.is_finite()) {
                return Err(rules(format!("curve {i} holds a non-finite number")));
            }
            let f32s: Vec<f32> = ch.frames.iter().map(|&f| f as f32).collect();
            if f32s.windows(2).any(|w| w[1] <= w[0]) {
                return Err(rules(format!("curve {i}: key frames collapse in float32")));
            }
            for k in 0..m {
                if !(ch.hl[k][0] < ch.frames[k] && ch.frames[k] < ch.hr[k][0]) {
                    return Err(rules(format!("curve {i} key {k}: the handles do not bracket the key in time")));
                }
            }
            for &p in &self.pinned_ticks {
                if ch.ticks.binary_search(&p).is_err() {
                    return Err(rules(format!("curve {i} has no key on the pinned tick {p}")));
                }
            }
        }
        if self.scene.frame_end < self.scene.frame_start {
            return Err(rules("frame_end is before frame_start"));
        }
        Ok(())
    }

    /// `plan.json` text (deterministic ASCII).
    pub fn header_text(&self) -> Result<String> {
        let v = json!({
            "schema": ADAPTIVE_SCHEMA, "name": self.name, "scene": self.scene, "curves": self.curves,
            "markers": self.markers, "props": self.props, "n_ticks": self.n_ticks,
            "pinned_ticks": self.pinned_ticks, "report": self.report,
        });
        Ok(json::dumps(&v))
    }

    /// The arrays of `plan.npz`.
    pub fn arrays(&self) -> Result<BTreeMap<String, NpyArray>> {
        let mut m = BTreeMap::new();
        for (i, ch) in self.channels.iter().enumerate() {
            let k = ch.ticks.len();
            let ticks: Vec<i64> = ch.ticks.iter().map(|&t| t as i64).collect();
            m.insert(format!("c{i}_ticks"), NpyArray::from_i64(&[k], &ticks)?);
            m.insert(format!("c{i}_frames"), NpyArray::from_f64(&[k], &ch.frames)?);
            m.insert(format!("c{i}_values"), NpyArray::from_f64(&[k], &ch.values)?);
            let hl: Vec<f64> = ch.hl.iter().flatten().copied().collect();
            let hr: Vec<f64> = ch.hr.iter().flatten().copied().collect();
            m.insert(format!("c{i}_hl"), NpyArray::from_f64(&[k, 2], &hl)?);
            m.insert(format!("c{i}_hr"), NpyArray::from_f64(&[k, 2], &hr)?);
        }
        Ok(m)
    }

    /// Read a plan from its two files' contents. Strict: unknown header keys are errors.
    pub fn from_parts(header: &str, arrays: &BTreeMap<String, NpyArray>) -> Result<AdaptivePlan> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Head {
            schema: String,
            name: String,
            scene: SceneSpec,
            curves: Vec<AdaptiveCurve>,
            markers: Vec<Marker>,
            props: Props,
            n_ticks: usize,
            pinned_ticks: Vec<usize>,
            report: Value,
        }
        json::parse_strict(header, Stage::Sidecar)?;
        let h: Head = serde_json::from_str(header).map_err(|e| rules(format!("plan.json: {e}")))?;
        if h.schema != ADAPTIVE_SCHEMA {
            return Err(rules(format!("plan schema {:?}, expected {ADAPTIVE_SCHEMA:?}", h.schema)));
        }
        if arrays.len() != 5 * h.curves.len() {
            return Err(rules(format!("plan.npz holds {} arrays, {} expected", arrays.len(), 5 * h.curves.len())));
        }
        let get = |k: String| arrays.get(&k).ok_or_else(|| rules(format!("plan.npz has no array {k:?}")));
        let mut channels = Vec::new();
        for (i, c) in h.curves.iter().enumerate() {
            let m = c.n_keys;
            let ticks_a = get(format!("c{i}_ticks"))?;
            let (fa, va, la, ra) = (
                get(format!("c{i}_frames"))?,
                get(format!("c{i}_values"))?,
                get(format!("c{i}_hl"))?,
                get(format!("c{i}_hr"))?,
            );
            if ticks_a.shape != [m] || fa.shape != [m] || va.shape != [m] || la.shape != [m, 2] || ra.shape != [m, 2] {
                return Err(rules(format!("curve {i}: array shapes do not match n_keys {m}")));
            }
            let pair = |v: Vec<f64>| -> Vec<[f64; 2]> { v.chunks(2).map(|p| [p[0], p[1]]).collect() };
            let ticks: Vec<usize> = ticks_a
                .i64s()?
                .into_iter()
                .map(|t| usize::try_from(t).map_err(|_| rules(format!("curve {i}: negative tick"))))
                .collect::<Result<_>>()?;
            channels.push(ChannelCurve {
                ticks,
                frames: fa.f64s()?,
                values: va.f64s()?,
                hl: pair(la.f64s()?),
                hr: pair(ra.f64s()?),
            });
        }
        let p = AdaptivePlan {
            name: h.name,
            scene: h.scene,
            curves: h.curves,
            markers: h.markers,
            props: h.props,
            report: h.report,
            n_ticks: h.n_ticks,
            pinned_ticks: h.pinned_ticks,
            channels,
        };
        p.validate()?;
        Ok(p)
    }
}

fn status_of(ok: bool) -> Status {
    if ok { Status::Pass } else { Status::Fail }
}

/// Compare what Blender holds after writing an adaptive plan with the plan (gates `W01`-`W13`).
///
/// Per curve the glue reads back `c<i>_co`, `c<i>_interp`, `c<i>_hl`, `c<i>_hr`, `c<i>_hlt`, `c<i>_hrt`. A group that
/// compared fewer items than it should is a `FAIL`; a group with nothing to compare is `NOTM`.
pub fn verify_adaptive(
    plan: &AdaptivePlan,
    rb: &Readback,
    arrays: &BTreeMap<String, NpyArray>,
    inputs: BTreeMap<String, String>,
) -> Result<GateDoc> {
    let nc = plan.curves.len();
    let mut gates = Vec::new();
    let found = plan.curves.iter().zip(&rb.curves).filter(|(p, r)| p.path == r.path && p.index == r.index).count();
    gates.push(
        Gate::new("W01", "curves present in plan order", status_of(found == nc && rb.curves.len() == nc))
            .rule("every planned curve exists once, in plan order, and Blender has no other curve")
            .with("compared", json!(found))
            .with("total", json!(nc))
            .with("extra_curves", json!(rb.curves.len().saturating_sub(nc))),
    );
    let counts_ok = plan.curves.iter().zip(&rb.curves).filter(|(p, r)| r.n_keys == p.n_keys).count();
    gates.push(
        Gate::new("W02", "key count survives update()", status_of(counts_ok == nc && rb.curves.len() == nc))
            .rule("update() may sort but must not delete or merge keys: every curve holds its own planned key count")
            .with("compared", json!(counts_ok))
            .with("total", json!(nc))
            .with("planned_keys", json!(plan.channels.iter().map(|c| c.ticks.len()).sum::<usize>())),
    );
    let total_keys: usize = plan.channels.iter().map(|c| c.ticks.len()).sum();
    let ip = EnumProp::Interpolation;
    let ht = EnumProp::HandleType;
    let want_ip = ip.value_of("BEZIER").map_err(|e| IoError::core(Stage::Rules, e))?;
    let want_ht = ht.value_of("FREE").map_err(|e| IoError::core(Stage::Rules, e))?;
    let (mut cmp_keys, mut cmp_h, mut cmp_enum, mut cmp_ht, mut pin_found) = (0usize, 0usize, 0usize, 0usize, 0usize);
    let (mut max_df, mut max_dv, mut max_dh) = (0.0f64, 0.0f64, 0.0f64);
    let (mut bad_ip, mut bad_ht) = (0usize, 0usize);
    let mut missing = Vec::new();
    let pin_total = nc * plan.pinned_ticks.len();
    for (i, (p, ch)) in plan.curves.iter().zip(&plan.channels).enumerate() {
        let r = rb.curves.get(i);
        let m = ch.ticks.len();
        if !r.is_some_and(|r| r.path == p.path && r.index == p.index && r.n_keys == m) {
            continue;
        }
        let names = ["co", "interp", "hl", "hr", "hlt", "hrt"].map(|s| format!("c{i}_{s}"));
        let (Some(co), Some(ipa), Some(hl), Some(hr), Some(hlt), Some(hrt)) = (
            arrays.get(&names[0]),
            arrays.get(&names[1]),
            arrays.get(&names[2]),
            arrays.get(&names[3]),
            arrays.get(&names[4]),
            arrays.get(&names[5]),
        ) else {
            missing.push(i);
            continue;
        };
        let (co, hl, hr) = (read_f32s(co, &names[0])?, read_f32s(hl, &names[2])?, read_f32s(hr, &names[3])?);
        let (ipv, hltv, hrtv) = (read_u8s(ipa, &names[1])?, read_u8s(hlt, &names[4])?, read_u8s(hrt, &names[5])?);
        if co.len() != 2 * m
            || hl.len() != 2 * m
            || hr.len() != 2 * m
            || ipv.len() != m
            || hltv.len() != m
            || hrtv.len() != m
        {
            missing.push(i);
            continue;
        }
        if ip.verify_readback(&vec![want_ip; m], &ipv).is_err() {
            bad_ip += 1;
        }
        cmp_enum += 1;
        if ht.verify_readback(&vec![want_ht; m], &hltv).is_err()
            || ht.verify_readback(&vec![want_ht; m], &hrtv).is_err()
        {
            bad_ht += 1;
        }
        cmp_ht += 1;
        for k in 0..m {
            max_df = nan_max(max_df, (f64::from(co[2 * k]) - f64::from(ch.frames[k] as f32)).abs());
            max_dv = nan_max(max_dv, (f64::from(co[2 * k + 1]) - f64::from(ch.values[k] as f32)).abs());
            for a in 0..2 {
                max_dh = nan_max(max_dh, (f64::from(hl[2 * k + a]) - f64::from(ch.hl[k][a] as f32)).abs());
                max_dh = nan_max(max_dh, (f64::from(hr[2 * k + a]) - f64::from(ch.hr[k][a] as f32)).abs());
            }
        }
        cmp_keys += m;
        cmp_h += m;
        let frames_rb: BTreeSet<u32> = (0..m).map(|k| co[2 * k].to_bits()).collect();
        for &pt in &plan.pinned_ticks {
            if let Ok(pos) = ch.ticks.binary_search(&pt)
                && frames_rb.contains(&(ch.frames[pos] as f32).to_bits())
            {
                pin_found += 1;
            }
        }
    }
    gates.push(
        Gate::new(
            "W03",
            "key frames equal float32(plan)",
            if cmp_keys == 0 { Status::Notm } else { status_of(cmp_keys == total_keys && max_df == 0.0) },
        )
        .rule("Blender holds exactly the float32 of every planned frame, per curve")
        .with("compared", json!(cmp_keys))
        .with("total", json!(total_keys))
        .with("max_abs_diff_frames", if cmp_keys == 0 { Value::Null } else { json!(max_df) })
        .with("non_finite_readback", json!(max_df.is_nan()))
        .with("curves_without_arrays", json!(missing)),
    );
    gates.push(
        Gate::new(
            "W04",
            "key values equal float32(plan)",
            if cmp_keys == 0 { Status::Notm } else { status_of(cmp_keys == total_keys && max_dv == 0.0) },
        )
        .rule("Blender holds exactly the float32 of every planned value")
        .with("compared", json!(cmp_keys))
        .with("total", json!(total_keys))
        .with("max_abs_diff", if cmp_keys == 0 { Value::Null } else { json!(max_dv) })
        .with("non_finite_readback", json!(max_dv.is_nan())),
    );
    gates.push(
        Gate::new(
            "W05",
            "interpolation enum read back",
            if cmp_enum == 0 { Status::Notm } else { status_of(cmp_enum == nc && bad_ip == 0) },
        )
        .rule("every key of every curve reads back BEZIER (table value)")
        .with("compared", json!(cmp_enum))
        .with("total", json!(nc))
        .with("curves_with_wrong_values", json!(bad_ip)),
    );
    gates.push(gate_enum_tables(rb));
    gates.push(gate_scene(&plan.scene, rb));
    gates.push(gate_markers(&plan.markers, rb));
    let (fr, fam) = plan.f32_stats();
    gates.push(
        Gate::new("W09", "float32 storage cost", Status::Info)
            .with("frame_max_abs_frames", json!(fr))
            .with("value_max_abs", json!(fam))
            .with("compared", json!(total_keys))
            .with("total", json!(total_keys)),
    );
    gates.push(gate_write_order(rb));
    gates.push(
        Gate::new("W11", "handle type FREE read back", if cmp_ht == 0 { Status::Notm } else { status_of(cmp_ht == nc && bad_ht == 0) })
            .rule("every left and right handle of every key reads back FREE: update() recomputes AUTO and AUTO_CLAMPED handles")
            .with("compared", json!(cmp_ht))
            .with("total", json!(nc))
            .with("curves_with_wrong_types", json!(bad_ht)),
    );
    gates.push(
        Gate::new(
            "W12",
            "handle coordinates equal float32(plan)",
            if cmp_h == 0 { Status::Notm } else { status_of(cmp_h == total_keys && max_dh == 0.0) },
        )
        .rule("both handles of every key hold exactly the float32 of the planned coordinates (delta == 0.0)")
        .with("compared", json!(cmp_h))
        .with("total", json!(total_keys))
        .with("max_abs_diff", if cmp_h == 0 { Value::Null } else { json!(max_dh) })
        .with("non_finite_readback", json!(max_dh.is_nan())),
    );
    gates.push(
        Gate::new(
            "W13",
            "pinned ticks keyed in every curve",
            if cmp_keys == 0 { Status::Notm } else { status_of(pin_found == pin_total) },
        )
        .rule("the contact, event, foot edge and end ticks hold a key in every curve of Blender")
        .with("compared", json!(pin_found))
        .with("total", json!(pin_total))
        .with("pinned_ticks", json!(plan.pinned_ticks.len())),
    );
    let doc = GateDoc {
        tool: "mjbx-blender verify-apply".into(),
        tool_version: env!("CARGO_PKG_VERSION").into(),
        inputs,
        gates,
    };
    doc.validate()?;
    Ok(doc)
}
