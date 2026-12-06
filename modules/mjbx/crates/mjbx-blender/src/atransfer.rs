//! `check-adaptive`: transfer gates of the adaptive (sparse) mode (package D7).
//!
//! The dense gates (`DT01`-`DT03`, `transfer.rs`) keep their rule: `WARN` above 0.02 mm, `FAIL` above 1 mm. A sparse
//! curve is accurate to its tolerance, not to float32, so the same `WARN` would be permanent. The adaptive mode has
//! no `WARN` at all, and it judges what is rendered:
//!
//! | gate | what | `PASS` | `FAIL` | `NOTM` |
//! | --- | --- | --- | --- | --- |
//! | `AT01` | every render frame (a tick on a whole scene frame), every object | max <= 1 mm | max > 1 mm | not all measured, non-finite, no frame grid, stride, tick count or frame set not the plan's |
//! | `AT02` | the pinned ticks (contact, events, foot edges, ends) | max <= 1 mm, every expected event tick pinned | max > 1 mm, or an expected event tick not pinned | not all measured, events not available (`WARN` instead with `--allow-unknown-contacts`) |
//! | `MB01` | the shutter samples of every render frame, when the scene has motion blur | max <= 1 mm | max > 1 mm | blur state unknown or unusable, fewer samples than the plan needs |
//! | `AT03` | every tick (information; the dense mode's `DT01` slice) | - | - | - |
//!
//! `SKIP` is only for what provably does not apply: motion blur read as off, or a clip that has no contact source
//! and says its foot flags were measured. A measurement that was not made is `NOTM`, never `PASS`.
//!
//! Reference of a shutter sample between two clip ticks: the dense clip interpolated linearly (hinges, root
//! position) and normalised linearly (root quaternion), which is what the dense mode keys. MuJoCo defines no state
//! between two ticks [T].

use std::collections::BTreeMap;

use mjbx_io::error::{IoError, Result, Stage};
use mjbx_io::gate::{Gate, GateDoc, Status};
use mjbx_io::npy::NpyArray;
use serde::Deserialize;
use serde_json::{Value, json};

use crate::transfer::{parse_names, parse_pos};

/// A world error above this many millimetres is a `FAIL` on every adaptive gate.
// threshold-source: M (1 mm world-space acceptance bound across AT01, AT02, and MB01)
pub const ADAPTIVE_FAIL_MM: f64 = 1.0;
/// Threshold text recorded on the gates.
pub const ADAPTIVE_THRESHOLD_TEXT: &str = "<= 1.0 mm (FAIL > 1.0 mm; no WARN band)";
/// Most shutter samples per render frame.
pub const MAX_SHUTTER_STEPS: u32 = 512;
/// Longest shutter, in frames.
pub const MAX_SHUTTER_FRAMES: f64 = 8.0;

fn rules(msg: impl Into<String>) -> IoError {
    IoError::data(Stage::Rules, msg)
}

fn structure(msg: impl Into<String>) -> IoError {
    IoError::data(Stage::Structure, msg)
}

/// Named arrays of an `.npz`.
pub type Archive = BTreeMap<String, NpyArray>;

/// Object names, sample count, positions and sample frames of a shutter archive.
type ShutterTable = (Vec<String>, usize, Vec<f64>, Vec<f64>);

/// The motion blur state read from the scene (`mb.json`). A field that was not read is `null`/absent.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MotionBlurState {
    /// `scene.render.use_motion_blur`; `None` when it could not be read.
    #[serde(default)]
    pub use_motion_blur: Option<bool>,
    /// Shutter length in frames.
    #[serde(default)]
    pub shutter: Option<f64>,
    /// `START`, `CENTER` or `END`.
    #[serde(default)]
    pub position: Option<String>,
    /// Samples per render frame.
    #[serde(default)]
    pub steps: Option<u32>,
    /// Render engine, informational.
    #[serde(default)]
    pub engine: Option<String>,
    /// Where the state came from (`input` for settings given by the caller, `scene`), informational.
    #[serde(default)]
    pub source: Option<String>,
}

/// Fewest shutter samples per render frame that still look between the clip ticks: one every half tick over the
/// shutter window, both ends included. Fewer is `NOTM` on `MB01`: a handful of samples on whole ticks cannot see
/// what a cubic does between two keys.
pub fn min_shutter_steps(shutter: f64, ticks_per_frame: usize) -> u32 {
    let per_window = (2.0 * shutter * ticks_per_frame as f64).ceil();
    (per_window.max(2.0) as u32).saturating_add(1)
}

/// Sample times (scene frames) of the shutter, or the reason they cannot be defined.
///
/// For every render frame `f` in `frame_start..=frame_end` and `j` in `0..steps`: evenly spaced over the shutter
/// window (`START`: `[f, f + S]`, `CENTER`: `[f - S/2, f + S/2]`, `END`: `[f - S, f]`), both ends included; one step
/// is the window centre. Times outside the clip are kept (the curves hold their end values there).
pub fn shutter_times(frame_start: i64, frame_end: i64, mb: &MotionBlurState) -> std::result::Result<Vec<f64>, String> {
    if frame_end < frame_start {
        return Err("frame_end is before frame_start".into());
    }
    let s = mb.shutter.ok_or("the shutter length was not read")?;
    if !s.is_finite() || s <= 0.0 || s > MAX_SHUTTER_FRAMES {
        return Err(format!("the shutter length {s} is not in (0, {MAX_SHUTTER_FRAMES}] frames"));
    }
    let steps = mb.steps.ok_or("the number of shutter samples was not read")?;
    if steps == 0 || steps > MAX_SHUTTER_STEPS {
        return Err(format!("{steps} shutter samples; 1..={MAX_SHUTTER_STEPS} are supported"));
    }
    let pos = mb.position.as_deref().ok_or("the shutter position was not read")?;
    let (lo, hi) = match pos {
        "START" => (0.0, s),
        "CENTER" => (-s / 2.0, s / 2.0),
        "END" => (-s, 0.0),
        other => return Err(format!("shutter position {other:?} is not START, CENTER or END")),
    };
    let mut out = Vec::new();
    for f in frame_start..=frame_end {
        for j in 0..steps {
            let u = if steps == 1 { 0.5 } else { f64::from(j) / f64::from(steps - 1) };
            out.push(f as f64 + lo + (hi - lo) * u);
        }
    }
    Ok(out)
}

/// `PASS`, `FAIL` or `NOTM`: never `WARN`.
pub fn classify_adaptive(max_mm: Option<f64>, compared: usize, total: usize) -> Status {
    if total == 0 || compared != total {
        return Status::Notm;
    }
    match max_mm {
        Some(v) if !v.is_finite() || v < 0.0 => Status::Notm,
        Some(v) if v > ADAPTIVE_FAIL_MM => Status::Fail,
        Some(_) => Status::Pass,
        None => Status::Notm,
    }
}

/// Error statistics of one slice.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Slice {
    /// Largest error, mm.
    pub max_mm: Option<f64>,
    /// Mean error, mm.
    pub mean_mm: Option<f64>,
    /// Pairs compared.
    pub compared: usize,
    /// Pairs expected.
    pub total: usize,
}

struct Acc {
    max: f64,
    sum: f64,
    n: usize,
    total: usize,
}

impl Acc {
    fn new(total: usize) -> Acc {
        Acc { max: 0.0, sum: 0.0, n: 0, total }
    }
    fn push(&mut self, e: f64) {
        if self.n == 0 || e > self.max {
            self.max = e;
        }
        self.sum += e;
        self.n += 1;
    }
    fn done(self) -> Slice {
        if self.n == 0 {
            Slice { max_mm: None, mean_mm: None, compared: 0, total: self.total }
        } else {
            Slice {
                max_mm: Some(self.max),
                mean_mm: Some(self.sum / self.n as f64),
                compared: self.n,
                total: self.total,
            }
        }
    }
}

fn err_mm(b: &[f64], t: &[f64], at: usize) -> f64 {
    let (dx, dy, dz) = (b[at] - t[at], b[at + 1] - t[at + 1], b[at + 2] - t[at + 2]);
    (dx * dx + dy * dy + dz * dz).sqrt() * 1000.0
}

/// Everything `check-adaptive` reads.
pub struct AdaptiveInput<'a> {
    /// Blender positions at every clip tick (`names`, `pos`).
    pub blender: &'a BTreeMap<String, NpyArray>,
    /// Truth positions at every clip tick.
    pub truth: &'a BTreeMap<String, NpyArray>,
    /// Ticks per scene frame as the caller states it, `None` when the ticks are not on a whole-tick frame grid.
    pub stride: Option<usize>,
    /// What the plan says about its own tick grid.
    pub plan: PlanGrid,
    /// The event ticks the clip expects to be pinned.
    pub events: EventTicks,
    /// Pinned ticks of the plan.
    pub pinned: &'a [usize],
    /// How many pinned ticks came from a contact, an event or a foot flag edge.
    pub contact_pins: usize,
    /// `false` when the clip's foot flags were never measured.
    pub foot_flags_known: bool,
    /// Accept a clip without any contact source as `SKIP` instead of `NOTM`.
    pub allow_unknown_contacts: bool,
    /// Scene frame range.
    pub frame_range: (i64, i64),
    /// The motion blur state; `None` when it was not read at all.
    pub motion_blur: Option<MotionBlurState>,
    /// The blur the plan was made for (`"on"` or `"off"`, `plan --blur-declared`); `None` when the plan does not say.
    pub plan_blur: Option<String>,
    /// Interior probe points per tick interval the reducer bounded (`0`: the error between ticks is not bounded).
    pub plan_subticks: usize,
    /// Blender and truth positions at the shutter samples (`names`, `pos`, `frames`); `None` when not measured.
    pub shutter: Option<(&'a Archive, &'a Archive)>,
}

/// The tick grid of a plan: what `AT01` checks the measurement against.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlanGrid {
    /// Ticks of the dense clip.
    pub n_ticks: usize,
    /// Scene frames per tick (`(last key frame - first key frame) / (n - 1)`).
    pub frames_per_tick: f64,
    /// First scene frame.
    pub frame_start: i64,
    /// Last scene frame.
    pub frame_end: i64,
}

impl PlanGrid {
    /// Ticks per scene frame when that is a whole number.
    pub fn ticks_per_frame(&self) -> Option<usize> {
        if !self.frames_per_tick.is_finite() || self.frames_per_tick <= 0.0 {
            return None;
        }
        let r = 1.0 / self.frames_per_tick;
        let k = r.round();
        (k >= 1.0 && (r - k).abs() < 1e-9).then_some(k as usize)
    }
}

/// The event ticks the clip says must hold a key.
#[derive(Clone, Debug, PartialEq)]
pub enum EventTicks {
    /// The clip was imported without its events, or no clip was given: nothing is known about the hits.
    Unknown(String),
    /// The ticks of the contact frame and of every clip event (may be empty: the clip lists none).
    Known(Vec<usize>),
}

fn shutter_archive(a: &Archive, label: &str) -> Result<ShutterTable> {
    for key in a.keys() {
        if !["names", "pos", "frames"].contains(&key.as_str()) {
            return Err(structure(format!("{label}: unexpected array {key:?}, expected names, pos and frames")));
        }
    }
    let names = parse_names(a.get("names").ok_or_else(|| structure(format!("{label}: no names")))?, label)?;
    let pos_a = a.get("pos").ok_or_else(|| structure(format!("{label}: no pos")))?;
    let (s, pos) = parse_pos(pos_a, names.len(), label)?;
    let fr_a = a.get("frames").ok_or_else(|| structure(format!("{label}: no frames")))?;
    let frames = fr_a.f64s().map_err(|e| structure(format!("{label}.frames: {}", e.msg)))?;
    if fr_a.shape != [s] || frames.len() != s {
        return Err(structure(format!("{label}.frames: shape {:?} for {s} samples", fr_a.shape)));
    }
    Ok((names, s, pos, frames))
}

/// The gates `AT01`-`AT03` and `MB01`.
pub fn evaluate_adaptive(inp: &AdaptiveInput, inputs: BTreeMap<String, String>) -> Result<GateDoc> {
    let (bn_a, bp_a) = extract_pair_frames(inp.blender, "blender")?;
    let (tn_a, tp_a) = extract_pair_frames(inp.truth, "truth")?;
    let (bn, tn) = (parse_names(bn_a, "blender")?, parse_names(tn_a, "truth")?);
    if bn.is_empty() || bn != tn {
        return Err(IoError::data(Stage::Cross, "blender and truth object names are empty or do not match"));
    }
    let k = bn.len();
    let (n, bpos) = parse_pos(bp_a, k, "blender")?;
    let (tn_ticks, tpos) = parse_pos(tp_a, k, "truth")?;
    if n != tn_ticks {
        return Err(IoError::data(Stage::Cross, format!("blender has {n} ticks, truth {tn_ticks}")));
    }
    let mut all = Acc::new(n * k);
    let st = inp.stride.unwrap_or(0);
    let mut render = Acc::new(if st >= 1 { (n - 1) / st * k + k } else { 0 });
    let mut pin = Acc::new(inp.pinned.len() * k);
    // the scene frame of every tick as Blender was asked for it: the optional `frames` array of the archives
    let recorded = |a: &Archive, label: &str| -> Result<Option<Vec<f64>>> {
        match a.get("frames") {
            None => Ok(None),
            Some(f) => {
                let v = f.f64s().map_err(|e| structure(format!("{label}.frames: {}", e.msg)))?;
                if f.shape != [n] {
                    return Err(structure(format!("{label}.frames: shape {:?} for {n} ticks", f.shape)));
                }
                Ok(Some(v))
            }
        }
    };
    let tick_frames = recorded(inp.blender, "blender")?;
    if let Some(tf) = recorded(inp.truth, "truth")?
        && tick_frames.as_ref() != Some(&tf)
    {
        return Err(IoError::data(Stage::Cross, "blender and truth archives record different tick frames"));
    }
    let render_ticks: Vec<usize> = if st >= 1 { (0..n).step_by(st).collect() } else { vec![] };
    let pinned: std::collections::BTreeSet<usize> = inp.pinned.iter().copied().collect();
    if let Some(&bad) = pinned.iter().find(|&&p| p >= n) {
        return Err(rules(format!("pinned tick {bad} is outside the {n} ticks of the clip")));
    }
    for t in 0..n {
        for o in 0..k {
            let e = err_mm(&bpos, &tpos, (t * k + o) * 3);
            if !e.is_finite() {
                return Err(rules(format!("non-finite position error at tick {t}, object {o}")));
            }
            all.push(e);
            if st >= 1 && t % st == 0 {
                render.push(e);
            }
            if pinned.contains(&t) {
                pin.push(e);
            }
        }
    }
    let (all, render, pin) = (all.done(), render.done(), pin.done());
    let mut gates = Vec::new();
    let fill = |g: Gate, s: &Slice| -> Gate {
        g.rule(ADAPTIVE_THRESHOLD_TEXT)
            .with("compared", json!(s.compared))
            .with("total", json!(s.total))
            .with("mean_mm", s.mean_mm.map_or(Value::Null, |m| json!(m)))
            .with("unit", json!("mm"))
            .with("fail_mm", json!(ADAPTIVE_FAIL_MM))
    };
    // AT01: every render frame
    let at01 = "render frame max error (mm)";
    let grid_problem: Option<String> = if inp.stride.is_none() {
        Some("the clip ticks are not on a whole-tick scene frame grid: render frames were not measured".into())
    } else if n != inp.plan.n_ticks {
        Some(format!("the blender archive holds {n} ticks, the plan {}: not the plan's tick set", inp.plan.n_ticks))
    } else if inp.plan.ticks_per_frame() != inp.stride {
        Some(format!(
            "the stride {:?} is not the plan's ({:?} ticks per scene frame)",
            inp.stride,
            inp.plan.ticks_per_frame()
        ))
    } else if inp.plan.frame_end != inp.plan.frame_start + ((n - 1) as f64 * inp.plan.frames_per_tick).ceil() as i64 {
        Some("the plan's frame range is not the one its tick grid ends on".into())
    } else {
        match &tick_frames {
            None => Some("the scene frame of every tick was not recorded: the render frame set is unverified".into()),
            Some(fr) => {
                let want = |t: usize| inp.plan.frame_start as f64 + t as f64 * inp.plan.frames_per_tick;
                if fr.len() != n {
                    Some(format!("{} recorded tick frames for {n} ticks", fr.len()))
                } else {
                    (0..n).find(|&t| !(fr[t] - want(t)).is_finite() || (fr[t] - want(t)).abs() > 1e-6).map(|t| {
                        format!("tick {t} was measured at scene frame {}, the plan has it at {}", fr[t], want(t))
                    })
                }
            }
        }
    };
    let g01 = if let Some(why) = grid_problem {
        Gate::new("AT01", at01, Status::Notm)
            .rule(ADAPTIVE_THRESHOLD_TEXT)
            .with("reason", json!(why))
            .with("plan_ticks", json!(inp.plan.n_ticks))
    } else {
        let status = classify_adaptive(render.max_mm, render.compared, render.total);
        let g = match render.max_mm {
            Some(v) => Gate::measured("AT01", at01, status, v),
            None => Gate::new("AT01", at01, status),
        };
        fill(g, &render)
            .with("stride", json!(st))
            .with("render_frames", json!(render_ticks.len()))
            .with("plan_ticks", json!(inp.plan.n_ticks))
    };
    gates.push(g01);
    // AT02: pinned ticks
    let at02 = "pinned tick max error (mm)";
    let expected: Option<&Vec<usize>> = match &inp.events {
        EventTicks::Known(v) => Some(v),
        EventTicks::Unknown(_) => None,
    };
    let missing: Vec<usize> = expected.map_or(vec![], |v| v.iter().copied().filter(|t| !pinned.contains(t)).collect());
    let measured_pin = |g: Gate| -> Gate {
        match pin.max_mm {
            Some(v) => Gate::measured("AT02", at02, g.status, v),
            None => g,
        }
    };
    let incomplete = |why: String| -> Gate {
        let (status, tail) = if inp.allow_unknown_contacts {
            (Status::Warn, " (accepted by --allow-unknown-contacts: the hits are NOT pinned and were not checked)")
        } else {
            (Status::Notm, "")
        };
        let g = measured_pin(Gate::new("AT02", at02, status)).rule(ADAPTIVE_THRESHOLD_TEXT);
        g.with("reason", json!(format!("{why}{tail}")))
            .with("foot_flags_known", json!(inp.foot_flags_known))
            .with("hits_pinned", json!(false))
            .with("end_ticks_max_mm", pin.max_mm.map_or(Value::Null, |m| json!(m)))
    };
    let g02 = if !missing.is_empty() {
        Gate::new("AT02", at02, Status::Fail)
            .rule(ADAPTIVE_THRESHOLD_TEXT)
            .with(
                "reason",
                json!(format!(
                    "{} expected event tick(s) are not pinned: {:?}",
                    missing.len(),
                    &missing[..missing.len().min(16)]
                )),
            )
            .with("missing_event_ticks", json!(missing))
    } else if let EventTicks::Unknown(why) = &inp.events {
        incomplete(format!("the clip's events are not available: {why}"))
    } else if inp.contact_pins == 0 && expected.is_some_and(Vec::is_empty) {
        if inp.foot_flags_known {
            Gate::new("AT02", at02, Status::Skip)
                .rule(ADAPTIVE_THRESHOLD_TEXT)
                .with("reason", json!("the clip lists no contact frame, event or foot flag edge to pin"))
                .with("foot_flags_known", json!(true))
                .with("end_ticks_max_mm", pin.max_mm.map_or(Value::Null, |m| json!(m)))
        } else {
            incomplete("the clip lists no event and its foot flags were never measured".into())
        }
    } else {
        let status = classify_adaptive(pin.max_mm, pin.compared, pin.total);
        let g = match pin.max_mm {
            Some(v) => Gate::measured("AT02", at02, status, v),
            None => Gate::new("AT02", at02, status),
        };
        fill(g, &pin)
            .with("pinned_ticks", json!(pinned.len()))
            .with("contact_pins", json!(inp.contact_pins))
            .with("expected_event_ticks", json!(expected.map_or(0, Vec::len)))
            .with("foot_flags_known", json!(inp.foot_flags_known))
    };
    gates.push(g02);
    // AT03: every tick, information
    let g03 = match all.max_mm {
        Some(v) => Gate::measured("AT03", "all ticks max error (mm)", Status::Info, v),
        None => Gate::new("AT03", "all ticks max error (mm)", Status::Notm),
    }
    .with("compared", json!(all.compared))
    .with("total", json!(all.total))
    .with("mean_mm", all.mean_mm.map_or(Value::Null, |m| json!(m)))
    .with(
        "note",
        json!("information only: the adaptive mode is judged on render frames (AT01) and shutter samples (MB01)"),
    );
    gates.push(g03);
    gates.push(motion_blur_gate(inp, k, &bn)?);
    let doc = GateDoc {
        tool: "mjbx-blender check-adaptive".into(),
        tool_version: env!("CARGO_PKG_VERSION").into(),
        inputs,
        gates,
    };
    doc.validate()?;
    Ok(doc)
}

fn motion_blur_gate(inp: &AdaptiveInput, k: usize, names: &[String]) -> Result<Gate> {
    let name = "shutter sample max error (mm)";
    let notm =
        |why: String| Gate::new("MB01", name, Status::Notm).rule(ADAPTIVE_THRESHOLD_TEXT).with("reason", json!(why));
    let Some(mb) = &inp.motion_blur else {
        return Ok(notm("the scene's motion blur state was not read".into()));
    };
    match mb.use_motion_blur {
        None => return Ok(notm("use_motion_blur could not be read from the scene".into())),
        Some(false) => {
            // not measured, said so: the caller stated blur off, nothing here read the render scene
            return Ok(Gate::new("MB01", name, Status::Skip)
                .rule(ADAPTIVE_THRESHOLD_TEXT)
                .with("reason", json!("the caller stated use_motion_blur = false (not read from the render scene)"))
                .with("state_source", json!(mb.source))
                .with("plan_blur", json!(inp.plan_blur))
                .with("plan_subticks", json!(inp.plan_subticks))
                .with("engine", json!(mb.engine)));
        }
        Some(true) => {}
    }
    // blur is on: the plan must have been made for it
    if inp.plan_blur.as_deref() != Some("on") {
        return Ok(notm(format!(
            "the scene has motion blur but the plan was made declaring blur {}: its assumption does not cover this render",
            inp.plan_blur.as_deref().map_or("unstated".to_string(), |b| format!("{b:?}"))
        ))
        .with("plan_blur", json!(inp.plan_blur))
        .with("plan_subticks", json!(inp.plan_subticks)));
    }
    if inp.plan_subticks == 0 {
        return Ok(notm("the plan was reduced without the between-tick bound (blur subsamples 0)".into())
            .with("plan_blur", json!(inp.plan_blur))
            .with("plan_subticks", json!(inp.plan_subticks)));
    }
    let Some(tpf) = inp.stride else {
        return Ok(notm("the clip ticks are not on a whole-tick frame grid: the sample density cannot be set".into()));
    };
    if let (Some(s), Some(steps)) = (mb.shutter, mb.steps)
        && s.is_finite()
        && s > 0.0
    {
        let need = min_shutter_steps(s, tpf);
        if steps < need {
            return Ok(notm(format!(
                "{steps} samples per frame measured; a shutter of {s} frames at {tpf} ticks per frame needs at least {need} (one every half tick)"
            ))
            .with("min_steps", json!(need)));
        }
    }
    let times = match shutter_times(inp.frame_range.0, inp.frame_range.1, mb) {
        Ok(t) => t,
        Err(why) => return Ok(notm(why)),
    };
    let Some((b, t)) = inp.shutter else {
        return Ok(notm("motion blur is on but the shutter samples were not measured".into()));
    };
    let (bn, bs, bpos, bfr) = shutter_archive(b, "blender shutter")?;
    let (tn, ts, tpos, tfr) = shutter_archive(t, "truth shutter")?;
    if bn != names || tn != names {
        return Err(IoError::data(Stage::Cross, "shutter archives: object names differ from the transfer archives"));
    }
    if bs != ts || bfr != tfr {
        return Err(IoError::data(Stage::Cross, "shutter archives: blender and truth sample counts or times differ"));
    }
    // the times Blender was asked for must be the ones this gate defines: a shorter or shifted list is not "all"
    let times_ok = bfr.len() == times.len() && bfr.iter().zip(&times).all(|(a, b)| a.to_bits() == b.to_bits());
    if !times_ok {
        return Ok(notm(format!(
            "the measured shutter times ({} samples) are not the {} the scene defines",
            bfr.len(),
            times.len()
        )));
    }
    let mut acc = Acc::new(times.len() * k);
    for s in 0..bs {
        for o in 0..k {
            let e = err_mm(&bpos, &tpos, (s * k + o) * 3);
            if !e.is_finite() {
                return Err(rules(format!("non-finite shutter error at sample {s}, object {o}")));
            }
            acc.push(e);
        }
    }
    let sl = acc.done();
    let status = classify_adaptive(sl.max_mm, sl.compared, sl.total);
    let g = match sl.max_mm {
        Some(v) => Gate::measured("MB01", name, status, v),
        None => Gate::new("MB01", name, status),
    };
    Ok(g.rule(ADAPTIVE_THRESHOLD_TEXT)
        .with("compared", json!(sl.compared))
        .with("total", json!(sl.total))
        .with("mean_mm", sl.mean_mm.map_or(Value::Null, |m| json!(m)))
        .with("shutter", json!(mb.shutter))
        .with("position", json!(mb.position))
        .with("steps", json!(mb.steps))
        .with("min_steps", json!(mb.shutter.map(|s| min_shutter_steps(s, tpf))))
        .with("samples", json!(times.len()))
        .with("state_source", json!(mb.source))
        .with("plan_blur", json!(inp.plan_blur))
        .with("plan_subticks", json!(inp.plan_subticks))
        .with("fail_mm", json!(ADAPTIVE_FAIL_MM)))
}

/// `names`, `pos` and an optional `frames` of a tick archive.
fn extract_pair_frames<'a>(a: &'a Archive, label: &str) -> Result<(&'a NpyArray, &'a NpyArray)> {
    for key in a.keys() {
        if !["names", "pos", "frames"].contains(&key.as_str()) {
            return Err(structure(format!(
                "{label}: unexpected array {key:?}, expected names, pos and optional frames"
            )));
        }
    }
    let names = a.get("names").ok_or_else(|| structure(format!("{label}: missing required array \"names\"")))?;
    let pos = a.get("pos").ok_or_else(|| structure(format!("{label}: missing required array \"pos\"")))?;
    Ok((names, pos))
}

/// The ticks a clip says must hold a key because of a hit: its contact frame and every event. Computed from the
/// stored `frame_sub` (the 600 Hz sample at or before the event), not from the plan's pins, so a plan that lost
/// one is caught. A clip imported without its events is `Unknown`: "no events" is not "no hits".
pub fn expected_event_ticks(cf: &mjbx_io::clipfile::ClipFile) -> EventTicks {
    let c = &cf.clip;
    let imp = cf.meta_extra.get("import");
    if imp.and_then(|i| i.get("source")).and_then(Value::as_str) == Some("match-rec")
        && imp.and_then(|i| i.get("events")).and_then(Value::as_str) != Some("imported")
    {
        return EventTicks::Unknown("the clip was imported without events.json (import-rec --events)".into());
    }
    let unattributed = imp.and_then(|i| i.get("events_unattributed")).and_then(Value::as_u64).unwrap_or(0);
    if unattributed > 0 {
        return EventTicks::Unknown(format!(
            "{unattributed} event(s) of events.json name no player (neither the oyuncu field nor the id): they may be hits of this player"
        ));
    }
    let n = c.n();
    let mut v = Vec::new();
    if c.contact_frame >= 0 && (c.contact_frame as usize) < n {
        v.push(c.contact_frame as usize);
    }
    for e in &c.events {
        // the 600 Hz sample -> the clip tick at or before it
        let tick = (e.frame_sub as f64 * c.fps.as_f64() / 600.0 + 1e-9).floor();
        if tick >= 0.0 && (tick as usize) < n {
            v.push(tick as usize);
        }
    }
    v.sort_unstable();
    v.dedup();
    EventTicks::Known(v)
}
