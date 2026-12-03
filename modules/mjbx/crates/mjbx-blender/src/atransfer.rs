//! `check-adaptive`: transfer gates of the adaptive (sparse) mode (package D7).
//!
//! The dense gates (`DT01`-`DT03`, `transfer.rs`) keep their rule: `WARN` above 0.02 mm, `FAIL` above 1 mm. A sparse
//! curve is accurate to its tolerance, not to float32, so the same `WARN` would be permanent. The adaptive mode has
//! no `WARN` at all, and it judges what is rendered:
//!
//! | gate | what | `PASS` | `FAIL` | `NOTM` |
//! | --- | --- | --- | --- | --- |
//! | `AT01` | every render frame (a tick on a whole scene frame), every object | max <= 1 mm | max > 1 mm | not all measured, non-finite, no frame grid |
//! | `AT02` | the pinned ticks (contact, events, foot edges, ends) | max <= 1 mm | max > 1 mm | not all measured, or no contact source known |
//! | `MB01` | the shutter samples of every render frame, when the scene has motion blur | max <= 1 mm | max > 1 mm | blur state unknown or unusable, samples missing |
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

use crate::transfer::{extract_pair, parse_names, parse_pos};

/// A world error above this many millimetres is a `FAIL` on every adaptive gate.
pub const ADAPTIVE_FAIL_MM: f64 = 1.0;
/// Threshold text recorded on the gates.
pub const ADAPTIVE_THRESHOLD_TEXT: &str = "<= 1.0 mm (FAIL > 1.0 mm; no WARN band)";
/// Most shutter samples per render frame.
pub const MAX_SHUTTER_STEPS: u32 = 64;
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
    /// Ticks per scene frame, `None` when the ticks are not on a whole-tick frame grid.
    pub stride: Option<usize>,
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
    /// Blender and truth positions at the shutter samples (`names`, `pos`, `frames`); `None` when not measured.
    pub shutter: Option<(&'a Archive, &'a Archive)>,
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
    let (bn_a, bp_a) = extract_pair(inp.blender, "blender")?;
    let (tn_a, tp_a) = extract_pair(inp.truth, "truth")?;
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
    let g01 = if inp.stride.is_none() {
        Gate::new("AT01", "render frame max error (mm)", Status::Notm).rule(ADAPTIVE_THRESHOLD_TEXT).with(
            "reason",
            json!("the clip ticks are not on a whole-tick scene frame grid: render frames were not measured"),
        )
    } else {
        let status = classify_adaptive(render.max_mm, render.compared, render.total);
        let g = match render.max_mm {
            Some(v) => Gate::measured("AT01", "render frame max error (mm)", status, v),
            None => Gate::new("AT01", "render frame max error (mm)", status),
        };
        fill(g, &render).with("stride", json!(st))
    };
    gates.push(g01);
    // AT02: pinned ticks
    let has_source = inp.contact_pins > 0;
    let g02 = if !has_source {
        let (status, why) = if inp.foot_flags_known {
            (Status::Skip, "the clip has no contact frame, event or foot flag edge to pin")
        } else if inp.allow_unknown_contacts {
            (
                Status::Skip,
                "the clip has no contact source and its foot flags were never measured (accepted by --allow-unknown-contacts)",
            )
        } else {
            (
                Status::Notm,
                "the clip has no contact source and its foot flags were never measured: contact frames could not be pinned",
            )
        };
        Gate::new("AT02", "pinned tick max error (mm)", status)
            .rule(ADAPTIVE_THRESHOLD_TEXT)
            .with("reason", json!(why))
            .with("foot_flags_known", json!(inp.foot_flags_known))
            .with("end_ticks_max_mm", pin.max_mm.map_or(Value::Null, |m| json!(m)))
    } else {
        let status = classify_adaptive(pin.max_mm, pin.compared, pin.total);
        let g = match pin.max_mm {
            Some(v) => Gate::measured("AT02", "pinned tick max error (mm)", status, v),
            None => Gate::new("AT02", "pinned tick max error (mm)", status),
        };
        fill(g, &pin).with("pinned_ticks", json!(pinned.len())).with("contact_pins", json!(inp.contact_pins))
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
            return Ok(Gate::new("MB01", name, Status::Skip)
                .rule(ADAPTIVE_THRESHOLD_TEXT)
                .with("reason", json!("the scene reports use_motion_blur = false"))
                .with("engine", json!(mb.engine)));
        }
        Some(true) => {}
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
        .with("samples", json!(times.len()))
        .with("fail_mm", json!(ADAPTIVE_FAIL_MM)))
}
