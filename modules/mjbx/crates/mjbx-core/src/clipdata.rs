//! `physanim-clip` rev 2 types (rev 1 is read as a subset).
//!
//! Rev 1 (`physanim/docs/CLIP_FORMAT.md`): `fps`, `t`, `root_pos`, `root_quat` (w x y z), one `q_<joint>`
//! array per hinge, contact frame, site position, two foot flag arrays at the clip's frame rate.
//! Rev 2 adds, all optional so a rev 1 clip is a valid rev 2 input after a version bump:
//! - `t_tick`: per-frame time on the 600 Hz grid (`i64` ticks);
//! - `qvel`: MuJoCo `qvel` per frame, `(n, nv)`;
//! - `contact_flags` + `contact_names`: stance flags at 600 Hz, `(n600, F)`, the `Reference600` layout;
//! - `events`: `[{kind, t_sim, frame_sub}]`, grammar and `frame_sub` rule as in `Reference600`;
//! - `model_digest`, `synthetic`, `sim_time_of_clip_zero_s` (the sim-to-clip offset).
//!
//! This module holds data types and validation only. Reading `.npz` is `mjbx-io` (D2).

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::error::{CoreError, Result};
use crate::quat::{self, Quat};
use crate::time::{self, Fps, RATE_HZ};

/// The `format` string of every clip sidecar.
pub const FORMAT: &str = "physanim-clip";
/// Revision 1: the engine's current format.
pub const REV_1: u32 = 1;
/// Revision 2: the format `mjbx` writes.
pub const REV_2: u32 = 2;
/// Tolerance of `|q| - 1` for a root quaternion (`Reference600` uses the same).
// threshold-source: M (Reference600 unit-quaternion norm tolerance)
pub const UNIT_TOL: f64 = 1e-6;
/// Allowed deviation of `t[i]` from `t[0] + i / fps_stored`, in seconds, relative to `max(1, |t|)`.
// threshold-source: M (float64 relative time-grid consistency tolerance for t[i] vs t[0] + i/fps)
pub const TIME_TOL: f64 = 1e-9;

/// A row-major `f64` matrix with checked shape.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Matrix {
    /// Number of rows.
    pub rows: usize,
    /// Number of columns.
    pub cols: usize,
    /// `rows * cols` values, row-major.
    pub data: Vec<f64>,
}

/// A row-major flag matrix with checked shape.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FlagMatrix {
    /// Number of rows.
    pub rows: usize,
    /// Number of columns.
    pub cols: usize,
    /// `rows * cols` flags, row-major.
    pub data: Vec<bool>,
}

/// One clip event. Exactly these three keys, as in `Reference600`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Event {
    /// `[a-z][a-z0-9_]*(:[a-z0-9_]+)?`.
    pub kind: String,
    /// Event time on the clip axis, seconds; may lie between two grid samples.
    pub t_sim: f64,
    /// `floor((t_sim - t0) * 600 + 1e-6)`.
    pub frame_sub: i64,
}

/// Model digest reference (`physanim.model.model_digest`), same shape as in `Reference600.meta`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModelDigest {
    /// `physanim-model-digest`.
    pub format: String,
    /// Digest revision.
    pub rev: u32,
    /// 64-hex sha256, same-build identity only.
    pub hash: String,
    /// Optional full digest for a tolerance compare across builds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub json: Option<serde_json::Value>,
}

/// The JSON sidecar of a clip. Unknown keys are ignored on read (the format says readers must).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ClipMeta {
    /// Must be [`FORMAT`].
    pub format: String,
    /// 1 or 2.
    pub rev: u32,
    /// Clip name.
    #[serde(default)]
    pub name: String,
    /// Frames per second as stored (a float in rev 1).
    pub fps: f64,
    /// Frame count.
    #[serde(default)]
    pub frames: usize,
    /// Key contact frame, -1 for none.
    #[serde(default = "minus_one")]
    pub contact_frame: i64,
    /// Contact site name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub site: Option<String>,
    /// Rev 2: events.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub events: Vec<Event>,
    /// Rev 2: model digest.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_digest: Option<ModelDigest>,
    /// Rev 2: true for a synthetic record (not a real capture or tracker output).
    #[serde(default, skip_serializing_if = "is_false")]
    pub synthetic: bool,
    /// Rev 2: offset between the tracker record axis and the clip axis at the start of the record.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sim_time_of_clip_zero_s: Option<f64>,
}

fn minus_one() -> i64 {
    -1
}

fn is_false(b: &bool) -> bool {
    !*b
}

impl ClipMeta {
    /// Parse a sidecar and check `format` and `rev`. Anything else (wrong format, revision 0 or 3,
    /// malformed JSON) is a `Schema` error, never a panic.
    pub fn from_json(text: &str) -> Result<ClipMeta> {
        // a count is a whole JSON integer, strictly: say so by name (serde alone would not name the key)
        if let Ok(serde_json::Value::Object(o)) = serde_json::from_str::<serde_json::Value>(text) {
            for key in ["frames", "contact_frame"] {
                if let Some(serde_json::Value::Number(n)) = o.get(key)
                    && !n.is_u64()
                    && !n.is_i64()
                {
                    return Err(CoreError::Schema(format!(
                        "sidecar key '{key}' must be a whole number written without a decimal point, got {n}"
                    )));
                }
            }
        }
        let m: ClipMeta = serde_json::from_str(text).map_err(|e| CoreError::Schema(format!("sidecar json: {e}")))?;
        if m.format != FORMAT {
            return Err(CoreError::Schema(format!("format {:?}, expected {FORMAT:?}", m.format)));
        }
        if m.rev != REV_1 && m.rev != REV_2 {
            return Err(CoreError::Schema(format!("unsupported rev {}", m.rev)));
        }
        if m.rev == REV_1
            && (!m.events.is_empty() || m.model_digest.is_some() || m.synthetic || m.sim_time_of_clip_zero_s.is_some())
        {
            return Err(CoreError::Schema("rev 1 sidecar carries rev 2 keys".into()));
        }
        Ok(m)
    }

    /// Serialise with a stable key order (struct field order, not alphabetical). `from_json` does not
    /// cross-check fps, frames or contact_frame against the arrays; `Clip::validate` and the D2 reader do.
    pub fn to_json(&self) -> Result<String> {
        serde_json::to_string_pretty(self).map_err(|e| CoreError::Schema(format!("sidecar json: {e}")))
    }
}

/// A clip: one character's motion as MuJoCo joint coordinates at a fixed frame rate.
#[derive(Clone, Debug, PartialEq)]
pub struct Clip {
    /// 1 or 2.
    pub rev: u32,
    /// The frame rate exactly as the file stores it.
    pub fps_stored: f64,
    /// The interpreted rational rate; must equal `Fps::from_f64(fps_stored)`.
    pub fps: Fps,
    /// Frame times in seconds, `t[i] = t[0] + i / fps`.
    pub t: Vec<f64>,
    /// Root body origin, metres.
    pub root_pos: Vec<[f64; 3]>,
    /// Root orientation, unit quaternion w x y z. Rev 1 may flip sign between frames; rev 2 may not.
    pub root_quat: Vec<Quat>,
    /// One array per hinge, radians, keyed by MuJoCo joint name.
    pub joints: BTreeMap<String, Vec<f64>>,
    /// Key contact frame, -1 for none.
    pub contact_frame: i64,
    /// Contact site in the root frame, `None` when absent (NaN in the rev 1 `.npz`).
    pub site_pos: Option<[f64; 3]>,
    /// Left foot stance flag per frame.
    pub foot_contact_left: Vec<bool>,
    /// Right foot stance flag per frame.
    pub foot_contact_right: Vec<bool>,
    /// Rev 2: per-frame 600 Hz ticks.
    pub t_tick: Option<Vec<i64>>,
    /// Rev 2: `qvel` per frame.
    pub qvel: Option<Matrix>,
    /// Rev 2: stance flags at 600 Hz.
    pub contact_flags: Option<FlagMatrix>,
    /// Rev 2: names of the `contact_flags` columns.
    pub contact_names: Vec<String>,
    /// Rev 2: events.
    pub events: Vec<Event>,
    /// Rev 2: digest of the model the clip belongs to.
    pub model_digest: Option<ModelDigest>,
    /// Rev 2: synthetic record marker.
    pub synthetic: bool,
    /// Rev 2: sim-to-clip offset.
    pub sim_time_of_clip_zero_s: Option<f64>,
}

/// True when `s` matches `[a-z][a-z0-9_]*` (no regex dependency, no trailing newline allowed).
pub fn is_ident(s: &str) -> bool {
    let mut it = s.bytes();
    matches!(it.next(), Some(b'a'..=b'z')) && it.all(|b| matches!(b, b'a'..=b'z' | b'0'..=b'9' | b'_'))
}

/// True when `s` matches `[a-z][a-z0-9_]*(:[a-z0-9_]+)?` fully.
pub fn is_event_kind(s: &str) -> bool {
    match s.split_once(':') {
        None => is_ident(s),
        Some((a, b)) => {
            is_ident(a) && !b.is_empty() && b.bytes().all(|c| matches!(c, b'a'..=b'z' | b'0'..=b'9' | b'_'))
        }
    }
}

fn finite_all(label: &str, it: impl Iterator<Item = f64>) -> Result<()> {
    for (i, v) in it.enumerate() {
        if !v.is_finite() {
            return Err(CoreError::NonFinite(format!("{label}[{i}]")));
        }
    }
    Ok(())
}

impl Clip {
    /// Number of frames (length of `t`).
    pub fn n(&self) -> usize {
        self.t.len()
    }

    /// Check every rule of the revision. Never panics; the first problem found is returned.
    pub fn validate(&self) -> Result<()> {
        if self.rev != REV_1 && self.rev != REV_2 {
            return Err(CoreError::Schema(format!("unsupported rev {}", self.rev)));
        }
        let n = self.n();
        if n == 0 {
            return Err(CoreError::Empty("clip has no frames".into()));
        }
        let same = |what: &str, len: usize| {
            if len == n { Ok(()) } else { Err(CoreError::LengthMismatch(format!("{what}: {len} != {n} frames"))) }
        };
        same("root_pos", self.root_pos.len())?;
        same("root_quat", self.root_quat.len())?;
        same("foot_contact_left", self.foot_contact_left.len())?;
        same("foot_contact_right", self.foot_contact_right.len())?;
        for (name, v) in &self.joints {
            if name.is_empty() {
                return Err(CoreError::Schema("empty joint name".into()));
            }
            same(&format!("joint {name}"), v.len())?;
            finite_all(&format!("joint {name}"), v.iter().copied())?;
        }
        // frame rate and times
        let (fps, _) = Fps::from_f64(self.fps_stored)?;
        if fps != self.fps {
            return Err(CoreError::BadFps(format!("fps {:?} does not match stored {}", self.fps, self.fps_stored)));
        }
        finite_all("t", self.t.iter().copied())?;
        for i in 0..n {
            let want = self.t[0] + i as f64 / self.fps_stored;
            if (self.t[i] - want).abs() > TIME_TOL * want.abs().max(1.0) {
                return Err(CoreError::TimeRange(format!("t[{i}] = {} but t[0] + i/fps = {want}", self.t[i])));
            }
        }
        finite_all("root_pos", self.root_pos.iter().flatten().copied())?;
        for (i, q) in self.root_quat.iter().enumerate() {
            if !q.is_finite() {
                return Err(CoreError::NonFinite(format!("root_quat[{i}]")));
            }
            if (q.norm() - 1.0).abs() > UNIT_TOL {
                return Err(CoreError::DegenerateQuat(format!("root_quat[{i}] is not unit (norm {})", q.norm())));
            }
        }
        if self.contact_frame < -1 || self.contact_frame >= n as i64 {
            return Err(CoreError::Schema(format!("contact_frame {} outside -1..{n}", self.contact_frame)));
        }
        if let Some(s) = self.site_pos {
            finite_all("site_pos", s.into_iter())?;
        }
        if self.rev == REV_1 {
            let has_rev2 = self.t_tick.is_some()
                || self.qvel.is_some()
                || self.contact_flags.is_some()
                || !self.contact_names.is_empty()
                || !self.events.is_empty()
                || self.model_digest.is_some()
                || self.synthetic
                || self.sim_time_of_clip_zero_s.is_some();
            if has_rev2 {
                return Err(CoreError::Schema("rev 1 clip carries rev 2 fields".into()));
            }
            return Ok(());
        }
        // ---- rev 2
        quat::check_continuous(&self.root_quat)?;
        let mut ticks = None;
        if let Some(tt) = &self.t_tick {
            same("t_tick", tt.len())?;
            for i in 0..n {
                if i > 0 && tt[i] <= tt[i - 1] {
                    return Err(CoreError::TimeRange(format!("t_tick not strictly increasing at {i}")));
                }
                let dev = (tt[i] as f64 / RATE_HZ as f64 - self.t[i]).abs();
                if dev > 0.5 / RATE_HZ as f64 + 1e-9 {
                    return Err(CoreError::TimeRange(format!("t_tick[{i}] is {dev} s from t[{i}]")));
                }
            }
            ticks = Some((tt[0], tt[n - 1]));
        }
        if let Some(m) = &self.qvel {
            if m.rows != n || m.cols == 0 || m.data.len() != m.rows.saturating_mul(m.cols) {
                return Err(CoreError::LengthMismatch(format!(
                    "qvel {}x{} with {} values for {n} frames",
                    m.rows,
                    m.cols,
                    m.data.len()
                )));
            }
            finite_all("qvel", m.data.iter().copied())?;
        }
        let mut rows600 = None;
        if let Some(c) = &self.contact_flags {
            if c.rows == 0 || c.cols == 0 || c.data.len() != c.rows.saturating_mul(c.cols) {
                return Err(CoreError::LengthMismatch(format!(
                    "contact_flags {}x{} with {} values",
                    c.rows,
                    c.cols,
                    c.data.len()
                )));
            }
            if self.contact_names.len() != c.cols {
                return Err(CoreError::LengthMismatch(
                    "contact_names must have one name per contact_flags column".into(),
                ));
            }
            if let Some((a, b)) = ticks
                && (b - a) as usize + 1 != c.rows
            {
                return Err(CoreError::LengthMismatch(format!(
                    "contact_flags has {} rows, t_tick spans {}",
                    c.rows,
                    b - a + 1
                )));
            }
            rows600 = Some(c.rows as i64);
        } else if !self.contact_names.is_empty() {
            return Err(CoreError::Schema("contact_names without contact_flags".into()));
        }
        let mut seen = std::collections::BTreeSet::new();
        for nm in &self.contact_names {
            if !is_ident(nm) || !seen.insert(nm.as_str()) {
                return Err(CoreError::Schema(format!("bad or duplicate contact name {nm:?}")));
            }
        }
        let t0 = self.t[0];
        let mut last: Option<(f64, &str)> = None;
        for (i, e) in self.events.iter().enumerate() {
            if !is_event_kind(&e.kind) {
                return Err(CoreError::Schema(format!("event {i}: bad kind {:?}", e.kind)));
            }
            if !e.t_sim.is_finite() {
                return Err(CoreError::NonFinite(format!("event {i} t_sim")));
            }
            let fs = time::frame_sub_of(e.t_sim, t0)?;
            if fs != e.frame_sub {
                return Err(CoreError::Schema(format!("event {i}: frame_sub {} but t_sim gives {fs}", e.frame_sub)));
            }
            if fs < 0 || rows600.is_some_and(|r| fs >= r) {
                return Err(CoreError::Schema(format!("event {i}: frame_sub {fs} outside the grid")));
            }
            if let Some((pt, pk)) = last
                && (e.t_sim, e.kind.as_str()) < (pt, pk)
            {
                return Err(CoreError::Schema(format!("event {i} is out of order")));
            }
            last = Some((e.t_sim, e.kind.as_str()));
        }
        if let Some(d) = &self.model_digest
            && (d.hash.len() != 64 || !d.hash.bytes().all(|b| b.is_ascii_hexdigit()))
        {
            return Err(CoreError::Schema("model_digest.hash must be 64 hex characters".into()));
        }
        if let Some(o) = self.sim_time_of_clip_zero_s
            && !o.is_finite()
        {
            return Err(CoreError::NonFinite("sim_time_of_clip_zero_s".into()));
        }
        Ok(())
    }

    /// The root quaternion track made sign-continuous (what every rev 1 reader does before interpolating).
    pub fn continuous_root_quat(&self) -> Result<Vec<Quat>> {
        let mut q = self.root_quat.clone();
        quat::make_continuous(&mut q)?;
        Ok(q)
    }
}
