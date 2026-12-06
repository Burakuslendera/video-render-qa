//! Sampler input types and their validation.

use mjbx_core::clipdata::{FlagMatrix, Matrix, is_event_kind, is_ident};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::{Result, SampleError};

/// Allowed deviation of a key quaternion's norm from 1 (`physanim.reference.UNIT_TOL`).
// threshold-source: M (physanim.reference.UNIT_TOL key quaternion norm tolerance)
pub const UNIT_TOL: f64 = 1e-6;
/// Two times closer than this (seconds) are the same knot.
// threshold-source: M (float64 knot-coincidence and key-range boundary tolerance)
pub const TIME_EPS: f64 = 1e-9;
/// Event kinds that describe a phase change; the suffix names a contact column.
pub const PHASE_KINDS: [&str; 2] = ["takeoff", "touchdown"];
/// `DIGEST_FORMAT` / `DIGEST_REV` of `physanim.reference` (a non-null `model_digest` must carry them).
pub const DIGEST_FORMAT: &str = "physanim-model-digest";
/// See [`DIGEST_FORMAT`].
pub const DIGEST_REV: i64 = 1;

/// Tangent rule for the scalar channels and the angular-velocity tangent of the root orientation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TangentRule {
    /// Fritsch-Carlson 1980 monotone tangents.
    Pchip,
    /// Akima 1970 tangents.
    Akima,
    /// Recorded velocities (`key_v`), bounded by the Fritsch-Carlson region condition (unless `qvel_fc_limit`
    /// is false).
    Qvel,
    /// Three-point parabolic tangents (exact for quadratics). Not in the original R8 list; added after the
    /// D3 measurement.
    Bessel,
}

impl TangentRule {
    /// Lower-case name (`pchip`, `akima`, `qvel`).
    pub fn name(self) -> &'static str {
        match self {
            TangentRule::Pchip => "pchip",
            TangentRule::Akima => "akima",
            TangentRule::Qvel => "qvel",
            TangentRule::Bessel => "bessel",
        }
    }
}

/// Strict deserialisers for the `mjbx_core` matrices inside a request: `mjbx_core::clipdata::Matrix` and
/// `FlagMatrix` accept unknown keys (other readers rely on that), a request must not.
mod strict {
    use mjbx_core::clipdata::{FlagMatrix, Matrix};
    use serde::{Deserialize, Deserializer};

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct M {
        rows: usize,
        cols: usize,
        data: Vec<f64>,
    }

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct F {
        rows: usize,
        cols: usize,
        data: Vec<bool>,
    }

    pub fn matrix<'de, D: Deserializer<'de>>(d: D) -> std::result::Result<Matrix, D::Error> {
        let m = M::deserialize(d)?;
        Ok(Matrix { rows: m.rows, cols: m.cols, data: m.data })
    }

    pub fn opt_matrix<'de, D: Deserializer<'de>>(d: D) -> std::result::Result<Option<Matrix>, D::Error> {
        Ok(Option::<M>::deserialize(d)?.map(|m| Matrix { rows: m.rows, cols: m.cols, data: m.data }))
    }

    pub fn flags<'de, D: Deserializer<'de>>(d: D) -> std::result::Result<FlagMatrix, D::Error> {
        let f = F::deserialize(d)?;
        Ok(FlagMatrix { rows: f.rows, cols: f.cols, data: f.data })
    }
}

/// A span of grid samples that must be the source exactly (A01 "strict span").
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StrictSpan {
    /// Name, carried into the metadata.
    pub label: String,
    /// Grid index of the span's first sample.
    pub k0: usize,
    /// `len x nq` source samples (only the columns in `channels` are used).
    #[serde(deserialize_with = "strict::matrix")]
    pub q: Matrix,
    /// Optional `len x nv` source velocities; without them the span's own finite differences are used.
    #[serde(default, deserialize_with = "strict::opt_matrix")]
    pub qvel: Option<Matrix>,
    /// Optional `len x nv` source accelerations; without them finite differences of the velocities are used.
    #[serde(default, deserialize_with = "strict::opt_matrix")]
    pub qacc: Option<Matrix>,
    /// `q` columns the span fixes (sorted, unique). `None` means every column. The root quaternion columns
    /// 3..7 are all in or all out.
    #[serde(default)]
    pub channels: Option<Vec<usize>>,
}

/// An event to carry into the output (`racket_contact`, ...). Phase events go in `phase_events`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EventIn {
    /// `[a-z][a-z0-9_]*(:[a-z0-9_]+)?`.
    pub kind: String,
    /// Time on the contract (clip) axis, seconds.
    pub t_sim: f64,
}

/// Hold padding in seconds before / after the clip keys (recorded in `meta.pad_s`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Pad {
    /// Before the first clip key.
    pub pre: f64,
    /// After the last clip key.
    pub post: f64,
}

/// Producer metadata the `Reference600` contract requires and the sampler cannot derive.
/// `model_profile` and `model_digest` are free JSON objects checked by [`SampleRequest::validate`] the way
/// `Reference600` checks them (extra keys in `model_profile` are carried to the output, not dropped).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProducerMeta {
    /// Clip name (`meta.clip`), optional.
    #[serde(default)]
    pub clip: Option<String>,
    /// The `nq - 7` hinge names in MuJoCo order.
    pub joint_names: Vec<String>,
    /// `{legs: str, ranges: str}`.
    pub model_profile: Value,
    /// `null` or `{format, rev, hash[, json]}`.
    pub model_digest: Value,
    /// 64-hex sha256 of the source clip or `None`.
    pub clip_sha256: Option<String>,
    /// Hold padding.
    pub pad_s: Pad,
    /// Offset between the tracker record axis and the contract axis.
    pub sim_time_of_clip_zero_s: f64,
}

/// Everything the sampler needs.
///
/// Every request type refuses unknown JSON keys (`deny_unknown_fields`, the matrices included): a misspelt
/// optional field (`strict_span`, `joint_ranges`, `chanels`, ...) would otherwise fall back to its default and
/// produce a valid-looking output without the producer's intent.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SampleRequest {
    /// Time of output sample 0 (contract axis).
    pub t0: f64,
    /// Number of output samples (600 Hz).
    pub n: usize,
    /// Key times, strictly increasing, at least two.
    pub key_t: Vec<f64>,
    /// `K x nq` key qpos (root position, unit root quaternion w x y z, hinges).
    #[serde(deserialize_with = "strict::matrix")]
    pub key_q: Matrix,
    /// Optional `K x nv` key qvel (root linear world, root angular body, hinge rates); required for `qvel`.
    #[serde(default, deserialize_with = "strict::opt_matrix")]
    pub key_v: Option<Matrix>,
    /// Tangent rule.
    pub tangent: TangentRule,
    /// Apply the Fritsch-Carlson region condition to `qvel` tangents. Required (no default): the D3 measurement
    /// shows it helps with spline-derived key velocities and hurts badly with recorded MuJoCo velocities, so the
    /// caller must choose. Ignored by the other rules.
    pub qvel_fc_limit: bool,
    /// `n x F` stance flags on the output grid.
    #[serde(deserialize_with = "strict::flags")]
    pub contact_flags: FlagMatrix,
    /// `F >= 1` contact column names.
    pub contact_names: Vec<String>,
    /// Optional `nq - 7` hinge ranges `[lo, hi]`; samples outside are clamped (rule `zero_clamped`).
    #[serde(default)]
    pub joint_range: Option<Vec<[f64; 2]>>,
    /// Strict spans.
    #[serde(default)]
    pub strict_spans: Vec<StrictSpan>,
    /// Optional explicit phase events; when given they must equal the contact-flag changes as a set (same
    /// count, every event on a change of its column with the right direction, no duplicates).
    #[serde(default)]
    pub phase_events: Option<Vec<EventIn>>,
    /// Other events carried to the output.
    #[serde(default)]
    pub events: Vec<EventIn>,
    /// Producer metadata.
    pub meta: ProducerMeta,
}

pub(crate) fn row(m: &Matrix, r: usize) -> &[f64] {
    &m.data[r * m.cols..(r + 1) * m.cols]
}

fn check_matrix(name: &str, m: &Matrix, rows: usize, cols: usize) -> Result<()> {
    // checked: a hostile `cols` must not wrap the product to the data length
    let want = rows.checked_mul(cols);
    if m.rows != rows || m.cols != cols || want != Some(m.data.len()) {
        return Err(SampleError::Shape(format!(
            "{name} must be {rows} x {cols} with {} values, got {} x {} with {}",
            want.map_or_else(|| "overflowing".to_string(), |w| w.to_string()),
            m.rows,
            m.cols,
            m.data.len()
        )));
    }
    if let Some(i) = m.data.iter().position(|v| !v.is_finite()) {
        return Err(SampleError::NonFinite(format!("{name} row {} column {}", i / cols, i % cols)));
    }
    Ok(())
}

pub(crate) fn check_unit_quat(name: &str, q: &[f64]) -> Result<()> {
    let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if !n.is_finite() || (n - 1.0).abs() > UNIT_TOL {
        return Err(SampleError::DegenerateQuat(format!("{name}: norm {n} is not 1 within {UNIT_TOL}")));
    }
    Ok(())
}

/// Parse a phase kind `takeoff:<name>` / `touchdown:<name>`: `(is_touchdown, column)`.
pub fn parse_phase_kind(kind: &str, names: &[String]) -> Result<(bool, usize)> {
    let (base, suffix) =
        kind.split_once(':').ok_or_else(|| SampleError::UnknownPhaseKind(format!("{kind:?} has no contact suffix")))?;
    let td = match base {
        "touchdown" => true,
        "takeoff" => false,
        _ => return Err(SampleError::UnknownPhaseKind(format!("{kind:?}: known phases are {PHASE_KINDS:?}"))),
    };
    let col = names
        .iter()
        .position(|s| s == suffix)
        .ok_or_else(|| SampleError::UnknownPhaseKind(format!("{kind:?}: {suffix:?} is not a contact column")))?;
    Ok((td, col))
}

impl SampleRequest {
    /// Number of qpos columns.
    pub fn nq(&self) -> usize {
        self.key_q.cols
    }

    /// Check every input rule the sampler relies on. Called by [`crate::sample`]; public for callers that
    /// want the error before building anything.
    pub fn validate(&self) -> Result<()> {
        if !self.t0.is_finite() {
            return Err(SampleError::NonFinite("t0".into()));
        }
        if self.n == 0 {
            return Err(SampleError::Shape("n must be >= 1".into()));
        }
        let k = self.key_t.len();
        if k < 2 {
            return Err(SampleError::TooFewKnots(format!("{k} keys; at least 2 are needed")));
        }
        if let Some(i) = self.key_t.iter().position(|v| !v.is_finite()) {
            return Err(SampleError::NonFinite(format!("key_t[{i}]")));
        }
        if let Some(i) = (1..k).find(|&i| self.key_t[i] <= self.key_t[i - 1]) {
            return Err(SampleError::NonMonotonicTime { index: i });
        }
        let nq = self.key_q.cols;
        if nq < 8 {
            return Err(SampleError::Shape(format!("nq must be >= 8 (free root + one hinge), got {nq}")));
        }
        check_matrix("key_q", &self.key_q, k, nq)?;
        for i in 0..k {
            check_unit_quat(&format!("key_q row {i}"), &row(&self.key_q, i)[3..7])?;
        }
        match (&self.key_v, self.tangent) {
            (Some(v), _) => check_matrix("key_v", v, k, nq - 1)?,
            (None, TangentRule::Qvel) => return Err(SampleError::MissingQvel),
            (None, _) => {}
        }
        let f = self.contact_names.len();
        if f == 0 {
            return Err(SampleError::Shape(
                "contact_names is empty: at least one contact column is needed (no flags = no stance phases)".into(),
            ));
        }
        let c = &self.contact_flags;
        if c.rows != self.n || c.cols != f || self.n.checked_mul(f) != Some(c.data.len()) {
            return Err(SampleError::Shape(format!(
                "contact_flags must be {} x {f} (one column per contact name), got {} x {} with {}",
                self.n,
                c.rows,
                c.cols,
                c.data.len()
            )));
        }
        for (i, s) in self.contact_names.iter().enumerate() {
            if !is_ident(s) || self.contact_names[..i].contains(s) {
                return Err(SampleError::Shape(format!("contact name {s:?} is not a unique [a-z][a-z0-9_]* name")));
            }
        }
        // grid inside the keys (no extrapolation)
        let t_end = mjbx_core::time::grid_time(self.t0, self.n as i64 - 1);
        let (ka, kb) = (self.key_t[0], self.key_t[k - 1]);
        if self.t0 < ka - TIME_EPS || t_end > kb + TIME_EPS {
            return Err(SampleError::OutOfKeyRange(format!(
                "grid [{}, {t_end}] is not inside the keys [{ka}, {kb}]",
                self.t0
            )));
        }
        if let Some(r) = &self.joint_range {
            if r.len() != nq - 7 {
                return Err(SampleError::BadRange(format!("{} ranges for {} hinges", r.len(), nq - 7)));
            }
            if let Some(i) = r.iter().position(|[lo, hi]| !(lo.is_finite() && hi.is_finite() && lo <= hi)) {
                return Err(SampleError::BadRange(format!("hinge {i}: {:?}", r[i])));
            }
        }
        self.validate_spans()?;
        self.validate_events()?;
        self.validate_meta()
    }

    fn validate_spans(&self) -> Result<()> {
        let nq = self.nq();
        let mut used: Vec<(usize, usize, Vec<usize>, &str)> = Vec::new();
        for s in &self.strict_spans {
            let len = s.q.rows;
            let need = if s.qvel.is_some() { 2 } else { 3 };
            if len < need {
                return Err(SampleError::BadSpan(format!("{:?}: {len} samples, at least {need} needed", s.label)));
            }
            check_matrix(&format!("span {:?} q", s.label), &s.q, len, nq)?;
            if let Some(v) = &s.qvel {
                check_matrix(&format!("span {:?} qvel", s.label), v, len, nq - 1)?;
            }
            if let Some(a) = &s.qacc {
                check_matrix(&format!("span {:?} qacc", s.label), a, len, nq - 1)?;
            }
            // checked: k0 comes from the request, so `k0 + len` must not wrap past usize::MAX
            let end = match s.k0.checked_add(len) {
                Some(e) if e <= self.n => e,
                _ => {
                    return Err(SampleError::BadSpan(format!(
                        "{:?}: samples {}..+{len} leave the grid",
                        s.label, s.k0
                    )));
                }
            };
            let ch: Vec<usize> = match &s.channels {
                None => (0..nq).collect(),
                Some(c) => c.clone(),
            };
            if ch.is_empty() || ch.windows(2).any(|w| w[1] <= w[0]) || ch.iter().any(|&c| c >= nq) {
                return Err(SampleError::BadSpan(format!("{:?}: channels must be sorted, unique, < {nq}", s.label)));
            }
            let nquat = ch.iter().filter(|&&c| (3..7).contains(&c)).count();
            if nquat != 0 && nquat != 4 {
                return Err(SampleError::BadSpan(format!("{:?}: root quaternion columns 3..7 all or none", s.label)));
            }
            if nquat == 4 {
                for r in 0..len {
                    check_unit_quat(&format!("span {:?} row {r}", s.label), &row(&s.q, r)[3..7])?;
                }
            }
            let (a, b) = (s.k0, end - 1);
            for (ua, ub, uch, ul) in &used {
                if a <= *ub && *ua <= b && ch.iter().any(|c| uch.contains(c)) {
                    return Err(SampleError::BadSpan(format!("{:?} overlaps {ul:?} on a shared channel", s.label)));
                }
            }
            used.push((a, b, ch, &s.label));
        }
        Ok(())
    }

    fn validate_events(&self) -> Result<()> {
        let t_end = mjbx_core::time::grid_time(self.t0, self.n as i64 - 1);
        let check = |e: &EventIn| -> Result<()> {
            if !is_event_kind(&e.kind) {
                return Err(SampleError::BadEvent(format!("kind {:?} does not match the event grammar", e.kind)));
            }
            if !e.t_sim.is_finite() {
                return Err(SampleError::NonFinite(format!("event {:?} t_sim", e.kind)));
            }
            let fs = mjbx_core::time::frame_sub_of(e.t_sim, self.t0)?;
            if fs < 0 || fs >= self.n as i64 || e.t_sim > t_end + 1e-6 / 600.0 {
                return Err(SampleError::BadEvent(format!("{:?} at {} is outside the grid", e.kind, e.t_sim)));
            }
            Ok(())
        };
        for e in &self.events {
            check(e)?;
            let base = e.kind.split(':').next().unwrap_or("");
            if PHASE_KINDS.contains(&base) {
                return Err(SampleError::BadEvent(format!("{:?} is a phase event; pass it in phase_events", e.kind)));
            }
        }
        if let Some(pe) = &self.phase_events {
            for e in pe {
                parse_phase_kind(&e.kind, &self.contact_names)?;
                check(e)?;
            }
        }
        Ok(())
    }

    fn validate_meta(&self) -> Result<()> {
        let m = &self.meta;
        let nh = self.nq() - 7;
        if m.joint_names.len() != nh {
            return Err(SampleError::BadMeta(format!(
                "joint_names lists {} names for {nh} hinges",
                m.joint_names.len()
            )));
        }
        let mp = &m.model_profile;
        if !(mp.get("legs").is_some_and(Value::is_string) && mp.get("ranges").is_some_and(Value::is_string)) {
            return Err(SampleError::BadMeta("model_profile must be {legs: str, ranges: str}".into()));
        }
        let md = &m.model_digest;
        if !md.is_null() {
            let ok = md.as_object().is_some_and(|o| {
                let keys_ok = o.keys().all(|k| ["format", "rev", "hash", "json"].contains(&k.as_str())) && o.len() >= 3;
                let hash_ok = o.get("hash").and_then(Value::as_str).is_some_and(|h| h.len() == 64 && is_lower_hex(h));
                let json_ok = o.get("json").is_none_or(Value::is_string);
                keys_ok
                    && hash_ok
                    && json_ok
                    && o.get("format").and_then(Value::as_str) == Some(DIGEST_FORMAT)
                    && o.get("rev").and_then(Value::as_i64) == Some(DIGEST_REV)
                    && o.get("rev").is_some_and(|v| v.is_i64() || v.is_u64())
            });
            if !ok {
                return Err(SampleError::BadMeta(format!(
                    "model_digest must be null or {{format: {DIGEST_FORMAT}, rev: {DIGEST_REV}, hash: 64-hex[, json]}}"
                )));
            }
        }
        if let Some(h) = &m.clip_sha256
            && !(h.len() == 64 && is_lower_hex(h))
        {
            return Err(SampleError::BadMeta("clip_sha256 must be null or 64 lower-case hex".into()));
        }
        let p = m.pad_s;
        if !(p.pre.is_finite() && p.post.is_finite() && p.pre >= 0.0 && p.post >= 0.0) {
            return Err(SampleError::BadMeta("pad_s must be finite and >= 0".into()));
        }
        if !m.sim_time_of_clip_zero_s.is_finite() {
            return Err(SampleError::BadMeta("sim_time_of_clip_zero_s must be finite".into()));
        }
        Ok(())
    }
}

fn is_lower_hex(s: &str) -> bool {
    s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}
