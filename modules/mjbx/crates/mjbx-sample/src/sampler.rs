//! The sampler: keys + flags + strict spans -> `Reference600`-shaped arrays.

use mjbx_core::clipdata::{Event, FlagMatrix, Matrix};
use mjbx_core::quat::{Quat, hemisphere_fix};
use mjbx_core::time::{RATE_HZ, frame_sub_of, grid_time};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::error::{Result, SampleError};
use crate::hermite::Piece;
use crate::kks::{KksPiece, geodesic_rate};
use crate::request::{SampleRequest, StrictSpan, TIME_EPS, TangentRule, parse_phase_kind, row};
use crate::tangent::{akima_from_slopes, bessel_from_slopes, fc_limit, pchip_from_slopes, slopes};

const DT: f64 = 1.0 / RATE_HZ as f64;

/// Measured properties of one sampling run (what the acceptance tests read).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Report {
    /// Tangent rule used.
    pub tangent: TangentRule,
    /// Largest value mismatch between the two pieces meeting at a knot (scalar units; m or rad). `None`
    /// (JSON `null`) when no scalar junction exists (`junctions_scalar == 0`): not measured, which is not 0.
    pub c0_max_jump: Option<f64>,
    /// Largest orientation mismatch between two KKS pieces meeting at a knot (rad); `None` when
    /// `junctions_angular == 0`.
    pub c0_max_jump_quat_rad: Option<f64>,
    /// Largest `|v(t-) - v(t+)|` over every knot of every scalar channel, strict-span seams included (m/s or
    /// rad/s); `None` when `junctions_scalar == 0`. Measured on the curve before the joint-range clamp: where
    /// a sample is clamped the `zero_clamped` rule sets its velocity to 0, which is a jump by design.
    pub c1_max_jump: Option<f64>,
    /// Largest `|w(t-) - w(t+)|` of the root body angular velocity over every orientation knot (rad/s);
    /// `None` when `junctions_angular == 0`.
    pub c1_max_jump_angular: Option<f64>,
    /// Number of (channel, knot) junctions checked, scalar and orientation together.
    pub junctions_checked: usize,
    /// Scalar (channel, knot) junctions checked, span seams included.
    pub junctions_scalar: usize,
    /// Orientation junctions checked, span seams included.
    pub junctions_angular: usize,
    /// Grid indices of the phase knots (contact-flag changes).
    pub phase_ticks: Vec<i64>,
    /// Phase knots inserted into scalar channels, summed over channels (a knot already at that time is reused).
    pub phase_knots_inserted: usize,
    /// Intervals whose `qvel` tangents the Fritsch-Carlson condition reduced.
    pub fc_scaled: usize,
    /// Intervals that still violate the condition (both ends fixed, or a fixed end alone above 3).
    pub fc_unresolved: usize,
    /// Hinge samples clamped to the joint range (per hinge, MuJoCo order).
    pub clamped_counts: Vec<usize>,
    /// Hinge samples outside the joint range inside strict spans (left as the source has them).
    pub strict_out_of_range: usize,
    /// Sign flips the hemisphere rule made on the output quaternions.
    pub quat_sign_flips: usize,
    /// Whether sample 0 was negated as a whole (`meta.quat_global_sign_flipped`).
    pub quat_global_sign_flipped: bool,
    /// Per strict span: largest deviation of the output from the span (scalar columns; rad or m) and of the
    /// orientation (rad), measured on the final output (after the hemisphere rule and the clamp). 0.0 when the
    /// copy is exact; `None` when the span fixes no column of that kind.
    pub spans: Vec<SpanReport>,
}

/// Exactness of one strict span in the output.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SpanReport {
    /// Span label.
    pub label: String,
    /// First grid index.
    pub k0: usize,
    /// Last grid index (inclusive).
    pub k1: usize,
    /// `q` columns the span fixes.
    pub channels: Vec<usize>,
    /// Largest `|out - span|` over the scalar columns; `None` when the span fixes only the root rotation.
    pub max_dev: Option<f64>,
    /// Largest orientation angle between output and span (rad); `None` when the span does not fix the root
    /// rotation.
    pub max_dev_quat_rad: Option<f64>,
}

/// `Reference600`-shaped output. Field meanings: `modules/physanim/docs/REFERENCE600.md`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Sampled {
    /// Time of sample 0.
    pub t0: f64,
    /// `n x nq` qpos.
    pub q: Matrix,
    /// `n x nv` qvel (analytic derivatives of `q`).
    pub qvel: Matrix,
    /// `n x nv` qacc.
    pub qacc: Matrix,
    /// `n x nv` clamp mask (root columns always false).
    pub clamped: FlagMatrix,
    /// Samples on a key or a phase knot.
    pub key_mask: Vec<bool>,
    /// Samples inside a strict span.
    pub strict_mask: Vec<bool>,
    /// Stance flags (copied from the request).
    pub contact_flags: FlagMatrix,
    /// Contact column names.
    pub contact_names: Vec<String>,
    /// Events `{kind, t_sim, frame_sub}`, sorted by `(t_sim, kind)`.
    pub events: Vec<Event>,
    /// `Reference600` metadata.
    pub meta: Value,
    /// Measurements of this run.
    pub report: Report,
}

/// Per-span derivative rows: `(qvel, qacc)`, each `len` rows of `nv`.
struct SpanDerivs {
    v: Vec<Vec<f64>>,
    a: Vec<Vec<f64>>,
}

/// Second-order finite difference of a sampled sequence (central inside, one-sided at the ends; `len >= 3`, or
/// a plain forward difference for `len == 2`).
fn fd(y: &[f64]) -> Vec<f64> {
    let l = y.len();
    if l == 2 {
        let d = (y[1] - y[0]) / DT;
        return vec![d, d];
    }
    let mut out = vec![0.0; l];
    out[0] = (-3.0 * y[0] + 4.0 * y[1] - y[2]) / (2.0 * DT);
    out[l - 1] = (3.0 * y[l - 1] - 4.0 * y[l - 2] + y[l - 3]) / (2.0 * DT);
    for k in 1..l - 1 {
        out[k] = (y[k + 1] - y[k - 1]) / (2.0 * DT);
    }
    out
}

fn vcol(c: usize) -> usize {
    if c < 3 { c } else { c - 1 }
}

fn quat_of(r: &[f64]) -> Quat {
    Quat([r[3], r[4], r[5], r[6]])
}

fn span_channels(s: &StrictSpan, nq: usize) -> Vec<usize> {
    s.channels.clone().unwrap_or_else(|| (0..nq).collect())
}

fn span_derivs(s: &StrictSpan, nq: usize) -> Result<SpanDerivs> {
    let len = s.q.rows;
    let nv = nq - 1;
    let mut v = vec![vec![0.0; nv]; len];
    match &s.qvel {
        Some(m) => (0..len).for_each(|r| v[r].copy_from_slice(row(m, r))),
        None => {
            for c in (0..3).chain(7..nq) {
                let col: Vec<f64> = (0..len).map(|r| row(&s.q, r)[c]).collect();
                for (r, d) in fd(&col).into_iter().enumerate() {
                    v[r][vcol(c)] = d;
                }
            }
            // root angular: body rates of the sample-to-sample geodesics, averaged (second order)
            let rates: Vec<[f64; 3]> = (0..len - 1)
                .map(|r| geodesic_rate(quat_of(row(&s.q, r)), quat_of(row(&s.q, r + 1)), DT, r))
                .collect::<Result<_>>()?;
            for r in 0..len {
                let w = if r == 0 {
                    if len == 2 { rates[0] } else { std::array::from_fn(|i| 1.5 * rates[0][i] - 0.5 * rates[1][i]) }
                } else if r == len - 1 {
                    if len == 2 {
                        rates[0]
                    } else {
                        std::array::from_fn(|i| 1.5 * rates[r - 1][i] - 0.5 * rates[r - 2][i])
                    }
                } else {
                    std::array::from_fn(|i| 0.5 * (rates[r - 1][i] + rates[r][i]))
                };
                v[r][3..6].copy_from_slice(&w);
            }
        }
    }
    let mut a = vec![vec![0.0; nv]; len];
    match &s.qacc {
        Some(m) => (0..len).for_each(|r| a[r].copy_from_slice(row(m, r))),
        None => {
            for (j, _) in v[0].iter().enumerate() {
                let col: Vec<f64> = (0..len).map(|r| v[r][j]).collect();
                for (r, d) in fd(&col).into_iter().enumerate() {
                    a[r][j] = d;
                }
            }
        }
    }
    Ok(SpanDerivs { v, a })
}

/// A knot of one channel group.
#[derive(Clone, Copy)]
struct Knot<T> {
    t: f64,
    y: T,
    fixed: bool,
    key: Option<usize>,
}

/// Collect the knots of one channel group: keys outside the group's spans, plus the span edges (fixed).
fn collect_knots<T: Copy>(
    req: &SampleRequest,
    spans: &[(usize, &StrictSpan)],
    key_val: impl Fn(usize) -> T,
    span_val: impl Fn(usize, usize) -> T,
) -> Result<Vec<Knot<T>>> {
    let edges: Vec<(f64, f64)> = spans
        .iter()
        .map(|(_, s)| (grid_time(req.t0, s.k0 as i64), grid_time(req.t0, (s.k0 + s.q.rows - 1) as i64)))
        .collect();
    let mut knots: Vec<Knot<T>> = Vec::new();
    for (i, &t) in req.key_t.iter().enumerate() {
        if edges.iter().all(|&(a, b)| t < a - TIME_EPS || t > b + TIME_EPS) {
            knots.push(Knot { t, y: key_val(i), fixed: false, key: Some(i) });
        }
    }
    for (j, (si, s)) in spans.iter().enumerate() {
        knots.push(Knot { t: edges[j].0, y: span_val(*si, 0), fixed: true, key: None });
        knots.push(Knot { t: edges[j].1, y: span_val(*si, s.q.rows - 1), fixed: true, key: None });
    }
    knots.sort_by(|a, b| a.t.total_cmp(&b.t));
    if knots.len() < 2 {
        return Err(SampleError::TooFewKnots(format!("{} knots after the strict spans", knots.len())));
    }
    if let Some(j) = (1..knots.len()).find(|&j| knots[j].t - knots[j - 1].t <= TIME_EPS) {
        return Err(SampleError::TooFewKnots(format!("knots {} and {j} coincide (span edge on a key?)", j - 1)));
    }
    Ok(knots)
}

/// Span membership of each grid sample for one channel group: `Some((span index in `spans`, row))`.
fn span_rows(n: usize, spans: &[(usize, &StrictSpan)]) -> Vec<Option<(usize, usize)>> {
    let mut out = vec![None; n];
    for (j, (_, s)) in spans.iter().enumerate() {
        for r in 0..s.q.rows {
            out[s.k0 + r] = Some((j, r));
        }
    }
    out
}

fn piece_index(knot_t: &[f64], t: f64) -> usize {
    knot_t.partition_point(|&x| x <= t).saturating_sub(1).min(knot_t.len() - 2)
}

struct Acc {
    c0: f64,
    c0q: f64,
    c1: f64,
    c1w: f64,
    junctions: usize,
    junctions_q: usize,
    fc_scaled: usize,
    fc_unresolved: usize,
    phase_inserted: usize,
}

/// Sample the request onto its 600 Hz grid. Validates the request first.
pub fn sample(req: &SampleRequest) -> Result<Sampled> {
    req.validate()?;
    let (n, nq) = (req.n, req.nq());
    let nv = nq - 1;
    let derivs: Vec<SpanDerivs> = req.strict_spans.iter().map(|s| span_derivs(s, nq)).collect::<Result<_>>()?;
    let mut q = vec![0.0; n * nq];
    let mut v = vec![0.0; n * nv];
    let mut a = vec![0.0; n * nv];
    let times: Vec<f64> = (0..n).map(|k| grid_time(req.t0, k as i64)).collect();
    let phase_ticks = phase_ticks(&req.contact_flags);
    let mut acc = Acc {
        c0: 0.0,
        c0q: 0.0,
        c1: 0.0,
        c1w: 0.0,
        junctions: 0,
        junctions_q: 0,
        fc_scaled: 0,
        fc_unresolved: 0,
        phase_inserted: 0,
    };

    // ---------------------------------------------------------------- scalar channels
    for c in (0..3).chain(7..nq) {
        let vc = vcol(c);
        let spans: Vec<(usize, &StrictSpan)> =
            req.strict_spans.iter().enumerate().filter(|(_, s)| span_channels(s, nq).contains(&c)).collect();
        let mut knots =
            collect_knots(req, &spans, |i| row(&req.key_q, i)[c], |si, r| row(&req.strict_spans[si].q, r)[c])?;
        let kt: Vec<f64> = knots.iter().map(|k| k.t).collect();
        let ky: Vec<f64> = knots.iter().map(|k| k.y).collect();
        let fixed: Vec<bool> = knots.iter().map(|k| k.fixed).collect();
        let (h, d) = slopes(&kt, &ky);
        let mut m = match req.tangent {
            TangentRule::Pchip => pchip_from_slopes(&h, &d),
            TangentRule::Akima => akima_from_slopes(&d),
            TangentRule::Bessel => bessel_from_slopes(&h, &d),
            TangentRule::Qvel => {
                let kv = req.key_v.as_ref().ok_or(SampleError::MissingQvel)?;
                knots.iter().map(|k| k.key.map_or(0.0, |i| row(kv, i)[vc])).collect()
            }
        };
        // fixed knots (span edges) keep the span's own tangent
        let span_edge_tangent = |kn: &Knot<f64>| -> f64 {
            for (si, s) in &spans {
                let r0 = grid_time(req.t0, s.k0 as i64);
                let r1 = grid_time(req.t0, (s.k0 + s.q.rows - 1) as i64);
                if kn.t == r0 {
                    return derivs[*si].v[0][vc];
                }
                if kn.t == r1 {
                    return derivs[*si].v[s.q.rows - 1][vc];
                }
            }
            0.0
        };
        for (j, kn) in knots.iter().enumerate() {
            if kn.fixed {
                m[j] = span_edge_tangent(kn);
            }
        }
        if req.tangent == TangentRule::Qvel && req.qvel_fc_limit {
            let (s, u) = fc_limit(&mut m, &d, &fixed);
            acc.fc_scaled += s;
            acc.fc_unresolved += u;
        }
        // phase knots: value and tangent from the local piece (the curve does not change)
        let mut pieces = build_pieces(&knots, &m);
        let srows = span_rows(n, &spans);
        let mut extra: Vec<(f64, f64, f64)> = Vec::new();
        for &kf in &phase_ticks {
            if srows[kf as usize].is_some() {
                continue;
            }
            let tf = times[kf as usize];
            let ktv: Vec<f64> =
                pieces.iter().map(|p| p.t0).chain([pieces[pieces.len() - 1].t0 + pieces[pieces.len() - 1].h]).collect();
            let pi = piece_index(&ktv, tf);
            let p = pieces[pi];
            if (tf - p.t0).abs() <= TIME_EPS || (tf - (p.t0 + p.h)).abs() <= TIME_EPS {
                continue;
            }
            let (y, d1, _) = p.eval(tf);
            extra.push((tf, y, d1));
        }
        if !extra.is_empty() {
            acc.phase_inserted += extra.len();
            let mut all: Vec<(f64, f64, f64, bool)> =
                knots.iter().zip(&m).map(|(k, &mm)| (k.t, k.y, mm, k.fixed)).collect();
            all.extend(extra.iter().map(|&(t, y, d1)| (t, y, d1, true)));
            all.sort_by(|x, y| x.0.total_cmp(&y.0));
            knots = all.iter().map(|&(t, y, _, f)| Knot { t, y, fixed: f, key: None }).collect();
            m = all.iter().map(|x| x.2).collect();
            pieces = build_pieces(&knots, &m);
        }
        // continuity at every junction (span seams included: the piece into a span edge ends on the span's tangent)
        for j in 1..pieces.len() {
            let (y0, d0, _) = pieces[j - 1].eval_u(1.0);
            let (y1, d1, _) = pieces[j].eval_u(0.0);
            acc.c0 = acc.c0.max((y0 - y1).abs());
            acc.c1 = acc.c1.max((d0 - d1).abs());
            acc.junctions += 1;
        }
        // seam against the samples actually written inside each span
        for (si, s) in &spans {
            let k1 = s.k0 + s.q.rows - 1;
            let dv = &derivs[*si].v;
            let ta = times[s.k0];
            let tb = times[k1];
            let kt2: Vec<f64> =
                pieces.iter().map(|p| p.t0).chain([pieces[pieces.len() - 1].t0 + pieces[pieces.len() - 1].h]).collect();
            if ta > kt2[0] + TIME_EPS {
                let p = pieces[piece_index(&kt2, ta - 0.5 * DT)];
                let (y, d1, _) = p.eval_u(1.0);
                acc.c0 = acc.c0.max((y - row(&s.q, 0)[c]).abs());
                acc.c1 = acc.c1.max((d1 - dv[0][vc]).abs());
                acc.junctions += 1;
            }
            if tb < kt2[kt2.len() - 1] - TIME_EPS {
                let p = pieces[piece_index(&kt2, tb + 0.5 * DT)];
                let (y, d1, _) = p.eval_u(0.0);
                acc.c0 = acc.c0.max((y - row(&s.q, s.q.rows - 1)[c]).abs());
                acc.c1 = acc.c1.max((d1 - dv[s.q.rows - 1][vc]).abs());
                acc.junctions += 1;
            }
        }
        let kt3: Vec<f64> =
            pieces.iter().map(|p| p.t0).chain([pieces[pieces.len() - 1].t0 + pieces[pieces.len() - 1].h]).collect();
        for k in 0..n {
            let (y, d1, d2) = match srows[k] {
                Some((j, r)) => {
                    let si = spans[j].0;
                    (row(&req.strict_spans[si].q, r)[c], derivs[si].v[r][vc], derivs[si].a[r][vc])
                }
                None => pieces[piece_index(&kt3, times[k])].eval(times[k]),
            };
            q[k * nq + c] = y;
            v[k * nv + vc] = d1;
            a[k * nv + vc] = d2;
        }
    }

    // ---------------------------------------------------------------- root orientation (KKS)
    {
        let spans: Vec<(usize, &StrictSpan)> =
            req.strict_spans.iter().enumerate().filter(|(_, s)| span_channels(s, nq).contains(&3)).collect();
        let knots = collect_knots(
            req,
            &spans,
            |i| quat_of(row(&req.key_q, i)),
            |si, r| quat_of(row(&req.strict_spans[si].q, r)),
        )?;
        let nk = knots.len();
        let h: Vec<f64> = knots.windows(2).map(|w| w[1].t - w[0].t).collect();
        let rates: Vec<[f64; 3]> =
            (0..nk - 1).map(|j| geodesic_rate(knots[j].y, knots[j + 1].y, h[j], j)).collect::<Result<_>>()?;
        let fixed: Vec<bool> = knots.iter().map(|k| k.fixed).collect();
        let mut w = vec![[0.0; 3]; nk];
        for i in 0..3 {
            let d: Vec<f64> = rates.iter().map(|r| r[i]).collect();
            let mut m = match req.tangent {
                TangentRule::Pchip => pchip_from_slopes(&h, &d),
                TangentRule::Akima => akima_from_slopes(&d),
                TangentRule::Bessel => bessel_from_slopes(&h, &d),
                TangentRule::Qvel => {
                    let kv = req.key_v.as_ref().ok_or(SampleError::MissingQvel)?;
                    knots.iter().map(|k| k.key.map_or(0.0, |ki| row(kv, ki)[3 + i])).collect()
                }
            };
            for (j, kn) in knots.iter().enumerate() {
                if kn.fixed {
                    m[j] = span_quat_edge_tangent(req, &spans, &derivs, kn.t)[i];
                }
            }
            if req.tangent == TangentRule::Qvel && req.qvel_fc_limit {
                let (s, u) = fc_limit(&mut m, &d, &fixed);
                acc.fc_scaled += s;
                acc.fc_unresolved += u;
            }
            for j in 0..nk {
                w[j][i] = m[j];
            }
        }
        let pieces: Vec<KksPiece> = (0..nk - 1)
            .map(|j| KksPiece::new(knots[j].t, h[j], knots[j].y, knots[j + 1].y, w[j], w[j + 1], j))
            .collect::<Result<_>>()?;
        for j in 1..pieces.len() {
            let (qa, wa, _) = pieces[j - 1].eval_u(1.0);
            let (qb, wb, _) = pieces[j].eval_u(0.0);
            acc.c0q = acc.c0q.max(qa.angle_to(qb));
            acc.c1w = acc.c1w.max((0..3).map(|i| (wa[i] - wb[i]).abs()).fold(0.0, f64::max));
            acc.junctions_q += 1;
        }
        let kt: Vec<f64> = knots.iter().map(|k| k.t).collect();
        let srows = span_rows(n, &spans);
        for (si, s) in &spans {
            let k1 = s.k0 + s.q.rows - 1;
            let dv = &derivs[*si].v;
            if times[s.k0] > kt[0] + TIME_EPS {
                let p = pieces[piece_index(&kt, times[s.k0] - 0.5 * DT)];
                let (qq, ww, _) = p.eval_u(1.0);
                acc.c0q = acc.c0q.max(qq.angle_to(quat_of(row(&s.q, 0))));
                acc.c1w = acc.c1w.max((0..3).map(|i| (ww[i] - dv[0][3 + i]).abs()).fold(0.0, f64::max));
                acc.junctions_q += 1;
            }
            if times[k1] < kt[nk - 1] - TIME_EPS {
                let p = pieces[piece_index(&kt, times[k1] + 0.5 * DT)];
                let (qq, ww, _) = p.eval_u(0.0);
                acc.c0q = acc.c0q.max(qq.angle_to(quat_of(row(&s.q, s.q.rows - 1))));
                let last = s.q.rows - 1;
                acc.c1w = acc.c1w.max((0..3).map(|i| (ww[i] - dv[last][3 + i]).abs()).fold(0.0, f64::max));
                acc.junctions_q += 1;
            }
        }
        for k in 0..n {
            let (qq, ww, wd) = match srows[k] {
                Some((j, r)) => {
                    let si = spans[j].0;
                    let d = &derivs[si];
                    (
                        quat_of(row(&req.strict_spans[si].q, r)),
                        [d.v[r][3], d.v[r][4], d.v[r][5]],
                        [d.a[r][3], d.a[r][4], d.a[r][5]],
                    )
                }
                None => pieces[piece_index(&kt, times[k])].eval(times[k]),
            };
            q[k * nq + 3..k * nq + 7].copy_from_slice(&qq.0);
            v[k * nv + 3..k * nv + 6].copy_from_slice(&ww);
            a[k * nv + 3..k * nv + 6].copy_from_slice(&wd);
        }
    }

    // ---------------------------------------------------------------- hemisphere rule on the output
    let mut track: Vec<Quat> = (0..n).map(|k| quat_of(&q[k * nq..(k + 1) * nq])).collect();
    let global = mjbx_core::quat::lead(track[0]) < 0.0;
    let flips = hemisphere_fix(&mut track)?;
    for (k, qq) in track.iter().enumerate() {
        q[k * nq + 3..k * nq + 7].copy_from_slice(&qq.0);
    }

    // ---------------------------------------------------------------- strict mask, clamp (R6)
    let mut strict_mask = vec![false; n];
    for s in &req.strict_spans {
        strict_mask[s.k0..s.k0 + s.q.rows].iter_mut().for_each(|x| *x = true);
    }
    let mut clamped = vec![false; n * nv];
    let mut clamped_counts = vec![0usize; nq - 7];
    let mut strict_out = 0usize;
    if let Some(ranges) = &req.joint_range {
        for c in 7..nq {
            let [lo, hi] = ranges[c - 7];
            let in_span: Vec<bool> = {
                let mut m = vec![false; n];
                for s in req.strict_spans.iter().filter(|s| span_channels(s, nq).contains(&c)) {
                    m[s.k0..s.k0 + s.q.rows].iter_mut().for_each(|x| *x = true);
                }
                m
            };
            for k in 0..n {
                let x = q[k * nq + c];
                if x < lo || x > hi {
                    if in_span[k] {
                        strict_out += 1;
                        continue;
                    }
                    q[k * nq + c] = x.clamp(lo, hi);
                    v[k * nv + c - 1] = 0.0;
                    a[k * nv + c - 1] = 0.0;
                    clamped[k * nv + c - 1] = true;
                    clamped_counts[c - 7] += 1;
                }
            }
        }
    }

    // ---------------------------------------------------------------- span exactness (measured on the output)
    let span_reports: Vec<SpanReport> = req.strict_spans.iter().map(|s| span_exactness(s, &q, nq)).collect();

    // ---------------------------------------------------------------- key mask
    let mut key_mask = vec![false; n];
    for &t in &req.key_t {
        let k = ((t - req.t0) * RATE_HZ as f64).round();
        if k >= 0.0 && (k as usize) < n && (times[k as usize] - t).abs() <= TIME_EPS {
            key_mask[k as usize] = true;
        }
    }
    for &kf in &phase_ticks {
        key_mask[kf as usize] = true;
    }

    // ---------------------------------------------------------------- events
    let events = build_events(req, &phase_ticks)?;

    let report = Report {
        tangent: req.tangent,
        c0_max_jump: (acc.junctions > 0).then_some(acc.c0),
        c0_max_jump_quat_rad: (acc.junctions_q > 0).then_some(acc.c0q),
        c1_max_jump: (acc.junctions > 0).then_some(acc.c1),
        c1_max_jump_angular: (acc.junctions_q > 0).then_some(acc.c1w),
        junctions_checked: acc.junctions + acc.junctions_q,
        junctions_scalar: acc.junctions,
        junctions_angular: acc.junctions_q,
        phase_ticks: phase_ticks.clone(),
        phase_knots_inserted: acc.phase_inserted,
        fc_scaled: acc.fc_scaled,
        fc_unresolved: acc.fc_unresolved,
        clamped_counts: clamped_counts.clone(),
        strict_out_of_range: strict_out,
        quat_sign_flips: flips,
        quat_global_sign_flipped: global,
        spans: span_reports,
    };
    let meta = build_meta(req, &report);
    Ok(Sampled {
        t0: req.t0,
        q: Matrix { rows: n, cols: nq, data: q },
        qvel: Matrix { rows: n, cols: nv, data: v },
        qacc: Matrix { rows: n, cols: nv, data: a },
        clamped: FlagMatrix { rows: n, cols: nv, data: clamped },
        key_mask,
        strict_mask,
        contact_flags: req.contact_flags.clone(),
        contact_names: req.contact_names.clone(),
        events,
        meta,
        report,
    })
}

/// Deviation of the written output `q` (`n x nq`, row-major) from one strict span, on the span's own columns.
pub(crate) fn span_exactness(s: &StrictSpan, q: &[f64], nq: usize) -> SpanReport {
    let ch = span_channels(s, nq);
    let has_scalar = ch.iter().any(|c| !(3..7).contains(c));
    let has_quat = ch.contains(&3);
    let (mut dev, mut devq) = (0.0f64, 0.0f64);
    for r in 0..s.q.rows {
        let k = s.k0 + r;
        let src = row(&s.q, r);
        for &c in ch.iter().filter(|c| !(3..7).contains(*c)) {
            dev = dev.max((q[k * nq + c] - src[c]).abs());
        }
        if has_quat {
            devq = devq.max(quat_of(&q[k * nq..(k + 1) * nq]).angle_to(quat_of(src)));
        }
    }
    SpanReport {
        label: s.label.clone(),
        k0: s.k0,
        k1: s.k0 + s.q.rows - 1,
        channels: ch,
        max_dev: has_scalar.then_some(dev),
        max_dev_quat_rad: has_quat.then_some(devq),
    }
}

fn build_pieces(knots: &[Knot<f64>], m: &[f64]) -> Vec<Piece> {
    knots
        .windows(2)
        .zip(m.windows(2))
        .map(|(k, mm)| Piece { t0: k[0].t, h: k[1].t - k[0].t, y0: k[0].y, y1: k[1].y, m0: mm[0], m1: mm[1] })
        .collect()
}

fn span_quat_edge_tangent(
    req: &SampleRequest,
    spans: &[(usize, &StrictSpan)],
    derivs: &[SpanDerivs],
    t: f64,
) -> [f64; 3] {
    for (si, s) in spans {
        let last = s.q.rows - 1;
        if t == grid_time(req.t0, s.k0 as i64) {
            let r = &derivs[*si].v[0];
            return [r[3], r[4], r[5]];
        }
        if t == grid_time(req.t0, (s.k0 + last) as i64) {
            let r = &derivs[*si].v[last];
            return [r[3], r[4], r[5]];
        }
    }
    [0.0; 3]
}

/// Grid indices where any contact column changes (`k` with `flags[k] != flags[k-1]`), ascending, unique.
pub fn phase_ticks(flags: &FlagMatrix) -> Vec<i64> {
    let f = flags.cols;
    (1..flags.rows)
        .filter(|&k| (0..f).any(|i| flags.data[k * f + i] != flags.data[(k - 1) * f + i]))
        .map(|k| k as i64)
        .collect()
}

/// Touchdown / take-off events exactly as `physanim.reference.events_from_contact` builds them
/// (`t_sim = t0 + k * (1/600)`), plus the request's other events; sorted by `(t_sim, kind)`.
fn build_events(req: &SampleRequest, _ticks: &[i64]) -> Result<Vec<Event>> {
    let f = req.contact_names.len();
    let flags = &req.contact_flags;
    let mut out: Vec<Event> = Vec::new();
    for (i, name) in req.contact_names.iter().enumerate() {
        for k in 1..flags.rows {
            let (now, before) = (flags.data[k * f + i], flags.data[(k - 1) * f + i]);
            if now != before {
                let t_sim = req.t0 + k as f64 * DT;
                let kind = format!("{}:{name}", if now { "touchdown" } else { "takeoff" });
                out.push(Event { kind, t_sim, frame_sub: frame_sub_of(t_sim, req.t0)? });
            }
        }
    }
    if let Some(pe) = &req.phase_events {
        if pe.len() != out.len() {
            return Err(SampleError::PhaseMismatch(format!(
                "{} phase events given, the contact flags change {} times",
                pe.len(),
                out.len()
            )));
        }
        // every given event must be one real change and no change may be named twice: with equal counts that
        // makes the given list equal to the flag changes as a set
        let mut seen: Vec<(usize, usize)> = Vec::with_capacity(pe.len());
        for e in pe {
            let (td, col) = parse_phase_kind(&e.kind, &req.contact_names)?;
            let k = ((e.t_sim - req.t0) * RATE_HZ as f64).round();
            let on_tick =
                k >= 1.0 && (k as usize) < flags.rows && (grid_time(req.t0, k as i64) - e.t_sim).abs() <= TIME_EPS;
            let matches = on_tick && {
                let k = k as usize;
                flags.data[k * f + col] == td && flags.data[(k - 1) * f + col] != td
            };
            if !matches {
                return Err(SampleError::PhaseMismatch(format!("{:?} at {} s", e.kind, e.t_sim)));
            }
            let key = (col, k as usize);
            if seen.contains(&key) {
                return Err(SampleError::PhaseMismatch(format!("{:?} at {} s is given twice", e.kind, e.t_sim)));
            }
            seen.push(key);
        }
    }
    for e in &req.events {
        out.push(Event { kind: e.kind.clone(), t_sim: e.t_sim, frame_sub: frame_sub_of(e.t_sim, req.t0)? });
    }
    out.sort_by(|a, b| a.t_sim.total_cmp(&b.t_sim).then_with(|| a.kind.cmp(&b.kind)));
    Ok(out)
}

/// `"exact"` when every root angular acceleration sample is the analytic KKS derivative or a source value;
/// `"approximate"` when a strict span fixes the root rotation without source `qacc` (its root angular
/// acceleration is then a finite difference of the span's rates, see `meta.sampler.strict_derivatives`).
pub(crate) fn qacc_root_angular(req: &SampleRequest) -> &'static str {
    let nq = req.nq();
    let fd = req.strict_spans.iter().any(|s| s.qacc.is_none() && span_channels(s, nq).contains(&3));
    if fd { "approximate" } else { "exact" }
}

fn build_meta(req: &SampleRequest, r: &Report) -> Value {
    let m = &req.meta;
    let mut o = Map::new();
    o.insert("source".into(), json!("mjbx-sample"));
    o.insert("joint_names".into(), json!(m.joint_names));
    o.insert("model_profile".into(), m.model_profile.clone());
    o.insert("model_digest".into(), m.model_digest.clone());
    o.insert("clip_sha256".into(), json!(m.clip_sha256));
    o.insert("spline".into(), json!(format!("hermite_{}+kks", req.tangent.name())));
    o.insert("pad_s".into(), json!({"pre": m.pad_s.pre, "post": m.pad_s.post}));
    o.insert("sim_time_of_clip_zero_s".into(), json!(m.sim_time_of_clip_zero_s));
    o.insert("clamp_velocity_rule".into(), json!("zero_clamped"));
    o.insert("time_grid_max_dev_s".into(), json!(0.0));
    o.insert("qacc_root_angular".into(), json!(qacc_root_angular(req)));
    if let Some(c) = &m.clip {
        o.insert("clip".into(), json!(c));
    }
    let counts: Map<String, Value> = m
        .joint_names
        .iter()
        .zip(&r.clamped_counts)
        .filter(|(_, c)| **c > 0)
        .map(|(nm, c)| (nm.clone(), json!(c)))
        .collect();
    o.insert("clamped_counts".into(), Value::Object(counts));
    o.insert("quat_global_sign_flipped".into(), json!(r.quat_global_sign_flipped));
    o.insert(
        "sampler".into(),
        json!({
            "crate": "mjbx-sample",
            "version": env!("CARGO_PKG_VERSION"),
            "tangent": req.tangent.name(),
            "qvel_fc_limit": req.tangent == TangentRule::Qvel && req.qvel_fc_limit,
            "orientation": "kks_cumulative_bezier",
            "phase_ticks": r.phase_ticks,
            "fc_scaled_intervals": r.fc_scaled,
            "fc_unresolved_intervals": r.fc_unresolved,
            "strict_out_of_range": r.strict_out_of_range,
            "strict_derivatives": req.strict_spans.iter().map(|s| json!({
                "label": s.label,
                "qvel": if s.qvel.is_some() { "source" } else { "finite_difference" },
                "qacc": if s.qacc.is_some() { "source" } else { "finite_difference" },
            })).collect::<Vec<_>>(),
            "strict_spans": r.spans.iter().map(|s| json!({
                "label": s.label, "k0": s.k0, "k1": s.k1, "channels": s.channels,
            })).collect::<Vec<_>>(),
        }),
    );
    Value::Object(o)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn span(channels: Option<Vec<usize>>) -> StrictSpan {
        let nq = 9;
        let mut data = vec![0.0; 3 * nq];
        for r in 0..3 {
            data[r * nq + 3] = 1.0;
            data[r * nq + 7] = 0.25 * r as f64;
        }
        StrictSpan { label: "s".into(), k0: 2, q: Matrix { rows: 3, cols: nq, data }, qvel: None, qacc: None, channels }
    }

    #[test]
    fn span_exactness_measures_the_written_output() {
        let nq = 9;
        let s = span(None);
        let mut q = vec![0.0; 6 * nq];
        q[2 * nq..5 * nq].copy_from_slice(&s.q.data);
        let rep = span_exactness(&s, &q, nq);
        assert_eq!((rep.k0, rep.k1), (2, 4));
        assert_eq!((rep.max_dev, rep.max_dev_quat_rad), (Some(0.0), Some(0.0)));
        // a hinge written 0.1 away from the span and a 0.2 rad turn of the root
        q[3 * nq + 7] += 0.1;
        let (sn, cs) = (0.1f64).sin_cos();
        q[4 * nq + 3..4 * nq + 7].copy_from_slice(&[cs, 0.0, 0.0, sn]);
        let rep = span_exactness(&s, &q, nq);
        assert!((rep.max_dev.unwrap() - 0.1).abs() < 1e-15, "{rep:?}");
        assert!((rep.max_dev_quat_rad.unwrap() - 0.2).abs() < 1e-12, "{rep:?}");
        // columns the span does not fix are not measured
        let rep = span_exactness(&span(Some(vec![3, 4, 5, 6])), &q, nq);
        assert_eq!(rep.max_dev, None);
        let rep = span_exactness(&span(Some(vec![8])), &q, nq);
        assert_eq!((rep.max_dev, rep.max_dev_quat_rad), (Some(0.0), None));
    }
}
