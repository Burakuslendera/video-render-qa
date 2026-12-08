//! Rust port of `physanim.kinks.com_accel_kink` (package C3), the single definition of the CoM acceleration
//! kink metric (`modules/physanim/docs/KINKS.md`). Same steps, same constants, same arithmetic order; the
//! test `kink_golden` compares it with the Python results to 1e-9.
//!
//! The CoM itself is an input: computing it needs the model's mass properties (MuJoCo), which this crate
//! does not have.

/// Rate of the grid the metric is defined on.
pub const RATE_HZ: f64 = 600.0;
/// Ballistic CoM acceleration is `(0, 0, -GRAVITY)`.
pub const GRAVITY: f64 = 9.81;
/// Running median window, samples (odd).
pub const MEDIAN_WIN: usize = 5;
/// Shortest flight, samples.
pub const MIN_FLIGHT: usize = 12;
/// Samples skipped at each end of a flight.
pub const EDGE_GUARD: usize = 13;
/// FAIL above this acceleration term, m/s^2 (provisional in C3).
// threshold-source: S (provisional, agent-set 2026-12-06, pending owner label; provisional C3 ballistic acceleration kink bound mirrored from physanim.kinks)
pub const FAIL_ABOVE: f64 = 6.0;
/// FAIL above this velocity-step term, m/s.
// threshold-source: S (provisional, agent-set 2026-12-06, pending owner label; provisional C3 velocity-step kink bound mirrored from physanim.kinks)
pub const DV_FAIL_ABOVE: f64 = 0.3;
/// FAIL above this single-sample velocity jump, m/s.
// threshold-source: S (provisional, agent-set 2026-12-06, pending owner label; provisional C3 single-sample velocity spike bound mirrored from physanim.kinks)
pub const SPIKE_FAIL_ABOVE: f64 = 0.5;

/// One judged term.
#[derive(Clone, Debug, PartialEq)]
pub struct Term {
    /// Largest value over the judged samples of all flights.
    pub value: f64,
    /// First sample that reaches it.
    pub frame: usize,
    /// FAIL above this.
    pub threshold: f64,
}

/// One flight of the record.
#[derive(Clone, Debug, PartialEq)]
pub struct Flight {
    /// First flight sample.
    pub start: usize,
    /// Last flight sample, inclusive.
    pub end: usize,
    /// Judged samples with a defined acceleration term.
    pub measured: usize,
}

/// Outcome of the metric.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KinkStatus {
    /// Every term within its threshold.
    Pass,
    /// A term is above its threshold.
    Fail,
    /// No flight in the record.
    Skip,
    /// A flight has no judged sample.
    Notm,
}

/// Result of the metric (`KinkResult` of the Python module, the fields the gate reports).
#[derive(Clone, Debug, PartialEq)]
pub struct KinkResult {
    /// Status.
    pub status: KinkStatus,
    /// Acceleration term, m/s^2 (peak distance of the filtered acceleration from ballistic).
    pub accel: Option<Term>,
    /// Velocity change over the median window not explained by ballistic flight, m/s.
    pub dv: Option<Term>,
    /// Single-sample velocity jump, m/s.
    pub spike: Option<Term>,
    /// The same acceleration maximum without the median (reported, never gated).
    pub raw_value: Option<f64>,
    /// Names of the terms above their threshold.
    pub failed: Vec<&'static str>,
    /// All flights.
    pub flights: Vec<Flight>,
    /// Flights with no judged sample.
    pub unmeasured_flights: usize,
}

type V3 = [f64; 3];
const NAN3: V3 = [f64::NAN; 3];

fn norm(d: V3) -> f64 {
    (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
}

fn finite3(v: V3) -> bool {
    v.iter().all(|x| x.is_finite())
}

/// Centred running median per column; `NaN` where the window leaves the finite part.
fn running_median(x: &[V3], win: usize) -> Vec<V3> {
    let h = win / 2;
    let mut out = vec![NAN3; x.len()];
    for k in h..x.len().saturating_sub(h) {
        let seg = &x[k - h..=k + h];
        if seg.iter().all(|r| finite3(*r)) {
            let mut m = NAN3;
            for (c, mc) in m.iter_mut().enumerate() {
                let mut col: Vec<f64> = seg.iter().map(|r| r[c]).collect();
                col.sort_by(f64::total_cmp);
                *mc = col[h];
            }
            out[k] = m;
        }
    }
    out
}

/// Centred sum over `win` rows per column, rows added in order; `NaN` where the window leaves the finite part.
fn window_sum(x: &[V3], win: usize) -> Vec<V3> {
    let h = win / 2;
    let mut out = vec![NAN3; x.len()];
    for k in h..x.len().saturating_sub(h) {
        let seg = &x[k - h..=k + h];
        if seg.iter().all(|r| finite3(*r)) {
            let mut s = seg[0];
            for r in &seg[1..] {
                s = [s[0] + r[0], s[1] + r[1], s[2] + r[2]];
            }
            out[k] = s;
        }
    }
    out
}

fn peak(arr: &[f64], lo: usize, hi: usize) -> Option<(f64, usize)> {
    if hi < lo || hi >= arr.len() {
        return None;
    }
    let mut best: Option<(f64, usize)> = None;
    for (i, v) in arr.iter().enumerate().take(hi + 1).skip(lo) {
        if v.is_finite() && best.is_none_or(|(b, _)| *v > b) {
            best = Some((*v, i));
        }
    }
    best
}

/// Maximal runs of at least `min_flight` samples with no foot flagged. `flags` is row-major `(n, feet)`,
/// `true` means stance.
pub fn flight_runs(flags: &[bool], feet: usize, min_flight: usize) -> Vec<(usize, usize)> {
    let n = flags.len().checked_div(feet).unwrap_or(0);
    let air = |k: usize| !flags[k * feet..(k + 1) * feet].iter().any(|f| *f);
    let (mut runs, mut k) = (Vec::new(), 0);
    while k < n {
        if air(k) {
            let mut j = k;
            while j + 1 < n && air(j + 1) {
                j += 1;
            }
            if j - k + 1 >= min_flight {
                runs.push((k, j));
            }
            k = j + 1;
        } else {
            k += 1;
        }
    }
    runs
}

/// The per-sample series of the definition, `NaN` where undefined (steps 2, 3 and 6 of the module text).
pub struct Series {
    /// Second difference (m/s^2).
    pub a: Vec<[f64; 3]>,
    /// Distance of the running median of `a` from ballistic.
    pub r: Vec<f64>,
    /// Distance of `a` itself from ballistic.
    pub rr: Vec<f64>,
    /// Velocity change over the median window not explained by ballistic flight (m/s).
    pub dv: Vec<f64>,
    /// Single-sample velocity jump (m/s).
    pub spike: Vec<f64>,
}

/// The series for a CoM track. An `Err` is input that cannot be measured at all.
pub fn series(com: &[V3]) -> Result<Series, String> {
    let n = com.len();
    if n < 3 {
        return Err(format!("com must have at least 3 rows, got {n}"));
    }
    if com.iter().any(|r| !finite3(*r)) {
        return Err("com contains NaN or inf".into());
    }
    let r2 = RATE_HZ * RATE_HZ;
    let mut a = vec![NAN3; n];
    for k in 1..n - 1 {
        for c in 0..3 {
            a[k][c] = (com[k + 1][c] - 2.0 * com[k][c] + com[k - 1][c]) * r2;
        }
    }
    let mut v = vec![NAN3; n];
    for j in 0..n - 1 {
        for c in 0..3 {
            v[j][c] = (com[j + 1][c] - com[j][c]) * RATE_HZ;
        }
    }
    if !(a[1..n - 1].iter().all(|r| finite3(*r)) && v[..n - 1].iter().all(|r| finite3(*r))) {
        return Err("the CoM is too large for float64 arithmetic at this rate (second difference overflows)".into());
    }
    let m = running_median(&a, MEDIAN_WIN);
    let sub = |x: V3, y: V3| [x[0] - y[0], x[1] - y[1], x[2] - y[2]];
    let bal = [0.0, 0.0, -GRAVITY];
    let r: Vec<f64> = m.iter().map(|x| norm(sub(*x, bal))).collect();
    let rr: Vec<f64> = a.iter().map(|x| norm(sub(*x, bal))).collect();
    let ab: Vec<V3> = a.iter().map(|x| sub(*x, bal)).collect();
    let dv: Vec<f64> = window_sum(&ab, MEDIAN_WIN).iter().map(|x| norm(*x) / RATE_HZ).collect();
    let vm = running_median(&v, MEDIAN_WIN);
    let spike: Vec<f64> = v.iter().zip(&vm).map(|(x, y)| norm(sub(*x, *y))).collect();
    Ok(Series { a, r, rr, dv, spike })
}

/// The metric on a CoM track (`n >= 3` rows) and stance flags `(n, feet)` with the module's constants.
/// An `Err` is input that cannot be measured at all (the Python `KinkError`); callers report NOTM.
pub fn com_accel_kink(com: &[V3], flags: &[bool], feet: usize) -> Result<KinkResult, String> {
    let n = com.len();
    if feet == 0 || n.checked_mul(feet) != Some(flags.len()) {
        return Err(format!("contact flags hold {} values, expected {n} rows of {feet} feet", flags.len()));
    }
    let Series { r, rr, dv, spike: sp, .. } = series(com)?;
    let mut flights = Vec::new();
    let mut unmeasured = 0usize;
    let (mut best, mut best_raw): (Option<(f64, usize)>, Option<f64>) = (None, None);
    let mut dv_best: Option<(f64, usize)> = None;
    let mut sp_best: Option<(f64, usize)> = None;
    for (k0, k1) in flight_runs(flags, feet, MIN_FLIGHT) {
        let lo = k0 + EDGE_GUARD;
        let pk = if k1 >= lo + EDGE_GUARD { peak(&r, lo, k1 - EDGE_GUARD) } else { None };
        let Some((pk_v, pk_i)) = pk else {
            unmeasured += 1;
            flights.push(Flight { start: k0, end: k1, measured: 0 });
            continue;
        };
        let hi = k1 - EDGE_GUARD;
        let measured = r[lo..=hi].iter().filter(|x| x.is_finite()).count();
        flights.push(Flight { start: k0, end: k1, measured });
        if best.is_none_or(|(b, _)| pk_v > b) {
            best = Some((pk_v, pk_i));
        }
        if let Some((rk, _)) = peak(&rr, lo, hi)
            && best_raw.is_none_or(|b| rk > b)
        {
            best_raw = Some(rk);
        }
        if let Some((dk, di)) = peak(&dv, lo, hi)
            && dv_best.is_none_or(|(b, _)| dk > b)
        {
            dv_best = Some((dk, di));
        }
        if let Some((sk, si)) = peak(&sp, lo, hi)
            && sp_best.is_none_or(|(b, _)| sk > b)
        {
            sp_best = Some((sk, si));
        }
    }
    if !flights.is_empty() && best.is_none() {
        return Err(format!(
            "{} flight(s) found but none has a judged sample: each is shorter than {} samples (2 x edge_guard {EDGE_GUARD} + 1) or lies within {EDGE_GUARD} samples of an end of the {n}-sample record",
            flights.len(),
            2 * EDGE_GUARD + 1
        ));
    }
    let (mut accel, mut dvt, mut spt) = (None, None, None);
    let mut failed = Vec::new();
    if let (Some((bv, bi)), Some((dvv, dvi)), Some((sv, si))) = (best, dv_best, sp_best) {
        accel = Some(Term { value: bv, frame: bi, threshold: FAIL_ABOVE });
        dvt = Some(Term { value: dvv, frame: dvi, threshold: DV_FAIL_ABOVE });
        spt = Some(Term { value: sv, frame: si, threshold: SPIKE_FAIL_ABOVE });
        for (name, t) in [("accel", &accel), ("dv", &dvt), ("spike", &spt)] {
            if t.as_ref().is_some_and(|t| t.value > t.threshold) {
                failed.push(name);
            }
        }
    } else if best.is_some() {
        return Err("a flight was judged but a velocity term could not be measured".into());
    }
    let status = if flights.is_empty() {
        KinkStatus::Skip
    } else if !failed.is_empty() {
        KinkStatus::Fail
    } else if unmeasured > 0 {
        KinkStatus::Notm
    } else {
        KinkStatus::Pass
    };
    Ok(KinkResult {
        status,
        accel,
        dv: dvt,
        spike: spt,
        raw_value: best_raw,
        failed,
        flights,
        unmeasured_flights: unmeasured,
    })
}
