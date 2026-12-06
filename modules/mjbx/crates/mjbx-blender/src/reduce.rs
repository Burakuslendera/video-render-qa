//! R11: adaptive (sparse) key reduction of a dense clip (package D7).
//!
//! Every channel of a dense plan (root position, root quaternion, one bone angle per hinge) is replaced by a
//! few cubic Bezier segments with free handles. The error that matters is the one in world space, so the
//! reduction is driven by forward kinematics ([`crate::fk`]) and ends in a closed loop against the dense truth.
//!
//! Stages (references in `docs`/PR text):
//!
//! 0. Pins: ticks that must hold a key in every channel (first, last, contact and event ticks, foot flag
//!    edges). Nothing below removes a pinned key.
//! 1. Lever arm `R_c` per channel: the largest world distance one unit of that channel can move a tracked
//!    point (root position 1, root quaternion component `2 r_root`, hinge: perpendicular distance to its axis).
//! 2. Schneider-style recursive splitting (Schneider 1990) with a fixed-x least-squares cubic per segment, on
//!    the budget `tau_c = alpha * eps_safe / R_c`. The two inner handles sit at `a + L/3` and `b - L/3`, so the
//!    curve is exactly linear in x and Blender's Bezier solve does not move the time axis.
//! 3. Windowed Bellman dynamic programme (Bellman 1961) over the knots, per pinned interval, `W <= 256`.
//! 4. Global check against FK on every tick with `float32` rounding and the joint range clamp, and a causal
//!    knot insertion at the failing peaks until `max error <= eps_safe`. A loop that does not converge is
//!    returned as [`Reduction::NoConverge`]; the caller falls back to the dense plan and says so.
//!
//! With `subticks = m > 0` (a scene with motion blur) the check also covers `m` points inside every tick interval:
//! the curve between two keys is a cubic, the reference between two ticks is the dense clip interpolated linearly
//! (what the shutter gate `MB01` measures), and a key may be inserted on the nearer tick of a failing interval.
//!
//! `eps_safe = max(eps / 2, eps - 0.025 mm)` leaves room for Blender's own `float32` evaluation (measured
//! about 0.011 mm). Everything is deterministic: no random numbers, ordered containers, `total_cmp` ties by index.

use std::collections::BTreeSet;

use mjbx_io::error::{IoError, Result, Stage};
use serde_json::{Value, json};

use crate::fk::{Fk, normalised};

/// Number of root channels in front of the hinges (3 position + 4 quaternion).
pub const ROOT_CHANNELS: usize = 7;
/// Lever arm floor, metres, for a hinge whose tracked points all lie on its axis (radius of a hand sphere).
// threshold-source: M (MJCF hand-sphere radius floor for hinges with on-axis tracked points)
pub const DEFAULT_R_FLOOR_M: f64 = 0.0448;
/// The largest DP window, ticks.
pub const MAX_DP_WINDOW: usize = 256;

/// Options of a reduction.
#[derive(Clone, Debug)]
pub struct ReduceOpts {
    /// Target world error in millimetres (`<= 1.0` is the acceptance bound).
    pub eps_mm: f64,
    /// Fraction of `eps_safe` spent per channel in stage 2.
    pub alpha: f64,
    /// DP window in ticks (`2..=256`).
    pub dp_window: usize,
    /// Failing peaks closer than this many ticks count as one island in stage 4.
    pub min_sep: usize,
    /// Stage 4 iteration limit.
    pub max_iters: usize,
    /// Lever arm floor, metres.
    pub r_floor_m: f64,
    /// Interior check points per tick interval (`0`: whole ticks only; `1..=16` when the scene has motion blur).
    pub subticks: usize,
}

/// Most interior check points per tick interval.
pub const MAX_SUBTICKS: usize = 16;

impl Default for ReduceOpts {
    fn default() -> ReduceOpts {
        ReduceOpts {
            eps_mm: 1.0,
            alpha: 0.5,
            dp_window: 192,
            min_sep: 10,
            max_iters: 200,
            r_floor_m: DEFAULT_R_FLOOR_M,
            subticks: 0,
        }
    }
}

impl ReduceOpts {
    /// `eps_safe` in millimetres.
    pub fn eps_safe_mm(&self) -> f64 {
        (0.5 * self.eps_mm).max(self.eps_mm - 0.025)
    }

    fn validate(&self) -> Result<()> {
        let ok = self.eps_mm.is_finite()
            && self.eps_mm > 0.0
            && self.eps_mm <= 1.0
            && self.alpha.is_finite()
            && self.alpha > 0.0
            && self.alpha <= 1.0
            && (2..=MAX_DP_WINDOW).contains(&self.dp_window)
            && self.min_sep >= 1
            && self.max_iters >= 1
            && self.r_floor_m.is_finite()
            && self.r_floor_m > 0.0
            && self.subticks <= MAX_SUBTICKS;
        if ok {
            Ok(())
        } else {
            Err(rules(format!(
                "reduce options out of range: {self:?} (eps in (0, 1] mm, alpha in (0, 1], window 2..=256)"
            )))
        }
    }
}

fn rules(msg: impl Into<String>) -> IoError {
    IoError::data(Stage::Rules, msg)
}

/// The dense input: `n` ticks of `nc` channel values (row-major `n x nc`) and the frame of every tick.
#[derive(Clone, Debug)]
pub struct DenseSignals<'a> {
    /// Row-major `n x nc` bone values, as in a dense plan.
    pub values: &'a [f64],
    /// Number of ticks.
    pub n: usize,
    /// Blender frame of every tick, strictly increasing and linear in the tick index.
    pub tick_frames: &'a [f64],
    /// Ticks that must hold a key in every channel (must include `0` and `n - 1`).
    pub pinned: &'a BTreeSet<usize>,
}

/// One reduced channel.
#[derive(Clone, Debug, PartialEq)]
pub struct ChannelCurve {
    /// Tick of every key, strictly increasing.
    pub ticks: Vec<usize>,
    /// Blender frame of every key.
    pub frames: Vec<f64>,
    /// Value of every key.
    pub values: Vec<f64>,
    /// Left handle `(frame, value)` of every key.
    pub hl: Vec<[f64; 2]>,
    /// Right handle `(frame, value)` of every key.
    pub hr: Vec<[f64; 2]>,
}

/// What a finished reduction measured.
#[derive(Clone, Debug, PartialEq)]
pub struct ReduceReport {
    /// `eps` asked for.
    pub eps_mm: f64,
    /// `eps_safe` used.
    pub eps_safe_mm: f64,
    /// Keys after stage 2.
    pub keys_schneider: usize,
    /// Keys after stage 3.
    pub keys_dp: usize,
    /// Keys at the end.
    pub keys_final: usize,
    /// Dense keys (`n * nc`).
    pub keys_dense: usize,
    /// Stage 4 iterations.
    pub fk_iters: usize,
    /// Largest world error before stage 4, millimetres.
    pub initial_max_mm: f64,
    /// Largest world error at the end (`float32` simulated), millimetres.
    pub final_max_mm: f64,
    /// Interior check points per tick interval.
    pub subticks: usize,
    /// Largest world error between ticks at the end (`float32` simulated), millimetres; `None` without sub-ticks.
    pub final_sub_max_mm: Option<f64>,
    /// Keys of every channel.
    pub keys_per_channel: Vec<usize>,
    /// Lever arms used, metres, per channel.
    pub lever_m: Vec<f64>,
}

/// The reducer's result.
#[derive(Clone, Debug)]
pub enum Reduction {
    /// Converged: every tick is within `eps_safe` (float32 simulated).
    Done(Vec<ChannelCurve>, ReduceReport),
    /// Stage 4 did not converge or stalled; the numbers say how far it got.
    NoConverge {
        /// Why.
        reason: String,
        /// Largest world error at the last iteration, millimetres.
        max_mm: f64,
        /// Iterations spent.
        iters: usize,
    },
}

// ------------------------------------------------------------------ basis of the fixed-x cubic

struct Basis {
    b: [Vec<f64>; 4],
    w1: Vec<f64>,
    w2: Vec<f64>,
}

fn make_basis(l: usize) -> Basis {
    let s: Vec<f64> = (0..=l).map(|i| i as f64 / l as f64).collect();
    let b0: Vec<f64> = s.iter().map(|&s| (1.0 - s).powi(3)).collect();
    let b1: Vec<f64> = s.iter().map(|&s| 3.0 * (1.0 - s).powi(2) * s).collect();
    let b2: Vec<f64> = s.iter().map(|&s| 3.0 * (1.0 - s) * s * s).collect();
    let b3: Vec<f64> = s.iter().map(|&s| s.powi(3)).collect();
    let mut w1 = vec![0.0; l + 1];
    let mut w2 = vec![0.0; l + 1];
    if l == 1 {
        w1[0] = 2.0 / 3.0;
        w1[1] = 1.0 / 3.0;
        w2[0] = 1.0 / 3.0;
        w2[1] = 2.0 / 3.0;
    } else if l == 2 {
        // the quadratic through the three samples: no error at all
        w1[1] = 4.0 / 3.0;
        w1[2] = -1.0 / 3.0;
        w2[0] = -1.0 / 3.0;
        w2[1] = 4.0 / 3.0;
    } else {
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
        let (g11, g12, g22) = (dot(&b1, &b1), dot(&b1, &b2), dot(&b2, &b2));
        let det = g11 * g22 - g12 * g12;
        let u1: Vec<f64> = (0..=l).map(|i| (g22 * b1[i] - g12 * b2[i]) / det).collect();
        let u2: Vec<f64> = (0..=l).map(|i| (-g12 * b1[i] + g11 * b2[i]) / det).collect();
        w1 = u1.clone();
        w1[0] -= dot(&u1, &b0);
        w1[l] -= dot(&u1, &b3);
        w2 = u2.clone();
        w2[0] -= dot(&u2, &b0);
        w2[l] -= dot(&u2, &b3);
    }
    Basis { b: [b0, b1, b2, b3], w1, w2 }
}

struct Cache(Vec<Option<Basis>>);

impl Cache {
    fn new(n: usize) -> Cache {
        Cache((0..=n).map(|_| None).collect())
    }
    fn get(&mut self, l: usize) -> &Basis {
        if self.0[l].is_none() {
            self.0[l] = Some(make_basis(l));
        }
        self.0[l].as_ref().expect("filled above")
    }
}

/// Fit the cubic on `y[a..=b]`: `(right handle y of a, left handle y of b, max error, tick of max error)`.
fn fit(cache: &mut Cache, y: &[f64], a: usize, b: usize) -> (f64, f64, f64, usize) {
    let l = b - a;
    let seg = &y[a..=b];
    if l == 1 {
        let dy = y[b] - y[a];
        return (y[a] + dy / 3.0, y[b] - dy / 3.0, 0.0, a);
    }
    let bs = cache.get(l);
    let hr: f64 = bs.w1.iter().zip(seg).map(|(w, v)| w * v).sum();
    let hl: f64 = bs.w2.iter().zip(seg).map(|(w, v)| w * v).sum();
    if l == 2 {
        return (hr, hl, 0.0, a + 1);
    }
    let (mut best, mut at) = (-1.0f64, a);
    for i in 0..=l {
        let yh = bs.b[0][i] * seg[0] + bs.b[1][i] * hr + bs.b[2][i] * hl + bs.b[3][i] * seg[l];
        let e = (seg[i] - yh).abs();
        if e > best {
            best = e;
            at = a + i;
        }
    }
    (hr, hl, best, at)
}

// ------------------------------------------------------------------ stage 2

fn schneider(cache: &mut Cache, y: &[f64], tau: f64, pinned: &BTreeSet<usize>) -> Vec<usize> {
    let mut knots: BTreeSet<usize> = pinned.clone();
    let pins: Vec<usize> = pinned.iter().copied().collect();
    let mut stack: Vec<(usize, usize)> = pins.windows(2).map(|w| (w[0], w[1])).collect();
    while let Some((a, b)) = stack.pop() {
        if b - a <= 1 {
            continue;
        }
        let (_, _, err, mut worst) = fit(cache, y, a, b);
        if err > tau {
            if worst <= a || worst >= b {
                worst = (a + b) / 2;
            }
            knots.insert(worst);
            stack.push((a, worst));
            stack.push((worst, b));
        }
    }
    knots.into_iter().collect()
}

// ------------------------------------------------------------------ stage 3

/// Bellman DP on `y[lo..=hi]` over a compact candidate set; `orig` are the stage 2 knots inside (absolute).
fn dp_window(cache: &mut Cache, y: &[f64], lo: usize, orig: &[usize], tau: f64) -> Vec<usize> {
    let hi = *orig.last().expect("a window has knots");
    let m = hi - lo + 1;
    if m <= 2 {
        return vec![lo, hi];
    }
    let step = (m / 24).max(2);
    let mut cand: BTreeSet<usize> = (0..m).step_by(step).map(|r| lo + r).collect();
    cand.insert(lo);
    cand.insert(hi);
    for &k in orig {
        cand.insert(k);
        if k > lo {
            cand.insert(k - 1);
        }
        if k < hi {
            cand.insert(k + 1);
        }
    }
    let cands: Vec<usize> = cand.into_iter().collect();
    let nc = cands.len();
    let next_orig =
        |k: usize| -> Option<usize> { orig.iter().position(|&o| o == k).and_then(|i| orig.get(i + 1)).copied() };
    const INF: usize = usize::MAX / 2;
    let mut cnt = vec![INF; nc];
    let mut err = vec![f64::INFINITY; nc];
    let mut parent = vec![usize::MAX; nc];
    cnt[0] = 0;
    err[0] = 0.0;
    for i in 0..nc - 1 {
        if cnt[i] >= INF {
            continue;
        }
        let ci = cands[i];
        let (cur_c, cur_e) = (cnt[i], err[i]);
        let next_c = cur_c + 1;
        let must_reach = next_orig(ci);
        let mut consec_bad = 0;
        for j in i + 1..nc {
            let cj = cands[j];
            if cnt[j] < next_c && must_reach.is_none_or(|m| cj > m) {
                if consec_bad >= 2 {
                    break;
                }
                continue;
            }
            let (_, _, e, _) = fit(cache, y, ci, cj);
            if e <= tau {
                consec_bad = 0;
                let ne = cur_e.max(e);
                if next_c < cnt[j] || (next_c == cnt[j] && ne < err[j]) {
                    cnt[j] = next_c;
                    err[j] = ne;
                    parent[j] = i;
                }
            } else if e > 2.0 * tau {
                consec_bad += 1;
                if consec_bad >= 2 && must_reach.is_none_or(|m| cj >= m) {
                    break;
                }
            } else {
                consec_bad = 0;
            }
        }
    }
    // the original path is always feasible, so the last candidate is reached
    let mut path = Vec::new();
    let mut cur = nc - 1;
    loop {
        path.push(cands[cur]);
        if cur == 0 || parent[cur] == usize::MAX {
            break;
        }
        cur = parent[cur];
    }
    path.reverse();
    if path.first() != Some(&lo) || path.last() != Some(&hi) {
        return orig.to_vec();
    }
    path
}

/// Optimise the knots of one interval between two pins; the interval ends stay.
fn dp_interval(cache: &mut Cache, y: &[f64], init: &[usize], tau: f64, w: usize) -> Vec<usize> {
    if init.len() <= 2 {
        return init.to_vec();
    }
    let mut knots = init.to_vec();
    for start_offset in 0..2usize {
        let k = knots.len();
        if k <= 2 + start_offset {
            break;
        }
        let mut out: Vec<usize> = knots[..=start_offset].to_vec();
        let mut idx = start_offset;
        while idx < k - 1 {
            let a = *out.last().expect("out has the first knot");
            if knots[idx + 1] - a > w {
                out.push(knots[idx + 1]);
                idx += 1;
                continue;
            }
            let mut j = idx + 1;
            while j + 1 < k && knots[j + 1] - a <= w {
                j += 1;
            }
            if j == idx + 1 {
                out.push(knots[j]);
                idx = j;
                continue;
            }
            let orig = &knots[idx..=j];
            let path = dp_window(cache, y, a, orig, tau);
            if path.len() - 1 <= j - idx {
                out.extend_from_slice(&path[1..]);
            } else {
                out.extend_from_slice(&knots[idx + 1..=j]);
            }
            idx = j;
        }
        // adjacent merge pass; never drops an interval end
        let mut merged = vec![out[0]];
        let mut i = 1;
        while i + 1 < out.len() {
            let a = *merged.last().expect("merged has the first knot");
            let (_, _, e, _) = fit(cache, y, a, out[i + 1]);
            if e > tau {
                merged.push(out[i]);
            }
            i += 1;
        }
        merged.push(*out.last().expect("out is not empty"));
        knots = merged;
    }
    knots
}

fn dp_all(cache: &mut Cache, y: &[f64], knots: &[usize], pinned: &BTreeSet<usize>, tau: f64, w: usize) -> Vec<usize> {
    let mut out: Vec<usize> = Vec::new();
    let mut start = 0;
    for i in 1..knots.len() {
        if pinned.contains(&knots[i]) || i == knots.len() - 1 {
            let part = dp_interval(cache, y, &knots[start..=i], tau, w);
            if out.is_empty() {
                out.extend(part);
            } else {
                out.extend_from_slice(&part[1..]);
            }
            start = i;
        }
    }
    out
}

// ------------------------------------------------------------------ curves and their float32 evaluation

struct Curve {
    ticks: Vec<usize>,
    hr_y: Vec<f64>, // right handle value of key k (segment k), last unused
    hl_y: Vec<f64>, // left handle value of key k (segment k-1), first unused
}

fn build(cache: &mut Cache, y: &[f64], knots: &[usize]) -> Curve {
    let m = knots.len();
    let mut hr_y = vec![0.0; m];
    let mut hl_y = vec![0.0; m];
    for k in 0..m - 1 {
        let (hr, hl, _, _) = fit(cache, y, knots[k], knots[k + 1]);
        hr_y[k] = hr;
        hl_y[k + 1] = hl;
    }
    Curve { ticks: knots.to_vec(), hr_y, hl_y }
}

fn f32r(v: f64) -> f64 {
    f64::from(v as f32)
}

/// The curve at every tick `0..n` as Blender holds it: key values and handle values rounded to `float32`.
fn eval(cache: &mut Cache, c: &Curve, y: &[f64], out: &mut [f64]) {
    for k in 0..c.ticks.len() - 1 {
        let (a, b) = (c.ticks[k], c.ticks[k + 1]);
        let bs = cache.get(b - a);
        let (va, vb) = (f32r(y[a]), f32r(y[b]));
        let (hr, hl) = (f32r(c.hr_y[k]), f32r(c.hl_y[k + 1]));
        for i in 0..=b - a {
            out[a + i] = bs.b[0][i] * va + bs.b[1][i] * hr + bs.b[2][i] * hl + bs.b[3][i] * vb;
        }
    }
}

/// The curve at `m` interior points of every tick interval: `out[t * m + j]` is at `t + (j + 1) / (m + 1)`.
fn eval_sub(c: &Curve, y: &[f64], m: usize, out: &mut [f64]) {
    for k in 0..c.ticks.len() - 1 {
        let (a, b) = (c.ticks[k], c.ticks[k + 1]);
        let l = (b - a) as f64;
        let (va, vb) = (f32r(y[a]), f32r(y[b]));
        let (hr, hl) = (f32r(c.hr_y[k]), f32r(c.hl_y[k + 1]));
        for t in a..b {
            for j in 0..m {
                let s = ((t - a) as f64 + (j + 1) as f64 / (m + 1) as f64) / l;
                let r = 1.0 - s;
                out[t * m + j] = r * r * r * va + 3.0 * r * r * s * hr + 3.0 * r * s * s * hl + s * s * s * vb;
            }
        }
    }
}

/// The dense clip interpolated linearly at the interior points: the reference of a shutter sample between ticks.
fn reference_sub(y: &[f64], m: usize) -> Vec<f64> {
    let n = y.len();
    let mut out = vec![0.0; (n - 1) * m];
    for t in 0..n - 1 {
        for j in 0..m {
            let u = (j + 1) as f64 / (m + 1) as f64;
            out[t * m + j] = y[t] * (1.0 - u) + y[t + 1] * u;
        }
    }
    out
}

fn finish_curve(c: &Curve, y: &[f64], tick_frames: &[f64]) -> ChannelCurve {
    let m = c.ticks.len();
    let frames: Vec<f64> = c.ticks.iter().map(|&t| tick_frames[t]).collect();
    let values: Vec<f64> = c.ticks.iter().map(|&t| y[t]).collect();
    let mut hl = vec![[0.0; 2]; m];
    let mut hr = vec![[0.0; 2]; m];
    for k in 0..m - 1 {
        let hf = (frames[k + 1] - frames[k]) / 3.0;
        hr[k] = [frames[k] + hf, c.hr_y[k]];
        hl[k + 1] = [frames[k + 1] - hf, c.hl_y[k + 1]];
    }
    let hf0 = if m > 1 { (frames[1] - frames[0]) / 3.0 } else { 1.0 / 3.0 };
    hl[0] = [frames[0] - hf0, if m > 1 { values[0] - (hr[0][1] - values[0]) } else { values[0] }];
    let hfe = if m > 1 { (frames[m - 1] - frames[m - 2]) / 3.0 } else { 1.0 / 3.0 };
    hr[m - 1] =
        [frames[m - 1] + hfe, if m > 1 { values[m - 1] + (values[m - 1] - hl[m - 1][1]) } else { values[m - 1] }];
    ChannelCurve { ticks: c.ticks.clone(), frames, values, hl, hr }
}

// ------------------------------------------------------------------ FK helpers

struct World<'a> {
    fk: &'a Fk,
    nh: usize,
}

impl World<'_> {
    /// World positions of every object at tick `t` from channel signals `y` (`nc` columns of `n`).
    fn at(&self, y: &[Vec<f64>], t: usize, out: &mut [[f64; 3]]) -> Result<()> {
        let rp = [y[0][t], y[1][t], y[2][t]];
        let q = normalised(&[y[3][t], y[4][t], y[5][t], y[6][t]])?;
        let theta: Vec<f64> = (0..self.nh).map(|h| self.fk.theta_of(h, y[ROOT_CHANNELS + h][t])).collect();
        for (o, slot) in out.iter_mut().enumerate() {
            *slot = self.fk.world(o, rp, &q, &theta);
        }
        Ok(())
    }
}

/// World error in millimetres of the signals `hat` against the truth positions, for every tick and object.
fn errors(w: &World, hat: &[Vec<f64>], truth: &[[f64; 3]], k: usize, count: usize) -> Result<Vec<f64>> {
    let mut err = vec![0.0; count * k];
    let mut buf = vec![[0.0; 3]; k];
    for t in 0..count {
        w.at(hat, t, &mut buf)?;
        for o in 0..k {
            let (p, q) = (buf[o], truth[t * k + o]);
            err[t * k + o] = ((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2) + (p[2] - q[2]).powi(2)).sqrt() * 1000.0;
        }
    }
    if err.iter().any(|e| !e.is_finite()) {
        return Err(rules("a non-finite world error while reducing"));
    }
    Ok(err)
}

/// World positions `count x k` of channel signals `y` (`nc` columns of `count`).
fn positions_of(fk: &Fk, y: &[Vec<f64>], count: usize, nh: usize) -> Result<Vec<[f64; 3]>> {
    let k = fk.objects.len();
    let w = World { fk, nh };
    let mut out = vec![[0.0; 3]; count * k];
    let mut buf = vec![[0.0; 3]; k];
    for t in 0..count {
        w.at(y, t, &mut buf)?;
        out[t * k..(t + 1) * k].copy_from_slice(&buf);
    }
    Ok(out)
}

/// The dense truth positions `n x k` (flat, `t * k + object`) of `values`.
pub fn truth_positions(fk: &Fk, values: &[f64], n: usize) -> Result<Vec<[f64; 3]>> {
    let nc = ROOT_CHANNELS + fk.hinges.len();
    if values.len() != n * nc {
        return Err(rules(format!("{} values for {n} ticks of {nc} channels", values.len())));
    }
    let k = fk.objects.len();
    let mut out = vec![[0.0; 3]; n * k];
    for t in 0..n {
        let r = &values[t * nc..(t + 1) * nc];
        let q = normalised(&[r[3], r[4], r[5], r[6]])?;
        let theta: Vec<f64> = (0..fk.hinges.len()).map(|h| fk.theta_of(h, r[ROOT_CHANNELS + h])).collect();
        for o in 0..k {
            out[t * k + o] = fk.world(o, [r[0], r[1], r[2]], &q, &theta);
        }
    }
    Ok(out)
}

/// Stage 1: lever arm per channel, metres.
#[allow(clippy::needless_range_loop)]
fn lever_arms(fk: &Fk, y: &[Vec<f64>], truth: &[[f64; 3]], n: usize, floor: f64) -> Vec<f64> {
    let k = fk.objects.len();
    let nh = fk.hinges.len();
    let mut r_root = 0.0f64;
    for t in 0..n {
        for o in 0..k {
            let p = truth[t * k + o];
            let d = ((p[0] - y[0][t]).powi(2) + (p[1] - y[1][t]).powi(2) + (p[2] - y[2][t]).powi(2)).sqrt();
            r_root = r_root.max(d);
        }
    }
    let mut lever = vec![0.0; ROOT_CHANNELS + nh];
    lever[..3].fill(1.0);
    lever[3..ROOT_CHANNELS].fill(2.0 * r_root);
    let mut hinge_max = vec![0.0f64; nh];
    for obj in &fk.objects {
        for t in 0..n {
            let mut p = obj.rest;
            for &h in obj.chain.iter().rev() {
                let hg = &fk.hinges[h];
                let r = [p[0] - hg.anchor[0], p[1] - hg.anchor[1], p[2] - hg.anchor[2]];
                let u = hg.axis;
                let c = [r[1] * u[2] - r[2] * u[1], r[2] * u[0] - r[0] * u[2], r[0] * u[1] - r[1] * u[0]];
                let perp = (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt();
                hinge_max[h] = hinge_max[h].max(perp);
                p = crate::fk::rodrigues(p, hg.anchor, hg.axis, fk.theta_of(h, y[ROOT_CHANNELS + h][t]));
            }
        }
    }
    for h in 0..nh {
        lever[ROOT_CHANNELS + h] = if hinge_max[h] > 1e-6 { hinge_max[h] } else { floor };
    }
    lever
}

// ------------------------------------------------------------------ the reducer

/// Reduce `sig` for the rig `fk`. `n >= 2`; the pins must contain `0` and `n - 1`.
pub fn reduce(fk: &Fk, sig: &DenseSignals, opt: &ReduceOpts) -> Result<Reduction> {
    opt.validate()?;
    let (n, nh) = (sig.n, fk.hinges.len());
    let nc = ROOT_CHANNELS + nh;
    let k = fk.objects.len();
    if n < 2 || sig.values.len() != n * nc || sig.tick_frames.len() != n {
        return Err(rules(format!(
            "reduce: {n} ticks, {} values, {} frames for {nc} channels",
            sig.values.len(),
            sig.tick_frames.len()
        )));
    }
    if sig.values.iter().chain(sig.tick_frames).any(|v| !v.is_finite()) {
        return Err(rules("reduce: the dense signals hold a non-finite number"));
    }
    if sig.tick_frames.windows(2).any(|w| w[1] <= w[0]) {
        return Err(rules("reduce: tick frames are not strictly increasing"));
    }
    if !sig.pinned.contains(&0) || !sig.pinned.contains(&(n - 1)) || sig.pinned.iter().any(|&p| p >= n) {
        return Err(rules("reduce: the pins must hold the first and the last tick and stay inside the clip"));
    }
    let y: Vec<Vec<f64>> = (0..nc).map(|c| (0..n).map(|t| sig.values[t * nc + c]).collect()).collect();
    let truth = truth_positions(fk, sig.values, n)?;
    let eps_safe = opt.eps_safe_mm();
    let lever = lever_arms(fk, &y, &truth, n, opt.r_floor_m);
    let mut cache = Cache::new(n);
    let taus: Vec<f64> = lever.iter().map(|r| opt.alpha * eps_safe / 1000.0 / r).collect();
    // stage 2
    let schn: Vec<Vec<usize>> = (0..nc).map(|c| schneider(&mut cache, &y[c], taus[c], sig.pinned)).collect();
    let keys_schneider: usize = schn.iter().map(Vec::len).sum();
    // stage 3
    let dp: Vec<Vec<usize>> =
        (0..nc).map(|c| dp_all(&mut cache, &y[c], &schn[c], sig.pinned, taus[c], opt.dp_window)).collect();
    let keys_dp: usize = dp.iter().map(Vec::len).sum();
    let mut curves: Vec<Curve> = (0..nc).map(|c| build(&mut cache, &y[c], &dp[c])).collect();
    let mut hat: Vec<Vec<f64>> = vec![vec![0.0; n]; nc];
    for c in 0..nc {
        eval(&mut cache, &curves[c], &y[c], &mut hat[c]);
    }
    let mut sets: Vec<BTreeSet<usize>> = dp.iter().map(|v| v.iter().copied().collect()).collect();
    // stage 4
    let w = World { fk, nh };
    let m = opt.subticks;
    let np = (n - 1) * m;
    let ref_sub: Vec<Vec<f64>> = if m > 0 { y.iter().map(|c| reference_sub(c, m)).collect() } else { vec![] };
    let truth_sub = if m > 0 { positions_of(fk, &ref_sub, np, nh)? } else { vec![] };
    let mut hat_sub: Vec<Vec<f64>> = if m > 0 { vec![vec![0.0; np]; nc] } else { vec![] };
    if m > 0 {
        for c in 0..nc {
            eval_sub(&curves[c], &y[c], m, &mut hat_sub[c]);
        }
    }
    let mut iters = 0usize;
    let mut initial_max = None;
    let (final_max, final_sub);
    loop {
        let err = errors(&w, &hat, &truth, k, n)?;
        let tick_max: Vec<f64> = (0..n).map(|t| err[t * k..(t + 1) * k].iter().copied().fold(0.0, f64::max)).collect();
        let cur_tick = tick_max.iter().copied().fold(0.0, f64::max);
        let (err_sub, sub_max) = if m > 0 {
            let e = errors(&w, &hat_sub, &truth_sub, k, np)?;
            let mx: Vec<f64> = (0..np).map(|p| e[p * k..(p + 1) * k].iter().copied().fold(0.0, f64::max)).collect();
            (e, mx)
        } else {
            (vec![], vec![])
        };
        let cur_sub = sub_max.iter().copied().fold(0.0, f64::max);
        let cur_max = cur_tick.max(cur_sub);
        initial_max.get_or_insert(cur_max);
        if cur_max <= eps_safe {
            final_max = cur_tick;
            final_sub = (m > 0).then_some(cur_sub);
            break;
        }
        iters += 1;
        if iters > opt.max_iters {
            return Ok(Reduction::NoConverge {
                reason: format!("stage 4 did not converge in {} iterations", opt.max_iters),
                max_mm: cur_max,
                iters,
            });
        }
        // probes `0..n` are ticks, `n..n + np` are interior points of the tick intervals
        let mut fail: Vec<(f64, usize)> =
            (0..n).filter(|&t| tick_max[t] > eps_safe).map(|t| (tick_max[t], t)).collect();
        fail.extend((0..np).filter(|&p| sub_max[p] > eps_safe).map(|p| (sub_max[p], n + p)));
        fail.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        let mut used = vec![false; n];
        let mut peaks = Vec::new();
        for (_, id) in fail {
            let (t, t_hi) = if id < n { (id, id) } else { ((id - n) / m, (id - n) / m + 1) };
            if used[t] || used[t_hi] {
                continue;
            }
            peaks.push(id);
            let lo = t.saturating_sub(opt.min_sep);
            let hi = (t_hi + opt.min_sep + 1).min(n);
            used[lo..hi].fill(true);
        }
        let mut dirty: BTreeSet<usize> = BTreeSet::new();
        for &id in &peaks {
            // what the curves hold, what the dense clip says, the error per object and the ticks a key may go on
            let (hv, rv, row, cands): (Vec<f64>, Vec<f64>, &[f64], Vec<usize>) = if id < n {
                (
                    (0..nc).map(|c| hat[c][id]).collect(),
                    (0..nc).map(|c| y[c][id]).collect(),
                    &err[id * k..(id + 1) * k],
                    vec![id],
                )
            } else {
                let p = id - n;
                let (t, j) = (p / m, p % m);
                let near_first = (j + 1) as f64 / (m + 1) as f64 <= 0.5;
                let cands = if near_first { vec![t, t + 1] } else { vec![t + 1, t] };
                (
                    (0..nc).map(|c| hat_sub[c][p]).collect(),
                    (0..nc).map(|c| ref_sub[c][p]).collect(),
                    &err_sub[p * k..(p + 1) * k],
                    cands,
                )
            };
            let obj = (0..k).max_by(|&a, &b| row[a].total_cmp(&row[b]).then(b.cmp(&a))).expect("k > 0");
            let ptrue = if id < n { truth[id * k + obj] } else { truth_sub[(id - n) * k + obj] };
            let rp = [hv[0], hv[1], hv[2]];
            let rq_raw = [hv[3], hv[4], hv[5], hv[6]];
            let theta: Vec<f64> = (0..nh).map(|h| fk.theta_of(h, hv[ROOT_CHANNELS + h])).collect();
            let phat = fk.world(obj, rp, &normalised(&rq_raw)?, &theta);
            let ev = [phat[0] - ptrue[0], phat[1] - ptrue[1], phat[2] - ptrue[2]];
            let en = (ev[0] * ev[0] + ev[1] * ev[1] + ev[2] * ev[2]).sqrt();
            if en <= 1e-12 {
                continue;
            }
            let dir = [ev[0] / en, ev[1] / en, ev[2] / en];
            let anc: Vec<usize> =
                (0..ROOT_CHANNELS).chain(fk.objects[obj].chain.iter().map(|&h| ROOT_CHANNELS + h)).collect();
            let free = |c: usize| cands.iter().any(|t| !sets[c].contains(t));
            let mut scores: Vec<(f64, usize)> = Vec::new();
            for &c in &anc {
                if !free(c) {
                    continue;
                }
                let truth_v = rv[c];
                if (hv[c] - truth_v).abs() < 1e-12 {
                    continue;
                }
                let (mut rp2, mut rq2, mut th2) = (rp, rq_raw, theta.clone());
                if c < 3 {
                    rp2[c] = truth_v;
                } else if c < ROOT_CHANNELS {
                    rq2[c - 3] = truth_v;
                } else {
                    th2[c - ROOT_CHANNELS] = fk.theta_of(c - ROOT_CHANNELS, truth_v);
                }
                let q2 = normalised(&rq2)?;
                let prest = fk.world(obj, rp2, &q2, &th2);
                let contrib =
                    (phat[0] - prest[0]) * dir[0] + (phat[1] - prest[1]) * dir[1] + (phat[2] - prest[2]) * dir[2];
                scores.push((contrib, c));
            }
            if scores.is_empty() {
                continue;
            }
            scores.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            let (best_contrib, mut best) = scores[0];
            if best_contrib <= 0.0 {
                let mut fb: Vec<(f64, usize)> =
                    anc.iter().filter(|&&c| free(c)).map(|&c| (lever[c] * (hv[c] - rv[c]).abs(), c)).collect();
                if fb.is_empty() {
                    continue;
                }
                fb.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
                best = fb[0].1;
            }
            let pick = |set: &BTreeSet<usize>| cands.iter().copied().find(|t| !set.contains(t)).expect("free channel");
            let tk = pick(&sets[best]);
            sets[best].insert(tk);
            dirty.insert(best);
            if en * 1000.0 > 1.8 * eps_safe && scores.len() >= 2 {
                let (sc, sci) = scores[1];
                if sc > 0.5 * best_contrib && sc * 1000.0 > 0.35 * eps_safe {
                    let tk2 = pick(&sets[sci]);
                    sets[sci].insert(tk2);
                    dirty.insert(sci);
                }
            }
        }
        if dirty.is_empty() {
            return Ok(Reduction::NoConverge {
                reason: "stage 4 stalled: no channel can take a new key".into(),
                max_mm: cur_max,
                iters,
            });
        }
        for &c in &dirty {
            let ks: Vec<usize> = sets[c].iter().copied().collect();
            curves[c] = build(&mut cache, &y[c], &ks);
            eval(&mut cache, &curves[c], &y[c], &mut hat[c]);
            if m > 0 {
                eval_sub(&curves[c], &y[c], m, &mut hat_sub[c]);
            }
        }
    }
    let out: Vec<ChannelCurve> = (0..nc).map(|c| finish_curve(&curves[c], &y[c], sig.tick_frames)).collect();
    let keys_per_channel: Vec<usize> = out.iter().map(|c| c.ticks.len()).collect();
    let report = ReduceReport {
        eps_mm: opt.eps_mm,
        eps_safe_mm: eps_safe,
        keys_schneider,
        keys_dp,
        keys_final: keys_per_channel.iter().sum(),
        keys_dense: n * nc,
        fk_iters: iters,
        initial_max_mm: initial_max.unwrap_or(0.0),
        final_max_mm: final_max,
        subticks: m,
        final_sub_max_mm: final_sub,
        keys_per_channel,
        lever_m: lever,
    };
    Ok(Reduction::Done(out, report))
}

impl ReduceReport {
    /// The report as JSON for `plan.json`.
    pub fn to_json(&self) -> Value {
        json!({
            "eps_mm": self.eps_mm, "eps_safe_mm": self.eps_safe_mm,
            "keys_schneider": self.keys_schneider, "keys_dp": self.keys_dp, "keys_final": self.keys_final,
            "keys_dense": self.keys_dense, "fk_iters": self.fk_iters,
            "initial_max_mm": self.initial_max_mm, "final_max_mm_f32_sim": self.final_max_mm,
            "subticks": self.subticks, "final_sub_max_mm_f32_sim": self.final_sub_max_mm,
            "keys_per_channel": self.keys_per_channel, "lever_m": self.lever_m,
        })
    }
}

/// Evaluate reduced curves back to dense signals at every tick (`float32` rounded like Blender stores them).
/// Used by the glTF writer and by tests; shares the evaluator with stage 4.
pub fn evaluate_curves(curves: &[ChannelCurve], n: usize) -> Result<Vec<Vec<f64>>> {
    let mut out = Vec::with_capacity(curves.len());
    let mut cache = Cache::new(n);
    for c in curves {
        if c.ticks.first() != Some(&0) || c.ticks.last() != Some(&(n - 1)) || c.ticks.len() < 2 {
            return Err(rules("a reduced curve does not span the clip"));
        }
        let cv = Curve {
            ticks: c.ticks.clone(),
            hr_y: c.hr.iter().map(|h| h[1]).collect(),
            hl_y: c.hl.iter().map(|h| h[1]).collect(),
        };
        let mut y = vec![0.0; n];
        for (k, &t) in c.ticks.iter().enumerate() {
            y[t] = c.values[k];
        }
        let mut hat = vec![0.0; n];
        eval(&mut cache, &cv, &y, &mut hat);
        out.push(hat);
    }
    Ok(out)
}

/// Evaluate reduced curves at `m` interior points of every tick interval (`out[c][t * m + j]` is at
/// `t + (j + 1) / (m + 1)`), `float32` rounded like Blender stores the keys. For tests and for the gates' reference.
pub fn evaluate_curves_sub(curves: &[ChannelCurve], n: usize, m: usize) -> Result<Vec<Vec<f64>>> {
    let mut out = Vec::with_capacity(curves.len());
    for c in curves {
        if c.ticks.first() != Some(&0) || c.ticks.last() != Some(&(n - 1)) || c.ticks.len() < 2 {
            return Err(rules("a reduced curve does not span the clip"));
        }
        let cv = Curve {
            ticks: c.ticks.clone(),
            hr_y: c.hr.iter().map(|h| h[1]).collect(),
            hl_y: c.hl.iter().map(|h| h[1]).collect(),
        };
        let mut y = vec![0.0; n];
        for (k, &t) in c.ticks.iter().enumerate() {
            y[t] = c.values[k];
        }
        let mut hat = vec![0.0; (n - 1) * m];
        eval_sub(&cv, &y, m, &mut hat);
        out.push(hat);
    }
    Ok(out)
}
