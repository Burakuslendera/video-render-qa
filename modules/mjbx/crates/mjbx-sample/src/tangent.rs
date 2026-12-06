//! Knot tangents for piecewise cubic Hermite curves.
//!
//! All three rules work on the interval slopes `d[k] = (y[k+1] - y[k]) / h[k]`, so the same code serves a
//! scalar channel and one component of an angular-velocity tangent (where `d[k]` is the constant body rate
//! of the geodesic between two key orientations).
//!
//! - [`pchip_from_slopes`]: Fritsch & Carlson 1980, in the weighted harmonic mean form of Fritsch & Butland
//!   1984 (the form `scipy.interpolate.PchipInterpolator` uses): zero at a sign change or a flat neighbour,
//!   three-point shape-preserving ends. No overshoot between keys.
//! - [`akima_from_slopes`]: Akima 1970, ends extended by two points on the parabola through the end keys (the
//!   construction of the paper); the "equal weights" fallback uses the relative test of
//!   `scipy.interpolate.Akima1DInterpolator` (`1e-9` of the largest weight sum).
//! - [`bessel_from_slopes`]: the three-point parabolic ("Bessel") tangent, `m_i = (h_i d_{i-1} + h_{i-1} d_i) /
//!   (h_{i-1} + h_i)` (de Boor, "A Practical Guide to Splines", 1978, ch. IV; Catmull-Rom 1974 for equal
//!   spacing). Exact for quadratics, so a ballistic parabola sampled at the keys is reproduced exactly; it can
//!   overshoot. Added after the D3 measurement showed PCHIP / Akima breaking ballistic flights (see the PR).
//! - [`fc_limit`]: the Fritsch-Carlson region condition `alpha^2 + beta^2 <= 9` applied to given tangents
//!   (recorded velocities), interval by interval, left to right. Knots marked `fixed` are never changed.

/// Interval slopes `(y[k+1] - y[k]) / h[k]` and widths `h[k]`. The caller guarantees `t` strictly increasing.
pub fn slopes(t: &[f64], y: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let h: Vec<f64> = t.windows(2).map(|w| w[1] - w[0]).collect();
    let d: Vec<f64> = y.windows(2).zip(&h).map(|(w, hk)| (w[1] - w[0]) / hk).collect();
    (h, d)
}

fn sgn(x: f64) -> f64 {
    if x > 0.0 {
        1.0
    } else if x < 0.0 {
        -1.0
    } else {
        0.0
    }
}

/// Three-point end tangent with the PCHIP shape rules (`scipy` `_edge_case`).
fn pchip_edge(h0: f64, h1: f64, d0: f64, d1: f64) -> f64 {
    let m = ((2.0 * h0 + h1) * d0 - h0 * d1) / (h0 + h1);
    if sgn(m) != sgn(d0) {
        0.0
    } else if sgn(d0) != sgn(d1) && m.abs() > 3.0 * d0.abs() {
        3.0 * d0
    } else {
        m
    }
}

/// PCHIP tangents at `h.len() + 1` knots from interval widths `h` and slopes `d` (`h.len() >= 1`).
pub fn pchip_from_slopes(h: &[f64], d: &[f64]) -> Vec<f64> {
    let nk = h.len() + 1;
    if nk == 2 {
        return vec![d[0], d[0]];
    }
    let mut m = vec![0.0; nk];
    for k in 1..nk - 1 {
        let (a, b) = (d[k - 1], d[k]);
        if a == 0.0 || b == 0.0 || sgn(a) != sgn(b) {
            m[k] = 0.0;
        } else {
            let w1 = 2.0 * h[k] + h[k - 1];
            let w2 = h[k] + 2.0 * h[k - 1];
            m[k] = (w1 + w2) / (w1 / a + w2 / b);
        }
    }
    m[0] = pchip_edge(h[0], h[1], d[0], d[1]);
    m[nk - 1] = pchip_edge(h[nk - 2], h[nk - 3], d[nk - 2], d[nk - 3]);
    m
}

/// Bessel (three-point parabola) tangents at `h.len() + 1` knots (`h.len() >= 1`). The end tangents are the slope
/// of the parabola through the first / last three knots (no shape rule).
pub fn bessel_from_slopes(h: &[f64], d: &[f64]) -> Vec<f64> {
    let nk = h.len() + 1;
    if nk == 2 {
        return vec![d[0], d[0]];
    }
    let mut m = vec![0.0; nk];
    for k in 1..nk - 1 {
        m[k] = (h[k] * d[k - 1] + h[k - 1] * d[k]) / (h[k - 1] + h[k]);
    }
    m[0] = ((2.0 * h[0] + h[1]) * d[0] - h[0] * d[1]) / (h[0] + h[1]);
    m[nk - 1] = ((2.0 * h[nk - 2] + h[nk - 3]) * d[nk - 2] - h[nk - 2] * d[nk - 3]) / (h[nk - 2] + h[nk - 3]);
    m
}

/// Akima 1970 tangents at `d.len() + 1` knots from interval slopes `d` (`d.len() >= 1`).
pub fn akima_from_slopes(d: &[f64]) -> Vec<f64> {
    let ns = d.len();
    if ns == 1 {
        return vec![d[0], d[0]];
    }
    // extended slope list e[j] = slope (j - 2), j = 0 .. ns + 3
    let mut e = vec![0.0; ns + 4];
    e[2..ns + 2].copy_from_slice(d);
    e[1] = 2.0 * e[2] - e[3];
    e[0] = 2.0 * e[1] - e[2];
    e[ns + 2] = 2.0 * e[ns + 1] - e[ns];
    e[ns + 3] = 2.0 * e[ns + 2] - e[ns + 1];
    let nk = ns + 1;
    // knot i uses slopes i-2, i-1, i, i+1, i.e. e[i], e[i+1], e[i+2], e[i+3]
    let w: Vec<(f64, f64)> = (0..nk).map(|i| ((e[i + 3] - e[i + 2]).abs(), (e[i + 1] - e[i]).abs())).collect();
    let wmax = w.iter().map(|(a, b)| a + b).fold(f64::NEG_INFINITY, f64::max);
    (0..nk)
        .map(|i| {
            let (w1, w2) = w[i];
            if w1 + w2 > 1e-9 * wmax {
                (w1 * e[i + 1] + w2 * e[i + 2]) / (w1 + w2)
            } else {
                0.5 * (e[i + 1] + e[i + 2])
            }
        })
        .collect()
}

/// A slope with `|d| <= FLAT_REL * max|d|` is a flat interval for [`fc_limit`]. Round-off in `q* q` leaves a
/// "flat" interval with a slope like 1e-18 instead of 0 (D3 audit, A02: the first clip key's y tangent went
/// from 0.0449 to 1.3e-15 through `m / d`); one rule for exact zero and round-off zero.
// threshold-source: M (D3 audit A02 round-off slope threshold separating flat intervals from real slopes)
pub const FLAT_REL: f64 = 1e-12;

/// Apply the Fritsch-Carlson region condition to tangents `m` (one per knot) against slopes `d`, left to right.
/// For an interval with `d` not flat, `alpha = m[k] / d`, `beta = m[k+1] / d`; when `alpha^2 + beta^2 > 9` both are
/// scaled by `3 / sqrt(alpha^2 + beta^2)`. A `fixed` knot is never changed: the free end alone is reduced until the
/// condition holds (to zero if the fixed end alone violates it). Flat intervals (`|d| <= FLAT_REL * max|d|`,
/// exact zero included) are left alone: the condition is undefined there.
///
/// Only the circle step of Fritsch & Carlson 1980 is applied. The sign step (zero a tangent whose sign
/// disagrees with a neighbouring slope) and the zeroing of tangents on flat intervals are not part of this
/// function; recorded velocities may legitimately disagree with the slopes. Returns `(scaled, unresolved)`: intervals whose tangents were changed, and
/// intervals that still violate the condition because both ends are fixed or the fixed end alone exceeds 3.
pub fn fc_limit(m: &mut [f64], d: &[f64], fixed: &[bool]) -> (usize, usize) {
    let (mut scaled, mut unresolved) = (0, 0);
    let flat = FLAT_REL * d.iter().fold(0.0f64, |a, x| a.max(x.abs()));
    for k in 0..d.len() {
        let dk = d[k];
        if dk.abs() <= flat {
            continue;
        }
        let (a, b) = (m[k] / dk, m[k + 1] / dk);
        let s = a * a + b * b;
        if s <= 9.0 {
            continue;
        }
        match (fixed[k], fixed[k + 1]) {
            (false, false) => {
                let tau = 3.0 / s.sqrt();
                m[k] = tau * a * dk;
                m[k + 1] = tau * b * dk;
                scaled += 1;
            }
            (true, true) => unresolved += 1,
            (fk, _) => {
                // one end fixed: shrink the free one so that fixed^2 + free^2 <= 9
                let (fixed_ratio, free_idx, free_ratio) = if fk { (a, k + 1, b) } else { (b, k, a) };
                let room = 9.0 - fixed_ratio * fixed_ratio;
                if room <= 0.0 {
                    m[free_idx] = 0.0;
                    unresolved += 1;
                } else {
                    m[free_idx] = room.sqrt() * sgn(free_ratio) * dk;
                }
                scaled += 1;
            }
        }
    }
    (scaled, unresolved)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pchip_matches_scipy_reference_values() {
        // scipy.interpolate.PchipInterpolator(x, y).derivative()(x) for x = [0, 1, 3, 4, 7], y = [0, 1, 1.5, 3, 2.5]
        let t = [0.0, 1.0, 3.0, 4.0, 7.0];
        let y = [0.0, 1.0, 1.5, 3.0, 2.5];
        let (h, d) = slopes(&t, &y);
        let m = pchip_from_slopes(&h, &d);
        let want = [1.25, 0.42857142857142855, 0.4655172413793104, 0.0, -0.5000000000000001];
        for (a, b) in m.iter().zip(want) {
            assert!((a - b).abs() < 1e-12, "{m:?}");
        }
    }

    #[test]
    fn akima_matches_scipy_reference_values() {
        // scipy.interpolate.Akima1DInterpolator(x, y).derivative()(x), same data
        let t = [0.0, 1.0, 3.0, 4.0, 7.0];
        let y = [0.0, 1.0, 1.5, 3.0, 2.5];
        let (_, d) = slopes(&t, &y);
        let m = akima_from_slopes(&d);
        let want = [1.375, 0.71875, 0.6379310344827586, 0.7857142857142856, -0.9999999999999998];
        for (a, b) in m.iter().zip(want) {
            assert!((a - b).abs() < 1e-12, "{m:?}");
        }
    }

    #[test]
    fn bessel_is_exact_for_quadratics() {
        let t = [0.0, 0.3, 0.45, 1.0, 1.7];
        let f = |x: f64| 2.0 * x * x - 3.0 * x + 1.0;
        let y: Vec<f64> = t.iter().map(|&x| f(x)).collect();
        let (h, d) = slopes(&t, &y);
        let m = bessel_from_slopes(&h, &d);
        for (x, mm) in t.iter().zip(m) {
            assert!((mm - (4.0 * x - 3.0)).abs() < 1e-12, "{mm} at {x}");
        }
    }

    #[test]
    fn fc_limit_scales_into_the_circle_and_respects_fixed() {
        let d = [1.0];
        let mut m = [4.0, 4.0];
        assert_eq!(fc_limit(&mut m, &d, &[false, false]), (1, 0));
        assert!((m[0] * m[0] + m[1] * m[1] - 9.0).abs() < 1e-12);
        let mut m = [2.0, 4.0];
        assert_eq!(fc_limit(&mut m, &d, &[true, false]), (1, 0));
        assert_eq!(m[0], 2.0);
        assert!((m[0] * m[0] + m[1] * m[1] - 9.0).abs() < 1e-12);
        let mut m = [4.0, 1.0];
        assert_eq!(fc_limit(&mut m, &d, &[true, false]), (1, 1));
        assert_eq!(m, [4.0, 0.0]);
        let mut m = [4.0, 4.0];
        assert_eq!(fc_limit(&mut m, &d, &[true, true]), (0, 1));
        assert_eq!(m, [4.0, 4.0]);
        let mut m = [1.0, 1.0];
        assert_eq!(fc_limit(&mut m, &d, &[false, false]), (0, 0));
    }

    #[test]
    fn fc_limit_keeps_the_sign_of_the_free_tangent_next_to_a_fixed_one() {
        // the free end is the right one (fixed left): a negative free tangent stays negative
        let d = [1.0];
        let mut m = [2.0, -4.0];
        assert_eq!(fc_limit(&mut m, &d, &[true, false]), (1, 0));
        assert!((m[1] + 5f64.sqrt()).abs() < 1e-12, "{m:?}");
        // the free end is the left one (fixed right), negative slope and positive tangent
        let d = [-1.0];
        let mut m = [4.0, -2.0];
        assert_eq!(fc_limit(&mut m, &d, &[false, true]), (1, 0));
        assert!((m[0] - 5f64.sqrt()).abs() < 1e-12, "{m:?}"); // the tangent was +4, it stays positive
        assert_eq!(m[1], -2.0);
        // a free tangent of the opposite sign to the slope keeps its own sign (no sign step)
        let d = [1.0];
        let mut m = [-4.0, 2.0];
        assert_eq!(fc_limit(&mut m, &d, &[false, true]), (1, 0));
        assert!((m[0] + 5f64.sqrt()).abs() < 1e-12 && m[1] == 2.0, "{m:?}");
    }

    #[test]
    fn fc_limit_treats_roundoff_slope_as_flat() {
        // A02: a slope of -8.7e-19 next to slopes of order 1 is round-off of an exactly flat interval
        for tiny in [0.0, -8.7e-19, 8.7e-19, 1e-13] {
            let d = [1.0, tiny, 1.0];
            let mut m = [0.0449, 0.0449, 0.7, 0.7];
            let before = m;
            assert_eq!(fc_limit(&mut m, &d, &[false; 4]), (0, 0), "{tiny}");
            assert_eq!(m, before, "{tiny}: tangents around a flat interval must not be touched");
        }
        // a slope 1e-9 of the largest is NOT flat: the same tangents are scaled into the circle
        let d = [1.0, 1e-9, 1.0];
        let mut m = [0.0449, 0.0449, 0.7, 0.7];
        let (scaled, _) = fc_limit(&mut m, &d, &[false; 4]);
        assert_eq!(scaled, 1);
        assert!(m[1].abs() < 1e-8 && m[2].abs() < 1e-8, "{m:?}");
        // all slopes flat: nothing happens, and no division by a zero scale
        let mut m = [1.0, 2.0, 3.0];
        assert_eq!(fc_limit(&mut m, &[0.0, 0.0], &[false; 3]), (0, 0));
        assert_eq!(m, [1.0, 2.0, 3.0]);
    }
}
