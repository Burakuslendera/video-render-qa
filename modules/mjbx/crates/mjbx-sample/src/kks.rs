//! Kim-Kim-Shin cumulative cubic Bezier orientation piece (Kim, Kim and Shin 1995, "A general construction
//! scheme for unit quaternion curves with simple high order derivatives").
//!
//! `q(u) = q0 * exp(b1 B1(u)) * exp(b2 B2(u)) * exp(b3 B3(u))`, `u in [0, 1]`, with the cumulative Bernstein
//! basis `B1 = 1 - (1-u)^3`, `B2 = 3u^2 - 2u^3`, `B3 = u^3`. The `b` vectors are half-angle vectors (the
//! `mjbx_core::quat` log/exp convention):
//!
//! - `b1 = h w0 / 6`, `b3 = h w1 / 6`, where `w0`, `w1` are the body-frame angular velocities wanted at the ends
//!   (the body rate of `q0 exp(b B(u))` at `u = 0` is `2 b B'(0) / h = 6 b / h`);
//! - `b2 = log(exp(b1)^-1 q0^-1 q1 exp(b3)^-1)`, so `q(1) = +-q1` (same rotation).
//!
//! The body angular velocity `w = 2 vec(q* dq/dt)` and its time derivative are analytic (see [`KksPiece::eval_u`]):
//! with `Ad(E*) v = E* v E`,
//! `w = (2/h) (Ad(E3*) Ad(E2*) (b1 B1') + Ad(E3*) (b2 B2') + b3 B3')`, and
//! `d/du Ad(E*) v = Ad(E*) v' + 2 B'(u) (Ad(E*) v x b)` for `E = exp(b B(u))`.

use mjbx_core::quat::Quat;

use crate::error::{Result, SampleError};

/// Pure-vector quaternions closer than this to a half turn (|w| of the relative rotation) are ambiguous.
// threshold-source: M (quaternion half-turn scalar-part singularity guard in KKS log)
pub const ANTIPODAL_TOL: f64 = 1e-6;

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn scale(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

/// `E* v E` for a unit quaternion `E`: `v` expressed in the frame rotated by `E` (rotation by `E^-1`).
pub fn rot_inv(e: Quat, v: [f64; 3]) -> [f64; 3] {
    let p = Quat([0.0, v[0], v[1], v[2]]);
    let r = e.conj().mul(p).mul(e);
    [r.0[1], r.0[2], r.0[3]]
}

/// Body-frame rotation vector rate of the geodesic from `qa` to `qb` over `h` seconds: `2 log(qa^-1 qb) / h`.
/// Errors when the two orientations are within [`ANTIPODAL_TOL`] of a half turn apart (`index` names `qa`).
pub fn geodesic_rate(qa: Quat, qb: Quat, h: f64, index: usize) -> Result<[f64; 3]> {
    let rel = qa.conj().mul(qb);
    if rel.0[0].abs() < ANTIPODAL_TOL {
        return Err(SampleError::AntipodalAmbiguous { index });
    }
    Ok(scale(rel.log(), 2.0 / h))
}

/// One KKS piece.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KksPiece {
    /// Start time.
    pub t0: f64,
    /// Length in seconds.
    pub h: f64,
    /// Start orientation (unit).
    pub q0: Quat,
    /// Half-angle control vectors.
    pub b: [[f64; 3]; 3],
}

impl KksPiece {
    /// Build the piece from end orientations and end body angular velocities (rad/s). `index` is the key index
    /// of `q0`, used in errors. Errors when the middle rotation is ambiguous (a half turn).
    pub fn new(t0: f64, h: f64, q0: Quat, q1: Quat, w0: [f64; 3], w1: [f64; 3], index: usize) -> Result<KksPiece> {
        let b1 = scale(w0, h / 6.0);
        let b3 = scale(w1, h / 6.0);
        let mid = Quat::exp(b1).conj().mul(q0.conj()).mul(q1).mul(Quat::exp(b3).conj());
        if mid.0[0].abs() < ANTIPODAL_TOL {
            return Err(SampleError::AntipodalAmbiguous { index });
        }
        let b2 = mid.log();
        Ok(KksPiece { t0, h, q0, b: [b1, b2, b3] })
    }

    /// Orientation, body angular velocity (rad/s) and its time derivative (rad/s^2) at `u in [0, 1]`.
    pub fn eval_u(&self, u: f64) -> (Quat, [f64; 3], [f64; 3]) {
        let s = 1.0 - u;
        let bb = [1.0 - s * s * s, 3.0 * u * u - 2.0 * u * u * u, u * u * u];
        let d1 = [3.0 * s * s, 6.0 * u - 6.0 * u * u, 3.0 * u * u];
        let d2 = [-6.0 * s, 6.0 - 12.0 * u, 6.0 * u];
        let [b1, b2, b3] = self.b;
        let e1 = Quat::exp(scale(b1, bb[0]));
        let e2 = Quat::exp(scale(b2, bb[1]));
        let e3 = Quat::exp(scale(b3, bb[2]));
        let q = self.q0.mul(e1).mul(e2).mul(e3);
        // w-terms (per unit u) and their u-derivatives
        let z = rot_inv(e2, scale(b1, d1[0]));
        let zd = add(rot_inv(e2, scale(b1, d2[0])), scale(cross(z, b2), 2.0 * d1[1]));
        let w1 = rot_inv(e3, z);
        let w1d = add(rot_inv(e3, zd), scale(cross(w1, b3), 2.0 * d1[2]));
        let w2 = rot_inv(e3, scale(b2, d1[1]));
        let w2d = add(rot_inv(e3, scale(b2, d2[1])), scale(cross(w2, b3), 2.0 * d1[2]));
        let w3 = scale(b3, d1[2]);
        let w3d = scale(b3, d2[2]);
        let h = self.h;
        let omega = scale(add(add(w1, w2), w3), 2.0 / h);
        let omega_dot = scale(add(add(w1d, w2d), w3d), 2.0 / (h * h));
        (q, omega, omega_dot)
    }

    /// [`KksPiece::eval_u`] at time `t` (clamped into the piece).
    pub fn eval(&self, t: f64) -> (Quat, [f64; 3], [f64; 3]) {
        self.eval_u(((t - self.t0) / self.h).clamp(0.0, 1.0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit(q: Quat) -> Quat {
        q.normalized().unwrap()
    }

    #[test]
    fn ends_and_end_rates_are_exact() {
        let q0 = unit(Quat::new(0.9, 0.1, -0.3, 0.2));
        let q1 = unit(Quat::new(0.7, 0.4, -0.1, 0.5));
        let (w0, w1) = ([1.0, -2.0, 0.5], [-0.3, 0.8, 2.5]);
        let p = KksPiece::new(0.0, 1.0 / 30.0, q0, q1, w0, w1, 0).unwrap();
        let (qa, wa, _) = p.eval_u(0.0);
        let (qb, wb, _) = p.eval_u(1.0);
        assert!(qa.angle_to(q0) < 1e-15);
        assert!(qb.angle_to(q1) < 1e-12, "{}", qb.angle_to(q1));
        for i in 0..3 {
            assert!((wa[i] - w0[i]).abs() < 1e-12 && (wb[i] - w1[i]).abs() < 1e-12, "{wa:?} {wb:?}");
        }
    }

    #[test]
    fn rates_match_finite_differences() {
        let q0 = unit(Quat::new(0.2, 0.9, -0.3, 0.2));
        let q1 = unit(Quat::new(0.1, 0.8, 0.1, 0.5));
        let p = KksPiece::new(0.0, 0.05, q0, q1, [3.0, -2.0, 0.5], [-0.3, 4.0, 2.5], 0).unwrap();
        let eps = 1e-6;
        for i in 1..20 {
            let t = 0.05 * i as f64 / 20.0;
            let (q, w, wd) = p.eval(t);
            let (qp, wp, _) = p.eval(t + eps);
            let (qm, wm, _) = p.eval(t - eps);
            // body rate from the quaternion derivative
            let dq = Quat([
                (qp.0[0] - qm.0[0]) / (2.0 * eps),
                (qp.0[1] - qm.0[1]) / (2.0 * eps),
                (qp.0[2] - qm.0[2]) / (2.0 * eps),
                (qp.0[3] - qm.0[3]) / (2.0 * eps),
            ]);
            let r = q.conj().mul(dq);
            for k in 0..3 {
                assert!((2.0 * r.0[k + 1] - w[k]).abs() < 1e-6, "w {k} {} {}", 2.0 * r.0[k + 1], w[k]);
                assert!(((wp[k] - wm[k]) / (2.0 * eps) - wd[k]).abs() < 1e-4, "wd {k}");
            }
        }
    }

    #[test]
    fn half_turn_is_refused() {
        let q0 = Quat::IDENTITY;
        let q1 = Quat::new(0.0, 0.0, 0.0, 1.0);
        assert_eq!(geodesic_rate(q0, q1, 0.1, 4), Err(SampleError::AntipodalAmbiguous { index: 4 }));
    }

    #[test]
    fn piece_with_an_ambiguous_middle_rotation_is_refused() {
        // q0 == q1, so geodesic_rate is happy (identity); the end rates alone make the middle rotation
        // exp(-b1) exp(-b3) a half turn: b1 = b3 = (pi/4 - delta, 0, 0) gives a scalar part sin(2 delta)
        let h = 1.0 / 30.0;
        let piece = |delta: f64| {
            let w = 6.0 * (std::f64::consts::FRAC_PI_4 - delta) / h;
            KksPiece::new(0.0, h, Quat::IDENTITY, Quat::IDENTITY, [w, 0.0, 0.0], [w, 0.0, 0.0], 7)
        };
        assert_eq!(piece(0.0).unwrap_err(), SampleError::AntipodalAmbiguous { index: 7 });
        // 2 delta = 2e-7 < ANTIPODAL_TOL is refused, 2 delta = 2e-6 > ANTIPODAL_TOL is accepted
        assert_eq!(piece(1e-7).unwrap_err(), SampleError::AntipodalAmbiguous { index: 7 });
        assert!(piece(1e-6).is_ok());
        // far from a half turn: fine
        assert!(piece(0.3).is_ok());
    }
}
