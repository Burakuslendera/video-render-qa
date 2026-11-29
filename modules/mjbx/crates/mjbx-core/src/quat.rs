//! Unit quaternions in **w x y z** order (scalar first, the MuJoCo and `physanim` order), all in `f64`.
//!
//! Hemisphere rules match `physanim`:
//! - [`make_continuous`] is `physanim.clip.continuous_quats` (only `dot(q_k, q_{k-1}) >= 0`);
//! - [`hemisphere_fix`] is `physanim.reference.hemisphere_fix` (adds the sample-0 rule: first non-zero
//!   component of `(w, x, y, z)` is positive), the rule `Reference600.validate` checks.
//!
//! A quaternion track must be hemisphere-continuous before anything interpolates its components, because
//! Blender (and any component-wise spline) does no sign test: `q` and `-q` are one rotation but their
//! midpoint is not.

use crate::error::{CoreError, Result};

/// A quaternion `[w, x, y, z]`. Not forced to unit length by the type; functions that need unit input say so.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Quat(pub [f64; 4]);

impl Quat {
    /// The identity rotation.
    pub const IDENTITY: Quat = Quat([1.0, 0.0, 0.0, 0.0]);

    /// Build from components in `w x y z` order.
    pub const fn new(w: f64, x: f64, y: f64, z: f64) -> Quat {
        Quat([w, x, y, z])
    }

    /// Scalar part.
    pub const fn w(self) -> f64 {
        self.0[0]
    }

    /// True when all four components are finite.
    pub fn is_finite(self) -> bool {
        self.0.iter().all(|c| c.is_finite())
    }

    /// Four-vector dot product, summed left to right without fused multiply-add (matches the order used
    /// by `physanim` for sign decisions).
    pub fn dot(self, o: Quat) -> f64 {
        let a = self.0;
        let b = o.0;
        a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
    }

    /// Euclidean norm.
    pub fn norm(self) -> f64 {
        self.dot(self).sqrt()
    }

    /// Component-wise negation: the same rotation.
    #[allow(clippy::should_implement_trait)]
    pub fn neg(self) -> Quat {
        Quat([-self.0[0], -self.0[1], -self.0[2], -self.0[3]])
    }

    /// Conjugate (the inverse for a unit quaternion).
    pub fn conj(self) -> Quat {
        Quat([self.0[0], -self.0[1], -self.0[2], -self.0[3]])
    }

    /// Hamilton product `self * o` (apply `o` first, then `self`).
    #[allow(clippy::should_implement_trait)]
    pub fn mul(self, o: Quat) -> Quat {
        let [w1, x1, y1, z1] = self.0;
        let [w2, x2, y2, z2] = o.0;
        Quat([
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ])
    }

    /// Scale to unit length. Errors on non-finite input or a norm too small to divide by.
    pub fn normalized(self) -> Result<Quat> {
        if !self.is_finite() {
            return Err(CoreError::NonFinite("quaternion".into()));
        }
        let n = self.norm();
        if n.is_nan() || n <= 1e-300 {
            return Err(CoreError::DegenerateQuat("zero norm".into()));
        }
        let q = self.0;
        Ok(Quat([q[0] / n, q[1] / n, q[2] / n, q[3] / n]))
    }

    /// Rotation of `angle` radians about `axis` (the axis is normalised; a zero axis is an error).
    pub fn from_axis_angle(axis: [f64; 3], angle: f64) -> Result<Quat> {
        if !angle.is_finite() || axis.iter().any(|c| !c.is_finite()) {
            return Err(CoreError::NonFinite("axis/angle".into()));
        }
        let n = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
        if n.is_nan() || n <= 1e-300 {
            return Err(CoreError::DegenerateQuat("zero rotation axis".into()));
        }
        let (s, c) = (0.5 * angle).sin_cos();
        Ok(Quat([c, s * axis[0] / n, s * axis[1] / n, s * axis[2] / n]))
    }

    /// Rotation angle in radians (0 to pi) between two unit quaternions. `q` and `-q` count as the same
    /// rotation. Uses the half-chord form, accurate for tiny angles where `acos(dot)` is not.
    pub fn angle_to(self, o: Quat) -> f64 {
        let b = if self.dot(o) < 0.0 { o.neg() } else { o };
        let (a, b) = (self.0, b.0);
        let (mut d2, mut s2) = (0.0, 0.0);
        for i in 0..4 {
            let d = a[i] - b[i];
            let s = a[i] + b[i];
            d2 += d * d;
            s2 += s * s;
        }
        4.0 * d2.sqrt().atan2(s2.sqrt())
    }

    /// Logarithm of a unit quaternion as the vector part `(v / |v|) * atan2(|v|, w)`: half the rotation
    /// angle times the axis. The shortest representative (`w >= 0`) is used, so the result has length
    /// at most `pi / 2`. Inverse of [`Quat::exp`] for unit input with `w >= 0`.
    pub fn log(self) -> [f64; 3] {
        if !self.is_finite() {
            return [f64::NAN; 3];
        }
        let q = if self.0[0] < 0.0 { self.neg() } else { self };
        let [w, x, y, z] = q.0;
        let n = (x * x + y * y + z * z).sqrt();
        // atan2(n, w) / n, with the series 1/w - n^2/(3 w^3) near n = 0 (w ~ 1 there)
        let f = if n < 1e-6 && w > 0.5 { 1.0 / w - n * n / (3.0 * w * w * w) } else { n.atan2(w) / n };
        if n == 0.0 { [0.0, 0.0, 0.0] } else { [x * f, y * f, z * f] }
    }

    /// Exponential of a pure vector (half-angle times axis): the unit quaternion
    /// `(cos|v|, sin|v| v/|v|)`.
    pub fn exp(v: [f64; 3]) -> Quat {
        let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        let f = if n < 1e-6 { 1.0 - n * n / 6.0 } else { n.sin() / n };
        Quat([n.cos(), v[0] * f, v[1] * f, v[2] * f])
    }

    /// Spherical interpolation along the shortest arc (`o` is negated when `dot < 0`). Both inputs should
    /// be unit; the result is unit to round-off. `t` outside 0..1 extrapolates.
    pub fn slerp(self, o: Quat, t: f64) -> Quat {
        let b = if self.dot(o) < 0.0 { o.neg() } else { o };
        let (a, bb) = (self.0, b.0);
        let (mut d2, mut s2) = (0.0, 0.0);
        for i in 0..4 {
            let d = a[i] - bb[i];
            let s = a[i] + bb[i];
            d2 += d * d;
            s2 += s * s;
        }
        let phi = 2.0 * d2.sqrt().atan2(s2.sqrt()); // 4-D angle between the unit vectors
        let sphi = phi.sin();
        let (ca, cb) =
            if sphi < 1e-8 { (1.0 - t, t) } else { (((1.0 - t) * phi).sin() / sphi, (t * phi).sin() / sphi) };
        Quat([ca * a[0] + cb * bb[0], ca * a[1] + cb * bb[1], ca * a[2] + cb * bb[2], ca * a[3] + cb * bb[3]])
    }

    /// Component-wise linear interpolation, then normalisation (what Blender does per F-curve key pair
    /// once the signs are consistent). The shortest arc is taken. Errors only on a zero result.
    pub fn nlerp(self, o: Quat, t: f64) -> Result<Quat> {
        let b = if self.dot(o) < 0.0 { o.neg() } else { o };
        let (a, bb) = (self.0, b.0);
        Quat([
            (1.0 - t) * a[0] + t * bb[0],
            (1.0 - t) * a[1] + t * bb[1],
            (1.0 - t) * a[2] + t * bb[2],
            (1.0 - t) * a[3] + t * bb[3],
        ])
        .normalized()
    }

    /// Signed rotation about +Z in `(-pi, pi]` for a unit quaternion (yaw of the `ZYX` decomposition).
    pub fn yaw(self) -> f64 {
        let [w, x, y, z] = self.0;
        (2.0 * (w * z + x * y)).atan2(1.0 - 2.0 * (y * y + z * z))
    }
}

/// First non-zero component of `(w, x, y, z)`, 1.0 when all are zero: the component whose sign picks the
/// hemisphere of a sample (`physanim.reference._lead`).
pub fn lead(q: Quat) -> f64 {
    q.0.iter().copied().find(|c| *c != 0.0).unwrap_or(1.0)
}

fn check_finite(track: &[Quat]) -> Result<()> {
    match track.iter().position(|q| !q.is_finite()) {
        Some(i) => Err(CoreError::NonFinite(format!("quaternion {i}"))),
        None => Ok(()),
    }
}

/// Make a track sign-continuous in place: flip `q[k]` whenever `dot(q[k], q[k-1]) < 0`
/// (`physanim.clip.continuous_quats`). Sample 0 is untouched. Returns the number of flips.
/// Errors on non-finite input and leaves the track unchanged in that case.
pub fn make_continuous(track: &mut [Quat]) -> Result<usize> {
    check_finite(track)?;
    let mut flips = 0;
    for k in 1..track.len() {
        if track[k].dot(track[k - 1]) < 0.0 {
            track[k] = track[k].neg();
            flips += 1;
        }
    }
    Ok(flips)
}

/// Make a track obey the `Reference600` hemisphere rule in place (`physanim.reference.hemisphere_fix`):
/// sample 0 has a positive lead component, and every sample has `dot >= 0` with its predecessor. Returns
/// the number of sign flips (the global flip of sample 0 included).
pub fn hemisphere_fix(track: &mut [Quat]) -> Result<usize> {
    check_finite(track)?;
    let mut flips = 0;
    if let Some(first) = track.first_mut()
        && lead(*first) < 0.0
    {
        *first = first.neg();
        flips += 1;
    }
    flips += make_continuous(track)?;
    Ok(flips)
}

/// Check the `Reference600` hemisphere rule without changing the track. `Err(Hemisphere{index: 0})` is a
/// sample-0 violation; otherwise `index` is the first `k >= 1` with `dot(q_k, q_{k-1}) < 0`.
pub fn check_hemisphere(track: &[Quat]) -> Result<()> {
    check_finite(track)?;
    if let Some(first) = track.first()
        && lead(*first) < 0.0
    {
        return Err(CoreError::Hemisphere { index: 0 });
    }
    check_continuous(track)
}

/// Check only the continuity rule (`dot >= 0` between neighbours), the rev 1 clip reader rule.
pub fn check_continuous(track: &[Quat]) -> Result<()> {
    check_finite(track)?;
    for k in 1..track.len() {
        if track[k].dot(track[k - 1]) < 0.0 {
            return Err(CoreError::Hemisphere { index: k });
        }
    }
    Ok(())
}

/// Unwrap a sequence of angles in radians in place so neighbours differ by at most pi (the shortest way
/// around), like `numpy.unwrap`, except that a step of exactly +pi is turned into -pi (numpy keeps +pi), so
/// later samples can differ from numpy by whole turns. Errors on non-finite input; finite input with
/// steps near `f64::MAX` can still overflow to NaN, so keep angles in a sane range.
pub fn unwrap_angles(a: &mut [f64]) -> Result<()> {
    if let Some(i) = a.iter().position(|v| !v.is_finite()) {
        return Err(CoreError::NonFinite(format!("angle {i}")));
    }
    let tau = std::f64::consts::TAU;
    let mut offset = 0.0;
    for k in 1..a.len() {
        let d = (a[k] + offset) - a[k - 1];
        // wrap the step into [-pi, pi)
        let wrapped = (d + std::f64::consts::PI).rem_euclid(tau) - std::f64::consts::PI;
        offset += wrapped - d;
        a[k] += offset;
    }
    Ok(())
}
