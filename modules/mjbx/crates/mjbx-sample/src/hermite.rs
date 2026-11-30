//! One cubic Hermite piece and its analytic derivatives.

/// A cubic Hermite piece on `[t0, t0 + h]` with end values `y0`, `y1` and end tangents `m0`, `m1` (per second).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Piece {
    /// Start time of the piece.
    pub t0: f64,
    /// Length of the piece in seconds (`> 0`).
    pub h: f64,
    /// Value at the start.
    pub y0: f64,
    /// Value at the end.
    pub y1: f64,
    /// Tangent (dy/dt) at the start.
    pub m0: f64,
    /// Tangent (dy/dt) at the end.
    pub m1: f64,
}

impl Piece {
    /// Value, first and second time derivative at normalised position `u` in `[0, 1]`.
    ///
    /// At `u = 0` the first derivative is `m0` and at `u = 1` it is `m1` exactly (the basis weights are exact
    /// there), which is what makes the joined curve C1 to round-off.
    pub fn eval_u(&self, u: f64) -> (f64, f64, f64) {
        let (u2, u3) = (u * u, u * u * u);
        let h = self.h;
        let dy = self.y0 - self.y1;
        let y = (2.0 * u3 - 3.0 * u2 + 1.0) * self.y0
            + (u3 - 2.0 * u2 + u) * h * self.m0
            + (-2.0 * u3 + 3.0 * u2) * self.y1
            + (u3 - u2) * h * self.m1;
        let d1 = (6.0 * u2 - 6.0 * u) * dy / h + (3.0 * u2 - 4.0 * u + 1.0) * self.m0 + (3.0 * u2 - 2.0 * u) * self.m1;
        let d2 = ((12.0 * u - 6.0) * dy / h + (6.0 * u - 4.0) * self.m0 + (6.0 * u - 2.0) * self.m1) / h;
        (y, d1, d2)
    }

    /// Normalised position of time `t`, clamped to `[0, 1]` (the caller only passes times within round-off of
    /// the piece).
    pub fn u_of(&self, t: f64) -> f64 {
        ((t - self.t0) / self.h).clamp(0.0, 1.0)
    }

    /// [`Piece::eval_u`] at time `t`.
    pub fn eval(&self, t: f64) -> (f64, f64, f64) {
        self.eval_u(self.u_of(t))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ends_are_exact_and_cubics_are_reproduced() {
        // y = 2 t^3 - t + 0.5 on [0.3, 0.8]
        let f = |t: f64| 2.0 * t * t * t - t + 0.5;
        let df = |t: f64| 6.0 * t * t - 1.0;
        let ddf = |t: f64| 12.0 * t;
        let p = Piece { t0: 0.3, h: 0.5, y0: f(0.3), y1: f(0.8), m0: df(0.3), m1: df(0.8) };
        assert_eq!(p.eval_u(0.0).1, p.m0);
        assert_eq!(p.eval_u(1.0).1, p.m1);
        assert_eq!(p.eval_u(0.0).0, p.y0);
        assert_eq!(p.eval_u(1.0).0, p.y1);
        for i in 0..=50 {
            let t = 0.3 + 0.5 * i as f64 / 50.0;
            let (y, d1, d2) = p.eval(t);
            assert!((y - f(t)).abs() < 1e-14 && (d1 - df(t)).abs() < 1e-13 && (d2 - ddf(t)).abs() < 1e-12);
        }
    }
}
