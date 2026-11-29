//! Time contract: exact rational frame rates and the 600 Hz tick grid.
//!
//! - A frame rate is a reduced fraction `num/den` frames per second (`29.97 fps` is `30000/1001`, never a
//!   decimal). Frame `k` is at `k * den / num` seconds, computed from integers, so there is no drift.
//! - The `Reference600` grid has exactly 600 samples per second ([`RATE_HZ`]); sample `k` is at
//!   `t0 + k / 600` ([`grid_time`]). A [`Tick`] is a count of 1/600 s.
//! - 24, 25, 30, 50, 60 fps frames fall on whole ticks. 29.97 and the other 1000/1001 rates do not
//!   (20.02 ticks per frame); [`Fps::frame_to_tick`] reports the rounded tick and its deviation, never
//!   hides it.
//! - Event times use the `physanim` rule [`frame_sub_of`]: the last grid sample at or before the event,
//!   with 1e-6 samples of slack.

use crate::error::{CoreError, Result};

/// Samples per second of the `Reference600` grid (a constant of the format).
pub const RATE_HZ: i64 = 600;
/// Slack, in samples, when mapping an event time to its grid sample (`physanim.reference.SUB_TOL`).
pub const SUB_TOL: f64 = 1e-6;

/// A count of 1/600 s ticks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Tick(pub i64);

impl Tick {
    /// The tick's time in seconds, `tick / 600`.
    pub fn seconds(self) -> f64 {
        self.0 as f64 / RATE_HZ as f64
    }
}

/// Time of grid sample `k`: `t0 + k / 600` (the same expression `Reference600.t` evaluates).
pub fn grid_time(t0: f64, k: i64) -> f64 {
    t0 + k as f64 / RATE_HZ as f64
}

/// Index of the last grid sample at or before `t_sim`: `floor((t_sim - t0) * 600 + 1e-6)`
/// (`physanim.reference.frame_sub_of`). Errors on non-finite input or a result outside `i64`.
pub fn frame_sub_of(t_sim: f64, t0: f64) -> Result<i64> {
    if !t_sim.is_finite() || !t0.is_finite() {
        return Err(CoreError::NonFinite("event time".into()));
    }
    let v = ((t_sim - t0) * RATE_HZ as f64 + SUB_TOL).floor();
    if v.is_nan() || v.abs() >= 9.0e15 {
        return Err(CoreError::TimeRange(format!("frame_sub of {t_sim}")));
    }
    Ok(v as i64)
}

/// Result of snapping a frame time to the tick grid.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TickSnap {
    /// Nearest tick (ties go up).
    pub tick: Tick,
    /// True when the frame time is exactly on the grid.
    pub exact: bool,
    /// `|tick/600 - frame time|` in seconds, at most 1/1200.
    pub deviation_s: f64,
}

/// A frame rate as a reduced positive fraction `num/den` (frames per second).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Fps {
    num: u32,
    den: u32,
}

fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

impl Fps {
    /// 24 fps.
    pub const F24: Fps = Fps { num: 24, den: 1 };
    /// 25 fps.
    pub const F25: Fps = Fps { num: 25, den: 1 };
    /// 30 fps.
    pub const F30: Fps = Fps { num: 30, den: 1 };
    /// 60 fps.
    pub const F60: Fps = Fps { num: 60, den: 1 };
    /// 29.97 fps, exactly 30000/1001.
    pub const NTSC30: Fps = Fps { num: 30000, den: 1001 };
    /// 23.976 fps, exactly 24000/1001.
    pub const NTSC24: Fps = Fps { num: 24000, den: 1001 };
    /// 59.94 fps, exactly 60000/1001.
    pub const NTSC60: Fps = Fps { num: 60000, den: 1001 };

    /// Build from a fraction, reduced to lowest terms. Zero numerator or denominator is an error.
    pub fn new(num: u32, den: u32) -> Result<Fps> {
        if num == 0 || den == 0 {
            return Err(CoreError::BadFps(format!("{num}/{den}")));
        }
        let g = gcd(num as u64, den as u64) as u32;
        Ok(Fps { num: num / g, den: den / g })
    }

    /// Blender's pair: `fps` and `fps_base` (`fps / fps_base` frames per second). `fps_base` is turned
    /// into a fraction with a denominator up to 1_000_000; it must reproduce the float within 1e-9
    /// relative error, else the input is rejected.
    pub fn from_blender(fps: u32, fps_base: f64) -> Result<Fps> {
        if fps == 0 || !fps_base.is_finite() || fps_base <= 0.0 {
            return Err(CoreError::BadFps(format!("fps {fps}, base {fps_base}")));
        }
        let (n, d) = rationalize(fps_base, 1_000_000, 1e-9)
            .ok_or_else(|| CoreError::BadFps(format!("fps_base {fps_base} is not a simple fraction")))?;
        // fps / (n/d) = fps*d / n
        let num = (fps as u64) * d;
        let den = n;
        let g = gcd(num, den);
        let (num, den) = (num / g, den / g);
        if num > u32::MAX as u64 || den > u32::MAX as u64 {
            return Err(CoreError::BadFps(format!("fps {fps}, base {fps_base} overflows")));
        }
        Ok(Fps { num: num as u32, den: den as u32 })
    }

    /// Interpret a stored `f64` frame rate (clip rev 1 keeps `fps` as a float). Integers are exact; the
    /// decimal spellings 23.976, 29.97, 59.94 (within 0.005 of `k * 1000/1001`) snap to the exact NTSC
    /// fraction and the second tuple field is `true`; any other value must be a simple fraction (denominator up to 10000,
    /// within 1e-12 relative) or it is rejected.
    pub fn from_f64(x: f64) -> Result<(Fps, bool)> {
        if !x.is_finite() || x <= 0.0 || x > 1.0e6 {
            return Err(CoreError::BadFps(format!("{x}")));
        }
        if x == x.round() {
            return Ok((Fps::new(x as u32, 1)?, false));
        }
        let k = (x * 1001.0 / 1000.0).round();
        if k >= 1.0 {
            let ntsc = k * 1000.0 / 1001.0;
            if (x - ntsc).abs() <= 0.005 {
                return Ok((Fps::new(k as u32 * 1000, 1001)?, true));
            }
        }
        let (n, d) =
            rationalize(x, 10_000, 1e-12).ok_or_else(|| CoreError::BadFps(format!("{x} is not a simple fraction")))?;
        if n > u32::MAX as u64 {
            return Err(CoreError::BadFps(format!("{x}")));
        }
        Ok((Fps::new(n as u32, d as u32)?, false))
    }

    /// Numerator (frames).
    pub fn num(self) -> u32 {
        self.num
    }

    /// Denominator (seconds).
    pub fn den(self) -> u32 {
        self.den
    }

    /// The rate as a float, for display only; never accumulate with it.
    pub fn as_f64(self) -> f64 {
        self.num as f64 / self.den as f64
    }

    /// Time of frame `k` in seconds: `k * den / num`, from exact integers (one rounding).
    pub fn frame_to_seconds(self, k: i64) -> f64 {
        (k as i128 * self.den as i128) as f64 / self.num as f64
    }

    /// Frame position (fractional) of a time in seconds.
    pub fn seconds_to_frame(self, t: f64) -> f64 {
        t * self.num as f64 / self.den as f64
    }

    /// Frame `k` snapped to the 600 Hz grid. `tick = round(k * den * 600 / num)`.
    pub fn frame_to_tick(self, k: i64) -> TickSnap {
        let n = k as i128 * self.den as i128 * RATE_HZ as i128;
        let d = self.num as i128;
        let tick = (2 * n + d).div_euclid(2 * d); // round half up
        let rem = tick * d - n; // exact, in units of 1/(600 d) s
        TickSnap {
            tick: Tick(tick as i64),
            exact: rem == 0,
            deviation_s: rem.abs() as f64 / (RATE_HZ as f64 * d as f64),
        }
    }

    /// Frame index of a tick when the tick sits exactly on a frame, else `None`.
    pub fn tick_to_frame_exact(self, tick: Tick) -> Option<i64> {
        // frame = tick * num / (600 den); exact iff divisible
        let n = tick.0 as i128 * self.num as i128;
        let d = RATE_HZ as i128 * self.den as i128;
        if n % d == 0 { Some((n / d) as i64) } else { None }
    }

    /// The last frame at or before the tick (`floor`).
    pub fn tick_to_frame_floor(self, tick: Tick) -> i64 {
        let n = tick.0 as i128 * self.num as i128;
        let d = RATE_HZ as i128 * self.den as i128;
        n.div_euclid(d) as i64
    }
}

/// Best fraction `n/d` for `x > 0` by continued fractions, with `d <= max_den` and relative error at
/// most `tol`; `None` when no such fraction exists.
fn rationalize(x: f64, max_den: u64, tol: f64) -> Option<(u64, u64)> {
    let (mut h0, mut h1) = (0u64, 1u64);
    let (mut k0, mut k1) = (1u64, 0u64);
    let mut r = x;
    for _ in 0..40 {
        let a = r.floor();
        if a > 1.0e12 {
            break;
        }
        let a = a as u64;
        let h2 = a.checked_mul(h1)?.checked_add(h0)?;
        let k2 = a.checked_mul(k1)?.checked_add(k0)?;
        if k2 > max_den {
            break;
        }
        (h0, h1, k0, k1) = (h1, h2, k1, k2);
        if ((h1 as f64 / k1 as f64) - x).abs() <= tol * x {
            return Some((h1, k1));
        }
        let frac = r - a as f64;
        if frac < 1e-15 {
            break;
        }
        r = 1.0 / frac;
    }
    if k1 != 0 && ((h1 as f64 / k1 as f64) - x).abs() <= tol * x { Some((h1, k1)) } else { None }
}
