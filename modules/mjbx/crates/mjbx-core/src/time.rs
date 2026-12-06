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
// threshold-source: M (physanim.reference.SUB_TOL 600 Hz event-mapping slack)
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

/// How a frame rate was spelled, one meaning for both [`Fps::classify_blender`] and [`Fps::classify_f64`].
///
/// The caller decides what to do with each case (accept, report, refuse); the classification itself never
/// hides a deviation. `Snapped` and `Approx` are the two cases a verifier should report.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RateSpelling {
    /// A whole number of frames per second (`24`, `25`, `30`, `60`, ...).
    Integer,
    /// An exact NTSC style fraction: `k * 1000 / 1001` for a whole `k` (23.976, 25/1.001, 29.97, 48/1.001,
    /// 50/1.001, 59.94, ...), reached from an exact spelling (a Blender `fps_base` of 1.001 as float32, or the
    /// `f64` of the fraction itself such as `30000.0 / 1001.0`).
    Ntsc,
    /// A decimal spelling of an NTSC rate that was moved to the exact fraction (`29.97` became 30000/1001).
    /// The stored decimal differs from the fraction by up to `1e-5` relative.
    Snapped,
    /// Any other rate: the best bounded fraction was taken (Blender `fps_base` 1.5, a 29.975 decimal, 12.5).
    Approx,
}

impl RateSpelling {
    /// True for the two spellings a verifier should report ([`RateSpelling::Snapped`] and [`RateSpelling::Approx`]).
    pub fn needs_report(self) -> bool {
        matches!(self, RateSpelling::Snapped | RateSpelling::Approx)
    }
}

/// Relative distance under which a stored `f64` rate is the exact spelling of an NTSC fraction (see
/// [`Fps::classify_f64`]); the same 1e-12 the fraction search uses for "exact".
// threshold-source: M (measured #116 separation between 1-ulp f64 NTSC fractions and 6-digit decimals)
pub const NTSC_EXACT_REL: f64 = 1e-12;

/// `k * 1000 / 1001` for a whole `k`, not itself a whole rate: `rate * 1.001` is an integer.
fn is_ntsc_fraction(f: Fps) -> bool {
    f.den != 1 && (f.num as u64 * 1001).is_multiple_of(f.den as u64 * 1000)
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

    /// Blender's pair: `fps` and `fps_base` (`fps / fps_base` frames per second).
    ///
    /// Blender stores `fps_base` as **float32**: setting 1.001 (the 23.98, 29.97 and 59.94 presets) reads
    /// back as `1.0010000467300415`. So the base is matched at float32 precision: the simplest fraction
    /// `n/d` with `d <= 10000` whose `f32` value equals `fps_base as f32` wins (1001/1000 for the
    /// presets, 1/1 for 1.0). The second tuple field classifies the result: [`RateSpelling::Integer`] for
    /// a whole rate, [`RateSpelling::Ntsc`] for any exact `k * 1000 / 1001` rate (25/1.001 and 50/1.001
    /// too), [`RateSpelling::Approx`] for everything else (the fraction is still the best bounded one,
    /// but the caller should report it). A Blender pair is never [`RateSpelling::Snapped`]. No fraction
    /// within the bound is an error.
    ///
    /// Bound: the denominator of `fps_base` is at most 10000, so the smallest base accepted is 1/10000 =
    /// 1e-4 and every `fps_base` below it (Blender allows down to 1e-5; measured, see the #49 notes) is
    /// refused with [`CoreError::BadFps`]. That is deliberate: such a pair means at least 10000 frames
    /// per second, far above the 600 Hz grid, so no frame could land on it. The refusal is an error,
    /// never a rounded fraction.
    pub fn classify_blender(fps: u32, fps_base: f64) -> Result<(Fps, RateSpelling)> {
        if fps == 0 || !fps_base.is_finite() || fps_base <= 0.0 || fps_base > 1.0e6 {
            return Err(CoreError::BadFps(format!("fps {fps}, base {fps_base}")));
        }
        let b32 = fps_base as f32;
        let mut found = None;
        for d in 1..=10_000u64 {
            let n = (fps_base * d as f64).round();
            if n >= 1.0 && ((n / d as f64) as f32) == b32 {
                found = Some((n as u64, d));
                break;
            }
        }
        let (n, d) = found.ok_or_else(|| CoreError::BadFps(format!("fps_base {fps_base} is not a simple fraction")))?;
        // fps / (n/d) = fps*d / n
        let num = (fps as u64) * d;
        let g = gcd(num, n);
        let (num, den) = (num / g, n / g);
        if num > u32::MAX as u64 || den > u32::MAX as u64 {
            return Err(CoreError::BadFps(format!("fps {fps}, base {fps_base} overflows")));
        }
        let f = Fps { num: num as u32, den: den as u32 };
        let kind = if f.den == 1 {
            RateSpelling::Integer
        } else if is_ntsc_fraction(f) {
            RateSpelling::Ntsc
        } else {
            RateSpelling::Approx
        };
        Ok((f, kind))
    }

    /// Legacy form of [`Fps::classify_blender`]: the second field is `true` ("approximate") when the rate is not one
    /// of the integer rates or 24000/1001, 30000/1001, 60000/1001, 120000/1001. That flag calls 25/1.001, 48/1.001
    /// and 50/1.001 "approximate" although they are exact `k * 1000 / 1001` fractions; the other function
    /// ([`Fps::from_f64`]) uses its flag for a different thing. Kept unchanged so existing callers compile; new code
    /// uses [`Fps::classify_blender`].
    pub fn from_blender(fps: u32, fps_base: f64) -> Result<(Fps, bool)> {
        let (f, _) = Fps::classify_blender(fps, fps_base)?;
        let known = f.den == 1 || (f.den == 1001 && matches!(f.num, 24000 | 30000 | 60000 | 120000));
        Ok((f, !known))
    }

    /// Interpret a stored `f64` frame rate (clip rev 1 keeps `fps` as a float). Integers are exact
    /// ([`RateSpelling::Integer`]).
    ///
    /// An NTSC rate (`k * 1000 / 1001`, `k` not a multiple of 1001) is recognised in two spellings:
    ///
    /// - the exact one, `x` within [`NTSC_EXACT_REL`] (1e-12) relative of `k * 1000.0 / 1001.0`: the `f64` that
    ///   `30000.0 / 1001.0`, `30 / 1.001` or `numpy.float64(30000) / 1001` gives. Measured (#116): these spellings
    ///   differ from each other by at most 1 ulp (2.2e-16 relative) and every decimal spelling with at most six
    ///   digits (23.976, 29.97, 59.94, 47.952, 119.88, ...) is at least 6.6e-7 relative away, so the bound separates
    ///   them with a margin of five orders. It is [`RateSpelling::Ntsc`], the same kind the Blender scene gives for
    ///   the same fraction ([`Fps::classify_blender`]); before #116 it came back as `Snapped`, so one rate was `Ntsc`
    ///   from the scene and `Snapped` from the clip.
    /// - the decimal one, within 1e-5 relative (23.976, 29.97, 59.94): snapped to the exact fraction,
    ///   [`RateSpelling::Snapped`].
    ///
    /// Any other value must be a simple fraction (denominator up to 10000, within 1e-12 relative) or it is rejected;
    /// it is [`RateSpelling::Approx`] (12.5, 29.975), or [`RateSpelling::Ntsc`] if that fraction turns out to be an
    /// exact NTSC one (not reachable after the check above; kept so the kind always follows the fraction).
    pub fn classify_f64(x: f64) -> Result<(Fps, RateSpelling)> {
        if !x.is_finite() || x <= 0.0 || x > 1.0e6 {
            return Err(CoreError::BadFps(format!("{x}")));
        }
        if x == x.round() {
            return Ok((Fps::new(x as u32, 1)?, RateSpelling::Integer));
        }
        let k = (x * 1001.0 / 1000.0).round();
        if k >= 1.0 && !(k as u64).is_multiple_of(1001) {
            let off = (x - k * 1000.0 / 1001.0).abs();
            if off <= NTSC_EXACT_REL * x {
                return Ok((Fps::new(k as u32 * 1000, 1001)?, RateSpelling::Ntsc));
            }
            if off <= 1e-5 * x {
                return Ok((Fps::new(k as u32 * 1000, 1001)?, RateSpelling::Snapped));
            }
        }
        let (n, d) =
            rationalize(x, 10_000, 1e-12).ok_or_else(|| CoreError::BadFps(format!("{x} is not a simple fraction")))?;
        if n > u32::MAX as u64 {
            return Err(CoreError::BadFps(format!("{x}")));
        }
        let f = Fps::new(n as u32, d as u32)?;
        Ok((f, if is_ntsc_fraction(f) { RateSpelling::Ntsc } else { RateSpelling::Approx }))
    }

    /// Legacy form of [`Fps::classify_f64`]: the second field is `true` only when a decimal NTSC spelling was snapped
    /// ([`RateSpelling::Snapped`]). It does not mean what the flag of [`Fps::from_blender`] means. Kept unchanged so
    /// existing callers compile; new code uses [`Fps::classify_f64`].
    pub fn from_f64(x: f64) -> Result<(Fps, bool)> {
        let (f, kind) = Fps::classify_f64(x)?;
        Ok((f, kind == RateSpelling::Snapped))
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

    /// Frame `k` snapped to the 600 Hz grid. `tick = round(k * den * 600 / num)`. Errors when the tick
    /// does not fit in `i64`.
    pub fn frame_to_tick(self, k: i64) -> Result<TickSnap> {
        let n = k as i128 * self.den as i128 * RATE_HZ as i128;
        let d = self.num as i128;
        let tick = (2 * n + d).div_euclid(2 * d); // round half up
        let rem = tick * d - n; // exact, in units of 1/(600 d) s
        let tick = i64::try_from(tick).map_err(|_| CoreError::TimeRange(format!("frame {k} as a tick")))?;
        Ok(TickSnap { tick: Tick(tick), exact: rem == 0, deviation_s: rem.abs() as f64 / (RATE_HZ as f64 * d as f64) })
    }

    /// Exact position of frame `k` on the 600 Hz tick grid: `k * den * 600 / num = floor + rem / div`.
    ///
    /// Returns `(Tick(floor), rem, div)` in lowest terms (`0 <= rem < div`, `gcd(rem, div) == 1`, and
    /// `rem == 0 => div == 1`). Negative `k` uses Euclidean floor division so `rem / div` is always in
    /// `[0, 1)`. Errors when `floor` does not fit in `i64`.
    pub fn frame_to_tick_pos(self, k: i64) -> Result<(Tick, u32, u32)> {
        let n = k as i128 * self.den as i128 * RATE_HZ as i128;
        let d = self.num as i128;
        let floor = n.div_euclid(d);
        let rem = n.rem_euclid(d) as u64;
        let div = self.num as u64;
        let g = gcd(rem, div);
        let tick = i64::try_from(floor).map_err(|_| CoreError::TimeRange(format!("frame {k} as a tick position")))?;
        Ok((Tick(tick), (rem / g) as u32, (div / g) as u32))
    }

    /// Frame index of a tick when the tick sits exactly on a frame, else `None` (also `None` when the
    /// frame index does not fit in `i64`).
    pub fn tick_to_frame_exact(self, tick: Tick) -> Option<i64> {
        // frame = tick * num / (600 den); exact iff divisible
        let n = tick.0 as i128 * self.num as i128;
        let d = RATE_HZ as i128 * self.den as i128;
        if n % d == 0 { i64::try_from(n / d).ok() } else { None }
    }

    /// The last frame at or before the tick (`floor`). Errors when it does not fit in `i64`.
    pub fn tick_to_frame_floor(self, tick: Tick) -> Result<i64> {
        let n = tick.0 as i128 * self.num as i128;
        let d = RATE_HZ as i128 * self.den as i128;
        i64::try_from(n.div_euclid(d)).map_err(|_| CoreError::TimeRange(format!("tick {} as a frame", tick.0)))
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
