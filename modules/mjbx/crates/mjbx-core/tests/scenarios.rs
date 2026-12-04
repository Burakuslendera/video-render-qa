//! Acceptance scenarios of package D1 (plan 6.1), measured, plus garbage-input tests.

use mjbx_core::CoreError;
use mjbx_core::blender_enum::{self, EnumProp};
use mjbx_core::clipdata::{self, Clip, ClipMeta, Event, FlagMatrix, Matrix};
use mjbx_core::quat::{self, Quat};
use mjbx_core::time::{self, Fps, RateSpelling, Tick};
use std::collections::BTreeMap;

/// What Blender 5.3 does between two quaternion keys: per-component lerp, then normalise; a zero vector
/// becomes (0, 1, 0, 0) (`normalize_qt`, measured in the d1 script). No sign test.
fn blender_eval(a: Quat, b: Quat, s: f64) -> Quat {
    let q = [0, 1, 2, 3].map(|i| (1.0 - s) * a.0[i] + s * b.0[i]);
    let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if n < 1e-9 { Quat::new(0.0, 1.0, 0.0, 0.0) } else { Quat::new(q[0] / n, q[1] / n, q[2] / n, q[3] / n) }
}

/// The d1 scenario of `062_blender_aktarim/d1_quat_flip.py` case D: 200 keys at 600 Hz on a 30 fps scene
/// (frame = 1 + i/20), axis (0.3, 0.5, 0.8), angle `120 deg * sin(2 pi i / 40)`, every 17th key (from 8)
/// sign-flipped. Evaluated half way between keys, so 199 samples.
fn d1_tracks() -> (Vec<Quat>, Vec<Quat>) {
    let ax = [0.3, 0.5, 0.8];
    let clean: Vec<Quat> = (0..200)
        .map(|i| {
            let th = (i as f64 / 40.0 * std::f64::consts::TAU).sin() * 120f64.to_radians();
            Quat::from_axis_angle(ax, th).unwrap()
        })
        .collect();
    let flipped = clean.iter().enumerate().map(|(i, q)| if i % 17 == 8 { q.neg() } else { *q }).collect();
    (clean, flipped)
}

fn count_bad(reference: &[Quat], track: &[Quat]) -> (usize, f64) {
    let (mut bad, mut worst) = (0, 0.0f64);
    for i in 0..199 {
        let want = blender_eval(reference[i], reference[i + 1], 0.5);
        let got = blender_eval(track[i], track[i + 1], 0.5);
        let e = want.angle_to(got).to_degrees();
        worst = worst.max(e);
        if e > 1.0 {
            bad += 1;
        }
    }
    (bad, worst)
}

#[test]
fn d1_scenario_zero_bad_samples_after_make_continuous() {
    let (clean, flipped) = d1_tracks();
    // the unrepaired track reproduces the Blender measurement: 24 of 199 samples wrong
    let (bad_raw, worst_raw) = count_bad(&clean, &flipped);
    eprintln!("d1 raw flipped track: {bad_raw}/199 samples > 1 deg, worst {worst_raw:.2} deg");
    assert_eq!(bad_raw, 24);
    assert!(worst_raw > 170.0);
    // repaired
    let mut fixed = flipped.clone();
    let flips = quat::make_continuous(&mut fixed).unwrap();
    let (bad, worst) = count_bad(&clean, &fixed);
    eprintln!("d1 after make_continuous: {bad}/199 samples > 1 deg, worst {worst:.3e} deg, {flips} flips");
    assert_eq!(bad, 0);
    assert!(worst < 1e-9);
    assert_eq!(flips, 12);
    for w in fixed.windows(2) {
        assert!(w[0].dot(w[1]) >= 0.0);
    }
    // Reference600 rule too (sample 0 here has w > 0)
    quat::check_hemisphere(&fixed).unwrap();
}

#[test]
fn z_rotation_minus_179_to_plus_179_goes_through_180_not_zero() {
    let z = [0.0, 0.0, 1.0];
    let a = Quat::from_axis_angle(z, (-179f64).to_radians()).unwrap();
    let b = Quat::from_axis_angle(z, 179f64.to_radians()).unwrap();
    let mut track = [a, b];
    // the raw pair is on opposite hemispheres, so a component lerp swings through the identity (the long way)
    assert!(a.dot(b) < 0.0);
    let long_way = blender_eval(a, b, 0.5);
    eprintln!("raw midpoint yaw {:.6} deg (long way)", long_way.yaw().to_degrees());
    assert!(long_way.yaw().abs() < 1e-9);
    quat::make_continuous(&mut track).unwrap();
    assert!(track[0].dot(track[1]) >= 0.0);
    let mut min_abs = f64::INFINITY;
    for i in 0..=1000 {
        let t = i as f64 / 1000.0;
        for q in [track[0].slerp(track[1], t), track[0].nlerp(track[1], t).unwrap()] {
            min_abs = min_abs.min(q.yaw().abs());
            assert!((q.norm() - 1.0).abs() < 1e-12);
        }
    }
    let mid = track[0].slerp(track[1], 0.5);
    eprintln!(
        "Z -179 to +179: midpoint |yaw| {:.12} deg, min |yaw| over 2002 samples {:.9} deg",
        mid.yaw().abs().to_degrees(),
        min_abs.to_degrees()
    );
    assert!((mid.yaw().abs() - std::f64::consts::PI).abs() < 1e-12);
    assert!(min_abs >= 179f64.to_radians() - 1e-12, "path must stay near +-180, never swing through 0");
    assert!((track[0].angle_to(track[1]) - 2f64.to_radians()).abs() < 1e-12, "the arc is 2 degrees, not 358");
}

#[test]
fn unwrap_angles_takes_the_short_way() {
    let mut a = [(-179f64).to_radians(), 179f64.to_radians(), 177f64.to_radians()];
    quat::unwrap_angles(&mut a).unwrap();
    assert!((a[1].to_degrees() + 181.0).abs() < 1e-12);
    assert!((a[2].to_degrees() + 183.0).abs() < 1e-12);
    assert!(quat::unwrap_angles(&mut [0.0, f64::NAN]).is_err());
}

#[test]
fn antipodal_pair_never_gives_a_zero_vector() {
    let q = Quat::from_axis_angle([1.0, 2.0, 3.0], 0.7).unwrap();
    for t in [0.0, 0.25, 0.5, 1.0] {
        let m = q.slerp(q.neg(), t);
        assert!((m.norm() - 1.0).abs() < 1e-12 && q.angle_to(m) < 1e-12);
        let n = q.nlerp(q.neg(), t).unwrap();
        assert!(q.angle_to(n) < 1e-12);
    }
}

#[test]
fn nlerp_error_table_matches_the_plan() {
    // plan 6.1: nlerp vs slerp: 30 deg -> 0.033, 90 deg -> 0.919, 150 deg -> 4.51 (max over the step)
    for (deg, want) in [(30.0, 0.033), (90.0, 0.919), (150.0, 4.51)] {
        let a = Quat::IDENTITY;
        let b = Quat::from_axis_angle([0.0, 0.0, 1.0], f64::to_radians(deg)).unwrap();
        let worst = (0..=400)
            .map(|i| i as f64 / 400.0)
            .map(|t| a.slerp(b, t).angle_to(a.nlerp(b, t).unwrap()).to_degrees())
            .fold(0.0, f64::max);
        eprintln!("nlerp error {deg} deg step: {worst:.4} deg (plan {want})");
        assert!((worst - want).abs() < want * 0.05 + 0.002, "{deg}: {worst}");
    }
}

// ---------------------------------------------------------------- time

#[test]
fn fps_29_97_is_exact_for_a_million_frames() {
    let fps = Fps::NTSC30;
    assert_eq!((fps.num(), fps.den()), (30000, 1001));
    let mut worst: f64 = 0.0;
    let frames: i64 = if cfg!(miri) { 3_000 } else { 1_000_000 };
    for k in 0..=frames {
        let t = fps.frame_to_seconds(k);
        // the exact value is k * 1001 / 30000; compare in integers scaled by 30000
        let err = (t * 30000.0 - (k * 1001) as f64).abs() / 30000.0;
        worst = worst.max(err);
        if k % 997 == 0 {
            assert_eq!(fps.seconds_to_frame(t).round() as i64, k);
        }
    }
    eprintln!("29.97 fps: worst |t - exact| over {frames} frames = {worst:.3e} s");
    assert!(worst <= 1e-6);
    // the decimal 29.97 would have drifted past 1 us within 31 frames
    let naive_err = 31.0 / 29.97 - fps.frame_to_seconds(31);
    assert!(naive_err > 1e-6, "{naive_err}");
}

#[test]
fn ticks_on_and_off_the_grid() {
    for (fps, ticks_per_frame) in [(Fps::F24, 25), (Fps::F25, 24), (Fps::F30, 20), (Fps::F60, 10)] {
        for k in -50..(if cfg!(miri) { 200 } else { 5000 }) {
            let s = fps.frame_to_tick(k).unwrap();
            assert!(s.exact && s.deviation_s == 0.0 && s.tick == Tick(k * ticks_per_frame), "{fps:?} {k}");
            assert_eq!(fps.tick_to_frame_exact(s.tick), Some(k));
        }
    }
    let f = Fps::NTSC30;
    let (mut worst, mut off) = (0.0f64, 0);
    let n_frames: i64 = if cfg!(miri) { 2_000 } else { 100_000 };
    for k in 0..n_frames {
        let s = f.frame_to_tick(k).unwrap();
        worst = worst.max(s.deviation_s);
        if !s.exact {
            off += 1;
        }
        assert_eq!(s.exact, k % 50 == 0, "29.97 fps is on the grid only every 50 frames (1001 ticks)");
        assert!((s.tick.seconds() - f.frame_to_seconds(k)).abs() <= 1.0 / 1200.0 + 1e-12);
        assert_eq!(f.seconds_to_frame(s.tick.seconds()).round() as i64, k);
    }
    eprintln!(
        "29.97 fps on the 600 Hz grid: {off}/{n_frames} frames off-grid, worst deviation {worst:.6e} s (limit 1/1200 = {:.6e})",
        1.0 / 1200.0
    );
    assert!(worst <= 1.0 / 1200.0 + 1e-15);
    assert_eq!(f.tick_to_frame_floor(Tick(1001)).unwrap(), 50);
    assert_eq!(f.tick_to_frame_floor(Tick(1000)).unwrap(), 49);
}

#[test]
fn fps_parsing() {
    // Blender stores fps_base as float32: 1.001 reads back as 1.0010000467300415 (measured in Blender 5.3.0
    // for the 23.98 / 29.97 / 59.94 presets). Both spellings must give the exact broadcast fractions.
    let blender_base = f64::from(1.001f32);
    assert_eq!(blender_base, 1.0010000467300415);
    for base in [blender_base, 1.001] {
        assert_eq!(Fps::from_blender(30, base).unwrap(), (Fps::NTSC30, false));
        assert_eq!(Fps::from_blender(24, base).unwrap(), (Fps::NTSC24, false));
        assert_eq!(Fps::from_blender(60, base).unwrap(), (Fps::NTSC60, false));
        assert_eq!(Fps::from_blender(120, base).unwrap(), (Fps::new(120000, 1001).unwrap(), false));
    }
    assert_eq!(Fps::from_blender(60, 1.0).unwrap(), (Fps::F60, false));
    assert_eq!(Fps::from_blender(25, 1.0).unwrap(), (Fps::F25, false));
    // an unknown base still gives a bounded fraction, flagged as approximate
    let (f, approx) = Fps::from_blender(30, f64::from(1.5f32)).unwrap();
    assert_eq!((f, approx), (Fps::new(20, 1).unwrap(), false)); // 30 / 1.5 = 20 exactly
    let (f, approx) = Fps::from_blender(30, f64::from(1.002f32)).unwrap();
    assert!(approx && f == Fps::new(15000, 501).unwrap(), "{f:?}");
    assert_eq!(Fps::from_f64(29.97).unwrap().0, Fps::NTSC30);
    // a base that needs a denominator above 10000 is refused
    assert!(Fps::from_blender(30, 1.0 + f64::from(f32::EPSILON)).is_err());
    assert_eq!(Fps::from_f64(29.97).unwrap(), (Fps::NTSC30, true));
    assert_eq!(Fps::from_f64(23.976).unwrap(), (Fps::NTSC24, true));
    assert_eq!(Fps::from_f64(59.94).unwrap(), (Fps::NTSC60, true));
    assert_eq!(Fps::from_f64(30.0).unwrap(), (Fps::F30, false));
    // NTSC snapping is relative (1e-5): 29.975 and 1000.004 are not NTSC spellings
    assert!(!Fps::from_f64(29.975).unwrap().1);
    assert!(!Fps::from_f64(1000.004).unwrap().1);
    assert_eq!(Fps::from_f64(29.97003).unwrap(), (Fps::NTSC30, true));
    assert_eq!(Fps::from_f64(12.5).unwrap().0, Fps::new(25, 2).unwrap());
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY, 1e9, 29.123456789012, std::f64::consts::PI * 10.0] {
        assert!(matches!(Fps::from_f64(bad), Err(CoreError::BadFps(_))), "{bad}");
    }
    for bad in [f64::NAN, 0.0, -1.0, f64::INFINITY] {
        assert!(Fps::from_blender(30, bad).is_err());
        assert!(Fps::from_blender(30, f64::from(bad as f32)).is_err());
    }
    assert!(Fps::from_blender(0, 1.0).is_err());
    assert!(Fps::new(0, 1).is_err() && Fps::new(1, 0).is_err());
    assert_eq!(Fps::new(60, 2).unwrap(), Fps::F30);
}

#[test]
fn fps_classification_one_meaning_for_both_entry_points() {
    // Blender stores fps_base as float32: 1.001 reads back as 1.0010000467300415 (measured in Blender 5.3.0
    // for the 23.98 / 29.97 / 59.94 presets). Both spellings must give the exact broadcast fractions.
    let blender_base = f64::from(1.001f32);
    assert_eq!(blender_base, 1.0010000467300415);
    for base in [blender_base, 1.001] {
        assert_eq!(Fps::classify_blender(30, base).unwrap(), (Fps::NTSC30, RateSpelling::Ntsc));
        assert_eq!(Fps::classify_blender(24, base).unwrap(), (Fps::NTSC24, RateSpelling::Ntsc));
        assert_eq!(Fps::classify_blender(60, base).unwrap(), (Fps::NTSC60, RateSpelling::Ntsc));
        assert_eq!(Fps::classify_blender(120, base).unwrap(), (Fps::new(120000, 1001).unwrap(), RateSpelling::Ntsc));
        // 25, 48 and 50 over 1.001 are exact x000/1001 fractions: Ntsc, not "approximate" (#49 item 1)
        assert_eq!(Fps::classify_blender(25, base).unwrap(), (Fps::new(25000, 1001).unwrap(), RateSpelling::Ntsc));
        assert_eq!(Fps::classify_blender(48, base).unwrap(), (Fps::new(48000, 1001).unwrap(), RateSpelling::Ntsc));
        assert_eq!(Fps::classify_blender(50, base).unwrap(), (Fps::new(50000, 1001).unwrap(), RateSpelling::Ntsc));
    }
    assert_eq!(Fps::classify_blender(60, 1.0).unwrap(), (Fps::F60, RateSpelling::Integer));
    assert_eq!(Fps::classify_blender(25, 1.0).unwrap(), (Fps::F25, RateSpelling::Integer));
    // an unknown base still gives a bounded fraction; a whole result is Integer, an inexact one is Approx
    let (f, kind) = Fps::classify_blender(30, f64::from(1.5f32)).unwrap();
    assert_eq!((f, kind), (Fps::new(20, 1).unwrap(), RateSpelling::Integer)); // 30 / 1.5 = 20 exactly
    let (f, kind) = Fps::classify_blender(30, f64::from(1.002f32)).unwrap();
    assert!(kind == RateSpelling::Approx && f == Fps::new(15000, 501).unwrap(), "{f:?}");
    assert_eq!(Fps::classify_blender(25, f64::from(1.5f32)).unwrap().1, RateSpelling::Approx);
    // a Blender pair is never "snapped"
    assert_eq!(Fps::classify_f64(29.97).unwrap().0, Fps::NTSC30);
    // a base that needs a denominator above 10000 is refused
    assert!(Fps::classify_blender(30, 1.0 + f64::from(f32::EPSILON)).is_err());
    assert_eq!(Fps::classify_f64(29.97).unwrap(), (Fps::NTSC30, RateSpelling::Snapped));
    assert_eq!(Fps::classify_f64(23.976).unwrap(), (Fps::NTSC24, RateSpelling::Snapped));
    assert_eq!(Fps::classify_f64(59.94).unwrap(), (Fps::NTSC60, RateSpelling::Snapped));
    assert_eq!(Fps::classify_f64(30.0).unwrap(), (Fps::F30, RateSpelling::Integer));
    // NTSC snapping is relative (1e-5): 29.975 and 1000.004 are not NTSC spellings
    assert_eq!(Fps::classify_f64(29.975).unwrap().1, RateSpelling::Approx);
    assert_eq!(Fps::classify_f64(1000.004).unwrap().1, RateSpelling::Approx);
    assert_eq!(Fps::classify_f64(29.97003).unwrap(), (Fps::NTSC30, RateSpelling::Snapped));
    assert_eq!(Fps::classify_f64(12.5).unwrap(), (Fps::new(25, 2).unwrap(), RateSpelling::Approx));
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY, 1e9, 29.123456789012, std::f64::consts::PI * 10.0] {
        assert!(matches!(Fps::classify_f64(bad), Err(CoreError::BadFps(_))), "{bad}");
    }
    for bad in [f64::NAN, 0.0, -1.0, f64::INFINITY] {
        assert!(Fps::classify_blender(30, bad).is_err());
        assert!(Fps::classify_blender(30, f64::from(bad as f32)).is_err());
    }
    assert!(Fps::classify_blender(0, 1.0).is_err());
    assert!(Fps::new(0, 1).is_err() && Fps::new(1, 0).is_err());
    assert_eq!(Fps::new(60, 2).unwrap(), Fps::F30);
}

#[test]
fn legacy_flags_keep_their_two_different_meanings() {
    // from_blender: "not one of the 4 known rates" (so 25/1.001 is flagged); from_f64: "decimal NTSC snapped"
    let base = f64::from(1.001f32);
    assert!(!Fps::from_blender(30, base).unwrap().1 && !Fps::from_blender(60, 1.0).unwrap().1);
    assert!(Fps::from_blender(25, base).unwrap().1 && Fps::from_blender(50, base).unwrap().1);
    assert!(Fps::from_f64(29.97).unwrap().1 && !Fps::from_f64(30.0).unwrap().1 && !Fps::from_f64(29.975).unwrap().1);
    // and the classification agrees with the fraction in both: same Fps value from both entry points
    for (fps, b) in [(24u32, base), (25, base), (30, 1.5), (7, 1.0)] {
        assert_eq!(Fps::from_blender(fps, b).unwrap().0, Fps::classify_blender(fps, b).unwrap().0);
    }
    assert_eq!(Fps::from_f64(29.97).unwrap().0, Fps::classify_f64(29.97).unwrap().0);
}

#[test]
fn rate_spelling_report_rule() {
    // only Snapped and Approx are reported; the exact spellings are not (a mutant that widens it must die)
    assert!(RateSpelling::Snapped.needs_report() && RateSpelling::Approx.needs_report());
    assert!(!RateSpelling::Integer.needs_report() && !RateSpelling::Ntsc.needs_report());
}

#[test]
fn tiny_fps_base_is_refused_not_rounded() {
    // Blender allows fps_base down to 1e-5. The smallest accepted base is 1/10000 = 1e-4 (denominator bound
    // 10000); below it the pair is refused (BadFps), and it would be above 10000 fps anyway (#49 item 3).
    for base in [1.0e-5f32, 2.0e-5, 4.9e-5] {
        for fps in [1u32, 24, 30] {
            let r = Fps::classify_blender(fps, f64::from(base));
            assert!(matches!(r, Err(CoreError::BadFps(_))), "fps {fps} base {base}: {r:?}");
        }
    }
    // and 1/10000 (rate 10000 fps for fps=1) is still a plain fraction, not an error: the bound is on the denominator
    assert_eq!(Fps::classify_blender(1, f64::from(1.0e-4f32)).unwrap().0, Fps::new(10000, 1).unwrap());
}

#[test]
fn blender_f32_frame_axis_error_budget() {
    // Blender stores key frames as f32. Worst case rounding error of a frame position in [2^e, 2^(e+1)) is
    // half an ulp = 2^(e-24) frames. First octave where it exceeds 1 us, per frame rate:
    let first_octave =
        |fps: Fps| (0..20).map(|e| 1u64 << e).find(|k| (0.5 * (*k as f64) / 16777216.0) * 2.0 / fps.as_f64() > 1e-6);
    let table: Vec<_> =
        [Fps::F24, Fps::F30, Fps::NTSC30, Fps::F60].iter().map(|f| (f.as_f64(), first_octave(*f))).collect();
    eprintln!("first octave start (frame) whose worst-case f32 error > 1 us: {table:?}");
    assert_eq!(first_octave(Fps::F24), Some(512));
    assert_eq!(first_octave(Fps::F30), Some(512));
    assert_eq!(first_octave(Fps::NTSC30), Some(512));
    assert_eq!(first_octave(Fps::F60), Some(1024));
    // 600 Hz tick positions: first tick whose f32 rounding error exceeds 1 us
    let first_tick = |fps: Fps| {
        (1..200_000i64).find(|t| {
            let frame = fps.seconds_to_frame(*t as f64 / 600.0);
            let r = blender_enum::to_blender_f32(frame).unwrap();
            (f64::from(r) - frame).abs() / fps.as_f64() > 1e-6
        })
    };
    let ticks: Vec<_> =
        [Fps::F24, Fps::F30, Fps::NTSC30, Fps::F60].iter().map(|f| (f.as_f64(), first_tick(*f))).collect();
    eprintln!("first 600 Hz tick with f32 frame error > 1 us: {ticks:?}");
    // the audit measured tick 10255 (frame 512.24) at 29.97 fps in Blender 5.3
    assert_eq!(first_tick(Fps::NTSC30), Some(10255));
    assert_eq!(first_tick(Fps::F30), Some(20481));
    assert_eq!(first_tick(Fps::F24), Some(12804));
    assert!(blender_enum::to_blender_f32(f64::NAN).is_err());
    assert!(blender_enum::to_blender_f32(1e300).is_err());
}

#[test]
fn to_blender_f32_reports_its_quantization_error() {
    // exact value: error 0; a value between two f32: error = |x - f32(x)|, at most half an ulp
    assert_eq!(blender_enum::to_blender_f32_checked(0.5).unwrap(), (0.5f32, 0.0));
    let x = 512.24f64;
    let (f, e) = blender_enum::to_blender_f32_checked(x).unwrap();
    assert_eq!(f, x as f32);
    assert_eq!(e, (x - f64::from(f)).abs());
    assert!(e > 0.0 && e <= 0.5 * f64::from(f32::EPSILON) * 512.0, "{e}");
    // the plain function agrees on the value, and the error follows the sign-free definition
    assert_eq!(blender_enum::to_blender_f32(x).unwrap(), f);
    assert_eq!(blender_enum::to_blender_f32_checked(-x).unwrap().1, e);
    // refusals: non-finite is NonFinite, too large is Range (not TimeRange)
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(matches!(blender_enum::to_blender_f32_checked(bad), Err(CoreError::NonFinite(_))), "{bad}");
    }
    for big in [1e300, -1e300, 3.5e38, f64::MAX] {
        assert!(matches!(blender_enum::to_blender_f32_checked(big), Err(CoreError::Range(_))), "{big}");
        assert!(matches!(blender_enum::to_blender_f32(big), Err(CoreError::Range(_))), "{big}");
    }
    // the largest f32 is accepted with error 0
    assert_eq!(blender_enum::to_blender_f32_checked(f64::from(f32::MAX)).unwrap(), (f32::MAX, 0.0));
    // frame axis: the worst error over frames 512..1024 is half an ulp (2^-15 frame) and exceeds 1 us at 24 fps
    let worst = (512 * 600..1024 * 600)
        .step_by(7)
        .map(|t| blender_enum::to_blender_f32_checked(t as f64 / 600.0).unwrap().1)
        .fold(0.0f64, f64::max);
    assert!(worst <= 2f64.powi(-15) + 1e-12 && worst > 2f64.powi(-16), "{worst}");
    assert!(2f64.powi(-15) / 24.0 > 1e-6); // the half-ulp bound itself is above 1 us at 24 fps
}

#[test]
fn huge_frame_and_tick_values_are_errors_not_wraps() {
    let f = Fps::NTSC30;
    assert!(f.frame_to_tick(i64::MAX).is_err());
    assert!(f.frame_to_tick(i64::MIN).is_err());
    assert!(matches!(f.frame_to_tick_pos(i64::MAX), Err(CoreError::TimeRange(_))));
    assert!(matches!(f.frame_to_tick_pos(i64::MIN), Err(CoreError::TimeRange(_))));
    assert!(Fps::new(u32::MAX, 1).unwrap().tick_to_frame_floor(Tick(i64::MAX)).is_err());
    assert_eq!(Fps::new(u32::MAX, 1).unwrap().tick_to_frame_exact(Tick(i64::MAX)), None);
    assert!(f.frame_to_tick(1_000_000_000_000).is_ok());
    assert!(f.frame_to_tick_pos(1_000_000_000_000).is_ok());
}

fn test_gcd(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

#[test]
fn frame_to_tick_pos_divisors_of_600_are_exact() {
    let rates = [
        (Fps::F24, 25i64),
        (Fps::F25, 24),
        (Fps::F30, 20),
        (Fps::new(50, 1).unwrap(), 12),
        (Fps::F60, 10),
        (Fps::new(120, 1).unwrap(), 5),
    ];
    let limit: i64 = if cfg!(miri) { 50 } else { 500 };
    let extra = [-(1i64 << 40), -1000, -1, 0, 1, 1000, 1i64 << 40];
    for (fps, ticks_per_frame) in rates {
        assert_eq!(time::RATE_HZ / i64::from(fps.num()), ticks_per_frame);
        for k in (-limit..=limit).chain(extra) {
            let (tick, rem, div) = fps.frame_to_tick_pos(k).unwrap();
            assert_eq!(tick, Tick(k * ticks_per_frame), "{fps:?} k={k}");
            assert_eq!(rem, 0, "{fps:?} k={k}");
            assert_eq!(div, 1, "{fps:?} k={k}");
        }
    }
}

#[test]
fn frame_to_tick_pos_ntsc_exact_and_reduced() {
    let ntsc_rates = [Fps::NTSC24, Fps::NTSC30, Fps::NTSC60, Fps::new(120000, 1001).unwrap()];
    let range_hi: i64 = if cfg!(miri) { 200 } else { 2_000 };
    let extra = [-1000i64, -50, -1, 0, 1, 50, 1000, 1i64 << 40, -(1i64 << 40)];

    for fps in ntsc_rates {
        let num = i128::from(fps.num());
        let den = i128::from(fps.den());
        for k in (-200..=range_hi).chain(extra) {
            let (tick, rem, div) = fps.frame_to_tick_pos(k).unwrap();
            assert!(div >= 1, "{fps:?} k={k}");
            assert!(rem < div, "{fps:?} k={k}: rem={rem} div={div}");
            assert_eq!(test_gcd(rem, div), 1, "{fps:?} k={k}: rem={rem} div={div}");
            if rem == 0 {
                assert_eq!(div, 1, "{fps:?} k={k}");
            }
            // Exact algebraic identity: (floor + rem / div) = k * den * 600 / num
            let lhs = (i128::from(tick.0) * i128::from(div) + i128::from(rem)) * num;
            let rhs = i128::from(k) * den * i128::from(time::RATE_HZ) * i128::from(div);
            assert_eq!(lhs, rhs, "{fps:?} k={k}: tick={} rem={rem} div={div}", tick.0);
        }
    }

    // Spot-check concrete Euclidean floor values on 30000/1001 (20.02 = 20 + 1/50 ticks per frame).
    assert_eq!(Fps::NTSC30.frame_to_tick_pos(0).unwrap(), (Tick(0), 0, 1));
    assert_eq!(Fps::NTSC30.frame_to_tick_pos(1).unwrap(), (Tick(20), 1, 50));
    assert_eq!(Fps::NTSC30.frame_to_tick_pos(50).unwrap(), (Tick(1001), 0, 1));
    assert_eq!(Fps::NTSC30.frame_to_tick_pos(-1).unwrap(), (Tick(-21), 49, 50));
    assert_eq!(Fps::NTSC30.frame_to_tick_pos(-50).unwrap(), (Tick(-1001), 0, 1));
    assert_eq!(Fps::NTSC30.frame_to_tick_pos(-1000).unwrap(), (Tick(-20020), 0, 1));
}

#[test]
fn frame_to_tick_pos_overflow_returns_time_range_error() {
    let rates = [
        Fps::F24,
        Fps::F25,
        Fps::F30,
        Fps::new(50, 1).unwrap(),
        Fps::F60,
        Fps::new(120, 1).unwrap(),
        Fps::NTSC24,
        Fps::NTSC30,
        Fps::NTSC60,
        Fps::new(120000, 1001).unwrap(),
    ];
    for fps in rates {
        assert!(matches!(fps.frame_to_tick_pos(i64::MAX), Err(CoreError::TimeRange(_))), "{fps:?} MAX");
        assert!(matches!(fps.frame_to_tick_pos(i64::MIN), Err(CoreError::TimeRange(_))), "{fps:?} MIN");
    }
}

#[test]
fn frame_sub_garbage() {
    assert!(time::frame_sub_of(f64::NAN, 0.0).is_err());
    assert!(time::frame_sub_of(0.0, f64::INFINITY).is_err());
    assert!(time::frame_sub_of(1e300, 0.0).is_err());
    assert_eq!(time::frame_sub_of(0.5, -0.5).unwrap(), 600);
}

// ---------------------------------------------------------------- garbage quaternions

#[test]
fn garbage_quaternion_inputs_are_errors_not_panics() {
    let bad = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY];
    for b in bad {
        let mut t = vec![Quat::IDENTITY, Quat::new(b, 0.0, 0.0, 0.0)];
        let before = t.clone();
        assert!(matches!(quat::make_continuous(&mut t), Err(CoreError::NonFinite(_))));
        assert!(quat::hemisphere_fix(&mut t).is_err());
        assert!(quat::check_hemisphere(&t).is_err() && quat::check_continuous(&t).is_err());
        assert_eq!(t[0], before[0]); // unchanged on error; NaN never compares equal, so compare bits
        assert_eq!(t[1].0.map(f64::to_bits), before[1].0.map(f64::to_bits));
        assert!(Quat::new(b, 0.0, 0.0, 0.0).normalized().is_err());
    }
    assert!(Quat::new(0.0, 0.0, 0.0, 0.0).normalized().is_err());
    assert!(Quat::from_axis_angle([0.0; 3], 1.0).is_err());
    assert!(Quat::from_axis_angle([1.0, 0.0, 0.0], f64::NAN).is_err());
    // empty and single-sample tracks are valid
    assert_eq!(quat::make_continuous(&mut []).unwrap(), 0);
    assert_eq!(quat::hemisphere_fix(&mut []).unwrap(), 0);
    let mut one = [Quat::new(-1.0, 0.0, 0.0, 0.0)];
    assert_eq!(quat::hemisphere_fix(&mut one).unwrap(), 1);
    assert_eq!(one[0].w(), 1.0);
    // sample-0 rule reports index 0
    assert_eq!(quat::check_hemisphere(&[Quat::new(-1.0, 0.0, 0.0, 0.0)]), Err(CoreError::Hemisphere { index: 0 }));
    // the sample-0 lead rule when w == 0: first non-zero of x y z
    let mut z = [Quat::new(0.0, -0.6, 0.0, 0.8)];
    quat::hemisphere_fix(&mut z).unwrap();
    assert_eq!(z[0], Quat::new(-0.0, 0.6, -0.0, -0.8));
    // log/exp of degenerate input stay finite
    assert!(Quat::new(1.0, 0.0, 0.0, 0.0).log().iter().all(|c| *c == 0.0));
    assert!(Quat::exp([0.0; 3]).0 == [1.0, 0.0, 0.0, 0.0]);
    assert!(Quat::IDENTITY.slerp(Quat::IDENTITY, 0.5).is_finite());
}

// ---------------------------------------------------------------- clip types

fn good_clip(rev: u32) -> Clip {
    let n = 4;
    let mut joints = BTreeMap::new();
    joints.insert("knee".to_string(), vec![0.0, 0.1, 0.2, 0.3]);
    let mut c = Clip {
        rev,
        fps_stored: 30.0,
        fps: Fps::F30,
        t: (0..n).map(|i| i as f64 / 30.0).collect(),
        root_pos: vec![[0.0, 0.0, 1.0]; n],
        root_quat: vec![Quat::IDENTITY; n],
        joints,
        contact_frame: -1,
        site_pos: None,
        foot_contact_left: vec![false; n],
        foot_contact_right: vec![true; n],
        t_tick: None,
        qvel: None,
        contact_flags: None,
        contact_names: vec![],
        events: vec![],
        model_digest: None,
        synthetic: false,
        sim_time_of_clip_zero_s: None,
    };
    if rev == 2 {
        c.t_tick = Some((0..n as i64).map(|i| i * 20).collect());
        c.qvel = Some(Matrix { rows: n, cols: 7, data: vec![0.0; n * 7] });
        c.contact_flags = Some(FlagMatrix { rows: 61, cols: 2, data: vec![false; 122] });
        c.contact_names = vec!["foot_right".into(), "foot_left".into()];
        c.events = vec![Event { kind: "touchdown:foot_left".into(), t_sim: 0.05, frame_sub: 30 }];
        c.synthetic = true;
        c.sim_time_of_clip_zero_s = Some(0.5);
    }
    c
}

fn check(rev: u32, f: &dyn Fn(&mut Clip)) -> Result<(), CoreError> {
    let mut c = good_clip(rev);
    f(&mut c);
    c.validate()
}

#[test]
fn good_clips_validate() {
    good_clip(1).validate().unwrap();
    good_clip(2).validate().unwrap();
}

#[test]
fn rev1_allows_sign_flips_rev2_does_not() {
    let mut c = good_clip(1);
    c.root_quat[2] = Quat::new(-1.0, 0.0, 0.0, 0.0);
    c.validate().unwrap();
    assert_eq!(quat::check_continuous(&c.continuous_root_quat().unwrap()), Ok(()));
    let mut c2 = good_clip(2);
    c2.root_quat[2] = Quat::new(-1.0, 0.0, 0.0, 0.0);
    assert_eq!(c2.validate(), Err(CoreError::Hemisphere { index: 2 }));
}

#[test]
fn clip_garbage_is_refused_with_errors() {
    let m = |f: &dyn Fn(&mut Clip)| check(2, f);
    assert!(matches!(
        m(&|c| {
            c.t.clear();
            c.root_pos.clear();
            c.root_quat.clear();
            c.foot_contact_left.clear();
            c.foot_contact_right.clear();
            c.joints.clear();
        }),
        Err(CoreError::Empty(_))
    ));
    assert!(matches!(m(&|c| c.rev = 3), Err(CoreError::Schema(_))));
    assert!(matches!(m(&|c| c.rev = 0), Err(CoreError::Schema(_))));
    assert!(matches!(
        m(&|c| {
            c.root_pos.pop();
        }),
        Err(CoreError::LengthMismatch(_))
    ));
    assert!(matches!(
        m(&|c| {
            c.root_quat.pop();
        }),
        Err(CoreError::LengthMismatch(_))
    ));
    assert!(matches!(m(&|c| c.foot_contact_left.push(true)), Err(CoreError::LengthMismatch(_))));
    assert!(matches!(
        m(&|c| {
            c.joints.get_mut("knee").unwrap().pop();
        }),
        Err(CoreError::LengthMismatch(_))
    ));
    assert!(matches!(m(&|c| c.joints.get_mut("knee").unwrap()[1] = f64::NAN), Err(CoreError::NonFinite(_))));
    assert!(matches!(
        m(&|c| {
            c.joints.insert(String::new(), vec![0.0; 4]);
        }),
        Err(CoreError::Schema(_))
    ));
    assert!(matches!(m(&|c| c.t[2] = f64::INFINITY), Err(CoreError::NonFinite(_))));
    assert!(matches!(m(&|c| c.t[2] += 1e-3), Err(CoreError::TimeRange(_))));
    assert!(matches!(m(&|c| c.fps_stored = 0.0), Err(CoreError::BadFps(_))));
    assert!(matches!(m(&|c| c.fps_stored = 25.0), Err(CoreError::BadFps(_))));
    assert!(matches!(m(&|c| c.root_pos[1][2] = f64::NAN), Err(CoreError::NonFinite(_))));
    assert!(matches!(m(&|c| c.root_quat[1] = Quat::new(2.0, 0.0, 0.0, 0.0)), Err(CoreError::DegenerateQuat(_))));
    assert!(matches!(m(&|c| c.root_quat[1] = Quat::new(f64::NAN, 0.0, 0.0, 0.0)), Err(CoreError::NonFinite(_))));
    assert!(matches!(m(&|c| c.contact_frame = 4), Err(CoreError::Schema(_))));
    assert!(matches!(m(&|c| c.contact_frame = -2), Err(CoreError::Schema(_))));
    assert!(matches!(m(&|c| c.site_pos = Some([f64::NAN; 3])), Err(CoreError::NonFinite(_))));
    assert!(matches!(m(&|c| c.t_tick.as_mut().unwrap()[2] = 20), Err(CoreError::TimeRange(_))));
    assert!(matches!(m(&|c| c.t_tick.as_mut().unwrap()[3] = 70), Err(CoreError::TimeRange(_))));
    assert!(matches!(m(&|c| c.qvel.as_mut().unwrap().rows = 3), Err(CoreError::LengthMismatch(_))));
    assert!(matches!(m(&|c| c.qvel.as_mut().unwrap().data[5] = f64::INFINITY), Err(CoreError::NonFinite(_))));
    assert!(matches!(m(&|c| c.qvel.as_mut().unwrap().cols = usize::MAX), Err(CoreError::LengthMismatch(_))));
    assert!(matches!(m(&|c| c.contact_flags.as_mut().unwrap().rows = 60), Err(CoreError::LengthMismatch(_))));
    assert!(matches!(
        m(&|c| {
            c.contact_names.pop();
        }),
        Err(CoreError::LengthMismatch(_))
    ));
    assert!(matches!(m(&|c| c.contact_names[1] = "foot_right".into()), Err(CoreError::Schema(_))));
    assert!(matches!(m(&|c| c.contact_names[0] = "Foot".into()), Err(CoreError::Schema(_))));
    assert!(matches!(m(&|c| c.contact_flags = None), Err(CoreError::Schema(_))));
    assert!(matches!(m(&|c| c.events[0].kind = "touchdown\n".into()), Err(CoreError::Schema(_))));
    assert!(matches!(m(&|c| c.events[0].kind = "Touchdown".into()), Err(CoreError::Schema(_))));
    assert!(matches!(m(&|c| c.events[0].kind = "a:".into()), Err(CoreError::Schema(_))));
    assert!(matches!(m(&|c| c.events[0].frame_sub = 31), Err(CoreError::Schema(_))));
    assert!(matches!(m(&|c| c.events[0].t_sim = f64::NAN), Err(CoreError::NonFinite(_))));
    assert!(matches!(
        m(&|c| c.events[0] = Event { kind: "x".into(), t_sim: 5.0, frame_sub: 3000 }),
        Err(CoreError::Schema(_))
    ));
    assert!(matches!(
        m(&|c| c.events.insert(0, Event { kind: "b".into(), t_sim: 0.06, frame_sub: 36 })),
        Err(CoreError::Schema(_))
    ));
    assert!(matches!(
        m(&|c| c.model_digest =
            Some(clipdata::ModelDigest { format: "x".into(), rev: 1, hash: "zz".into(), json: None })),
        Err(CoreError::Schema(_))
    ));
    assert!(matches!(m(&|c| c.sim_time_of_clip_zero_s = Some(f64::NAN)), Err(CoreError::NonFinite(_))));
    // rev 1 carrying a rev 2 field
    assert!(matches!(check(1, &|c| c.synthetic = true), Err(CoreError::Schema(_))));
    assert!(matches!(check(1, &|c| c.t_tick = Some(vec![0; 4])), Err(CoreError::Schema(_))));
}

#[test]
fn sidecar_json_round_trip_and_garbage() {
    let m = ClipMeta {
        format: clipdata::FORMAT.into(),
        rev: 2,
        name: "serve".into(),
        fps: 29.97,
        frames: 120,
        contact_frame: 40,
        site: Some("hand".into()),
        events: vec![Event { kind: "racket_contact".into(), t_sim: 1.3333333333333333, frame_sub: 800 }],
        model_digest: Some(clipdata::ModelDigest {
            format: "physanim-model-digest".into(),
            rev: 1,
            hash: "a".repeat(64),
            json: None,
        }),
        synthetic: true,
        sim_time_of_clip_zero_s: Some(0.5),
    };
    let text = m.to_json().unwrap();
    assert!(text.is_ascii());
    assert_eq!(ClipMeta::from_json(&text).unwrap(), m);
    // unknown keys are ignored
    let r1 = r#"{"format":"physanim-clip","rev":1,"fps":30.0,"frames":3,"future_key":{"a":[1,2]},"joints":{"k":{}}}"#;
    let p = ClipMeta::from_json(r1).unwrap();
    assert_eq!((p.rev, p.contact_frame), (1, -1));
    let deep = "[".repeat(if cfg!(miri) { 2_000 } else { 100_000 });
    for bad in [
        "",
        "{}",
        "[]",
        "null",
        "42",
        "{\"format\":\"physanim-clip\"}",
        &deep,
        r#"{"format":"other","rev":1,"fps":30}"#,
        r#"{"format":"physanim-clip","rev":3,"fps":30}"#,
        r#"{"format":"physanim-clip","rev":0,"fps":30}"#,
        r#"{"format":"physanim-clip","rev":1,"fps":"30"}"#,
        r#"{"format":"physanim-clip","rev":1,"fps":30,"synthetic":true}"#,
        r#"{"format":"physanim-clip","rev":2,"fps":30,"events":[{"kind":"a"}]}"#,
        "{\"format\":\"physanim-clip\",\"rev\":2,\"fps\":30",
        "\u{0}\u{1}",
    ] {
        assert!(matches!(ClipMeta::from_json(bad), Err(CoreError::Schema(_))), "{:?}", &bad[..bad.len().min(40)]);
    }
}

// ---------------------------------------------------------------- Blender enum table (issue A)

#[test]
fn enum_table_equals_the_measured_blender_5_3_values() {
    let handle = [("FREE", 0), ("AUTO", 1), ("VECTOR", 2), ("ALIGNED", 3), ("AUTO_CLAMPED", 4)];
    for (n, v) in handle {
        assert_eq!(EnumProp::HandleType.value_of(n).unwrap(), v);
    }
    let interp = [
        "CONSTANT", "LINEAR", "BEZIER", "BACK", "BOUNCE", "CIRC", "CUBIC", "ELASTIC", "EXPO", "QUAD", "QUART", "QUINT",
        "SINE",
    ];
    for (v, n) in interp.iter().enumerate() {
        assert_eq!(EnumProp::Interpolation.value_of(n).unwrap() as usize, v);
    }
    for (n, v) in [("AUTO", 0), ("EASE_IN", 1), ("EASE_OUT", 2), ("EASE_IN_OUT", 3)] {
        assert_eq!(EnumProp::Easing.value_of(n).unwrap(), v);
    }
    // the RNA list order differs (ALIGNED is item 1 in the list but value 3): the list index must never be used
    assert_eq!(EnumProp::HandleType.identifier_of(1).unwrap(), "AUTO");
    for p in EnumProp::ALL {
        let t = p.table();
        for (i, (n, v)) in t.iter().enumerate() {
            assert_eq!(usize::from(*v), i, "{p:?} table must be in value order");
            assert_eq!(p.identifier_of(i64::from(*v)).unwrap(), *n);
        }
        // runtime check: identical table passes (any order), changes are caught
        let mut rt: Vec<(String, i64)> = t.iter().rev().map(|(n, v)| (n.to_string(), i64::from(*v))).collect();
        p.check_runtime_table(&rt).unwrap();
        let last = rt.len() - 1;
        rt[last].1 += 1;
        assert!(p.check_runtime_table(&rt).is_err());
        rt[last].1 -= 1;
        rt.push(("EXTRA".into(), 99));
        assert!(p.check_runtime_table(&rt).is_err());
        rt.pop();
        let dup = rt[0].clone();
        rt.push(dup);
        assert!(p.check_runtime_table(&rt).is_err()); // duplicate identifier
        rt.pop();
        rt.pop();
        assert!(p.check_runtime_table(&rt).is_err()); // one item missing
    }
}

#[test]
fn enum_out_of_range_values_are_rejected_before_blender_sees_them() {
    for (p, bad) in [
        (EnumProp::HandleType, 5),
        (EnumProp::Interpolation, 13),
        (EnumProp::Easing, 4),
        (EnumProp::HandleType, 255),
        (EnumProp::HandleType, -1),
        (EnumProp::Interpolation, 256),
        (EnumProp::Easing, i64::MAX),
    ] {
        assert!(matches!(p.validate_values(&[0, bad]), Err(CoreError::Enum(_))), "{p:?} {bad}");
    }
    assert_eq!(EnumProp::HandleType.validate_values(&[0, 4, 3]).unwrap(), vec![0, 4, 3]);
    assert_eq!(EnumProp::Interpolation.validate_values(&[]).unwrap(), Vec::<u8>::new());
    assert!(EnumProp::Interpolation.value_of("linear").is_err());
    assert!(EnumProp::Interpolation.identifier_of(99).is_err());
}

#[test]
fn enum_failed_write_corruption_is_detected_on_readback() {
    let written = EnumProp::HandleType.validate_values(&[0, 0, 4, 0, 0, 0]).unwrap();
    EnumProp::HandleType.verify_readback(&written, &[0, 0, 4, 0, 0, 0]).unwrap();
    // measured failure mode: TypeError leaves 255 from the first bad element on
    let corrupt = [0, 0, 255, 255, 255, 255];
    let e = EnumProp::HandleType.verify_readback(&written, &corrupt).unwrap_err();
    assert!(e.to_string().contains("element 2"), "{e}");
    // whole array 255 (float input)
    assert!(EnumProp::HandleType.verify_readback(&written, &[255; 6]).is_err());
    // length mismatch
    assert!(EnumProp::HandleType.verify_readback(&written, &[0; 5]).is_err());
    // recovery: rewriting from the known-good source verifies again
    let rewritten: Vec<i64> = written.iter().map(|b| i64::from(*b)).collect();
    EnumProp::HandleType.verify_readback(&written, &rewritten).unwrap();
    assert_eq!(blender_enum::WRITE_ORDER.len(), 6);
}

#[test]
fn sidecar_counts_are_whole_json_integers_and_the_error_names_the_key() {
    let doc = |frames: &str, cf: &str| {
        format!(r#"{{"format":"physanim-clip","rev":2,"name":"x","fps":30.0,"frames":{frames},"contact_frame":{cf}}}"#)
    };
    assert_eq!(clipdata::ClipMeta::from_json(&doc("331", "-1")).unwrap().frames, 331);
    for (frames, cf, key) in [("331.0", "-1", "frames"), ("3.31e2", "-1", "frames"), ("331", "-1.0", "contact_frame")] {
        match clipdata::ClipMeta::from_json(&doc(frames, cf)) {
            Err(CoreError::Schema(m)) => assert!(m.contains(&format!("'{key}'")), "{m}"),
            other => panic!("frames {frames} contact_frame {cf}: {other:?}"),
        }
    }
    // other bad counts are still refused (by the typed parse), never accepted
    for frames in ["-1", "\"331\"", "null", "true"] {
        assert!(matches!(clipdata::ClipMeta::from_json(&doc(frames, "-1")), Err(CoreError::Schema(_))), "{frames}");
    }
    // and fps keeps accepting an integer spelling
    let ok = r#"{"format":"physanim-clip","rev":2,"name":"x","fps":30,"frames":331,"contact_frame":-1}"#;
    assert!(clipdata::ClipMeta::from_json(ok).is_ok());
}

// ---------------------------------------------------------------------------------------------- #116 item 1

/// The `f64` spellings a producer can give an NTSC rate `k * 1000 / 1001` (measured over k = 1..999:
/// they differ by at most 1 ulp).
fn ntsc_spellings(k: u32) -> [f64; 3] {
    [f64::from(k) * 1000.0 / 1001.0, f64::from(k * 1000) / 1001.0, f64::from(k) / 1.001]
}

#[test]
fn the_exact_f64_of_an_ntsc_fraction_is_ntsc_not_snapped() {
    for k in [24u32, 25, 30, 48, 50, 60, 120, 7, 143, 1, 1000, 240] {
        let want = Fps::new(k * 1000, 1001).unwrap();
        for x in ntsc_spellings(k) {
            assert_eq!(Fps::classify_f64(x).unwrap(), (want, RateSpelling::Ntsc), "k {k} x {x:e}");
        }
    }
    // the three constants named in the issue
    assert_eq!(Fps::classify_f64(24000.0 / 1001.0).unwrap(), (Fps::NTSC24, RateSpelling::Ntsc));
    assert_eq!(Fps::classify_f64(30000.0 / 1001.0).unwrap(), (Fps::NTSC30, RateSpelling::Ntsc));
    assert_eq!(Fps::classify_f64(60000.0 / 1001.0).unwrap(), (Fps::NTSC60, RateSpelling::Ntsc));
    // the legacy flag of from_f64 means "a decimal was snapped": the exact spelling is not one
    assert!(!Fps::from_f64(30000.0 / 1001.0).unwrap().1);
    assert!(Fps::from_f64(29.97).unwrap().1);
}

#[test]
fn the_same_rate_has_the_same_kind_from_the_scene_and_from_the_clip() {
    // one fraction, two producers: Blender (fps, 1.001 as float32) and a clip that stores the f64 of the fraction
    let base = f64::from(1.001f32);
    for fps in 1u32..=240 {
        let (fb, kb) = Fps::classify_blender(fps, base).unwrap();
        for x in ntsc_spellings(fps) {
            let (fc, kc) = Fps::classify_f64(x).unwrap();
            assert_eq!((fb, kb), (fc, kc), "fps {fps} x {x:e}");
        }
        assert_eq!(kb, RateSpelling::Ntsc, "fps {fps}");
    }
}

#[test]
fn the_ntsc_spelling_bound_is_one_e_minus_12_and_decimals_stay_snapped() {
    let x = 30000.0 / 1001.0;
    assert_eq!(Fps::classify_f64(x * (1.0 + 1e-13)).unwrap(), (Fps::NTSC30, RateSpelling::Ntsc));
    assert_eq!(Fps::classify_f64(x * (1.0 - 1e-13)).unwrap(), (Fps::NTSC30, RateSpelling::Ntsc));
    assert_eq!(Fps::classify_f64(x * (1.0 + 1e-11)).unwrap(), (Fps::NTSC30, RateSpelling::Snapped));
    assert_eq!(Fps::classify_f64(x * (1.0 - 1e-11)).unwrap(), (Fps::NTSC30, RateSpelling::Snapped));
    // 1e-5 relative still snaps, 2e-5 does not (it is a different rate then)
    assert_eq!(Fps::classify_f64(x * (1.0 + 9e-6)).unwrap().1, RateSpelling::Snapped);
    assert_ne!(Fps::classify_f64(x * (1.0 + 2e-5)).unwrap().1, RateSpelling::Snapped);
    for (dec, fps) in
        [(23.976, Fps::NTSC24), (29.97, Fps::NTSC30), (59.94, Fps::NTSC60), (47.952, Fps::new(48000, 1001).unwrap())]
    {
        assert_eq!(Fps::classify_f64(dec).unwrap(), (fps, RateSpelling::Snapped), "{dec}");
    }
    // whole numbers and a plain fraction never become Ntsc
    assert_eq!(Fps::classify_f64(1001.0 * 1000.0 / 1001.0).unwrap().1, RateSpelling::Integer);
    assert_eq!(Fps::classify_f64(12.5).unwrap().1, RateSpelling::Approx);
}

#[test]
fn a_blender_base_of_1_001_with_a_denominator_other_than_1001_is_ntsc() {
    // 7 / 1.001 = 7000/1001 = 1000/143 and 143 / 1.001 = 143000/1001 = 1000/7: the reduced denominator is not 1001
    let base = f64::from(1.001f32);
    assert_eq!(Fps::classify_blender(7, base).unwrap(), (Fps::new(1000, 143).unwrap(), RateSpelling::Ntsc));
    assert_eq!(Fps::classify_blender(143, base).unwrap(), (Fps::new(1000, 7).unwrap(), RateSpelling::Ntsc));
    assert_eq!(Fps::classify_blender(7, 1.001).unwrap().1, RateSpelling::Ntsc);
    // and the clip side agrees (same kind and fraction)
    assert_eq!(Fps::classify_f64(7000.0 / 1001.0).unwrap(), (Fps::new(1000, 143).unwrap(), RateSpelling::Ntsc));
    assert_eq!(Fps::classify_f64(143000.0 / 1001.0).unwrap(), (Fps::new(1000, 7).unwrap(), RateSpelling::Ntsc));
    // a base that is not 1.001 stays Approx
    assert_eq!(Fps::classify_blender(7, 1.002).unwrap().1, RateSpelling::Approx);
}

#[test]
fn the_fps_base_bound_is_exactly_1e_minus_4() {
    // refused: every base under 1e-4 (needs a denominator above 10000), including the three the issue names
    for base in [5.0e-5, 7.0e-5, 9.0e-5, 9.9e-5, 9.99e-5] {
        for fps in [1u32, 24, 30] {
            for b in [base, f64::from(base as f32)] {
                let r = Fps::classify_blender(fps, b);
                assert!(matches!(r, Err(CoreError::BadFps(_))), "fps {fps} base {b:e}: {r:?}");
            }
        }
    }
    // accepted: 1e-4 itself and the next simple fraction above it, 1/9999
    assert_eq!(Fps::classify_blender(1, 1.0e-4).unwrap().0, Fps::new(10000, 1).unwrap());
    assert_eq!(Fps::classify_blender(1, 1.0 / 9999.0).unwrap().0, Fps::new(9999, 1).unwrap());
}
