#![allow(missing_docs)]
//! Package D7: the forward kinematics, the reducer (R11) and the adaptive plan, on a synthetic rig that has geoms
//! and sites (so there is something to measure).

use std::collections::BTreeSet;

use mjbx_blender::adaptive::{AdaptiveOpts, AdaptiveOutcome, AdaptivePlan, pinned_ticks, plan_adaptive};
mod common;
use common::{chain_rig, chain_rig_value, frames, wiggle, wiggly_clip};
use mjbx_blender::fk::{Fk, normalised, quat_rotate, rodrigues};
use mjbx_blender::reduce::{
    DenseSignals, ROOT_CHANNELS, ReduceOpts, Reduction, evaluate_curves, reduce, truth_positions,
};
use mjbx_blender::rig::RigDesc;
use mjbx_core::time::Fps;
use serde_json::json;

/// Options a 1200 tick wiggle cannot satisfy: alpha 1 and a single stage 4 repair round (measured: 1.048 mm left).
fn hard_opts() -> ReduceOpts {
    ReduceOpts { eps_mm: 1.0, alpha: 1.0, max_iters: 1, ..ReduceOpts::default() }
}

fn pins(n: usize, mid: &[usize]) -> BTreeSet<usize> {
    let mut s: BTreeSet<usize> = mid.iter().copied().collect();
    s.insert(0);
    s.insert(n - 1);
    s
}

fn max_err_mm(fk: &Fk, values: &[f64], curves: &[mjbx_blender::reduce::ChannelCurve], n: usize) -> f64 {
    let truth = truth_positions(fk, values, n).unwrap();
    let ev = evaluate_curves(curves, n).unwrap();
    let mut flat = vec![0.0; n * ev.len()];
    for t in 0..n {
        for (c, e) in ev.iter().enumerate() {
            flat[t * ev.len() + c] = e[t];
        }
    }
    let got = truth_positions(fk, &flat, n).unwrap();
    truth
        .iter()
        .zip(&got)
        .map(|(a, b)| ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt() * 1000.0)
        .fold(0.0, f64::max)
}

fn run(
    eps: f64,
    n: usize,
    mid: &[usize],
) -> (Vec<mjbx_blender::reduce::ChannelCurve>, mjbx_blender::reduce::ReduceReport, Vec<f64>) {
    let fk = Fk::new(&chain_rig()).unwrap();
    let values = wiggle(n);
    let fr = frames(n);
    let p = pins(n, mid);
    let sig = DenseSignals { values: &values, n, tick_frames: &fr, pinned: &p };
    match reduce(&fk, &sig, &ReduceOpts { eps_mm: eps, ..ReduceOpts::default() }).unwrap() {
        Reduction::Done(c, r) => (c, r, values),
        Reduction::NoConverge { reason, .. } => panic!("no convergence: {reason}"),
    }
}

// --- forward kinematics ------------------------------------------------------------------------------------------

#[test]
fn fk_matches_a_hand_computed_pose() {
    let fk = Fk::new(&chain_rig()).unwrap();
    assert_eq!(fk.keys(), vec!["shin_g", "thigh_g", "tip_site", "torso_g"]);
    let tip = fk.keys().iter().position(|k| k == "tip_site").unwrap();
    // knee bent by 90 degrees about +x through (0, 0.1, -0.4): the point (0, 0.1, -0.9) is 0.5 m below the knee and
    // swings to 0.5 m in front of... y' = 0.1 - 0.5 sin(90) ... rotation about +x maps (0, y, z) -> (y cos - z sin, y sin + z cos).
    let theta = [0.0, 0.0, std::f64::consts::FRAC_PI_2];
    let p = fk.world(tip, [1.0, 2.0, 3.0], &[1.0, 0.0, 0.0, 0.0], &theta);
    // relative to the knee: (0, 0, -0.5) -> (0.5, 0, 0) wait: y' = 0*cos - (-0.5)*sin = 0.5, z' = 0*sin + (-0.5)*cos = 0
    assert!(
        (p[0] - 1.0).abs() < 1e-12 && (p[1] - (2.0 + 0.1 + 0.5)).abs() < 1e-12 && (p[2] - (3.0 - 0.4)).abs() < 1e-12,
        "{p:?}"
    );
    // the root quaternion turns the whole chain: 90 degrees about z maps x -> y
    let h = std::f64::consts::FRAC_1_SQRT_2;
    let q = normalised(&[h, 0.0, 0.0, h]).unwrap();
    let r = quat_rotate(&q, [1.0, 0.0, 0.0]);
    assert!((r[0]).abs() < 1e-12 && (r[1] - 1.0).abs() < 1e-12);
    let r = rodrigues([1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], std::f64::consts::PI);
    assert!((r[0] + 1.0).abs() < 1e-12 && r[1].abs() < 1e-12);
}

#[test]
fn fk_refuses_a_rig_with_nothing_to_measure_and_a_zero_quaternion() {
    let mut v = chain_rig_value();
    v["geoms"] = json!([]);
    v["sites"] = json!([]);
    let rig = RigDesc::from_json(&v.to_string()).unwrap();
    assert!(Fk::new(&rig).is_err(), "no geom and no site must not be a rig that measures");
    assert!(normalised(&[0.0, 0.0, 0.0, 0.0]).is_err());
    assert!(normalised(&[f64::NAN, 0.0, 0.0, 1.0]).is_err());
}

#[test]
fn theta_is_clamped_to_the_joint_range() {
    let fk = Fk::new(&chain_rig()).unwrap();
    // elbow: rest 0.2, range [-1, 1]; a bone value of 5 is clamped to 1 - 0.2
    assert!((fk.theta_of(0, 5.0) - 0.8).abs() < 1e-12);
    assert!((fk.theta_of(0, -5.0) + 1.2).abs() < 1e-12);
}

// --- the reducer -------------------------------------------------------------------------------------------------

#[test]
fn reduction_meets_the_bound_with_fewer_keys_and_the_curve_is_monotone() {
    let n = 1200;
    let fk = Fk::new(&chain_rig()).unwrap();
    let mut prev = 0usize;
    let mut table = Vec::new();
    for eps in [1.0, 0.5, 0.1, 0.05] {
        let (c, rep, values) = run(eps, n, &[300, 301, 900]);
        let e = max_err_mm(&fk, &values, &c, n);
        table.push((eps, rep.keys_final, e));
        assert!(e <= eps, "eps {eps}: error {e} mm above the bound");
        assert!(rep.keys_final < rep.keys_dense, "eps {eps}: no reduction");
        assert!(rep.keys_final >= prev, "eps {eps}: keys must not shrink as the bound tightens ({table:?})");
        prev = rep.keys_final;
    }
}

#[test]
fn pinned_ticks_hold_a_key_in_every_channel() {
    let n = 800;
    let (c, _, _) = run(1.0, n, &[123, 400, 401, 777]);
    for (i, ch) in c.iter().enumerate() {
        for t in [0usize, 123, 400, 401, 777, n - 1] {
            assert!(ch.ticks.binary_search(&t).is_ok(), "channel {i} lost the pinned tick {t}");
        }
        assert!(ch.ticks.windows(2).all(|w| w[0] < w[1]));
    }
}

#[test]
fn the_reducer_is_deterministic() {
    let a = run(0.5, 700, &[200]);
    let b = run(0.5, 700, &[200]);
    assert_eq!(a.0, b.0);
    assert_eq!(a.1, b.1);
}

#[test]
fn bad_options_and_bad_inputs_are_refused() {
    let fk = Fk::new(&chain_rig()).unwrap();
    let n = 100;
    let values = wiggle(n);
    let fr = frames(n);
    let p = pins(n, &[]);
    let sig = DenseSignals { values: &values, n, tick_frames: &fr, pinned: &p };
    for opt in [
        ReduceOpts { eps_mm: 0.0, ..ReduceOpts::default() },
        ReduceOpts { eps_mm: 1.5, ..ReduceOpts::default() },
        ReduceOpts { eps_mm: f64::NAN, ..ReduceOpts::default() },
        ReduceOpts { alpha: 0.0, ..ReduceOpts::default() },
        ReduceOpts { dp_window: 1, ..ReduceOpts::default() },
        ReduceOpts { dp_window: 257, ..ReduceOpts::default() },
        ReduceOpts { r_floor_m: 0.0, ..ReduceOpts::default() },
    ] {
        assert!(reduce(&fk, &sig, &opt).is_err(), "{opt:?}");
    }
    // pins without the last tick
    let bad: BTreeSet<usize> = [0usize].into_iter().collect();
    let sig = DenseSignals { values: &values, n, tick_frames: &fr, pinned: &bad };
    assert!(reduce(&fk, &sig, &ReduceOpts::default()).is_err());
    // a NaN in the values
    let mut v2 = values.clone();
    v2[37] = f64::NAN;
    let sig = DenseSignals { values: &v2, n, tick_frames: &fr, pinned: &p };
    assert!(reduce(&fk, &sig, &ReduceOpts::default()).is_err(), "a NaN signal must not reduce");
}

#[test]
fn eps_safe_keeps_a_margin() {
    let o = ReduceOpts::default();
    assert!((o.eps_safe_mm() - 0.975).abs() < 1e-12);
    let o = ReduceOpts { eps_mm: 0.05, ..ReduceOpts::default() };
    assert!((o.eps_safe_mm() - 0.025).abs() < 1e-12);
}

#[test]
fn a_reducer_that_cannot_converge_says_so() {
    let fk = Fk::new(&chain_rig()).unwrap();
    let n = 1200;
    let values = wiggle(n);
    let fr = frames(n);
    let p = pins(n, &[]);
    let sig = DenseSignals { values: &values, n, tick_frames: &fr, pinned: &p };
    // the whole budget spent per channel (alpha 1) and a single stage 4 repair round do not reach 1 mm
    let opt = hard_opts();
    match reduce(&fk, &sig, &opt).unwrap() {
        Reduction::NoConverge { max_mm, iters, .. } => {
            assert!(max_mm > 1.0 && iters >= 1, "{max_mm} {iters}");
        }
        Reduction::Done(_, r) => panic!("converged where it should not have: {r:?}"),
    }
}

// --- the adaptive plan -------------------------------------------------------------------------------------------

fn adaptive(opt: &AdaptiveOpts, n: usize) -> AdaptiveOutcome {
    plan_adaptive(&wiggly_clip(n), &chain_rig(), Fps::F30, 2, None, opt).unwrap()
}

#[test]
fn an_adaptive_plan_is_sparse_free_and_pins_the_contact_and_the_events() {
    let n = 90;
    let cf = wiggly_clip(n);
    let (pins, src) = pinned_ticks(&cf);
    assert!(pins.contains(&0) && pins.contains(&(n - 1)));
    assert!(pins.contains(&(n / 2)), "the key contact frame must be pinned");
    assert!(src.events >= 1 && src.contact == 1, "{src:?}");
    let AdaptiveOutcome::Adaptive(p) =
        adaptive(&AdaptiveOpts { reduce: ReduceOpts::default(), dense_fallback: true }, n)
    else {
        panic!("expected an adaptive plan");
    };
    assert!(p.curves.iter().all(|c| c.interpolation == "BEZIER" && c.handle_type == "FREE"));
    for (c, ch) in p.curves.iter().zip(&p.channels) {
        assert_eq!(c.n_keys, ch.ticks.len());
        for t in &p.pinned_ticks {
            assert!(ch.ticks.binary_search(t).is_ok(), "pinned tick {t} lost in {}", c.path);
        }
    }
    p.validate().unwrap();
}

#[test]
fn an_adaptive_plan_round_trips_through_its_files_and_is_deterministic() {
    let o = AdaptiveOpts { reduce: ReduceOpts::default(), dense_fallback: true };
    let (AdaptiveOutcome::Adaptive(a), AdaptiveOutcome::Adaptive(b)) = (adaptive(&o, 90), adaptive(&o, 90)) else {
        panic!()
    };
    assert_eq!(a.header_text().unwrap(), b.header_text().unwrap());
    let arrays = a.arrays().unwrap();
    let back = AdaptivePlan::from_parts(&a.header_text().unwrap(), &arrays).unwrap();
    assert_eq!(back.channels, a.channels);
    assert_eq!(back.pinned_ticks, a.pinned_ticks);
}

#[test]
fn a_damaged_adaptive_plan_does_not_validate() {
    let AdaptiveOutcome::Adaptive(p) =
        adaptive(&AdaptiveOpts { reduce: ReduceOpts::default(), dense_fallback: true }, 90)
    else {
        panic!()
    };
    let mut q = (*p).clone();
    q.channels[2].ticks.swap(1, 2);
    assert!(q.validate().is_err(), "keys out of order");
    let mut q = (*p).clone();
    let t = q.pinned_ticks[1];
    let ch = &mut q.channels[0];
    if let Ok(pos) = ch.ticks.binary_search(&t) {
        ch.ticks.remove(pos);
        ch.frames.remove(pos);
        ch.values.remove(pos);
        ch.hl.remove(pos);
        ch.hr.remove(pos);
    }
    q.curves[0].n_keys = q.channels[0].ticks.len();
    assert!(q.validate().is_err(), "a dropped pinned key must not validate");
    let mut q = (*p).clone();
    q.curves[1].handle_type = "AUTO".into();
    assert!(q.validate().is_err(), "AUTO handles are recomputed by update()");
    let mut q = (*p).clone();
    q.channels[3].values[1] = f64::NAN;
    assert!(q.validate().is_err(), "a NaN key");
}

#[test]
fn no_convergence_falls_back_to_dense_or_fails_without_writing() {
    let hard = ReduceOpts { eps_mm: 0.05, ..hard_opts() };
    match adaptive(&AdaptiveOpts { reduce: hard.clone(), dense_fallback: true }, 1200) {
        AdaptiveOutcome::Dense { plan, reason } => {
            assert!(!reason.is_empty());
            assert_eq!(plan.report["adaptive"]["fallback_to_dense"], json!(true));
            assert_eq!(plan.report["mode"], json!("dense"));
        }
        AdaptiveOutcome::Adaptive(p) => panic!("converged: {}", p.report["reduction"]),
        _ => panic!("expected a dense fallback"),
    }
    match adaptive(&AdaptiveOpts { reduce: hard, dense_fallback: false }, 1200) {
        AdaptiveOutcome::Failed { max_mm, iters, .. } => assert!(max_mm > 0.025 && iters >= 1),
        other => panic!("expected a failure without the fallback, got {other:?}"),
    }
}

#[test]
fn chain_rig_geometry_is_used_by_the_reduction_report() {
    let AdaptiveOutcome::Adaptive(p) =
        adaptive(&AdaptiveOpts { reduce: ReduceOpts::default(), dense_fallback: true }, 90)
    else {
        panic!()
    };
    let red = &p.report["reduction"];
    assert!(red["final_max_mm_f32_sim"].as_f64().unwrap() <= 1.0);
    assert_eq!(red["keys_dense"].as_u64().unwrap() as usize, 90 * (ROOT_CHANNELS + 3));
}

#[test]
fn stage_4_repairs_what_the_per_channel_budget_cannot_guarantee() {
    // alpha = 1 spends the whole world budget in every channel, so the channels add up above eps; only the global
    // forward-kinematics loop (stage 4) brings the error back under the bound.
    let n = 1200;
    let fk = Fk::new(&chain_rig()).unwrap();
    let values = wiggle(n);
    let fr = frames(n);
    let p = pins(n, &[]);
    let sig = DenseSignals { values: &values, n, tick_frames: &fr, pinned: &p };
    let opt = ReduceOpts { alpha: 1.0, ..ReduceOpts::default() };
    let Reduction::Done(c, rep) = reduce(&fk, &sig, &opt).unwrap() else { panic!("no convergence") };
    assert!(rep.initial_max_mm > opt.eps_safe_mm(), "the fixture must need stage 4: {rep:?}");
    assert!(rep.fk_iters >= 1);
    assert!(rep.final_max_mm <= opt.eps_safe_mm());
    assert!(max_err_mm(&fk, &values, &c, n) <= 1.0, "and the measured world error is within 1 mm");
}
