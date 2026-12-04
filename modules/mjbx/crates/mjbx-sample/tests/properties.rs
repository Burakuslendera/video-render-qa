//! Measured properties of the sampler: interpolation, C1, analytic derivatives, monotonicity, locality, phase
//! knots, strict spans, clamp, events, metadata.

mod common;

use common::*;
use mjbx_core::quat::Quat;
use mjbx_sample::{StrictSpan, TangentRule, sample};
use proptest::prelude::*;

const RULES: [TangentRule; 4] = [TangentRule::Pchip, TangentRule::Akima, TangentRule::Qvel, TangentRule::Bessel];

fn with_v(mut r: mjbx_sample::SampleRequest) -> mjbx_sample::SampleRequest {
    r.key_v = Some(key_velocities(&r));
    r
}

fn qrow(m: &mjbx_core::clipdata::Matrix, k: usize) -> Quat {
    Quat([get(m, k, 3), get(m, k, 4), get(m, k, 5), get(m, k, 6)])
}

#[test]
fn keys_are_hit_exactly_and_c1_holds() {
    for rule in RULES {
        let r = with_v(request(30, rule));
        let out = sample(&r).unwrap();
        for (i, _) in r.key_t.iter().enumerate() {
            let k = i * 20;
            for c in (0..3).chain(7..NQ) {
                assert_eq!(get(&out.q, k, c), get(&r.key_q, i, c), "{rule:?} key {i} col {c}");
            }
            let kq = Quat([get(&r.key_q, i, 3), get(&r.key_q, i, 4), get(&r.key_q, i, 5), get(&r.key_q, i, 6)]);
            assert!(qrow(&out.q, k).angle_to(kq) < 1e-12, "{rule:?} key {i} rotation");
        }
        let rep = &out.report;
        assert!(rep.c1_max_jump.unwrap() <= 1e-9 && rep.c1_max_jump_angular.unwrap() <= 1e-9, "{rule:?} {rep:?}");
        assert!(rep.c0_max_jump.unwrap() <= 1e-12 && rep.c0_max_jump_quat_rad.unwrap() <= 1e-12, "{rule:?} {rep:?}");
        assert!(rep.junctions_scalar > 0 && rep.junctions_angular > 0);
        assert_eq!(rep.junctions_checked, rep.junctions_scalar + rep.junctions_angular);
    }
}

#[test]
fn qvel_is_the_derivative_of_q() {
    // a 5-point central difference is exact for a cubic: away from knots it must equal qvel to round-off
    for rule in RULES {
        let out = sample(&with_v(request(30, rule))).unwrap();
        let mut worst: f64 = 0.0;
        for k in 2..out.q.rows - 2 {
            if out.key_mask[k - 1] || out.key_mask[k] || out.key_mask[k + 1] {
                continue; // a key / phase knot strictly inside the stencil: two cubics
            }
            for c in (0..3).chain(7..NQ) {
                let fd = (get(&out.q, k - 2, c) - 8.0 * get(&out.q, k - 1, c) + 8.0 * get(&out.q, k + 1, c)
                    - get(&out.q, k + 2, c))
                    * (600.0 / 12.0);
                let vc = if c < 3 { c } else { c - 1 };
                worst = worst.max((fd - get(&out.qvel, k, vc)).abs());
            }
        }
        assert!(worst < 1e-8, "{rule:?} {worst}");
    }
}

#[test]
fn angular_velocity_matches_the_quaternions() {
    for rule in RULES {
        let out = sample(&with_v(request(30, rule))).unwrap();
        let mut worst: f64 = 0.0;
        for k in 1..out.q.rows - 1 {
            let (qa, qb, q) = (qrow(&out.q, k - 1), qrow(&out.q, k + 1), qrow(&out.q, k));
            // body rate from the central rotation step
            let rel = qa.conj().mul(qb).log();
            for (i, r) in rel.iter().enumerate() {
                worst = worst.max((2.0 * r * 300.0 - get(&out.qvel, k, 3 + i)).abs());
            }
            assert!((q.norm() - 1.0).abs() < 1e-12);
            assert!(qa.dot(q) >= 0.0, "hemisphere rule at {k}");
        }
        assert!(worst < 2e-3, "{rule:?} {worst}");
    }
}

#[test]
fn output_obeys_the_hemisphere_rule_for_any_key_signs() {
    // q and -q are the same rotation: flip every other key, and make key 0 lead negative
    let mut r = request(30, TangentRule::Akima);
    let plain = sample(&r).unwrap();
    for i in 0..r.key_t.len() {
        if i % 2 == 0 {
            r.key_q.data[i * NQ + 3..i * NQ + 7].iter_mut().for_each(|x| *x = -*x);
        }
    }
    let out = sample(&r).unwrap();
    let track: Vec<Quat> = (0..out.q.rows).map(|k| qrow(&out.q, k)).collect();
    mjbx_core::quat::check_hemisphere(&track).unwrap();
    assert!(out.report.quat_sign_flips > 0);
    assert!(out.report.quat_global_sign_flipped);
    // same rotations as with consistent signs
    let worst = (0..out.q.rows).map(|k| qrow(&out.q, k).angle_to(qrow(&plain.q, k))).fold(0.0, f64::max);
    assert!(worst < 1e-12, "{worst}");
}

#[test]
fn qvel_without_fc_uses_the_given_velocities() {
    let mut r = with_v(request(30, TangentRule::Qvel));
    r.qvel_fc_limit = false;
    let out = sample(&r).unwrap();
    assert_eq!(out.report.fc_scaled, 0);
    for i in 0..r.key_t.len() {
        for c in 0..NQ - 1 {
            assert!((get(&out.qvel, i * 20, c) - get(r.key_v.as_ref().unwrap(), i, c)).abs() < 1e-9, "key {i} dof {c}");
        }
    }
}

#[test]
fn fc_limit_counts_and_bounds_tangents() {
    let mut r = request(30, TangentRule::Qvel);
    let mut v = key_velocities(&r);
    v.data.iter_mut().for_each(|x| *x *= 20.0); // far too fast for the keys
    r.key_v = Some(v);
    let out = sample(&r).unwrap();
    assert!(out.report.fc_scaled > 0);
    r.qvel_fc_limit = false;
    assert_eq!(sample(&r).unwrap().report.fc_scaled, 0);
}

#[test]
fn bessel_and_qvel_reproduce_a_parabola() {
    // ballistic root height z = 1 + 2 t - g t^2 / 2: the in-flight acceleration must be -g everywhere
    let g = 9.81;
    for rule in [TangentRule::Bessel, TangentRule::Qvel] {
        let mut r = request(30, rule);
        for i in 0..r.key_t.len() {
            let t = r.key_t[i];
            r.key_q.data[i * NQ + 2] = 1.0 + 2.0 * t - 0.5 * g * t * t;
        }
        let mut v = key_velocities(&r);
        for i in 0..r.key_t.len() {
            v.data[i * (NQ - 1) + 2] = 2.0 - g * r.key_t[i];
        }
        r.key_v = Some(v);
        let out = sample(&r).unwrap();
        for k in 0..out.q.rows {
            assert!((get(&out.qacc, k, 2) + g).abs() < 1e-9, "{rule:?} sample {k}: {}", get(&out.qacc, k, 2));
        }
    }
    // PCHIP flattens the apex (documented D3 finding): the acceleration is not -g there
    let mut r = request(30, TangentRule::Pchip);
    for i in 0..r.key_t.len() {
        let t = r.key_t[i];
        r.key_q.data[i * NQ + 2] = 1.0 + 2.0 * t - 0.5 * g * t * t;
    }
    let out = sample(&r).unwrap();
    let worst = (0..out.q.rows).map(|k| (get(&out.qacc, k, 2) + g).abs()).fold(0.0, f64::max);
    assert!(worst > 1.0, "{worst}");
}

/// Miri runs with isolation: proptest's failure persistence calls `GetCurrentDirectoryW`, which isolation refuses
/// (not UB, but the run stops). Under Miri the persistence is off and the case count is small.
fn proptest_config() -> ProptestConfig {
    let mut c = ProptestConfig::default();
    if cfg!(miri) {
        c.cases = 4;
        c.failure_persistence = None;
    } else {
        c.cases = 128;
    }
    c
}

proptest! {
    #![proptest_config(proptest_config())]

    #[test]
    fn pchip_is_monotone_and_does_not_overshoot(steps in prop::collection::vec(0.0f64..0.2, 8..20), up in any::<bool>()) {
        let mut r = request(steps.len() - 1, TangentRule::Pchip);
        let mut y = 0.0;
        for (i, s) in steps.iter().enumerate() {
            if i > 0 { y += if up { *s } else { -*s }; }
            r.key_q.data[i * NQ + 7] = y;
        }
        let out = sample(&r).unwrap();
        for k in 1..out.q.rows {
            let d = get(&out.q, k, 7) - get(&out.q, k - 1, 7);
            prop_assert!(if up { d >= -1e-15 } else { d <= 1e-15 }, "not monotone at {}", k);
            let i = (k / 20).min(r.key_t.len() - 2);
            let (a, b) = (get(&r.key_q, i, 7), get(&r.key_q, i + 1, 7));
            let x = get(&out.q, k, 7);
            prop_assert!(x >= a.min(b) - 1e-15 && x <= a.max(b) + 1e-15, "overshoot at {}", k);
        }
    }
}

#[test]
fn locality_one_key_moves_at_most_four_intervals() {
    for (rule, reach) in [(TangentRule::Pchip, 2), (TangentRule::Bessel, 2), (TangentRule::Akima, 3)] {
        let r = request(30, rule);
        let base = sample(&r).unwrap();
        let mut r2 = r.clone();
        r2.key_q.data[15 * NQ + 7] += 0.0015;
        let moved = sample(&r2).unwrap();
        let changed: Vec<usize> = (0..base.q.rows).filter(|&k| get(&base.q, k, 7) != get(&moved.q, k, 7)).collect();
        let (lo, hi) = (changed[0], *changed.last().unwrap());
        assert!(lo > (15 - reach) * 20 && hi < (15 + reach) * 20, "{rule:?}: {lo}..{hi}");
        // other channels untouched
        assert!((0..base.q.rows).all(|k| get(&base.q, k, 8) == get(&moved.q, k, 8)));
    }
}

#[test]
fn phase_knots_sit_on_the_flag_tick_and_leave_the_curve_unchanged() {
    for rule in RULES {
        let r = with_v(request(30, rule));
        let mut flat = r.clone();
        flat.contact_flags.data.iter_mut().for_each(|f| *f = true);
        let a = sample(&r).unwrap();
        let b = sample(&flat).unwrap();
        assert_eq!(a.report.phase_ticks, vec![110, 170]);
        assert_eq!(b.report.phase_ticks, Vec::<i64>::new());
        assert!(a.key_mask[110] && a.key_mask[170] && !b.key_mask[110] && !b.key_mask[170]);
        // 110 and 170 are not on 30 fps keys (multiples of 20 are): a knot per tick in each of the 5 scalar channels
        assert_eq!(a.report.phase_knots_inserted, 10);
        let worst = a.q.data.iter().zip(&b.q.data).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max);
        let worst_v = a.qvel.data.iter().zip(&b.qvel.data).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max);
        assert!(worst < 1e-12 && worst_v < 1e-9, "{rule:?} {worst} {worst_v}");
        assert!(a.report.c1_max_jump.unwrap() <= 1e-9);
    }
}

fn exact_span(r: &mjbx_sample::SampleRequest, k0: usize, len: usize, channels: Option<Vec<usize>>) -> StrictSpan {
    // the "clip" inside the span: a different motion (shifted in time and offset), so the keys disagree with it
    let src = |k: usize, c: usize| {
        let t = (k0 + k) as f64 / 600.0;
        let mut row = motion(t + 0.05);
        row[7] += 0.02;
        row[0] += 0.003;
        let _ = r;
        row[c]
    };
    StrictSpan { label: "span_a".into(), k0, q: mat(len, NQ, src), qvel: None, qacc: None, channels }
}

#[test]
fn strict_span_is_copied_exactly_with_a_c1_seam() {
    for rule in RULES {
        let mut r = with_v(request(30, rule));
        r.strict_spans = vec![exact_span(&r, 205, 150, None)];
        let out = sample(&r).unwrap();
        let s = &out.report.spans[0];
        assert_eq!((s.k0, s.k1), (205, 354));
        assert_eq!(s.max_dev, Some(0.0), "{rule:?}");
        assert_eq!(s.max_dev_quat_rad, Some(0.0), "{rule:?}");
        let rep = &out.report;
        assert!(rep.c1_max_jump.unwrap() <= 1e-9 && rep.c1_max_jump_angular.unwrap() <= 1e-9, "{rule:?} {rep:?}");
        assert!((205..=354).all(|k| out.strict_mask[k]) && !out.strict_mask[204] && !out.strict_mask[355]);
        // the seam velocity is the span's own finite-difference velocity
        let span_q: Vec<f64> = (0..3).map(|j| r.strict_spans[0].q.data[j * NQ + 7]).collect();
        let v0 = (-3.0 * span_q[0] + 4.0 * span_q[1] - span_q[2]) * 300.0;
        assert!((get(&out.qvel, 205, 6) - v0).abs() < 1e-9);
    }
}

#[test]
fn lower_layer_span_leaves_other_channels_to_the_keys() {
    let mut r = request(30, TangentRule::Pchip);
    let plain = sample(&r).unwrap();
    r.strict_spans = vec![exact_span(&r, 205, 150, Some(vec![0, 1, 2, 3, 4, 5, 6, 7]))];
    let out = sample(&r).unwrap();
    assert_eq!(out.report.spans[0].max_dev, Some(0.0));
    // hinge 2 (column 8) is not in the span: same as without the span
    assert!((0..out.q.rows).all(|k| get(&out.q, k, 8) == get(&plain.q, k, 8)));
}

#[test]
fn clamp_zeroes_velocity_and_acceleration() {
    let mut r = request(30, TangentRule::Akima);
    r.joint_range = Some(vec![[-0.5, 0.5], [-10.0, 10.0]]);
    let out = sample(&r).unwrap();
    let n_cl = out.clamped.data.iter().filter(|x| **x).count();
    assert!(n_cl > 0);
    assert_eq!(out.report.clamped_counts[0], n_cl);
    for k in 0..out.q.rows {
        if out.clamped.data[k * (NQ - 1) + 6] {
            assert!(get(&out.q, k, 7).abs() <= 0.5);
            assert_eq!(get(&out.qvel, k, 6), 0.0);
            assert_eq!(get(&out.qacc, k, 6), 0.0);
        }
        // root columns are never clamped
        assert!((0..6).all(|c| !out.clamped.data[k * (NQ - 1) + c]));
    }
    assert_eq!(out.meta["clamped_counts"]["h1"], serde_json::json!(n_cl));
}

#[test]
fn events_follow_the_contract() {
    let mut r = request(30, TangentRule::Pchip);
    r.t0 = 0.0;
    r.events.push(mjbx_sample::EventIn { kind: "racket_contact".into(), t_sim: 0.2 });
    let out = sample(&r).unwrap();
    let kinds: Vec<(&str, i64)> = out.events.iter().map(|e| (e.kind.as_str(), e.frame_sub)).collect();
    assert_eq!(
        kinds,
        vec![
            ("takeoff:foot_left", 110),
            ("takeoff:foot_right", 110),
            ("racket_contact", 120),
            ("touchdown:foot_left", 170),
            ("touchdown:foot_right", 170),
        ]
    );
    // the same float expression as physanim.reference.events_from_contact: t0 + k * (1/600)
    assert_eq!(out.events[0].t_sim, 110.0 * (1.0 / 600.0));
}

#[test]
fn meta_has_every_required_key() {
    let out = sample(&request(30, TangentRule::Bessel)).unwrap();
    for k in [
        "source",
        "joint_names",
        "model_profile",
        "model_digest",
        "clip_sha256",
        "spline",
        "pad_s",
        "sim_time_of_clip_zero_s",
        "clamp_velocity_rule",
        "time_grid_max_dev_s",
    ] {
        assert!(out.meta.get(k).is_some(), "{k}");
    }
    assert_eq!(out.meta["clamp_velocity_rule"], "zero_clamped");
    assert_eq!(out.meta["spline"], "hermite_bessel+kks");
    assert!(out.meta.get("t_clip0_s").is_none());
}

#[test]
fn two_keys_report_no_continuity_measurement() {
    // one piece per channel: there is no junction, so the C0 / C1 fields are "not measured", not 0
    let mut r = request(1, TangentRule::Pchip);
    r.contact_flags.data.iter_mut().for_each(|f| *f = true);
    let out = sample(&r).unwrap();
    let rep = &out.report;
    assert_eq!((rep.junctions_checked, rep.junctions_scalar, rep.junctions_angular), (0, 0, 0));
    assert_eq!(rep.c0_max_jump, None);
    assert_eq!(rep.c1_max_jump, None);
    assert_eq!(rep.c0_max_jump_quat_rad, None);
    assert_eq!(rep.c1_max_jump_angular, None);
    let js = serde_json::to_value(rep).unwrap();
    assert!(js["c1_max_jump"].is_null() && js["c1_max_jump_angular"].is_null(), "{js}");
}

#[test]
fn span_report_fields_follow_the_span_columns() {
    let mut r = request(30, TangentRule::Pchip);
    // quaternion only: no scalar deviation is measured
    r.strict_spans = vec![exact_span(&r, 205, 150, Some(vec![3, 4, 5, 6]))];
    let out = sample(&r).unwrap();
    assert_eq!(out.report.spans[0].max_dev, None);
    assert_eq!(out.report.spans[0].max_dev_quat_rad, Some(0.0));
    // hinges only: no orientation deviation is measured
    r.strict_spans = vec![exact_span(&r, 205, 150, Some(vec![7, 8]))];
    let out = sample(&r).unwrap();
    assert_eq!(out.report.spans[0].max_dev, Some(0.0));
    assert_eq!(out.report.spans[0].max_dev_quat_rad, None);
}

#[test]
fn qacc_root_angular_reports_finite_difference_spans() {
    let mut r = request(30, TangentRule::Pchip);
    assert_eq!(sample(&r).unwrap().meta["qacc_root_angular"], "exact");
    // a span without qacc that does not fix the rotation: the root angular acceleration is still analytic
    r.strict_spans = vec![exact_span(&r, 205, 150, Some(vec![7]))];
    assert_eq!(sample(&r).unwrap().meta["qacc_root_angular"], "exact");
    // a span without qacc that fixes the rotation: finite difference inside it
    r.strict_spans = vec![exact_span(&r, 205, 150, Some(vec![3, 4, 5, 6]))];
    let out = sample(&r).unwrap();
    assert_eq!(out.meta["qacc_root_angular"], "approximate");
    assert_eq!(out.meta["sampler"]["strict_derivatives"][0]["qacc"], "finite_difference");
    // the same span with source accelerations: no finite difference left
    let mut s = exact_span(&r, 205, 150, Some(vec![3, 4, 5, 6]));
    s.qacc = Some(mat(150, NQ - 1, |_, _| 0.0));
    r.strict_spans = vec![s];
    assert_eq!(sample(&r).unwrap().meta["qacc_root_angular"], "exact");
}

#[test]
fn span_root_rates_without_source_velocity_are_second_order() {
    // body rotation about x with angle a t^2 / 2: the exact body rate is a t and the exact acceleration a.
    // Rates between samples are a (t + dt/2); the averaged interior value and the 1.5 / -0.5 end formulas are
    // exact for this motion, so any change of the weights (0.5, 1.5, -0.5) or of the indices shows up.
    let a = 3.0;
    let (k0, len) = (205usize, 40usize);
    let mut r = request(30, TangentRule::Pchip);
    let q = mat(len, NQ, |i, c| {
        let t = (k0 + i) as f64 / 600.0;
        let mut row = motion(t);
        row[3..7].copy_from_slice(&quat_axis_angle([1.0, 0.0, 0.0], 0.5 * a * t * t));
        row[c]
    });
    r.strict_spans =
        vec![StrictSpan { label: "rot".into(), k0, q, qvel: None, qacc: None, channels: Some(vec![3, 4, 5, 6]) }];
    let out = sample(&r).unwrap();
    for i in 0..len {
        let t = (k0 + i) as f64 / 600.0;
        let (wx, wy, wz) = (get(&out.qvel, k0 + i, 3), get(&out.qvel, k0 + i, 4), get(&out.qvel, k0 + i, 5));
        assert!((wx - a * t).abs() < 1e-9 && wy.abs() < 1e-12 && wz.abs() < 1e-12, "row {i}: {wx} vs {}", a * t);
        // finite difference of those rates: exactly a (central inside, one-sided second order at the ends)
        assert!((get(&out.qacc, k0 + i, 3) - a).abs() < 1e-7, "row {i}: {}", get(&out.qacc, k0 + i, 3));
    }
    assert_eq!(out.meta["qacc_root_angular"], "approximate");
}

#[test]
fn clamp_applies_to_each_bound_on_its_own() {
    // only an upper bound: the hinge never exceeds it, is pinned to it exactly, and the low side is untouched
    let mut r = request(30, TangentRule::Akima);
    let plain = sample(&r).unwrap();
    let (lo_plain, hi_plain) = (0..plain.q.rows)
        .map(|k| get(&plain.q, k, 7))
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), x| (l.min(x), h.max(x)));
    assert!(lo_plain < -0.4 && hi_plain > 0.4, "{lo_plain} {hi_plain}");
    r.joint_range = Some(vec![[-10.0, 0.4], [-10.0, 10.0]]);
    let up = sample(&r).unwrap();
    let hi_cl = (0..up.q.rows).map(|k| get(&up.q, k, 7)).fold(f64::NEG_INFINITY, f64::max);
    let lo_cl = (0..up.q.rows).map(|k| get(&up.q, k, 7)).fold(f64::INFINITY, f64::min);
    assert_eq!(hi_cl, 0.4);
    assert_eq!(lo_cl, lo_plain);
    let over = (0..plain.q.rows).filter(|&k| get(&plain.q, k, 7) > 0.4).count();
    assert!(over > 0 && up.report.clamped_counts[0] == over, "{over} {:?}", up.report.clamped_counts);
    // only a lower bound, the mirror image
    r.joint_range = Some(vec![[-0.4, 10.0], [-10.0, 10.0]]);
    let dn = sample(&r).unwrap();
    let lo_cl = (0..dn.q.rows).map(|k| get(&dn.q, k, 7)).fold(f64::INFINITY, f64::min);
    let hi_cl = (0..dn.q.rows).map(|k| get(&dn.q, k, 7)).fold(f64::NEG_INFINITY, f64::max);
    assert_eq!(lo_cl, -0.4);
    assert_eq!(hi_cl, hi_plain);
    let under = (0..plain.q.rows).filter(|&k| get(&plain.q, k, 7) < -0.4).count();
    assert!(under > 0 && dn.report.clamped_counts[0] == under, "{under} {:?}", dn.report.clamped_counts);
}
