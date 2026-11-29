//! Property tests (proptest). Under Miri the case count drops so the interpreter finishes.

use mjbx_core::quat::{self, Quat};
use proptest::prelude::*;

fn config() -> ProptestConfig {
    ProptestConfig { cases: if cfg!(miri) { 4 } else { 512 }, failure_persistence: None, ..ProptestConfig::default() }
}

fn unit() -> impl Strategy<Value = Quat> {
    (-1.0f64..1.0, -1.0f64..1.0, -1.0f64..1.0, -1.0f64..1.0)
        .prop_filter("not near zero", |(a, b, c, d)| a * a + b * b + c * c + d * d > 1e-6)
        .prop_map(|(a, b, c, d)| Quat::new(a, b, c, d).normalized().unwrap())
}

fn track() -> impl Strategy<Value = Vec<Quat>> {
    prop::collection::vec(unit(), 0..40)
}

proptest! {
    #![proptest_config(config())]

    #[test]
    fn make_continuous_gives_non_negative_neighbour_products(t in track()) {
        let mut c = t.clone();
        quat::make_continuous(&mut c).unwrap();
        for w in c.windows(2) {
            prop_assert!(w[0].dot(w[1]) >= 0.0);
        }
        // same rotations: every sample is the original or its negation, sample 0 untouched
        for (a, b) in c.iter().zip(&t) {
            prop_assert!(a == b || *a == b.neg());
        }
        if let (Some(a), Some(b)) = (c.first(), t.first()) {
            prop_assert_eq!(a, b);
        }
        // idempotent
        let mut again = c.clone();
        prop_assert_eq!(quat::make_continuous(&mut again).unwrap(), 0);
        prop_assert_eq!(again, c);
    }

    #[test]
    fn sign_noise_does_not_change_the_repaired_track(t in track(), mask in prop::collection::vec(any::<bool>(), 40)) {
        // flipping signs of any samples must give the same repaired track up to one global sign
        let mut a = t.clone();
        let mut b: Vec<Quat> = t.iter().zip(&mask).map(|(q, m)| if *m { q.neg() } else { *q }).collect();
        quat::make_continuous(&mut a).unwrap();
        quat::make_continuous(&mut b).unwrap();
        if let Some(first) = a.first() {
            let s = if first.dot(b[0]) < 0.0 { -1.0 } else { 1.0 };
            for (x, y) in a.iter().zip(&b) {
                for i in 0..4 {
                    prop_assert!((x.0[i] - s * y.0[i]).abs() < 1e-15 || x.dot(*y).abs() < 1e-9);
                }
            }
        }
    }

    #[test]
    fn hemisphere_fix_satisfies_the_reference600_rule(t in track()) {
        let mut c = t.clone();
        quat::hemisphere_fix(&mut c).unwrap();
        prop_assert!(quat::check_hemisphere(&c).is_ok());
        if let Some(f) = c.first() {
            prop_assert!(quat::lead(*f) >= 0.0);
        }
    }

    #[test]
    fn log_exp_round_trip(q in unit()) {
        let back = Quat::exp(q.log());
        let want = if q.w() < 0.0 { q.neg() } else { q };
        for i in 0..4 {
            prop_assert!((back.0[i] - want.0[i]).abs() < 1e-12, "{:?} vs {:?}", back, want);
        }
        let l = q.log();
        prop_assert!((l[0] * l[0] + l[1] * l[1] + l[2] * l[2]).sqrt() <= std::f64::consts::FRAC_PI_2 + 1e-12);
    }

    #[test]
    fn exp_log_round_trip(v in (-1.5f64..1.5, -1.5f64..1.5, -1.5f64..1.5)) {
        let v = [v.0, v.1, v.2];
        let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        prop_assume!(n < std::f64::consts::FRAC_PI_2 - 1e-6);
        let back = Quat::exp(v).log();
        for i in 0..3 {
            prop_assert!((back[i] - v[i]).abs() < 1e-12);
        }
    }

    #[test]
    fn slerp_is_unit_hits_ends_and_splits_the_angle(a in unit(), b in unit(), t in 0.0f64..1.0) {
        let m = a.slerp(b, t);
        prop_assert!((m.norm() - 1.0).abs() < 1e-12);
        prop_assert!(a.angle_to(a.slerp(b, 0.0)) < 1e-12);
        prop_assert!(b.angle_to(a.slerp(b, 1.0)) < 1e-12);
        let total = a.angle_to(b);
        prop_assert!((a.angle_to(m) - t * total).abs() < 1e-9);
        prop_assert!((a.angle_to(m) + m.angle_to(b) - total).abs() < 1e-9);
    }

    #[test]
    fn angle_ignores_sign_and_is_a_metric(a in unit(), b in unit()) {
        prop_assert!((a.angle_to(b) - a.angle_to(b.neg())).abs() < 1e-12);
        prop_assert!((a.angle_to(b) - b.angle_to(a)).abs() < 1e-12);
        prop_assert!(a.angle_to(a) < 1e-12);
        prop_assert!(a.angle_to(b) <= std::f64::consts::PI + 1e-12);
    }

    #[test]
    fn unwrap_keeps_steps_within_pi(v in prop::collection::vec(-20.0f64..20.0, 0..50)) {
        let mut u = v.clone();
        quat::unwrap_angles(&mut u).unwrap();
        for w in u.windows(2) {
            prop_assert!((w[1] - w[0]).abs() <= std::f64::consts::PI + 1e-9);
        }
        // each value differs from the original by a whole number of turns
        for (a, b) in u.iter().zip(&v) {
            let k = (a - b) / std::f64::consts::TAU;
            prop_assert!((k - k.round()).abs() < 1e-9);
        }
    }
}
