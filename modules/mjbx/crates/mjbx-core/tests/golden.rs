//! Golden vectors produced by the physanim Python reference (`tools/gen_golden.py`).
//! Sign-only operations must match exactly; numeric ones to 1e-12.

use mjbx_core::quat::{self, Quat};
use mjbx_core::time;
use serde_json::Value;

const TOL: f64 = 1e-12;

fn doc() -> Value {
    // include_str! (not a file read) so the test also runs under Miri's isolation; Miri gets the cut-down copy
    let text = if cfg!(miri) {
        include_str!("golden/physanim_golden_small.json")
    } else {
        include_str!("golden/physanim_golden.json")
    };
    serde_json::from_str(text).expect("golden json")
}

fn quats(v: &Value) -> Vec<Quat> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|r| {
            let r = r.as_array().unwrap();
            Quat::new(r[0].as_f64().unwrap(), r[1].as_f64().unwrap(), r[2].as_f64().unwrap(), r[3].as_f64().unwrap())
        })
        .collect()
}

fn floats(v: &Value) -> Vec<f64> {
    v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect()
}

fn max_diff(a: &[Quat], b: &[Quat]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).flat_map(|(x, y)| (0..4).map(move |i| (x.0[i] - y.0[i]).abs())).fold(0.0, f64::max)
}

#[test]
fn golden_file_is_the_expected_kind() {
    let d = doc();
    assert_eq!(d["format"], "mjbx-core-golden");
    assert!(d["cases"]["tracks"].as_array().unwrap().len() >= if cfg!(miri) { 3 } else { 8 });
}

#[test]
fn continuous_and_hemisphere_fix_match_physanim_exactly() {
    let d = doc();
    let mut flips_total = 0;
    for (i, case) in d["cases"]["tracks"].as_array().unwrap().iter().enumerate() {
        let input = quats(&case["input"]);
        let mut c = input.clone();
        flips_total += quat::make_continuous(&mut c).unwrap();
        assert_eq!(max_diff(&c, &quats(&case["continuous"])), 0.0, "continuous_quats, track {i}");
        let mut h = input.clone();
        quat::hemisphere_fix(&mut h).unwrap();
        assert_eq!(max_diff(&h, &quats(&case["hemisphere_fix"])), 0.0, "hemisphere_fix, track {i}");
        // the fixed track passes the rule checks (unit-length is not required for the sign rule)
        quat::check_hemisphere(&h).unwrap_or_else(|e| panic!("track {i}: {e}"));
    }
    assert!(flips_total > if cfg!(miri) { 5 } else { 50 }, "golden tracks must actually contain flips ({flips_total})");
}

#[test]
fn d1_flip_scenario_is_repaired_to_the_unflipped_track() {
    let d = doc();
    let case = &d["cases"]["d1_scenario"];
    let (unflipped, mut flipped) = (quats(&case["unflipped"]), quats(&case["flipped"]));
    quat::make_continuous(&mut flipped).unwrap();
    assert_eq!(max_diff(&unflipped, &flipped), 0.0);
}

#[test]
fn frame_sub_and_grid_time_match_physanim() {
    let d = doc();
    let cases = d["cases"]["frame_sub"].as_array().unwrap();
    assert!(cases.len() >= if cfg!(miri) { 10 } else { 30 });
    for c in cases {
        let (t, t0) = (c["t_sim"].as_f64().unwrap(), c["t0"].as_f64().unwrap());
        assert_eq!(time::frame_sub_of(t, t0).unwrap(), c["frame_sub"].as_i64().unwrap(), "t={t} t0={t0}");
    }
    for c in d["cases"]["grid_t"].as_array().unwrap() {
        let t0 = c["t0"].as_f64().unwrap();
        for (k, want) in floats(&c["t"]).into_iter().enumerate() {
            assert!((time::grid_time(t0, k as i64) - want).abs() <= TOL, "grid t0={t0} k={k}");
        }
    }
}

#[test]
fn qmul_matches_physanim() {
    let d = doc();
    let c = &d["cases"]["qmul"];
    let (a, b, ab) = (quats(&c["a"]), quats(&c["b"]), quats(&c["ab"]));
    let got: Vec<Quat> = a.iter().zip(&b).map(|(x, y)| x.mul(*y)).collect();
    let m = max_diff(&got, &ab);
    assert!(m <= TOL, "qmul max diff {m:e}");
}

#[test]
fn log_exp_angle_slerp_match_numpy_reference() {
    let d = doc();
    let c = &d["cases"]["log"];
    let (q, want) = (quats(&c["q"]), c["log"].as_array().unwrap());
    let mut worst: f64 = 0.0;
    for (q, w) in q.iter().zip(want) {
        let w = floats(w);
        let g = q.log();
        for i in 0..3 {
            worst = worst.max((g[i] - w[i]).abs());
        }
    }
    assert!(worst <= TOL, "log max diff {worst:e}");

    let c = &d["cases"]["exp"];
    let (v, want) = (c["v"].as_array().unwrap(), quats(&c["q"]));
    let got: Vec<Quat> = v
        .iter()
        .map(|r| {
            let r = floats(r);
            Quat::exp([r[0], r[1], r[2]])
        })
        .collect();
    let m = max_diff(&got, &want);
    assert!(m <= TOL, "exp max diff {m:e}");

    let c = &d["cases"]["angle"];
    let (a, b, want) = (quats(&c["a"]), quats(&c["b"]), floats(&c["angle"]));
    let m = a.iter().zip(&b).zip(&want).map(|((x, y), w)| (x.angle_to(*y) - w).abs()).fold(0.0, f64::max);
    assert!(m <= TOL, "angle max diff {m:e}");

    let c = &d["cases"]["slerp"];
    let (a, b, t, want) = (quats(&c["a"]), quats(&c["b"]), floats(&c["t"]), quats(&c["q"]));
    let got: Vec<Quat> = (0..a.len()).map(|i| a[i].slerp(b[i], t[i])).collect();
    let m = max_diff(&got, &want);
    assert!(m <= TOL, "slerp max diff {m:e}");
}
