//! Integration tests for `mjbx check` gates X08 (CoM acceleration kink) and X09 (time mapping and
//! frame rate), covering mixed judged/unjudged flights, sub-threshold airborne runs, and absent
//! `frame_map_old`/`frame_map_new` pairs.

mod check_common;

use check_common::*;
use mjbx_core::clipdata::FlagMatrix;
use mjbx_io::check::kink::{self, KinkStatus};
use mjbx_io::gate::Status;

#[test]
fn x08_mixed_judged_and_unjudged_flights_is_not_measured() {
    let mut fx = Fx::good();
    // Flight 1: 50..65 has 15 samples (>= MIN_FLIGHT = 12, < 2 * EDGE_GUARD + 1 = 27), so it is
    // detected as a flight with zero judged samples.
    // Flight 2: 200..420 has 220 samples on the smooth ballistic parabola of `clean_com`, so it
    // yields judged samples and `com_accel_kink` returns `Ok` with one unmeasured flight.
    let data: Vec<bool> = (0..ROWS).flat_map(|k| [!((50..65).contains(&k) || (200..420).contains(&k)); 2]).collect();
    let flags = FlagMatrix { rows: ROWS, cols: 2, data };

    let kr = kink::com_accel_kink(&fx.com, &flags.data, flags.cols).expect("mixed flights return Ok");
    assert_eq!(kr.status, KinkStatus::Notm);
    assert_eq!(kr.flights.len(), 2);
    assert_eq!((kr.flights[0].start, kr.flights[0].end, kr.flights[0].measured), (50, 64, 0));
    assert_eq!((kr.flights[1].start, kr.flights[1].end), (200, 419));
    assert!(kr.flights[1].measured > 0);
    assert_eq!(kr.unmeasured_flights, 1);

    fx.cf.clip.contact_flags = Some(flags);
    let d = fx.doc();
    assert_eq!(st(&d, "X08"), Status::Notm, "{:?}", gate(&d, "X08").detail);
    assert_eq!(cov(&d, "X08"), (1, 2));
    assert_eq!(d.exit_code(), 1);
    let gaps = gate(&d, "X08").detail["not_measured"].as_array().expect("not_measured array");
    assert!(
        gaps.iter().any(|v| v.as_str().is_some_and(|s| s.contains("50..64") && s.contains("no judged sample"))),
        "expected unjudged flight gap, got {gaps:?}"
    );
}

#[test]
fn x08_sub_min_flight_airborne_run_is_skipped() {
    let mut fx = Fx::good();
    // A 5-sample airborne run is below MIN_FLIGHT (12) and must not be treated as a flight.
    // Checking lengths 2, 5, and MIN_FLIGHT - 1 directly also guards against lowering MIN_FLIGHT.
    for run_len in [2usize, 5, kink::MIN_FLIGHT - 1] {
        let end = 200 + run_len;
        let data: Vec<bool> = (0..ROWS).flat_map(|k| [!(200..end).contains(&k); 2]).collect();
        let kr = kink::com_accel_kink(&fx.com, &data, 2).expect("sub-MIN_FLIGHT run returns Ok(Skip)");
        assert_eq!(kr.status, KinkStatus::Skip, "run_len={run_len}");
        assert!(kr.flights.is_empty(), "run_len={run_len}");
        assert_eq!(kr.unmeasured_flights, 0, "run_len={run_len}");
    }

    let data: Vec<bool> = (0..ROWS).flat_map(|k| [!(200..205).contains(&k); 2]).collect();
    fx.cf.clip.contact_flags = Some(FlagMatrix { rows: ROWS, cols: 2, data });
    let d = fx.doc();
    assert_eq!(st(&d, "X08"), Status::Skip, "{:?}", gate(&d, "X08").detail);
    assert_eq!(cov(&d, "X08"), (0, 0));
    assert_eq!(d.exit_code(), 1); // X04 is NOTM on every scene (no independent flag reader)
}

#[test]
fn x09_missing_frame_map_pair_is_not_measured() {
    let mut fx = Fx::good();
    let obj = info_mut(&mut fx).as_object_mut().expect("scene info is a JSON object");
    assert!(obj.remove("frame_map_old").is_some());
    assert!(obj.remove("frame_map_new").is_some());

    let d = fx.doc();
    assert_eq!(st(&d, "X09"), Status::Notm, "{:?}", gate(&d, "X09").detail);
    assert_eq!(cov(&d, "X09"), (1, 2));
    assert_eq!(d.exit_code(), 1);
    let gaps = gate(&d, "X09").detail["not_measured"].as_array().expect("not_measured array");
    assert!(
        gaps.iter().any(|v| v.as_str().is_some_and(|s| s.contains("frame_map_old") && s.contains("frame_map_new"))),
        "expected missing frame_map gap, got {gaps:?}"
    );
}
