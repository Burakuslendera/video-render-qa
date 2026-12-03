#![allow(missing_docs)]
//! Package D7 on real match records (P2 and P3 of the studio set): every hit is pinned, and the error between ticks
//! stays within the bound.
//!
//! Needs `MJBX_REAL_REC_ROOT` (folders `<name>/rec.npz`, `events.json`, `model.xml`) and `MJBX_REAL_RIG_ROOT`
//! (`<name>/rig.json`, a `physanim-rig` description of the same model; P1 shares the model of P2 and uses its rig).
//!
//! The tests are `#[ignore]`d: without the data they are reported as ignored (a skip), never as passed. Run them
//! where the data is with `cargo test -p mjbx-blender --test real_rec -- --ignored`; with the variables unset they
//! then fail loudly instead of returning early.

use std::path::{Path, PathBuf};

use mjbx_blender::adaptive::{AdaptiveOpts, AdaptiveOutcome, AdaptivePlan, plan_adaptive};
use mjbx_blender::fk::Fk;
use mjbx_blender::reduce::{ChannelCurve, ReduceOpts, evaluate_curves, evaluate_curves_sub, truth_positions};
use mjbx_blender::rig::RigDesc;
use mjbx_core::time::Fps;
use mjbx_io::clipfile::ClipFile;
use mjbx_io::limits::Limits;
use mjbx_io::rec::{RecOptions, import_rec, joint_names_from_mjcf};

fn roots() -> Option<(PathBuf, PathBuf)> {
    match (std::env::var("MJBX_REAL_REC_ROOT"), std::env::var("MJBX_REAL_RIG_ROOT")) {
        (Ok(a), Ok(b)) => Some((a.into(), b.into())),
        _ => panic!("MJBX_REAL_REC_ROOT and MJBX_REAL_RIG_ROOT must be set to run the real-record tests (--ignored)"),
    }
}

/// The rig of a record (P1 has the model of P2).
fn rig_of(rig_root: &Path, name: &str) -> RigDesc {
    let dir = if rig_root.join(name).join("rig.json").is_file() { name } else { "P2" };
    RigDesc::from_json(&std::fs::read_to_string(rig_root.join(dir).join("rig.json")).unwrap()).unwrap()
}

fn import(rec_root: &Path, name: &str, with_events: bool) -> (ClipFile, Vec<u64>) {
    let dir = rec_root.join(name);
    let rec = std::fs::read(dir.join("rec.npz")).unwrap();
    let events = std::fs::read_to_string(dir.join("events.json")).unwrap();
    let model = std::fs::read_to_string(dir.join("model.xml")).unwrap();
    let opt = RecOptions {
        label: "A",
        joint_names: joint_names_from_mjcf(&model).unwrap(),
        joint_source: "model.xml".into(),
        stride: 1,
        name,
        foot_flags_none: true,
        events_json: with_events.then_some(events.as_str()),
    };
    let (cf, _) = import_rec(&rec, &opt, &Limits::default()).unwrap();
    // the hits of player A, read from the file here and not through the importer: the 600 Hz tick of every kontakt
    let v: serde_json::Value = serde_json::from_str(&events).unwrap();
    let hits = v
        .as_array()
        .unwrap()
        .iter()
        .filter(|e| e["tur"] == "kontakt" && e["oyuncu"] == "A")
        .map(|e| e["adim"].as_u64().unwrap())
        .collect();
    (cf, hits)
}

fn plan(cf: &ClipFile, rig: &RigDesc, subticks: usize) -> AdaptivePlan {
    let opt = AdaptiveOpts { reduce: ReduceOpts { subticks, ..ReduceOpts::default() }, dense_fallback: false };
    match plan_adaptive(cf, rig, Fps::F30, 0, None, &opt).unwrap() {
        AdaptiveOutcome::Adaptive(p) => *p,
        other => panic!("{other:?}"),
    }
}

/// Largest world error, mm, over the ticks listed and over `m` interior points of every interval.
fn errors_mm(fk: &Fk, dense: &[f64], channels: &[ChannelCurve], n: usize, ticks: &[usize], m: usize) -> (f64, f64) {
    let nc = channels.len();
    let k = fk.keys().len();
    let hat = evaluate_curves(channels, n).unwrap();
    let flat: Vec<f64> = (0..n).flat_map(|t| (0..nc).map(move |c| (t, c))).map(|(t, c)| hat[c][t]).collect();
    let (ph, pt) = (truth_positions(fk, &flat, n).unwrap(), truth_positions(fk, dense, n).unwrap());
    let dist = |a: &[f64; 3], b: &[f64; 3]| {
        ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt() * 1000.0
    };
    let at_ticks = ticks
        .iter()
        .flat_map(|&t| (0..k).map(move |o| (t, o)))
        .map(|(t, o)| dist(&ph[t * k + o], &pt[t * k + o]))
        .fold(0.0, f64::max);
    let sub = evaluate_curves_sub(channels, n, m).unwrap();
    let rows = (n - 1) * m;
    let (mut a, mut b) = (vec![0.0; rows * nc], vec![0.0; rows * nc]);
    for t in 0..n - 1 {
        for j in 0..m {
            let u = (j + 1) as f64 / (m + 1) as f64;
            for c in 0..nc {
                a[(t * m + j) * nc + c] = sub[c][t * m + j];
                b[(t * m + j) * nc + c] = dense[t * nc + c] * (1.0 - u) + dense[(t + 1) * nc + c] * u;
            }
        }
    }
    let (qa, qb) = (truth_positions(fk, &a, rows).unwrap(), truth_positions(fk, &b, rows).unwrap());
    let between = qa.iter().zip(&qb).map(|(x, y)| dist(x, y)).fold(0.0, f64::max);
    (at_ticks, between)
}

fn dense_values(cf: &ClipFile, rig: &RigDesc) -> Vec<f64> {
    let o = mjbx_blender::plan::ImportOpts { scene_fps: Fps::F30, frame_start: 0, stride: 1, name: None };
    mjbx_blender::plan::plan_import(cf, rig, &o).unwrap().values
}

#[test]
#[ignore = "needs the real records: MJBX_REAL_REC_ROOT, MJBX_REAL_RIG_ROOT"]
fn every_hit_of_p2_and_p3_is_a_key_and_the_clip_without_events_pins_none_of_them() {
    let (rec_root, rig_root) = roots().unwrap();
    for name in ["P2", "P3"] {
        let rig = RigDesc::from_json(&std::fs::read_to_string(rig_root.join(name).join("rig.json")).unwrap()).unwrap();
        let (cf, hits) = import(&rec_root, name, true);
        assert!(hits.len() >= 2, "{name}: the record has two hits of player A, {hits:?}");
        let p = plan(&cf, &rig, 0);
        for h in &hits {
            let t = *h as usize;
            assert!(p.pinned_ticks.contains(&t), "{name}: hit tick {t} is not pinned");
            for (c, ch) in p.channels.iter().enumerate() {
                assert!(ch.ticks.binary_search(&t).is_ok(), "{name}: channel {c} has no key on hit tick {t}");
            }
        }
        // the importer without events.json is what the first version did: the second hit is not a pin
        let (bare, _) = import(&rec_root, name, false);
        let q = plan(&bare, &rig, 0);
        let last = *hits.last().unwrap() as usize;
        assert!(!q.pinned_ticks.contains(&last), "{name}: without events the second hit tick {last} is not pinned");
        assert!(q.pinned_ticks.len() < p.pinned_ticks.len());
        // and the keyed hit is exact where it was 0.46 / 0.54 mm off before
        let fk = Fk::new(&rig).unwrap();
        let dense = dense_values(&cf, &rig);
        let ticks: Vec<usize> = hits.iter().map(|&h| h as usize).collect();
        let (at_hits, _) = errors_mm(&fk, &dense, &p.channels, p.n_ticks, &ticks, 1);
        assert!(at_hits < 0.05, "{name}: error at the hit ticks {at_hits} mm");
    }
}

#[test]
#[ignore = "needs the real records: MJBX_REAL_REC_ROOT, MJBX_REAL_RIG_ROOT"]
fn p3_between_ticks_stays_within_a_millimetre_with_the_blur_bound_and_not_without() {
    let (rec_root, rig_root) = roots().unwrap();
    let rig = RigDesc::from_json(&std::fs::read_to_string(rig_root.join("P3").join("rig.json")).unwrap()).unwrap();
    let (cf, _) = import(&rec_root, "P3", true);
    let fk = Fk::new(&rig).unwrap();
    let dense = dense_values(&cf, &rig);
    let with = plan(&cf, &rig, 4);
    let (_, between) = errors_mm(&fk, &dense, &with.channels, with.n_ticks, &[0], 8);
    assert!(between <= 1.0, "with the sub-tick bound: {between} mm between ticks");
    let rep = &with.report["reduction"];
    assert_eq!(rep["subticks"], 4);
    assert!(rep["final_sub_max_mm_f32_sim"].as_f64().unwrap() <= 0.975);
    let without = plan(&cf, &rig, 0);
    let (_, between0) = errors_mm(&fk, &dense, &without.channels, without.n_ticks, &[0], 8);
    eprintln!("P3 between ticks: {between0:.4} mm without, {between:.4} mm with the sub-tick bound");
    assert!(between0 > 1.0, "the premise: without the bound the error between ticks is {between0} mm");
    let keys = |p: &AdaptivePlan| p.channels.iter().map(|c| c.ticks.len()).sum::<usize>();
    assert!(keys(&with) > keys(&without), "the bound costs keys: {} against {}", keys(&with), keys(&without));
}

#[test]
#[ignore = "needs the real records: MJBX_REAL_REC_ROOT, MJBX_REAL_RIG_ROOT"]
fn the_push_of_p1_carries_its_player_only_in_the_id_and_is_still_pinned() {
    // the itme record has no `oyuncu` field (id `P1.A.itme`); the importer used to count it as another player's, which
    // left tick 3367 unpinned at 0.706 mm
    let (rec_root, rig_root) = roots().unwrap();
    let rig = rig_of(&rig_root, "P1");
    let (cf, _) = import(&rec_root, "P1", true);
    let push: Vec<_> = cf.clip.events.iter().filter(|e| e.kind == "itme").collect();
    assert_eq!(push.len(), 1, "P1.A.itme is A's: {:?}", cf.clip.events);
    assert_eq!(cf.meta_extra["import"]["events_unattributed"], 0);
    let tick = push[0].frame_sub as usize;
    let p = plan(&cf, &rig, 4);
    assert!(p.pinned_ticks.contains(&tick), "the push tick {tick} is not pinned");
    for (c, ch) in p.channels.iter().enumerate() {
        assert!(ch.ticks.binary_search(&tick).is_ok(), "channel {c} has no key on the push tick {tick}");
    }
    let fk = Fk::new(&rig).unwrap();
    let dense = dense_values(&cf, &rig);
    let (at_push, _) = errors_mm(&fk, &dense, &p.channels, p.n_ticks, &[tick], 1);
    assert!(at_push < 0.05, "error at the push tick {at_push} mm (0.706 mm when it was not pinned)");
    // B's push (P1.B.itme) is not A's
    assert_eq!(cf.meta_extra["import"]["events_kept"].as_u64().unwrap() as usize, cf.clip.events.len());
}
