//! Every input the sampler cannot represent faithfully is an explicit error (no silent smoothing).

mod common;

use common::*;
use mjbx_sample::{EventIn, SampleError, SampleRequest, StrictSpan, TangentRule, sample};
use serde_json::{Value, json};

fn base() -> mjbx_sample::SampleRequest {
    request(12, TangentRule::Pchip)
}

fn err(req: &mjbx_sample::SampleRequest) -> SampleError {
    sample(req).expect_err("must be refused")
}

#[test]
fn valid_request_samples() {
    let out = sample(&base()).unwrap();
    assert_eq!(out.q.rows, 241);
}

#[test]
fn non_finite_inputs() {
    let mut r = base();
    r.t0 = f64::NAN;
    assert!(matches!(err(&r), SampleError::NonFinite(_)));
    let mut r = base();
    r.key_t[3] = f64::INFINITY;
    assert!(matches!(err(&r), SampleError::NonFinite(_)));
    let mut r = base();
    r.key_q.data[2 * NQ + 8] = f64::NAN;
    assert!(matches!(err(&r), SampleError::NonFinite(_)));
    let mut r = base();
    let mut v = key_velocities(&r);
    v.data[5] = f64::NAN;
    r.key_v = Some(v);
    assert!(matches!(err(&r), SampleError::NonFinite(_)));
    let mut r = base();
    r.events.push(EventIn { kind: "racket_contact".into(), t_sim: f64::NAN });
    assert!(matches!(err(&r), SampleError::NonFinite(_)));
}

#[test]
fn non_monotonic_time() {
    let mut r = base();
    r.key_t[5] = r.key_t[4];
    assert_eq!(err(&r), SampleError::NonMonotonicTime { index: 5 });
    let mut r = base();
    r.key_t[7] = r.key_t[6] - 0.01;
    assert_eq!(err(&r), SampleError::NonMonotonicTime { index: 7 });
}

#[test]
fn too_few_knots() {
    let mut r = base();
    r.key_t.truncate(1);
    r.key_q = mat(1, NQ, |_, c| motion(0.0)[c]);
    r.n = 1;
    r.contact_flags = mjbx_core::clipdata::FlagMatrix { rows: 1, cols: 2, data: vec![true, true] };
    match err(&r) {
        SampleError::TooFewKnots(m) => assert!(m.contains("1 keys; at least 2"), "{m}"),
        e => panic!("{e:?}"),
    }
}

#[test]
fn degenerate_quaternions() {
    for bad in [[0.0, 0.0, 0.0, 0.0], [1.01, 0.0, 0.0, 0.0], [0.5, 0.5, 0.5, 0.49]] {
        let mut r = base();
        r.key_q.data[4 * NQ + 3..4 * NQ + 7].copy_from_slice(&bad);
        assert!(matches!(err(&r), SampleError::DegenerateQuat(_)), "{bad:?}");
    }
}

#[test]
fn antipodal_neighbours() {
    let mut r = base();
    // key 6 is key 5 turned by exactly 180 degrees about z (|dot| = 0): the path is ambiguous
    let q5: Vec<f64> = r.key_q.data[5 * NQ + 3..5 * NQ + 7].to_vec();
    let turned = [-q5[3], -q5[2], q5[1], q5[0]]; // q5 * (0, 0, 0, 1)
    r.key_q.data[6 * NQ + 3..6 * NQ + 7].copy_from_slice(&turned);
    assert!(matches!(err(&r), SampleError::AntipodalAmbiguous { .. }), "{:?}", sample(&r).err());
}

#[test]
fn unknown_phase_kinds() {
    for kind in ["landing:foot_right", "takeoff:foot_middle", "takeoff", "touchdown:"] {
        let mut r = request(12, TangentRule::Pchip);
        r.phase_events = Some(vec![EventIn { kind: kind.into(), t_sim: 110.0 / 600.0 }]);
        let e = err(&r);
        assert!(matches!(e, SampleError::UnknownPhaseKind(_)), "{kind}: {e:?}");
    }
}

#[test]
fn phase_events_must_match_the_flags() {
    let all = |dt: f64| {
        vec![
            EventIn { kind: "takeoff:foot_left".into(), t_sim: 110.0 / 600.0 + dt },
            EventIn { kind: "takeoff:foot_right".into(), t_sim: 110.0 / 600.0 + dt },
            EventIn { kind: "touchdown:foot_left".into(), t_sim: 170.0 / 600.0 },
            EventIn { kind: "touchdown:foot_right".into(), t_sim: 170.0 / 600.0 },
        ]
    };
    let mut r = request(12, TangentRule::Pchip);
    r.phase_events = Some(all(0.0));
    assert!(sample(&r).is_ok());
    r.phase_events = Some(all(1.0 / 600.0));
    assert!(matches!(err(&r), SampleError::PhaseMismatch(_)));
    let mut ev = all(0.0);
    ev[2].kind = "takeoff:foot_left".into();
    r.phase_events = Some(ev);
    assert!(matches!(err(&r), SampleError::PhaseMismatch(_)));
    let mut ev = all(0.0);
    ev.pop();
    r.phase_events = Some(ev);
    assert!(matches!(err(&r), SampleError::PhaseMismatch(_)));
    // right count, every event on a real change, but one change named twice and another missing
    let mut ev = all(0.0);
    ev[1] = ev[0].clone();
    r.phase_events = Some(ev);
    match err(&r) {
        SampleError::PhaseMismatch(m) => assert!(m.contains("twice"), "{m}"),
        e => panic!("{e:?}"),
    }
    // the same event four times
    r.phase_events = Some(vec![all(0.0)[0].clone(); 4]);
    assert!(matches!(err(&r), SampleError::PhaseMismatch(_)));
}

#[test]
fn bad_events() {
    for (kind, t) in [("Racket", 0.1), ("racket_contact\n", 0.1), ("racket_contact", 5.0), ("takeoff:foot_left", 0.1)] {
        let mut r = base();
        r.events.push(EventIn { kind: kind.into(), t_sim: t });
        assert!(matches!(err(&r), SampleError::BadEvent(_)), "{kind:?}");
    }
}

#[test]
fn grid_outside_keys() {
    let mut r = base();
    r.t0 = -1.0 / 600.0;
    assert!(matches!(err(&r), SampleError::OutOfKeyRange(_)));
    let mut r = base();
    r.n += 1;
    r.contact_flags.rows += 1;
    r.contact_flags.data.extend([true, true]);
    assert!(matches!(err(&r), SampleError::OutOfKeyRange(_)));
}

#[test]
fn qvel_needs_velocities() {
    let r = request(12, TangentRule::Qvel);
    assert_eq!(err(&r), SampleError::MissingQvel);
}

#[test]
fn shapes() {
    let mut r = base();
    r.key_q.data.pop();
    assert!(matches!(err(&r), SampleError::Shape(_)));
    let mut r = base();
    r.contact_flags.data.pop();
    assert!(matches!(err(&r), SampleError::Shape(_)));
    let mut r = base();
    r.contact_names = vec!["foot_right".into(), "foot_right".into()];
    assert!(matches!(err(&r), SampleError::Shape(_)));
    let mut r = base();
    r.key_q = mat(r.key_t.len(), 7, |i, c| motion(i as f64 / 30.0)[c]);
    assert!(matches!(err(&r), SampleError::Shape(_)));
    // no contact column at all: there would be no stance phase to judge, refuse instead of "all flight"
    let mut r = base();
    r.contact_names = vec![];
    r.contact_flags = mjbx_core::clipdata::FlagMatrix { rows: r.n, cols: 0, data: vec![] };
    match err(&r) {
        SampleError::Shape(m) => assert!(m.contains("contact_names is empty"), "{m}"),
        e => panic!("{e:?}"),
    }
}

fn span(k0: usize, len: usize, channels: Option<Vec<usize>>) -> StrictSpan {
    StrictSpan {
        label: "s".into(),
        k0,
        q: mat(len, NQ, |r, c| motion((k0 + r) as f64 / 600.0)[c]),
        qvel: None,
        qacc: None,
        channels,
    }
}

#[test]
fn bad_spans() {
    let cases: Vec<Vec<StrictSpan>> = vec![
        vec![span(10, 2, None)],                               // too short without qvel
        vec![span(230, 20, None)],                             // leaves the grid
        vec![span(10, 20, None), span(25, 20, Some(vec![7]))], // overlaps on channel 7
        vec![span(10, 20, Some(vec![3, 4]))],                  // half a quaternion
        vec![span(10, 20, Some(vec![8, 7]))],                  // unsorted
        vec![span(10, 20, Some(vec![9]))],                     // out of range
    ];
    for (i, spans) in cases.into_iter().enumerate() {
        let mut r = base();
        r.strict_spans = spans;
        assert!(matches!(err(&r), SampleError::BadSpan(_)), "case {i}: {:?}", sample(&r).err());
    }
    // non-overlapping channels may share samples
    let mut r = base();
    r.strict_spans = vec![span(10, 20, Some(vec![7])), span(15, 20, Some(vec![8]))];
    assert!(sample(&r).is_ok());
    // a degenerate quaternion inside a span
    let mut r = base();
    let mut s = span(10, 20, None);
    s.q.data[5 * NQ + 3] = 3.0;
    r.strict_spans = vec![s];
    assert!(matches!(err(&r), SampleError::DegenerateQuat(_)));
}

#[test]
fn bad_ranges_and_meta() {
    let mut r = base();
    r.joint_range = Some(vec![[0.0, 1.0]]);
    assert!(matches!(err(&r), SampleError::BadRange(_)));
    let mut r = base();
    r.joint_range = Some(vec![[0.0, 1.0], [2.0, 1.0]]);
    assert!(matches!(err(&r), SampleError::BadRange(_)));
    let mut r = base();
    r.meta.joint_names.pop();
    assert!(matches!(err(&r), SampleError::BadMeta(_)));
    let mut r = base();
    r.meta.model_profile = json!({"legs": "athlete"});
    assert!(matches!(err(&r), SampleError::BadMeta(_)));
    let mut r = base();
    r.meta.model_digest = json!({"format": "other", "rev": 1, "hash": "0".repeat(64)});
    assert!(matches!(err(&r), SampleError::BadMeta(_)));
    let mut r = base();
    r.meta.model_digest = json!({"format": "physanim-model-digest", "rev": 1, "hash": "0".repeat(64)});
    assert!(sample(&r).is_ok());
    let mut r = base();
    r.meta.clip_sha256 = Some("ABC".into());
    assert!(matches!(err(&r), SampleError::BadMeta(_)));
    let mut r = base();
    r.meta.pad_s.pre = -0.1;
    assert!(matches!(err(&r), SampleError::BadMeta(_)));
}

/// A request with every optional field present, so every nested object appears in its JSON.
fn full_request_json() -> Value {
    let mut r = request(12, TangentRule::Qvel);
    r.key_v = Some(key_velocities(&r));
    r.joint_range = Some(vec![[-5.0, 5.0], [-5.0, 5.0]]);
    let mut s = span(10, 20, Some(vec![7, 8]));
    s.qvel = Some(mat(20, NQ - 1, |_, _| 0.0));
    s.qacc = Some(mat(20, NQ - 1, |_, _| 0.0));
    r.strict_spans = vec![s];
    r.phase_events = Some(vec![]);
    r.events = vec![EventIn { kind: "racket_contact".into(), t_sim: 0.1 }];
    r.meta.clip_sha256 = Some("0".repeat(64));
    let v = serde_json::to_value(&r).unwrap();
    let back: SampleRequest = serde_json::from_value(v.clone()).expect("the full request must round-trip");
    assert_eq!(back, r);
    v
}

fn parse(v: &Value) -> Result<SampleRequest, String> {
    serde_json::from_value::<SampleRequest>(v.clone()).map_err(|e| e.to_string())
}

fn rename(v: &mut Value, path: &[&str], old: &str, new: &str) {
    let mut o = v;
    for p in path {
        o = if let Ok(i) = p.parse::<usize>() { &mut o[i] } else { &mut o[*p] };
    }
    let obj = o.as_object_mut().unwrap();
    let x = obj.remove(old).unwrap_or_else(|| panic!("{old} missing"));
    obj.insert(new.into(), x);
}

#[test]
fn unknown_fields_are_refused() {
    let base = full_request_json();
    // misspelt optional fields that used to fall back to their defaults without an error (audit M1)
    let cases: [(&[&str], &str, &str); 7] = [
        (&[], "strict_spans", "strict_span"),
        (&[], "joint_range", "joint_ranges"),
        (&[], "phase_events", "phase_event"),
        (&["strict_spans", "0"], "channels", "chanels"),
        (&["events", "0"], "t_sim", "t_sim_s"),
        (&["meta", "pad_s"], "post", "pots"),
        (&["meta"], "clip", "clip_name"),
    ];
    for (path, old, new) in cases {
        let mut v = base.clone();
        rename(&mut v, path, old, new);
        let e = parse(&v).expect_err(new);
        assert!(e.contains("unknown field") && e.contains(new), "{new}: {e}");
    }
    // an extra key in a nested matrix
    let mut v = base.clone();
    v["strict_spans"][0]["q"]["dtype"] = json!("f64");
    assert!(parse(&v).unwrap_err().contains("unknown field `dtype`"));
}

/// Every JSON object of a request is a request type: insert one unknown key into each and expect the parse to
/// name it. Walks the serialised full request, so a new nested type is covered without editing this test.
/// `meta.model_profile` / `meta.model_digest` are free objects checked by `validate` the way `Reference600`
/// checks them, so they are skipped (their contents are carried to the output, not dropped).
#[test]
fn every_request_object_refuses_an_unknown_key() {
    fn objects(v: &Value, path: Vec<String>, out: &mut Vec<Vec<String>>) {
        match v {
            Value::Object(o) => {
                if path == ["meta", "model_profile"] || path == ["meta", "model_digest"] {
                    return;
                }
                out.push(path.clone());
                for (k, x) in o {
                    let mut p = path.clone();
                    p.push(k.clone());
                    objects(x, p, out);
                }
            }
            Value::Array(a) => {
                for (i, x) in a.iter().enumerate() {
                    let mut p = path.clone();
                    p.push(i.to_string());
                    objects(x, p, out);
                }
            }
            _ => {}
        }
    }
    let base = full_request_json();
    let mut paths = Vec::new();
    objects(&base, vec![], &mut paths);
    let mut checked = Vec::new();
    for p in &paths {
        let mut v = base.clone();
        let mut o = &mut v;
        for k in p {
            o = if let Ok(i) = k.parse::<usize>() { &mut o[i] } else { &mut o[k.as_str()] };
        }
        o.as_object_mut().unwrap().insert("zz_not_a_field".into(), json!(1));
        let e = parse(&v).expect_err(&format!("{p:?} accepted an unknown key"));
        assert!(e.contains("zz_not_a_field"), "{p:?}: {e}");
        checked.push(p.join("."));
    }
    // request, key_q, key_v, contact_flags, span, span q / qvel / qacc, event, meta, pad_s
    for must in [
        "",
        "key_q",
        "key_v",
        "contact_flags",
        "strict_spans.0",
        "strict_spans.0.q",
        "strict_spans.0.qvel",
        "strict_spans.0.qacc",
        "events.0",
        "meta",
        "meta.pad_s",
    ] {
        assert!(checked.iter().any(|c| c == must), "{must:?} not covered: {checked:?}");
    }
}

/// D8 fuzz finding: `k0 + len` wrapped (release) or panicked (debug) for a span that starts near `usize::MAX`;
/// it must be a plain `BadSpan` in both profiles.
#[test]
fn span_start_near_usize_max_is_a_bad_span_not_an_overflow() {
    for k0 in [usize::MAX, usize::MAX - 1, usize::MAX - 2, usize::MAX - 20] {
        let mut s = span(10, 20, None);
        s.k0 = k0;
        let mut r = base();
        r.strict_spans = vec![s];
        assert!(matches!(err(&r), SampleError::BadSpan(_)), "k0 = {k0}: {:?}", sample(&r).err());
    }
}

#[test]
fn span_overlap_counts_the_shared_boundary_sample() {
    // [10, 29] and [29, 48]: sample 29 belongs to both on channel 7 -> refused
    let mut r = base();
    r.strict_spans = vec![span(10, 20, Some(vec![7])), span(29, 20, Some(vec![7]))];
    r.strict_spans[1].label = "t".into();
    assert!(matches!(err(&r), SampleError::BadSpan(_)), "{:?}", sample(&r).err());
    // the other order of the list
    r.strict_spans.reverse();
    assert!(matches!(err(&r), SampleError::BadSpan(_)));
    // [10, 29] and [30, 49] touch without sharing a sample: accepted
    let mut r = base();
    r.strict_spans = vec![span(10, 20, Some(vec![7])), span(30, 20, Some(vec![7]))];
    r.strict_spans[1].label = "t".into();
    assert!(sample(&r).is_ok(), "{:?}", sample(&r).err());
    // sharing a sample on different channels is fine
    let mut r = base();
    r.strict_spans = vec![span(10, 20, Some(vec![7])), span(29, 20, Some(vec![8]))];
    r.strict_spans[1].label = "t".into();
    assert!(sample(&r).is_ok(), "{:?}", sample(&r).err());
}

#[test]
fn a_phase_event_on_tick_zero_is_refused() {
    // the stance flags cannot change at sample 0 (there is no sample -1): an event there names no change
    let all = |t0_event: bool| {
        let mut v = vec![
            EventIn { kind: "takeoff:foot_left".into(), t_sim: 110.0 / 600.0 },
            EventIn { kind: "takeoff:foot_right".into(), t_sim: 110.0 / 600.0 },
            EventIn { kind: "touchdown:foot_left".into(), t_sim: 170.0 / 600.0 },
            EventIn { kind: "touchdown:foot_right".into(), t_sim: 170.0 / 600.0 },
        ];
        if t0_event {
            v[0].t_sim = 0.0; // = t0
        }
        v
    };
    let mut r = request(12, TangentRule::Pchip);
    r.phase_events = Some(all(false));
    assert!(sample(&r).is_ok());
    r.phase_events = Some(all(true));
    assert!(matches!(err(&r), SampleError::PhaseMismatch(_)), "{:?}", sample(&r).err());
    // a touchdown at tick 0 on a request that starts with both feet down is just as impossible
    r.phase_events = Some(vec![EventIn { kind: "touchdown:foot_left".into(), t_sim: 0.0 }; 4]);
    assert!(matches!(err(&r), SampleError::PhaseMismatch(_)));
}
