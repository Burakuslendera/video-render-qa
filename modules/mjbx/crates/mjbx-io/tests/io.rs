//! Acceptance tests of `mjbx-io` (package D2). Each test names the guard it protects; the mutation
//! record in the D2 report shows that removing the guard turns the test red.

use std::collections::BTreeMap;

use mjbx_io::clipfile::{
    Check, ClipFile, arrays_of, canonical_sidecar, check_io_rules, check_qpos, check_site_world, read_clip,
    sidecar_normalised_keys, sidecar_of, upgrade_to_rev2, write_clip,
};
use mjbx_io::gate::{Gate, GateDoc, Status};
use mjbx_io::json;
use mjbx_io::limits::Limits;
use mjbx_io::npy::{NpyArray, parse_npy, write_npy};
use mjbx_io::npz::{content_sha256, read_npz, sha256_hex, write_npz, zip_stored};
use mjbx_io::rec::{RecOptions, import_rec, joint_names_from_mjcf};
use mjbx_io::synth::{fixture_bytes, synthetic_clip};
use mjbx_io::verify::{VerifyInput, verify};
use mjbx_io::{Class, Stage};
use serde_json::{Value, json};

const REV1_NPZ: &[u8] = include_bytes!("fixtures/rev1_physanim.npz");
const REV1_JSON: &[u8] = include_bytes!("fixtures/rev1_physanim.json");
const REV1_COMPRESSED: &[u8] = include_bytes!("fixtures/rev1_compressed.npz");
const OBJECT_NPZ: &[u8] = include_bytes!("fixtures/object_array.npz");

fn lim() -> Limits {
    Limits::default()
}

fn rev2() -> ClipFile {
    synthetic_clip(8, 2, false, false).expect("synthetic")
}

// ---------------------------------------------------------------- npy

#[test]
fn npy_round_trip_every_kind() {
    let cases = vec![
        NpyArray::from_f64(&[], &[1.5]).unwrap(),
        NpyArray::from_f64(&[2, 3], &[0.0, -0.0, f64::MIN_POSITIVE, 1e300, -1e-300, 3.25]).unwrap(),
        NpyArray::from_i64(&[3], &[i64::MIN, 0, i64::MAX]).unwrap(),
        NpyArray::from_bool(&[4], &[true, false, false, true]).unwrap(),
        NpyArray::from_strings(&["a".into(), "bcd".into(), "".into()]).unwrap(),
        NpyArray::from_f64(&[0, 3], &[]).unwrap(),
    ];
    for a in cases {
        let bytes = write_npy(&a).unwrap();
        assert_eq!((bytes.len() - a.data.len()) % 64, 0, "header is 64-byte aligned");
        assert_eq!(parse_npy(&bytes, &lim()).unwrap(), a);
    }
}

#[test]
fn npy_header_is_what_numpy_writes() {
    // np.save of np.arange(3.0): 128-byte header, length field 118, this exact dict text.
    let b = write_npy(&NpyArray::from_f64(&[3], &[0.0, 1.0, 2.0]).unwrap()).unwrap();
    assert_eq!(&b[..10], b"\x93NUMPY\x01\x00\x76\x00");
    assert_eq!(&b[10..10 + 57], b"{'descr': '<f8', 'fortran_order': False, 'shape': (3,), }".as_slice());
    assert_eq!(b.len(), 128 + 24);
    assert_eq!(b[127], b'\n');
}

#[test]
fn npy_trailing_bytes_and_truncation_are_errors() {
    let a = NpyArray::from_f64(&[2], &[1.0, 2.0]).unwrap();
    let good = write_npy(&a).unwrap();
    let mut long = good.clone();
    long.push(0);
    assert!(parse_npy(&long, &lim()).unwrap_err().msg.contains("trailing"));
    assert!(parse_npy(&good[..good.len() - 1], &lim()).unwrap_err().msg.contains("truncated"));
    for cut in 0..good.len() {
        assert!(parse_npy(&good[..cut], &lim()).is_err(), "prefix of {cut} bytes must not parse");
    }
}

#[test]
fn npy_nul_in_string_is_refused_on_write() {
    assert!(NpyArray::from_strings(&["a\0b".into()]).is_err());
}

// ---------------------------------------------------------------- npz written by NumPy

#[test]
fn numpy_savez_and_savez_compressed_are_read_with_the_same_content() {
    let a = read_npz(REV1_NPZ, &lim()).unwrap();
    let b = read_npz(REV1_COMPRESSED, &lim()).unwrap();
    assert_eq!(a.len(), 14);
    assert_eq!(content_sha256(&a), content_sha256(&b), "stored and deflated archives give one content hash");
    assert_eq!(a, b);
}

#[test]
fn numpy_pickled_object_array_is_refused_not_skipped() {
    let e = read_npz(OBJECT_NPZ, &lim()).unwrap_err();
    assert_eq!(e.class, Class::Unsupported);
    assert!(e.msg.contains("object"), "{e}");
}

#[test]
fn numpy_written_rev1_clip_is_read_and_checked() {
    let cf = read_clip(REV1_NPZ, Some(REV1_JSON), &lim()).unwrap();
    assert_eq!(cf.clip.rev, 1);
    assert_eq!(cf.clip.n(), 12);
    assert_eq!(cf.clip.joints.len(), 3);
    assert_eq!(cf.site.as_deref(), Some("tip"));
    assert!(matches!(check_qpos(&cf), Some(Check::Pass(w)) if w < 1e-12));
    assert!(matches!(check_site_world(&cf), Some(Check::Partial { worst, compared: 3, total: 36 }) if worst < 1e-9));
    assert!(cf.meta_extra.contains_key("note"));
    // the same file without its sidecar reads as rev 1 with no name
    let bare = read_clip(REV1_NPZ, None, &lim()).unwrap();
    assert!(!bare.has_sidecar);
    assert_eq!(bare.name, "");
}

// ---------------------------------------------------------------- rev 1 in, rev 2 out

#[test]
fn rev1_upgrade_flips_signs_only_and_keeps_qpos_consistent() {
    let cf = read_clip(REV1_NPZ, Some(REV1_JSON), &lim()).unwrap();
    assert!(cf.clip.root_quat.windows(2).any(|w| w[0].dot(w[1]) < 0.0), "the fixture must have sign changes");
    let (up, rep) = upgrade_to_rev2(&cf).unwrap();
    let changed = cf.clip.root_quat.iter().zip(&up.clip.root_quat).filter(|(a, b)| a != b).count();
    assert!(changed > 0);
    assert_eq!(rep.quat_flips, changed);
    assert!(rep.qpos_adjusted);
    assert_eq!(up.clip.rev, 2);
    // same rotations: each quaternion is the input or its exact negation
    for (a, b) in cf.clip.root_quat.iter().zip(&up.clip.root_quat) {
        assert!(a == b || a.neg() == *b);
    }
    assert!(up.clip.root_quat.windows(2).all(|w| w[0].dot(w[1]) >= 0.0));
    assert!(matches!(check_qpos(&up), Some(Check::Pass(w)) if w < 1e-12), "qpos follows the quaternion");
    // every other array is untouched
    let (a0, a1) = (arrays_of(&cf).unwrap(), arrays_of(&up).unwrap());
    for (k, v) in &a0 {
        if k != "root_quat" && k != "qpos" {
            assert_eq!(&a1[k], v, "array {k} changed");
        }
    }
}

#[test]
fn npz_round_trip_sha_is_identical_and_rewrite_is_byte_identical() {
    let cf = read_clip(REV1_NPZ, Some(REV1_JSON), &lim()).unwrap();
    let (up, _) = upgrade_to_rev2(&cf).unwrap();
    let (npz1, js1) = write_clip(&up).unwrap();
    let again = read_clip(&npz1, Some(js1.as_bytes()), &lim()).unwrap();
    assert_eq!(content_sha256(&arrays_of(&up).unwrap()), content_sha256(&read_npz(&npz1, &lim()).unwrap()));
    assert_eq!(again.clip, up.clip);
    let (npz2, js2) = write_clip(&again).unwrap();
    assert_eq!(sha256_hex(&npz1), sha256_hex(&npz2), "npz byte-identical after read and write");
    assert_eq!(js1, js2, "sidecar byte-identical after read and write");
    // and again from the re-read: a fixed point
    let third = read_clip(&npz2, Some(js2.as_bytes()), &lim()).unwrap();
    assert_eq!(write_clip(&third).unwrap(), (npz2, js2));
}

#[test]
fn rev2_file_from_numpy_container_keeps_content_through_mjbx() {
    // rewrite a rev 2 clip's arrays through the compressed NumPy-style container path is not possible
    // here; instead prove that content (not container bytes) is what the round trip preserves:
    let cf = rev2();
    let (npz, js) = write_clip(&cf).unwrap();
    let a = read_npz(&npz, &lim()).unwrap();
    let rebuilt = write_npz(&a).unwrap();
    assert_eq!(rebuilt, npz);
    let _ = js;
}

#[test]
fn write_refuses_rev1_and_invalid_clips() {
    let cf = read_clip(REV1_NPZ, Some(REV1_JSON), &lim()).unwrap();
    assert!(write_clip(&cf).unwrap_err().msg.contains("rev 2"));
    let mut bad = rev2();
    bad.clip.root_pos[1][0] = f64::NAN;
    assert!(write_clip(&bad).is_err());
    let mut bad = rev2();
    if let Some(q) = bad.clip.qvel.as_mut() {
        q.cols = 4;
        q.data.truncate(8 * 4);
    }
    assert!(write_clip(&bad).unwrap_err().msg.contains("qvel"));
}

// ---------------------------------------------------------------- determinism

#[test]
fn write_is_deterministic_and_pinned() {
    let cf = rev2();
    let first = write_clip(&cf).unwrap();
    for _ in 0..5 {
        assert_eq!(write_clip(&cf).unwrap(), first);
    }
    // the layout is a contract: any change to the byte layout must be a deliberate edit of these values
    assert_eq!(sha256_hex(&first.0), "bb00005fefd9a440f0a631c3012ceda68ead505e2b9f92538078ee98e8f2ab29");
    assert_eq!(sha256_hex(first.1.as_bytes()), "7e0bff12878558b555de5777bf55424b1b6740e7a65fd63d1ca824187c87e3e5");
    assert!(first.1.is_ascii() && first.1.ends_with("}\n") && !first.1.contains('\r'));
    // entries are sorted, stored, with the fixed 1980-01-01 time and no extra field
    let b = &first.0;
    assert_eq!(&b[..4], b"PK\x03\x04");
    assert_eq!(u16::from_le_bytes([b[8], b[9]]), 0, "method stored");
    assert_eq!(u16::from_le_bytes([b[10], b[11]]), 0, "dos time 00:00:00");
    assert_eq!(u16::from_le_bytes([b[12], b[13]]), 0x0021, "dos date 1980-01-01");
    assert_eq!(u16::from_le_bytes([b[28], b[29]]), 0, "no extra field");
    let names: Vec<_> = read_npz(b, &lim()).unwrap().into_keys().collect();
    let mut sorted = names.clone();
    sorted.sort();
    assert_eq!(names, sorted);
}

#[test]
fn insertion_order_and_input_container_do_not_change_the_output() {
    let from_numpy = read_clip(REV1_NPZ, Some(REV1_JSON), &lim()).unwrap();
    let from_deflate = read_clip(REV1_COMPRESSED, Some(REV1_JSON), &lim()).unwrap();
    let a = write_clip(&upgrade_to_rev2(&from_numpy).unwrap().0).unwrap();
    let b = write_clip(&upgrade_to_rev2(&from_deflate).unwrap().0).unwrap();
    assert_eq!(a, b, "stored and deflated NumPy inputs give the same bytes");
}

// ---------------------------------------------------------------- hostile input

#[test]
fn every_truncation_of_a_good_file_is_an_error() {
    let (npz, _) = write_clip(&rev2()).unwrap();
    for cut in 0..npz.len() {
        assert!(read_clip(&npz[..cut], None, &lim()).is_err(), "prefix of {cut} bytes was accepted");
    }
}

#[test]
fn a_flipped_byte_is_an_error_or_leaves_the_clip_unchanged() {
    let cf = rev2();
    let (npz, js) = write_clip(&cf).unwrap();
    let want = arrays_of(&cf).unwrap();
    let mut accepted = 0usize;
    for i in 0..npz.len() {
        for mask in [0x01u8, 0x80] {
            let mut b = npz.clone();
            b[i] ^= mask;
            match read_clip(&b, Some(js.as_bytes()), &lim()) {
                Err(_) => {}
                Ok(got) => {
                    accepted += 1;
                    assert_eq!(
                        arrays_of(&got).unwrap(),
                        want,
                        "byte {i} mask {mask:#x}: a different clip was accepted silently"
                    );
                }
            }
        }
    }
    // the bytes no check covers (time stamps, version fields, attributes) may be accepted, nothing else
    assert!(accepted < npz.len() / 2, "{accepted} of {} flips were accepted", npz.len() * 2);
}

#[test]
fn garbage_sidecars_never_panic() {
    let cf = rev2();
    let (npz, js) = write_clip(&cf).unwrap();
    for i in 0..js.len() {
        let mut b = js.clone().into_bytes();
        b[i] ^= 0x20;
        let _ = read_clip(&npz, Some(&b), &lim());
        let _ = read_clip(&npz, Some(&b[..i]), &lim());
    }
    let deep = format!("{}1{}", "[".repeat(100_000), "]".repeat(100_000));
    assert!(read_clip(&npz, Some(deep.as_bytes()), &lim()).is_err());
}

#[test]
fn duplicate_zip_entry_names_are_refused() {
    let one = write_npy(&NpyArray::from_f64(&[1], &[1.0]).unwrap()).unwrap();
    let two = write_npy(&NpyArray::from_f64(&[1], &[2.0]).unwrap()).unwrap();
    let z = zip_stored(&[("a.npy".into(), one), ("a.npy".into(), two)]).unwrap();
    let e = read_npz(&z, &lim()).unwrap_err();
    assert_eq!(e.stage, Stage::Container);
    assert!(e.msg.contains("duplicate"), "{e}");
}

#[test]
fn every_limit_is_enforced() {
    let (npz, js) = write_clip(&rev2()).unwrap();
    let tight = |f: fn(&mut Limits)| {
        let mut l = lim();
        f(&mut l);
        read_clip(&npz, Some(js.as_bytes()), &l).unwrap_err()
    };
    for e in [
        tight(|l| l.max_file_bytes = 100),
        tight(|l| l.max_entries = 3),
        tight(|l| l.max_array_bytes = 64),
        tight(|l| l.max_total_bytes = 500),
        tight(|l| l.max_header_bytes = 8),
        tight(|l| l.max_ndim = 1),
        tight(|l| l.max_sidecar_bytes = 10),
    ] {
        assert_eq!(e.class, Class::Limit, "{e}");
    }
}

#[test]
fn a_declared_size_that_lies_is_caught() {
    // a stored entry whose central-directory size is larger than the data it holds
    let a = write_npy(&NpyArray::from_f64(&[2], &[1.0, 2.0]).unwrap()).unwrap();
    let mut z = zip_stored(&[("a.npy".into(), a.clone())]).unwrap();
    let cd = z.windows(4).position(|w| w == b"PK\x01\x02").unwrap();
    let size = (a.len() as u32 + 500).to_le_bytes();
    z[cd + 20..cd + 24].copy_from_slice(&size);
    z[cd + 24..cd + 28].copy_from_slice(&size);
    assert!(read_npz(&z, &lim()).is_err());
}

// ---------------------------------------------------------------- sidecar rules

#[test]
fn json_strictness_and_ascii_output() {
    assert!(json::parse_strict("{\"a\": 1, \"a\": 2}", Stage::Sidecar).is_err());
    assert!(json::parse_strict("{\"a\": {\"b\": 1, \"b\": 1}}", Stage::Sidecar).is_err());
    assert!(json::parse_strict("[1, NaN]", Stage::Sidecar).is_err());
    assert!(json::parse_strict("\u{feff}{\"a\": 1}", Stage::Sidecar).is_ok(), "a BOM is tolerated");
    let v = json!({"b": ["x\u{e9}", "\u{1F600}", "tab\t\u{1}"], "a": {}, "c": [], "d": 1.0e-7, "e": 30.0});
    let t = json::dumps(&v);
    assert!(t.is_ascii());
    assert!(t.contains("\\u00e9") && t.contains("\\ud83d\\ude00") && t.contains("\\t\\u0001"), "{t}");
    assert!(t.find("\"a\"").unwrap() < t.find("\"b\"").unwrap(), "keys sorted");
    assert_eq!(json::parse_strict(&t, Stage::Sidecar).unwrap(), v, "ASCII output parses back to the same value");
    assert_eq!(json::dumps(&v), t);
}

#[test]
fn sidecar_cross_checks_have_teeth() {
    let cf = rev2();
    let (npz, _) = write_clip(&cf).unwrap();
    let with = |f: &dyn Fn(&mut serde_json::Map<String, Value>)| {
        let mut v = sidecar_of(&cf).unwrap();
        if let Value::Object(m) = &mut v {
            f(m);
        }
        json::dumps(&v)
    };
    let err = |t: String| read_clip(&npz, Some(t.as_bytes()), &lim()).unwrap_err();
    assert_eq!(err(with(&|m| drop(m.insert("fps".into(), json!(24.0))))).stage, Stage::Cross);
    assert_eq!(err(with(&|m| drop(m.insert("frames".into(), json!(7))))).stage, Stage::Cross);
    assert_eq!(err(with(&|m| drop(m.insert("contact_frame".into(), json!(-1))))).stage, Stage::Cross);
    assert_eq!(err(with(&|m| drop(m.insert("duration_s".into(), json!(1.0))))).stage, Stage::Cross);
    assert_eq!(err(with(&|m| drop(m.insert("joints".into(), json!({"x": {}}))))).stage, Stage::Cross);
    let ok = with(&|m| drop(m.insert("duration_s".into(), json!(7.0 / 30.0))));
    assert!(read_clip(&npz, Some(ok.as_bytes()), &lim()).is_ok());
}

#[test]
fn qvel_columns_must_match_the_hinge_count() {
    let mut cf = rev2();
    if let Some(q) = cf.clip.qvel.as_mut() {
        q.cols += 1;
        q.data = (0..q.rows * q.cols).map(|i| i as f64).collect();
    }
    let (npz, js) = fixture_bytes(&cf).unwrap();
    let e = read_clip(&npz, Some(js.as_bytes()), &lim()).unwrap_err();
    assert_eq!(e.stage, Stage::Rules);
    assert!(e.msg.contains("qvel"), "{e}");
}

// ---------------------------------------------------------------- verify

fn run_verify(npz: &[u8], side: Option<&[u8]>) -> GateDoc {
    verify(&VerifyInput { npz_name: "c.npz", npz, sidecar_name: side.map(|_| "c.json"), sidecar: side }, &lim())
}

#[test]
fn verify_of_a_good_rev2_clip_passes_with_full_coverage() {
    let (npz, js) = write_clip(&rev2()).unwrap();
    let d = run_verify(&npz, Some(js.as_bytes()));
    assert_eq!(d.overall(), Status::Pass, "{}", d.to_text().unwrap());
    assert_eq!(d.exit_code(), 0);
    let cov = &d.gates[9];
    assert_eq!(cov.value, Some(json!(1.0)));
    assert_eq!(d.gates[7].status, Status::Skip, "no upgrade for a rev 2 file");
    assert_eq!(d.gates[5].status, Status::Skip, "no optional arrays in this clip");
    assert_eq!(d.inputs.len(), 2);
}

#[test]
fn verify_cannot_pass_without_a_sidecar() {
    let (npz, _) = write_clip(&rev2()).unwrap();
    let d = run_verify(&npz, None);
    assert_ne!(d.overall(), Status::Pass);
    assert_eq!(d.exit_code(), 1);
    assert_eq!(d.gates[1].status, Status::Notm);
    assert_eq!(d.gates[4].status, Status::Notm);
}

#[test]
fn verify_coverage_counts_only_what_a_check_touched() {
    // qpos without joint_names: the array is present, no check can assign its columns -> not checked
    let mut cf = synthetic_clip(8, 1, false, true).unwrap();
    cf.arrays_extra.remove("joint_names");
    let (npz, js) = fixture_bytes(&cf).unwrap();
    let d = run_verify(&npz, Some(js.as_bytes()));
    assert_eq!(d.gates[5].status, Status::Notm);
    assert_eq!(d.gates[9].status, Status::Notm);
    assert_eq!(d.exit_code(), 1);
    let nc = d.gates[9].detail["not_checked"].as_array().unwrap();
    assert!(nc.contains(&json!("array:qpos")), "{nc:?}");
    // fraction is validated / items, not a constant
    let total = d.gates[9].detail["items"].as_u64().unwrap();
    let valid = d.gates[9].detail["validated"].as_u64().unwrap();
    assert_eq!(d.gates[9].value, Some(json!(valid as f64 / total as f64)));
    assert!(valid < total);
}

#[test]
fn verify_reports_carried_keys_as_warn_not_pass() {
    let (npz, js) = fixture_bytes(&synthetic_clip(8, 1, true, true).unwrap()).unwrap();
    let d = run_verify(&npz, Some(js.as_bytes()));
    assert_eq!(d.gates[9].status, Status::Warn);
    assert_eq!(d.exit_code(), 0);
    let carried = d.gates[9].detail["carried_round_trip_only"].as_array().unwrap();
    assert!(carried.contains(&json!("sidecar:notes")));
    assert_eq!(d.gates[7].value, Some(json!(2)), "two quaternion sign flips were made");
}

#[test]
fn verify_fails_a_qpos_that_disagrees_and_a_broken_container() {
    let mut cf = synthetic_clip(8, 1, false, true).unwrap();
    let a = cf.arrays_extra["qpos"].clone();
    let mut v = a.f64s().unwrap();
    v[3 * 10 + 8] += 1e-3;
    cf.arrays_extra.insert("qpos".into(), NpyArray::from_f64(&a.shape, &v).unwrap());
    let (npz, js) = fixture_bytes(&cf).unwrap();
    let d = run_verify(&npz, Some(js.as_bytes()));
    assert_eq!(d.gates[5].status, Status::Fail);
    assert_eq!(d.overall(), Status::Fail);
    let d = run_verify(&npz[..40], Some(js.as_bytes()));
    assert_eq!(d.gates[0].status, Status::Fail);
    assert!(d.gates[1..].iter().all(|g| g.status == Status::Notm), "later gates are not measured, not passed");
    assert_eq!(d.exit_code(), 1);
}

#[test]
fn verify_site_world_mismatch_is_a_fail() {
    let mut cf = synthetic_clip(8, 1, false, true).unwrap();
    let a = cf.arrays_extra["site_world"].clone();
    let mut v = a.f64s().unwrap();
    v[4 * 3] += 0.01; // the contact frame is 4
    cf.arrays_extra.insert("site_world".into(), NpyArray::from_f64(&a.shape, &v).unwrap());
    assert!(matches!(check_site_world(&cf), Some(Check::Fail(_))));
}

#[test]
fn verify_output_is_valid_gate_result_json() {
    let (npz, js) = write_clip(&rev2()).unwrap();
    let t = run_verify(&npz, Some(js.as_bytes())).to_text().unwrap();
    let v: Value = serde_json::from_str(&t).unwrap();
    assert_eq!(v["schema"], "gate-result/1");
    assert!(t.is_ascii());
    for g in v["gates"].as_array().unwrap() {
        assert!(matches!(g["status"].as_str(), Some("PASS" | "FAIL" | "WARN" | "SKIP" | "NOTM" | "INFO")));
    }
}

#[test]
fn selftest_is_green_and_every_gate_is_measured() {
    let d = mjbx_io::selftest::selftest();
    assert_eq!(d.overall(), Status::Pass, "{}", d.to_text().unwrap());
    assert_eq!(d.gates.len(), 12);
    assert!(d.gates.iter().all(|g| g.status == Status::Pass));
    assert_eq!(
        d.to_text().unwrap(),
        mjbx_io::selftest::selftest().to_text().unwrap(),
        "self test output is deterministic"
    );
}

// ---------------------------------------------------------------- gate rules

fn doc(gs: Vec<Gate>) -> GateDoc {
    GateDoc { tool: "t".into(), tool_version: "0".into(), inputs: BTreeMap::new(), gates: gs }
}

#[test]
fn gate_exit_codes_follow_the_repository_rule() {
    let g = |id: &str, s: Status| Gate::new(id, "x", s);
    assert_eq!(doc(vec![g("A01", Status::Pass), g("A02", Status::Warn)]).exit_code(), 0);
    assert_eq!(doc(vec![g("A01", Status::Pass), g("A02", Status::Notm)]).exit_code(), 1);
    assert_eq!(doc(vec![g("A01", Status::Pass), g("A02", Status::Fail)]).exit_code(), 1);
    assert_eq!(doc(vec![g("A01", Status::Skip)]).exit_code(), 1, "SKIP only: nothing measured");
    assert_eq!(doc(vec![g("A01", Status::Skip), g("A02", Status::Info)]).exit_code(), 1);
    assert_eq!(doc(vec![]).exit_code(), 1);
    assert_eq!(doc(vec![g("A01", Status::Pass), g("A02", Status::Skip)]).exit_code(), 0);
    assert_eq!(Gate::measured("A01", "x", Status::Pass, f64::NAN).status, Status::Notm);
    assert_eq!(Gate::measured("A01", "x", Status::Pass, f64::NEG_INFINITY).status, Status::Notm);
}

// ---------------------------------------------------------------- import-rec

fn rec_with(n: usize, nq: usize, flips: bool) -> Vec<u8> {
    let mut q = Vec::new();
    for i in 0..n {
        let a = 0.1 * i as f64;
        let s = if flips && i % 5 == 4 { -1.0 } else { 1.0 };
        q.extend_from_slice(&[0.1 * i as f64, 0.0, 0.9]);
        q.extend_from_slice(&[s * a.cos(), 0.0, 0.0, s * a.sin()]);
        q.extend((0..nq - 7).map(|k| 0.01 * (k + 1) as f64 * i as f64));
    }
    let mut m = BTreeMap::new();
    m.insert("qpos_A".to_string(), NpyArray::from_f64(&[n, nq], &q).unwrap());
    m.insert("t_step".to_string(), NpyArray::from_i64(&[n], &(0..n as i64).collect::<Vec<_>>()).unwrap());
    m.insert("ball".to_string(), NpyArray::from_f64(&[n, 2], &vec![0.0; n * 2]).unwrap());
    write_npz(&m).unwrap()
}

fn rec_opts(stride: usize, foot_ok: bool) -> RecOptions<'static> {
    RecOptions {
        label: "A",
        joint_names: vec!["knee".into(), "hip".into(), "ankle".into()],
        joint_source: "test".into(),
        stride,
        name: "clip_a",
        foot_flags_none: foot_ok,
        events_json: None,
    }
}

#[test]
fn import_rec_makes_a_valid_rev2_clip_on_the_600hz_grid() {
    let rec = rec_with(101, 10, true);
    let (cf, rep) = import_rec(&rec, &rec_opts(1, true), &lim()).unwrap();
    assert_eq!((rep.rec_frames, rep.clip_frames, rep.dropped_tail), (101, 101, 0));
    assert!(rep.quat_flips > 0);
    assert_eq!(cf.clip.fps_stored, 600.0);
    assert_eq!(cf.clip.t_tick.as_ref().unwrap()[100], 100);
    assert_eq!(cf.clip.joints["knee"][10], 0.01 * 1.0 * 10.0);
    let (npz, js) = write_clip(&cf).unwrap();
    let d = run_verify(&npz, Some(js.as_bytes()));
    assert_ne!(d.overall(), Status::Fail, "{}", d.to_text().unwrap());
    assert_eq!(d.exit_code(), 0);
}

#[test]
fn import_rec_decimates_by_taking_samples_and_records_ticks() {
    let rec = rec_with(101, 10, false);
    let (cf, rep) = import_rec(&rec, &rec_opts(20, true), &lim()).unwrap();
    assert_eq!((rep.clip_frames, rep.dropped_tail), (6, 0));
    assert_eq!(cf.clip.fps_stored, 30.0);
    assert_eq!(cf.clip.t_tick.clone().unwrap(), vec![0, 20, 40, 60, 80, 100]);
    let (cf, rep) = import_rec(&rec, &rec_opts(30, true), &lim()).unwrap();
    assert_eq!((rep.clip_frames, rep.dropped_tail), (4, 10));
    assert_eq!(cf.clip.fps_stored, 20.0);
}

#[test]
fn import_rec_refuses_what_it_cannot_do_honestly() {
    let rec = rec_with(50, 10, false);
    assert!(
        import_rec(&rec, &rec_opts(1, false), &lim()).unwrap_err().msg.contains("foot"),
        "foot flags must be acknowledged"
    );
    assert!(import_rec(&rec, &rec_opts(7, true), &lim()).is_err(), "stride must divide 600");
    assert!(import_rec(&rec, &rec_opts(0, true), &lim()).is_err());
    let mut o = rec_opts(1, true);
    o.label = "B";
    assert!(import_rec(&rec, &o, &lim()).unwrap_err().msg.contains("qpos_B"));
    let mut o = rec_opts(1, true);
    o.joint_names.pop();
    assert!(import_rec(&rec, &o, &lim()).unwrap_err().msg.contains("columns"));
    let mut o = rec_opts(1, true);
    o.joint_names = vec!["a".into(), "a".into(), "b".into()];
    assert!(import_rec(&rec, &o, &lim()).is_err(), "duplicate joint names");
    // a t_step that skips is not a 600 Hz grid
    let mut m = read_npz(&rec, &lim()).unwrap();
    let mut ts: Vec<i64> = (0..50).collect();
    ts[10] = 11;
    m.insert("t_step".into(), NpyArray::from_i64(&[50], &ts).unwrap());
    assert!(import_rec(&write_npz(&m).unwrap(), &rec_opts(1, true), &lim()).unwrap_err().msg.contains("consecutive"));
    // NaN in the record
    let mut m = read_npz(&rec, &lim()).unwrap();
    let mut q = m["qpos_A"].f64s().unwrap();
    q[33] = f64::NAN;
    m.insert("qpos_A".into(), NpyArray::from_f64(&[50, 10], &q).unwrap());
    assert!(import_rec(&write_npz(&m).unwrap(), &rec_opts(1, true), &lim()).is_err());
    // float32 qpos is widened, and the sidecar says so
    let mut m = read_npz(&rec, &lim()).unwrap();
    let q: Vec<u8> = m["qpos_A"].f64s().unwrap().iter().flat_map(|v| (*v as f32).to_le_bytes()).collect();
    m.insert("qpos_A".into(), NpyArray { descr: "<f4".into(), shape: vec![50, 10], data: q });
    let (cf, _) = import_rec(&write_npz(&m).unwrap(), &rec_opts(1, true), &lim()).unwrap();
    assert_eq!(cf.meta_extra["import"]["qpos_dtype"], "<f4");
}

#[test]
fn import_rec_takes_qvel_when_the_record_has_it() {
    let mut m = read_npz(&rec_with(40, 10, false), &lim()).unwrap();
    m.insert("qvel_A".into(), NpyArray::from_f64(&[40, 9], &vec![0.5; 360]).unwrap());
    let (cf, rep) = import_rec(&write_npz(&m).unwrap(), &rec_opts(1, true), &lim()).unwrap();
    assert!(rep.qvel_imported);
    assert_eq!(cf.clip.qvel.as_ref().unwrap().cols, 9);
    m.insert("qvel_A".into(), NpyArray::from_f64(&[40, 8], &vec![0.5; 320]).unwrap());
    assert!(import_rec(&write_npz(&m).unwrap(), &rec_opts(1, true), &lim()).is_err());
}

#[test]
fn mjcf_joint_scan_reads_names_in_order_and_refuses_what_it_cannot_name() {
    let xml = r#"<mujoco>
      <!-- <joint name="in_comment"/> -->
      <default><joint armature="0.01" damping="0.5"/><default class="big"><joint range="-1 1"/></default></default>
      <worldbody><body name="pelvis"><joint name="root" type="free"/>
        <body name="a"><joint name="lumbar_z" class="big" range="-0.7 0.7"/>
          <body name="b"><joint name="hip" type="hinge" axis="1 0 0"/><geom type="sphere" size="0.1"/></body></body>
        <body name="c"><joint name='knee' axis="0 1 0" /></body>
      </body></worldbody></mujoco>"#;
    assert_eq!(joint_names_from_mjcf(xml).unwrap(), ["lumbar_z", "hip", "knee"]);
    let case = |x: &str| joint_names_from_mjcf(x).unwrap_err();
    assert!(case("<mujoco><body><joint name='h'/></body></mujoco>").msg.contains("free root"));
    assert!(
        case("<mujoco><body><joint name='r' type='free'/><joint name='s' type='slide'/></body></mujoco>")
            .msg
            .contains("slide")
    );
    assert!(
        case("<mujoco><body><joint name='r' type='free'/><joint axis='1 0 0'/></body></mujoco>")
            .msg
            .contains("without a name")
    );
    assert!(
        case("<mujoco><default><joint type='ball'/></default><body><joint name='r' type='free'/></body></mujoco>")
            .msg
            .contains("default")
    );
    assert!(case("<mujoco><body></mujoco>").msg.contains("mismatched"));
    assert!(case("<mujoco><body><joint name='r' type='free'></mujoco>").msg.contains("mismatched"));
    assert!(case("<mujoco/>").msg.contains("no joint"));
    let free = joint_names_from_mjcf("<mujoco><body><freejoint/><joint name='h'/></body></mujoco>").unwrap();
    assert_eq!(free, ["h"]);
}

#[test]
fn site_pos_nan_round_trip_uses_one_canonical_nan() {
    let mut cf = rev2();
    cf.clip.site_pos = None;
    cf.clip.contact_frame = -1;
    let (npz, js) = write_clip(&cf).unwrap();
    let back = read_clip(&npz, Some(js.as_bytes()), &lim()).unwrap();
    assert_eq!(back.clip.site_pos, None);
    assert_eq!(write_clip(&back).unwrap(), (npz.clone(), js));
    let a = read_npz(&npz, &lim()).unwrap();
    assert!(a["site_pos"].data.as_chunks::<8>().0.iter().all(|c| *c == f64::NAN.to_le_bytes()));
}

#[test]
fn content_hash_depends_on_name_dtype_shape_and_data() {
    let one = |name: &str, a: NpyArray| {
        let mut m = BTreeMap::new();
        m.insert(name.to_string(), a);
        content_sha256(&m)
    };
    let v: Vec<f64> = (0..6).map(f64::from).collect();
    let base = one("x", NpyArray::from_f64(&[2, 3], &v).unwrap());
    assert_eq!(base, one("x", NpyArray::from_f64(&[2, 3], &v).unwrap()), "same input, same hash");
    assert_ne!(base, one("x", NpyArray::from_f64(&[3, 2], &v).unwrap()), "shape is part of the hash");
    assert_ne!(base, one("x", NpyArray::from_f64(&[6], &v).unwrap()), "rank is part of the hash");
    assert_ne!(base, one("y", NpyArray::from_f64(&[2, 3], &v).unwrap()), "name is part of the hash");
    let iv: Vec<i64> = (0..6).collect();
    assert_ne!(base, one("x", NpyArray::from_i64(&[2, 3], &iv).unwrap()), "dtype is part of the hash");
    let mut w = v.clone();
    w[5] = 6.0;
    assert_ne!(base, one("x", NpyArray::from_f64(&[2, 3], &w).unwrap()), "data is part of the hash");
}

// ------------------------------------------------------------ round 2 (audit of PR #56)

fn run_verify_text(npz: &[u8], side: &str) -> GateDoc {
    verify(
        &VerifyInput { npz_name: "c.npz", npz, sidecar_name: Some("c.json"), sidecar: Some(side.as_bytes()) },
        &lim(),
    )
}

fn list_has(d: &GateDoc, key: &str, item: &str) -> bool {
    d.gates[9].detail[key].as_array().is_some_and(|a| a.contains(&json!(item)))
}

// B1: an item counts as validated only when a check compared all of its elements. site_world has a rule only
// at the contact frame, so 7 of 8 rows wrong must not come out as "validated".
#[test]
fn site_world_rows_without_a_rule_are_carried_never_validated() {
    let mut cf = synthetic_clip(8, 1, false, true).unwrap();
    let a = cf.arrays_extra["site_world"].clone();
    let mut v = a.f64s().unwrap();
    for (i, x) in v.iter_mut().enumerate() {
        if i / 3 != 4 {
            *x += 5.0;
        }
    }
    cf.arrays_extra.insert("site_world".into(), NpyArray::from_f64(&a.shape, &v).unwrap());
    let (npz, js) = fixture_bytes(&cf).unwrap();
    let d = run_verify_text(&npz, &js);
    assert_eq!(d.gates[5].status, Status::Warn, "{}", d.to_text().unwrap());
    let sw = &d.gates[5].detail["site_world"];
    assert_eq!(sw["status"], json!("PARTIAL"));
    assert_eq!(sw["elements_compared"], json!(3));
    assert_eq!(sw["elements_total"], json!(24));
    assert!(list_has(&d, "carried_round_trip_only", "array:site_world"), "{}", d.to_text().unwrap());
    assert!(!list_has(&d, "not_checked", "array:site_world"));
    assert_eq!(d.gates[9].status, Status::Warn);
    assert_eq!(d.overall(), Status::Warn, "never a plain PASS while rows were not compared");
    let (done, all) = (d.gates[9].detail["elements_compared"].as_u64(), d.gates[9].detail["elements_total"].as_u64());
    assert!(done < all, "{done:?} of {all:?}");
}

// B1, the compared row still fails when it is wrong.
#[test]
fn site_world_wrong_at_the_contact_frame_fails() {
    let mut cf = synthetic_clip(8, 1, false, true).unwrap();
    let a = cf.arrays_extra["site_world"].clone();
    let mut v = a.f64s().unwrap();
    v[4 * 3] += 1e-5;
    cf.arrays_extra.insert("site_world".into(), NpyArray::from_f64(&a.shape, &v).unwrap());
    assert!(matches!(check_site_world(&cf), Some(Check::Fail(_))), "tolerance is 1e-6 m");
    let (npz, js) = fixture_bytes(&cf).unwrap();
    assert_eq!(run_verify_text(&npz, &js).gates[5].status, Status::Fail);
}

// A clip with a site but no contact frame has nothing to compare site_world with. That is a SKIP plus a
// carried array (WARN), not an unpassable NOTM and not a PASS.
#[test]
fn site_world_without_a_contact_frame_is_skipped_and_carried() {
    let mut cf = synthetic_clip(8, 1, false, true).unwrap();
    cf.clip.contact_frame = -1;
    assert!(matches!(check_site_world(&cf), Some(Check::NotApplicable(_))));
    let (npz, js) = fixture_bytes(&cf).unwrap();
    let d = run_verify_text(&npz, &js);
    assert_eq!(d.gates[5].detail["site_world"]["status"], json!("SKIP"));
    assert!(list_has(&d, "carried_round_trip_only", "array:site_world"));
    assert_eq!(d.overall(), Status::Warn, "{}", d.to_text().unwrap());
    assert_eq!(d.exit_code(), 0);
}

#[test]
fn qpos_tolerance_is_pinned_at_1e_9() {
    let mut cf = synthetic_clip(8, 1, false, true).unwrap();
    let a = cf.arrays_extra["qpos"].clone();
    let mut v = a.f64s().unwrap();
    v[3 * 10 + 8] += 1e-7;
    cf.arrays_extra.insert("qpos".into(), NpyArray::from_f64(&a.shape, &v).unwrap());
    assert!(matches!(check_qpos(&cf), Some(Check::Fail(_))));
}

#[test]
fn nan_in_qpos_is_a_fail() {
    let mut cf = synthetic_clip(8, 1, false, true).unwrap();
    let a = cf.arrays_extra["qpos"].clone();
    let mut v = a.f64s().unwrap();
    v[2 * 10 + 9] = f64::NAN;
    cf.arrays_extra.insert("qpos".into(), NpyArray::from_f64(&a.shape, &v).unwrap());
    assert!(matches!(check_qpos(&cf), Some(Check::Fail(_))), "{:?}", check_qpos(&cf));
}

#[test]
fn zip_method_mismatch_between_headers_is_refused() {
    let a = write_npy(&NpyArray::from_f64(&[2], &[1.0, 2.0]).unwrap()).unwrap();
    let mut z = zip_stored(&[("a.npy".into(), a)]).unwrap();
    z[8] = 8;
    assert!(read_npz(&z, &lim()).is_err());
}

#[test]
fn zip_end_record_count_must_match_the_central_directory() {
    let one = write_npy(&NpyArray::from_f64(&[1], &[1.0]).unwrap()).unwrap();
    let two = write_npy(&NpyArray::from_f64(&[1], &[2.0]).unwrap()).unwrap();
    let mut z = zip_stored(&[("a.npy".into(), one), ("b.npy".into(), two)]).unwrap();
    let e = z.len() - 22;
    z[e + 8..e + 10].copy_from_slice(&1u16.to_le_bytes());
    z[e + 10..e + 12].copy_from_slice(&1u16.to_le_bytes());
    let err = read_npz(&z, &lim()).unwrap_err();
    assert!(err.msg.contains("end record count"), "{err}");
}

#[test]
fn zip_uncompressed_size_that_lies_in_both_headers_is_refused() {
    let a = write_npy(&NpyArray::from_f64(&[2], &[1.0, 2.0]).unwrap()).unwrap();
    let mut z = zip_stored(&[("a.npy".into(), a.clone())]).unwrap();
    let cd = z.windows(4).position(|w| w == b"PK\x01\x02").unwrap();
    let size = (a.len() as u32 + 1).to_le_bytes();
    z[22..26].copy_from_slice(&size);
    z[cd + 24..cd + 28].copy_from_slice(&size);
    assert!(read_npz(&z, &lim()).is_err());
}

#[test]
fn zip_bytes_after_the_end_record_are_an_error() {
    let a = write_npy(&NpyArray::from_f64(&[2], &[1.0, 2.0]).unwrap()).unwrap();
    let z = zip_stored(&[("a.npy".into(), a)]).unwrap();
    assert!(read_npz(&z, &lim()).is_ok());
    let mut junk = z.clone();
    junk.extend_from_slice(&[0u8; 100]);
    let e = read_npz(&junk, &lim()).unwrap_err();
    assert!(e.msg.contains("100 bytes follow"), "{e}");
    // a declared comment that is exactly as long as the tail is a valid (if odd) archive
    let mut with_comment = z.clone();
    let end = with_comment.len() - 22;
    with_comment[end + 20..end + 22].copy_from_slice(&3u16.to_le_bytes());
    with_comment.extend_from_slice(b"abc");
    assert!(read_npz(&with_comment, &lim()).is_ok());
    with_comment.push(0);
    assert!(read_npz(&with_comment, &lim()).is_err());
}

#[test]
fn duration_s_tolerance_is_pinned() {
    let cf = synthetic_clip(8, 2, false, false).unwrap();
    let (npz, js) = write_clip(&cf).unwrap();
    let mut v: Value = serde_json::from_str(&js).unwrap();
    v["duration_s"] = json!(7.0 / 30.0 * (1.0 + 1e-6));
    let js = serde_json::to_string(&v).unwrap();
    assert!(read_clip(&npz, Some(js.as_bytes()), &lim()).is_err());
}

#[test]
fn npy_header_limit_boundary() {
    let a = write_npy(&NpyArray::from_f64(&[2], &[1.0, 2.0]).unwrap()).unwrap();
    let hlen = usize::from(u16::from_le_bytes([a[8], a[9]]));
    let mut l = lim();
    l.max_header_bytes = hlen;
    assert!(parse_npy(&a, &l).is_ok());
    l.max_header_bytes = hlen - 1;
    assert!(parse_npy(&a, &l).is_err());
}

// M1: semantically equal sidecars must not fail the round trip (V07) or the upgrade (V08).
fn edited_sidecar(js: &str, edit: impl Fn(&mut serde_json::Map<String, Value>)) -> String {
    let Value::Object(mut m) = serde_json::from_str::<Value>(js).unwrap() else { panic!("not an object") };
    edit(&mut m);
    serde_json::to_string_pretty(&Value::Object(m)).unwrap()
}

#[test]
fn equal_sidecar_spellings_pass_the_round_trip() {
    type Edit = Box<dyn Fn(&mut serde_json::Map<String, Value>)>;
    let ins = |k: &'static str, v: Value| -> Edit {
        Box::new(move |m| {
            m.insert(k.into(), v.clone());
        })
    };
    let rev2_cases: Vec<(&str, Edit)> = vec![
        ("site null", ins("site", Value::Null)),
        ("integer fps", ins("fps", json!(30))),
        ("empty events", ins("events", json!([]))),
        ("synthetic false", ins("synthetic", json!(false))),
        ("integer sim_time_of_clip_zero_s", ins("sim_time_of_clip_zero_s", json!(0))),
        ("null model_digest", ins("model_digest", Value::Null)),
    ];
    // a rev 2 clip that has none of those keys set, so each edit only changes the spelling
    let mut cf = synthetic_clip(8, 2, false, false).unwrap();
    cf.clip.events.clear();
    cf.clip.synthetic = false;
    cf.clip.model_digest = None;
    cf.clip.sim_time_of_clip_zero_s = None;
    cf.site = None;
    let (npz, js) = write_clip(&cf).unwrap();
    let base = run_verify_text(&npz, &js);
    assert_eq!(base.gates[6].status, Status::Pass, "{}", base.to_text().unwrap());
    for (name, edit) in &rev2_cases {
        let side = edited_sidecar(&js, edit);
        assert_ne!(side, js);
        let d = run_verify_text(&npz, &side);
        assert_eq!(d.gates[6].status, Status::Pass, "{name}: {}", d.to_text().unwrap());
        assert_eq!(d.overall(), base.overall(), "{name}");
    }
    // rev 1 files as the producers write them: null site, integer fps
    for (name, edit) in [("rev1 site null", ins("site", Value::Null)), ("rev1 integer fps", ins("fps", json!(30)))] {
        let side = edited_sidecar(std::str::from_utf8(REV1_JSON).unwrap(), edit);
        let d = run_verify_text(REV1_NPZ, &side);
        assert_eq!(d.gates[6].status, Status::Pass, "{name}: {}", d.to_text().unwrap());
        assert_eq!(d.gates[7].status, Status::Pass, "{name}: {}", d.to_text().unwrap());
    }
}

#[test]
fn the_canonical_sidecar_form_keeps_real_differences() {
    let mut a = serde_json::Map::new();
    a.insert("note".into(), json!("x"));
    a.insert("fps".into(), json!(30));
    let mut b = a.clone();
    b.insert("note".into(), json!("y"));
    assert_ne!(canonical_sidecar(&a), canonical_sidecar(&b));
    assert_eq!(canonical_sidecar(&canonical_sidecar(&a)), canonical_sidecar(&a), "idempotent");
}

#[test]
fn upgrade_reports_the_keys_the_canonical_form_rewrote() {
    let mut m = serde_json::Map::new();
    for (k, v) in
        [("site", Value::Null), ("fps", json!(30)), ("frames", json!(8)), ("events", json!([])), ("name", json!("a"))]
    {
        m.insert(k.into(), v);
    }
    assert_eq!(sidecar_normalised_keys(&m), vec!["events".to_string(), "fps".to_string(), "site".to_string()]);
    let cf = read_clip(REV1_NPZ, Some(REV1_JSON), &lim()).unwrap();
    let out = sidecar_of(&upgrade_to_rev2(&cf).unwrap().0).unwrap();
    assert_eq!(Value::Object(canonical_sidecar(out.as_object().unwrap())), out, "the writer emits the canonical form");
}

#[test]
fn a_clip_of_one_frame_is_refused_like_physanim_does() {
    let mut cf = synthetic_clip(8, 1, false, false).unwrap();
    assert!(check_io_rules(&cf.clip).is_ok());
    cf.clip.t.truncate(1);
    let e = check_io_rules(&cf.clip).unwrap_err();
    assert!(e.msg.contains("at least 2 frames"), "{e}");
}

#[test]
fn mjcf_scanner_skips_joint_references_in_equality_and_tendon() {
    let xml = r#"<mujoco>
      <worldbody><body name="pelvis"><freejoint/>
        <body name="a"><joint name="hip" type="hinge" axis="0 1 0"/>
          <body name="b"><joint name="knee" axis="0 1 0"/></body></body></body></worldbody>
      <equality>
        <joint name="couple" joint1="hip" joint2="knee"/>
        <joint joint1="hip"/>
      </equality>
      <tendon><fixed name="t"><joint joint="hip" coef="1"/><joint joint="knee" coef="-1"/></fixed></tendon>
    </mujoco>"#;
    assert_eq!(joint_names_from_mjcf(xml).unwrap(), vec!["hip".to_string(), "knee".to_string()]);
}

#[test]
fn the_writer_emits_the_canonical_form_for_carried_real_numbers() {
    // 61 frames at 30 fps last exactly 2 s; a producer may write the carried duration_s as the integer 2
    let mut cf = synthetic_clip(61, 2, false, false).unwrap();
    cf.meta_extra.insert("duration_s".into(), json!(2));
    let text = json::dumps(&sidecar_of(&cf).unwrap());
    assert!(text.contains("\"duration_s\": 2.0"), "{text}");
}

// L08: when the only optional array is a site_world with nothing to compare it with, V06 measured
// nothing and must say SKIP, never PASS; the array is carried (V10 WARN).
#[test]
fn v06_is_skip_when_every_optional_check_is_not_applicable() {
    let mut cf = synthetic_clip(8, 1, false, true).unwrap();
    cf.arrays_extra.remove("qpos");
    cf.arrays_extra.remove("joint_names");
    cf.clip.contact_frame = -1;
    let (npz, js) = fixture_bytes(&cf).unwrap();
    let d = run_verify_text(&npz, &js);
    assert_eq!(d.gates[5].status, Status::Skip, "{}", d.to_text().unwrap());
    assert_eq!(d.gates[5].detail["site_world"]["status"], json!("SKIP"));
    assert_eq!(d.gates[9].status, Status::Warn);
    assert!(list_has(&d, "carried_round_trip_only", "array:site_world"));
}

const EVENTS: &str = r#"[
 {"tur": "adim_inis", "oyuncu": "A", "t_sim": 0.05, "adim": 30},
 {"tur": "kontakt", "oyuncu": "A", "t_sim": 0.2000001, "adim": 120},
 {"tur": "kontakt", "oyuncu": "B", "t_sim": 0.3, "adim": 180},
 {"tur": "atis", "id": "P1.S0.atis", "t_sim": 0.1, "adim": 60},
 {"tur": "itme", "id": "P1.A.itme", "t_sim": 0.15, "adim": 90},
 {"tur": "itme", "id": "P1.B.itme", "t_sim": 0.16, "adim": 96},
 {"tur": "sendeleme_bas", "oyuncu": "A", "t_sim": 0.1, "adim": 60},
 {"tur": "kontakt", "oyuncu": "A", "t_sim": 9.0, "adim": 5400}
]"#;

fn with_events(text: &str) -> RecOptions<'_> {
    RecOptions { events_json: Some(text), ..rec_opts(1, true) }
}

#[test]
fn import_rec_events_keeps_this_players_hits_sorted_on_the_clip_axis_and_says_so() {
    let rec = rec_with(200, 10, false);
    let (cf, rep) = import_rec(&rec, &with_events(EVENTS), &lim()).unwrap();
    // adim_inis is a footstep (the foot flags own it); B's hits and the ball's atis (segment S0) are not A's; the
    // push (itme) carries its player only in the id: A's is kept, B's is not; 9.0 s is outside
    let got: Vec<(&str, i64)> = cf.clip.events.iter().map(|e| (e.kind.as_str(), e.frame_sub)).collect();
    assert_eq!(got, vec![("sendeleme_bas", 60), ("itme", 90), ("kontakt", 120)], "sorted by time, 600 Hz grid index");
    assert_eq!((rep.events_kept, rep.events_other, rep.events_outside, rep.events_unattributed), (3, 3, 1, 0));
    let imp = &cf.meta_extra["import"];
    assert_eq!(imp["events"], "imported");
    assert_eq!(imp["events_kept"], 3);
    assert_eq!(imp["events_unattributed"], 0);
    assert_eq!(imp["events_outside_clip"], 1);
    assert_eq!(imp["events_sha256"].as_str().unwrap().len(), 64);
    // without the file the clip has no events and the sidecar says it never had them
    let (cf, rep) = import_rec(&rec, &rec_opts(1, true), &lim()).unwrap();
    assert!(cf.clip.events.is_empty() && rep.events_kept == 0);
    assert_eq!(cf.meta_extra["import"]["events"], "none");
    assert!(cf.meta_extra["import"]["events_sha256"].is_null());
}

#[test]
fn an_event_that_names_no_player_anywhere_is_counted_not_dropped() {
    // neither the oyuncu field nor an id with a player part: the importer cannot say whose hit it is, so it says so
    let rec = rec_with(200, 10, false);
    let text = r#"[{"tur": "itme", "t_sim": 0.15}, {"tur": "itme", "id": "x", "t_sim": 0.16},
                   {"tur": "kontakt", "oyuncu": "A", "t_sim": 0.2}]"#;
    let (cf, rep) = import_rec(&rec, &with_events(text), &lim()).unwrap();
    assert_eq!((rep.events_kept, rep.events_unattributed, rep.events_other), (1, 2, 0));
    assert_eq!(cf.meta_extra["import"]["events_unattributed"], 2);
}

#[test]
fn import_rec_events_follow_the_time_offset_and_the_stride() {
    // the record starts at tick 300 (0.5 s): an event at 0.5 s + 5 ticks is the clip's tick 5
    let mut m = read_npz(&rec_with(100, 10, false), &lim()).unwrap();
    m.insert("t_step".into(), NpyArray::from_i64(&[100], &(300..400).collect::<Vec<_>>()).unwrap());
    let rec = write_npz(&m).unwrap();
    let text = r#"[{"tur": "kontakt", "oyuncu": "A", "t_sim": 0.5083334}]"#;
    let (cf, _) = import_rec(&rec, &with_events(text), &lim()).unwrap();
    assert_eq!(cf.clip.events[0].frame_sub, 5);
    assert!((cf.clip.events[0].t_sim - 5.0 / 600.0).abs() < 1e-6, "{}", cf.clip.events[0].t_sim);
    // before the start of the record: outside
    let text = r#"[{"tur": "kontakt", "oyuncu": "A", "t_sim": 0.4}]"#;
    let (cf, rep) = import_rec(&rec, &with_events(text), &lim()).unwrap();
    assert!(cf.clip.events.is_empty() && rep.events_outside == 1);
    // stride 20: the clip is at 30 Hz, the event stays at its 600 Hz time and lands between ticks
    let rec = rec_with(200, 10, false);
    let text = r#"[{"tur": "kontakt", "oyuncu": "A", "t_sim": 0.2}]"#;
    let opt = RecOptions { events_json: Some(text), ..rec_opts(20, true) };
    let (cf, _) = import_rec(&rec, &opt, &lim()).unwrap();
    assert_eq!(cf.clip.events[0].frame_sub, 120);
    // the last kept tick bounds "inside": record of 200 samples at stride 20 keeps ticks 0..=9 (t < 0.3167 s)
    let text = r#"[{"tur": "kontakt", "oyuncu": "A", "t_sim": 0.31}]"#;
    let opt = RecOptions { events_json: Some(text), ..rec_opts(20, true) };
    assert_eq!(import_rec(&rec, &opt, &lim()).unwrap().1.events_kept, 1);
    let text = r#"[{"tur": "kontakt", "oyuncu": "A", "t_sim": 0.34}]"#;
    let opt = RecOptions { events_json: Some(text), ..rec_opts(20, true) };
    assert_eq!(import_rec(&rec, &opt, &lim()).unwrap().1.events_outside, 1);
}

#[test]
fn import_rec_refuses_a_malformed_events_file_instead_of_dropping_events() {
    let rec = rec_with(100, 10, false);
    for bad in [
        "not json",
        r#"{"tur": "kontakt"}"#,
        r#"[3]"#,
        r#"[{"oyuncu": "A", "t_sim": 0.1}]"#,
        r#"[{"tur": "kontakt", "oyuncu": "A"}]"#,
        r#"[{"tur": "kontakt", "oyuncu": "A", "t_sim": "0.1"}]"#,
        r#"[{"tur": "Kontakt", "oyuncu": "A", "t_sim": 0.1}]"#,
    ] {
        assert!(import_rec(&rec, &with_events(bad), &lim()).is_err(), "{bad}");
    }
    // a well-formed file without a single event of this player is fine and says so
    let (cf, rep) = import_rec(&rec, &with_events("[]"), &lim()).unwrap();
    assert!(cf.clip.events.is_empty());
    assert_eq!(cf.meta_extra["import"]["events"], "imported", "an empty list is a statement, unlike no file");
    assert_eq!(rep.events_kept, 0);
}

// mjbx check follow-up (#67 item 8): the reader, not only the writer, refuses a non-finite root value, so a
// non-finite forward kinematics in `check` can only come from finite inputs that overflow.
#[test]
fn the_reader_refuses_non_finite_root_and_joint_values() {
    let cf = rev2();
    let (npz, js) = write_clip(&cf).unwrap();
    let arrays = read_npz(&npz, &lim()).unwrap();
    let targets: Vec<String> = arrays
        .keys()
        .filter(|k| matches!(k.as_str(), "root_pos" | "root_quat" | "t") || k.starts_with("q_"))
        .cloned()
        .collect();
    assert!(targets.len() >= 4, "{targets:?}");
    for key in &targets {
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut a = arrays.clone();
            let src = &a[key];
            let mut v = src.f64s().unwrap();
            v[1] = bad;
            let shape = src.shape.clone();
            a.insert(key.clone(), NpyArray::from_f64(&shape, &v).unwrap());
            let bytes = write_npz(&a).unwrap();
            let r = read_clip(&bytes, Some(js.as_bytes()), &lim());
            assert!(r.is_err(), "{key} = {bad} was accepted by the reader");
        }
    }
    // the unmodified arrays still read (the loop above did not fail for another reason)
    assert!(read_clip(&write_npz(&arrays).unwrap(), Some(js.as_bytes()), &lim()).is_ok());
}
