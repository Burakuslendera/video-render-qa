#![allow(missing_docs)]

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use mjbx_blender::transfer::{
    DENSE_TRANSFER_FAIL_MM, DENSE_TRANSFER_THRESHOLD_TEXT, DENSE_TRANSFER_WARN_MM, DenseTransferStats, SliceStats,
    check_dense_transfer, check_dense_transfer_slices, classify_error_mm, evaluate_dense_transfer,
    measure_dense_transfer,
};
use mjbx_io::gate::{Gate, GateDoc, Status};
use mjbx_io::limits::Limits;
use mjbx_io::npy::NpyArray;
use mjbx_io::npz::{read_npz, write_npz};
use serde_json::Value;

fn scratch(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("mjbx-blender-transfer-{}-{tag}", std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

fn run_cli(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_mjbx-blender")).args(args).output().unwrap()
}

fn exit_code(o: &Output) -> i32 {
    o.status.code().unwrap()
}

fn path_str(p: &Path) -> &str {
    p.to_str().unwrap()
}

fn parse_stdout_json(o: &Output) -> Value {
    serde_json::from_slice(&o.stdout)
        .unwrap_or_else(|e| panic!("stdout is not valid json ({e}): {}", String::from_utf8_lossy(&o.stdout)))
}

fn gate<'a>(doc: &'a GateDoc, id: &str) -> &'a Gate {
    doc.gates.iter().find(|g| g.id == id).unwrap_or_else(|| panic!("missing gate {id}"))
}

fn gate_value_f64(doc: &GateDoc, id: &str) -> f64 {
    let g = gate(doc, id);
    let v = g.value.as_ref().unwrap_or_else(|| panic!("gate {id} is missing numeric value"));
    v.as_f64().unwrap_or_else(|| panic!("gate {id} value is not a number: {v}"))
}

fn json_gate<'a>(doc: &'a Value, id: &str) -> &'a Value {
    doc["gates"]
        .as_array()
        .unwrap_or_else(|| panic!("gates is not an array: {doc}"))
        .iter()
        .find(|g| g["id"].as_str() == Some(id))
        .unwrap_or_else(|| panic!("missing gate {id} in json: {doc}"))
}

fn assert_close(actual: f64, expected: f64, tol: f64, label: &str) {
    let diff = (actual - expected).abs();
    assert!(diff <= tol, "{label}: actual={actual}, expected={expected}, diff={diff}, tol={tol}");
}

fn make_world_arrays(names: &[&str], ticks: usize, pos: &[f64]) -> BTreeMap<String, NpyArray> {
    let owned: Vec<String> = names.iter().map(|s| (*s).to_string()).collect();
    let mut map = BTreeMap::new();
    map.insert("names".to_string(), NpyArray::from_strings(&owned).unwrap());
    map.insert("pos".to_string(), NpyArray::from_f64(&[ticks, names.len(), 3], pos).unwrap());
    map
}

fn synthetic_pair(
    stride: usize,
    ticks: usize,
    names: &[&str],
    on_frame_mm: f64,
    half_frame_mm: f64,
    other_mm: f64,
) -> (BTreeMap<String, NpyArray>, BTreeMap<String, NpyArray>) {
    let objects = names.len();
    let mut truth_pos = Vec::with_capacity(ticks * objects * 3);
    let mut blender_pos = Vec::with_capacity(ticks * objects * 3);
    for t in 0..ticks {
        let is_on_frame = t % stride == 0;
        let is_half_frame = stride >= 2 && t % stride == stride / 2;
        let tick_err_mm = if is_on_frame {
            on_frame_mm
        } else if is_half_frame {
            half_frame_mm
        } else {
            other_mm
        };
        for o in 0..objects {
            let y = 0.5 * (o as f64);
            let z = 1.0 + 0.0625 * (t as f64);
            truth_pos.extend_from_slice(&[0.0, y, z]);
            let err_mm = if o == 0 { tick_err_mm } else { 0.5 * tick_err_mm };
            blender_pos.extend_from_slice(&[err_mm / 1000.0, y, z]);
        }
    }
    (make_world_arrays(names, ticks, &blender_pos), make_world_arrays(names, ticks, &truth_pos))
}

fn write_pair(
    dir: &Path,
    tag: &str,
    blender: &BTreeMap<String, NpyArray>,
    truth: &BTreeMap<String, NpyArray>,
) -> (PathBuf, PathBuf) {
    let bp = dir.join(format!("{tag}_blender.npz"));
    let tp = dir.join(format!("{tag}_truth.npz"));
    fs::write(&bp, write_npz(blender).unwrap()).unwrap();
    fs::write(&tp, write_npz(truth).unwrap()).unwrap();
    (bp, tp)
}

fn valid_stats() -> DenseTransferStats {
    DenseTransferStats {
        stride: 20,
        ticks: 41,
        objects: 2,
        all_ticks: SliceStats { max_mm: Some(0.005), mean_mm: Some(0.0025), compared: 82, total: 82, applicable: true },
        half_frame: SliceStats { max_mm: Some(0.005), mean_mm: Some(0.0025), compared: 4, total: 4, applicable: true },
        on_frame: SliceStats { max_mm: Some(0.005), mean_mm: Some(0.0025), compared: 6, total: 6, applicable: true },
    }
}

#[test]
fn pass_at_real_p2_scale_prints_numeric_values() {
    let (blender_raw, truth_raw) = synthetic_pair(20, 41, &["torso", "face_site"], 0.0089, 0.0097, 0.0106);
    let blender_bytes = write_npz(&blender_raw).unwrap();
    let truth_bytes = write_npz(&truth_raw).unwrap();
    let limits = Limits::default();
    let blender = read_npz(&blender_bytes, &limits).unwrap();
    let truth = read_npz(&truth_bytes, &limits).unwrap();

    let stats = measure_dense_transfer(&blender, &truth, 20).unwrap();
    assert_eq!(stats.stride, 20);
    assert_eq!(stats.ticks, 41);
    assert_eq!(stats.objects, 2);
    assert_eq!(stats.all_ticks.compared, 82);
    assert_eq!(stats.all_ticks.total, 82);
    assert_eq!(stats.half_frame.compared, 4);
    assert_eq!(stats.half_frame.total, 4);
    assert_eq!(stats.on_frame.compared, 6);
    assert_eq!(stats.on_frame.total, 6);
    assert_close(stats.all_ticks.max_mm.unwrap(), 0.0106, 1e-9, "stats.all_ticks.max_mm");
    assert_close(stats.half_frame.max_mm.unwrap(), 0.0097, 1e-9, "stats.half_frame.max_mm");
    assert_close(stats.on_frame.max_mm.unwrap(), 0.0089, 1e-9, "stats.on_frame.max_mm");

    let doc = check_dense_transfer(&blender, &truth, 20, BTreeMap::new()).unwrap();
    assert_eq!(doc.overall(), Status::Pass);
    assert_eq!(doc.exit_code(), 0);

    for (id, expected) in [("DT01", 0.0106), ("DT02", 0.0097), ("DT03", 0.0089)] {
        let g = gate(&doc, id);
        assert_eq!(g.status, Status::Pass, "{id} should be PASS");
        assert!(g.value.is_some(), "{id} must carry a numeric value");
        assert_close(gate_value_f64(&doc, id), expected, 1e-9, id);
    }

    let dt01 = gate(&doc, "DT01");
    assert_eq!(dt01.threshold.as_deref(), Some(DENSE_TRANSFER_THRESHOLD_TEXT));
    assert_close(
        dt01.detail.get("warn_mm").and_then(Value::as_f64).unwrap(),
        DENSE_TRANSFER_WARN_MM,
        1e-12,
        "DT01.detail.warn_mm",
    );
    assert_close(
        dt01.detail.get("fail_mm").and_then(Value::as_f64).unwrap(),
        DENSE_TRANSFER_FAIL_MM,
        1e-12,
        "DT01.detail.fail_mm",
    );
    assert_close(
        dt01.detail.get("all_ticks_max_mm").and_then(Value::as_f64).unwrap(),
        0.0106,
        1e-9,
        "DT01.detail.all_ticks_max_mm",
    );
    assert_close(
        dt01.detail.get("half_frame_max_mm").and_then(Value::as_f64).unwrap(),
        0.0097,
        1e-9,
        "DT01.detail.half_frame_max_mm",
    );
    assert_close(
        dt01.detail.get("on_frame_max_mm").and_then(Value::as_f64).unwrap(),
        0.0089,
        1e-9,
        "DT01.detail.on_frame_max_mm",
    );
    assert_eq!(dt01.detail.get("compared").and_then(Value::as_u64), Some(82));
    assert_eq!(dt01.detail.get("total").and_then(Value::as_u64), Some(82));
    assert_eq!(dt01.detail.get("stride").and_then(Value::as_u64), Some(20));
    assert_eq!(dt01.detail.get("ticks").and_then(Value::as_u64), Some(41));
    assert_eq!(dt01.detail.get("objects").and_then(Value::as_u64), Some(2));
    assert_eq!(dt01.detail.get("unit").and_then(Value::as_str), Some("mm"));
    assert!(dt01.detail.get("mean_mm").and_then(Value::as_f64).is_some());

    let serialized = doc.to_json().unwrap();
    assert_eq!(serialized["schema"], "gate-result/1");
    for (id, expected) in [("DT01", 0.0106), ("DT02", 0.0097), ("DT03", 0.0089)] {
        let jg = json_gate(&serialized, id);
        assert_eq!(jg["status"], "PASS");
        assert_close(jg["value"].as_f64().unwrap(), expected, 1e-9, id);
    }
}

#[test]
fn warn_band_boundaries_and_regression_alarm() {
    assert_eq!(classify_error_mm(Some(DENSE_TRANSFER_WARN_MM), 10, 10), Status::Pass);
    assert_eq!(classify_error_mm(Some(0.0201), 10, 10), Status::Warn);
    assert_eq!(classify_error_mm(Some(0.05), 10, 10), Status::Warn);

    // Exactly 0.02 mm stays PASS.
    let (b_edge, t_edge) = synthetic_pair(20, 41, &["torso", "face_site"], 0.02, 0.02, 0.02);
    let doc_edge = check_dense_transfer(&b_edge, &t_edge, 20, BTreeMap::new()).unwrap();
    assert_eq!(doc_edge.overall(), Status::Pass);
    assert_eq!(doc_edge.exit_code(), 0);
    for id in ["DT01", "DT02", "DT03"] {
        assert_eq!(gate(&doc_edge, id).status, Status::Pass, "{id} at 0.02 mm");
        assert_close(gate_value_f64(&doc_edge, id), 0.02, 1e-9, id);
    }

    // 0.0201 mm triggers WARN with exit code 0 and exact numeric value.
    let (b_just_over, t_just_over) = synthetic_pair(20, 41, &["torso", "face_site"], 0.01, 0.0201, 0.0201);
    let doc_just_over = check_dense_transfer(&b_just_over, &t_just_over, 20, BTreeMap::new()).unwrap();
    assert_eq!(doc_just_over.overall(), Status::Warn);
    assert_eq!(doc_just_over.exit_code(), 0);
    assert_eq!(gate(&doc_just_over, "DT01").status, Status::Warn);
    assert_eq!(gate(&doc_just_over, "DT02").status, Status::Warn);
    assert_eq!(gate(&doc_just_over, "DT03").status, Status::Pass);
    assert_close(gate_value_f64(&doc_just_over, "DT01"), 0.0201, 1e-9, "DT01 at 0.0201 mm");
    assert_close(gate_value_f64(&doc_just_over, "DT02"), 0.0201, 1e-9, "DT02 at 0.0201 mm");
    assert_close(gate_value_f64(&doc_just_over, "DT03"), 0.01, 1e-9, "DT03 at 0.01 mm");

    // 0.05 mm regression alarm triggers WARN across all slices with exit code 0.
    let (b_warn, t_warn) = synthetic_pair(20, 41, &["torso", "face_site"], 0.05, 0.05, 0.05);
    let doc_warn = check_dense_transfer(&b_warn, &t_warn, 20, BTreeMap::new()).unwrap();
    assert_eq!(doc_warn.overall(), Status::Warn);
    assert_eq!(doc_warn.exit_code(), 0);
    for id in ["DT01", "DT02", "DT03"] {
        assert_eq!(gate(&doc_warn, id).status, Status::Warn, "{id} at 0.05 mm");
        assert_close(gate_value_f64(&doc_warn, id), 0.05, 1e-9, id);
    }
}

#[test]
fn fail_band_boundaries_and_r4_contract() {
    assert_eq!(classify_error_mm(Some(DENSE_TRANSFER_FAIL_MM), 10, 10), Status::Warn);
    assert_eq!(classify_error_mm(Some(1.0001), 10, 10), Status::Fail);
    assert_eq!(classify_error_mm(Some(1.5), 10, 10), Status::Fail);

    // Exactly 1.0 mm stays WARN (exit code 0).
    let (b_edge, t_edge) = synthetic_pair(20, 41, &["torso", "face_site"], 1.0, 1.0, 1.0);
    let doc_edge = check_dense_transfer(&b_edge, &t_edge, 20, BTreeMap::new()).unwrap();
    assert_eq!(doc_edge.overall(), Status::Warn);
    assert_eq!(doc_edge.exit_code(), 0);
    for id in ["DT01", "DT02", "DT03"] {
        assert_eq!(gate(&doc_edge, id).status, Status::Warn, "{id} at 1.0 mm");
        assert_close(gate_value_f64(&doc_edge, id), 1.0, 1e-9, id);
    }

    // 1.0001 mm triggers FAIL (exit code 1) with exact numeric value.
    let (b_just_over, t_just_over) = synthetic_pair(20, 41, &["torso", "face_site"], 0.01, 1.0001, 1.0001);
    let doc_just_over = check_dense_transfer(&b_just_over, &t_just_over, 20, BTreeMap::new()).unwrap();
    assert_eq!(doc_just_over.overall(), Status::Fail);
    assert_eq!(doc_just_over.exit_code(), 1);
    assert_eq!(gate(&doc_just_over, "DT01").status, Status::Fail);
    assert_eq!(gate(&doc_just_over, "DT02").status, Status::Fail);
    assert_eq!(gate(&doc_just_over, "DT03").status, Status::Pass);
    assert_close(gate_value_f64(&doc_just_over, "DT01"), 1.0001, 1e-9, "DT01 at 1.0001 mm");
    assert_close(gate_value_f64(&doc_just_over, "DT02"), 1.0001, 1e-9, "DT02 at 1.0001 mm");
    assert_close(gate_value_f64(&doc_just_over, "DT03"), 0.01, 1e-9, "DT03 at 0.01 mm");

    // 1.5 mm triggers FAIL across all slices (exit code 1).
    let (b_fail, t_fail) = synthetic_pair(20, 41, &["torso", "face_site"], 1.5, 1.5, 1.5);
    let doc_fail = check_dense_transfer(&b_fail, &t_fail, 20, BTreeMap::new()).unwrap();
    assert_eq!(doc_fail.overall(), Status::Fail);
    assert_eq!(doc_fail.exit_code(), 1);
    for id in ["DT01", "DT02", "DT03"] {
        assert_eq!(gate(&doc_fail, id).status, Status::Fail, "{id} at 1.5 mm");
        assert_close(gate_value_f64(&doc_fail, id), 1.5, 1e-9, id);
    }
}

#[test]
fn notm_on_unmeasured_half_frames_or_invalid_stats() {
    // an applicable slice with no tick in the data is NOTM: stride 20 over 5 ticks has a half-frame tick (10)
    // only from tick 11 on, so DT02 has total 0 and is not measured, never a PASS
    let (b_short, t_short) = synthetic_pair(20, 5, &["torso", "face_site"], 0.005, 0.0, 0.0);
    let doc_short = check_dense_transfer(&b_short, &t_short, 20, BTreeMap::new()).unwrap();
    assert_eq!(gate(&doc_short, "DT01").status, Status::Pass);
    assert_eq!(gate(&doc_short, "DT02").status, Status::Notm);
    assert!(gate(&doc_short, "DT02").value.is_none(), "unmeasured DT02 must have value None");
    assert_eq!(gate(&doc_short, "DT03").status, Status::Pass);
    assert_eq!(doc_short.overall(), Status::Notm);
    assert_eq!(doc_short.exit_code(), 1);

    // Direct classify_error_mm invalid cases.
    assert_eq!(classify_error_mm(Some(f64::NAN), 10, 10), Status::Notm);
    assert_eq!(classify_error_mm(Some(f64::INFINITY), 10, 10), Status::Notm);
    assert_eq!(classify_error_mm(Some(-0.001), 10, 10), Status::Notm);
    assert_eq!(classify_error_mm(Some(0.005), 9, 10), Status::Notm);
    assert_eq!(classify_error_mm(None, 0, 0), Status::Notm);

    // Direct evaluate_dense_transfer with NaN.
    let mut s_nan = valid_stats();
    s_nan.all_ticks.max_mm = Some(f64::NAN);
    let doc_nan = evaluate_dense_transfer(&s_nan, BTreeMap::new()).unwrap();
    assert_eq!(gate(&doc_nan, "DT01").status, Status::Notm);
    assert!(gate(&doc_nan, "DT01").value.is_none());
    assert_eq!(doc_nan.overall(), Status::Notm);
    assert_eq!(doc_nan.exit_code(), 1);

    // Direct evaluate_dense_transfer with +Inf.
    let mut s_inf = valid_stats();
    s_inf.half_frame.max_mm = Some(f64::INFINITY);
    let doc_inf = evaluate_dense_transfer(&s_inf, BTreeMap::new()).unwrap();
    assert_eq!(gate(&doc_inf, "DT02").status, Status::Notm);
    assert!(gate(&doc_inf, "DT02").value.is_none());
    assert_eq!(doc_inf.overall(), Status::Notm);
    assert_eq!(doc_inf.exit_code(), 1);

    // Direct evaluate_dense_transfer with negative error (-0.001).
    let mut s_neg = valid_stats();
    s_neg.on_frame.max_mm = Some(-0.001);
    let doc_neg = evaluate_dense_transfer(&s_neg, BTreeMap::new()).unwrap();
    assert_eq!(gate(&doc_neg, "DT03").status, Status::Notm);
    assert_eq!(doc_neg.overall(), Status::Notm);
    assert_eq!(doc_neg.exit_code(), 1);

    // Direct evaluate_dense_transfer with compared < total.
    let mut s_short = valid_stats();
    s_short.all_ticks.compared = s_short.all_ticks.total - 1;
    let doc_short = evaluate_dense_transfer(&s_short, BTreeMap::new()).unwrap();
    assert_eq!(gate(&doc_short, "DT01").status, Status::Notm);
    assert_eq!(doc_short.overall(), Status::Notm);
    assert_eq!(doc_short.exit_code(), 1);
}

#[test]
fn cli_check_transfer_roundtrip_and_error_codes() {
    let d = scratch("cli");

    // 1. PASS case + --out + overwrite guard.
    let (b_pass_arr, t_pass_arr) = synthetic_pair(20, 41, &["torso", "face_site"], 0.0089, 0.0097, 0.0106);
    let (b_pass, t_pass) = write_pair(&d, "pass", &b_pass_arr, &t_pass_arr);
    let report = d.join("report.json");

    let o_pass = run_cli(&[
        "check-transfer",
        "--blender",
        path_str(&b_pass),
        "--truth",
        path_str(&t_pass),
        "--stride",
        "20",
        "--out",
        path_str(&report),
    ]);
    assert_eq!(exit_code(&o_pass), 0, "stderr: {}", String::from_utf8_lossy(&o_pass.stderr));
    let v_pass = parse_stdout_json(&o_pass);
    assert_eq!(v_pass["schema"], "gate-result/1");
    for (id, expected) in [("DT01", 0.0106), ("DT02", 0.0097), ("DT03", 0.0089)] {
        let g = json_gate(&v_pass, id);
        assert_eq!(g["status"], "PASS");
        assert_close(g["value"].as_f64().unwrap(), expected, 1e-9, id);
    }
    assert!(report.is_file(), "--out report file must be created");
    let before = fs::read(&report).unwrap();
    let v_file: Value = serde_json::from_slice(&before).unwrap();
    assert_eq!(v_file["schema"], "gate-result/1");

    // Re-running without --overwrite must exit 3 and preserve the existing report file.
    let (b_warn_arr, t_warn_arr) = synthetic_pair(20, 41, &["torso", "face_site"], 0.05, 0.05, 0.05);
    let (b_warn, t_warn) = write_pair(&d, "warn", &b_warn_arr, &t_warn_arr);
    let o_no_overwrite = run_cli(&[
        "check-transfer",
        "--blender",
        path_str(&b_warn),
        "--truth",
        path_str(&t_warn),
        "--stride",
        "20",
        "--out",
        path_str(&report),
    ]);
    assert_eq!(exit_code(&o_no_overwrite), 3, "existing --out without --overwrite must exit 3");
    assert_eq!(fs::read(&report).unwrap(), before, "existing report must remain untouched");

    // Re-running with --overwrite must exit 0 and replace the report file.
    let o_overwrite = run_cli(&[
        "check-transfer",
        "--blender",
        path_str(&b_warn),
        "--truth",
        path_str(&t_warn),
        "--stride",
        "20",
        "--out",
        path_str(&report),
        "--overwrite",
    ]);
    assert_eq!(exit_code(&o_overwrite), 0, "stderr: {}", String::from_utf8_lossy(&o_overwrite.stderr));
    let after = fs::read(&report).unwrap();
    assert_ne!(after, before, "--overwrite must replace the report file");
    let v_after: Value = serde_json::from_slice(&after).unwrap();
    assert_eq!(json_gate(&v_after, "DT01")["status"], "WARN");

    // 2. WARN case (0.05 mm) -> exit 0, stdout JSON shows WARN and numeric value.
    let o_warn =
        run_cli(&["check-transfer", "--blender", path_str(&b_warn), "--truth", path_str(&t_warn), "--stride", "20"]);
    assert_eq!(exit_code(&o_warn), 0, "stderr: {}", String::from_utf8_lossy(&o_warn.stderr));
    let v_warn = parse_stdout_json(&o_warn);
    assert_eq!(v_warn["schema"], "gate-result/1");
    for id in ["DT01", "DT02", "DT03"] {
        let g = json_gate(&v_warn, id);
        assert_eq!(g["status"], "WARN");
        assert_close(g["value"].as_f64().unwrap(), 0.05, 1e-9, id);
    }

    // 3. FAIL case (1.2 mm) -> exit 1, stdout JSON shows FAIL and numeric value.
    let (b_fail_arr, t_fail_arr) = synthetic_pair(20, 41, &["torso", "face_site"], 1.2, 1.2, 1.2);
    let (b_fail, t_fail) = write_pair(&d, "fail", &b_fail_arr, &t_fail_arr);
    let o_fail =
        run_cli(&["check-transfer", "--blender", path_str(&b_fail), "--truth", path_str(&t_fail), "--stride", "20"]);
    assert_eq!(exit_code(&o_fail), 1, "FAIL case must exit 1");
    let v_fail = parse_stdout_json(&o_fail);
    assert_eq!(v_fail["schema"], "gate-result/1");
    for id in ["DT01", "DT02", "DT03"] {
        let g = json_gate(&v_fail, id);
        assert_eq!(g["status"], "FAIL");
        assert_close(g["value"].as_f64().unwrap(), 1.2, 1e-9, id);
    }

    // 4. Data rejections -> exit 1: --stride 0, mismatched names, mismatched shape.
    let o_stride0 =
        run_cli(&["check-transfer", "--blender", path_str(&b_pass), "--truth", path_str(&t_pass), "--stride", "0"]);
    assert_eq!(exit_code(&o_stride0), 1, "--stride 0 must exit 1");

    let (b_bad_names_arr, _) = synthetic_pair(20, 41, &["torso", "wrong_site"], 0.005, 0.005, 0.005);
    let b_bad_names = d.join("bad_names.npz");
    fs::write(&b_bad_names, write_npz(&b_bad_names_arr).unwrap()).unwrap();
    let o_bad_names = run_cli(&[
        "check-transfer",
        "--blender",
        path_str(&b_bad_names),
        "--truth",
        path_str(&t_pass),
        "--stride",
        "20",
    ]);
    assert_eq!(exit_code(&o_bad_names), 1, "mismatched names must exit 1");

    let (b_bad_shape_arr, _) = synthetic_pair(20, 21, &["torso", "face_site"], 0.005, 0.005, 0.005);
    let b_bad_shape = d.join("bad_shape.npz");
    fs::write(&b_bad_shape, write_npz(&b_bad_shape_arr).unwrap()).unwrap();
    let o_bad_shape = run_cli(&[
        "check-transfer",
        "--blender",
        path_str(&b_bad_shape),
        "--truth",
        path_str(&t_pass),
        "--stride",
        "20",
    ]);
    assert_eq!(exit_code(&o_bad_shape), 1, "mismatched shape must exit 1");

    // 5. --out aliasing --blender or --truth -> exit 2, inputs untouched.
    let b_before = fs::read(&b_pass).unwrap();
    let t_before = fs::read(&t_pass).unwrap();
    let alias_blender = d.join(".").join("pass_blender.npz");
    for out_alias in [b_pass.as_path(), alias_blender.as_path(), t_pass.as_path()] {
        let o_alias = run_cli(&[
            "check-transfer",
            "--blender",
            path_str(&b_pass),
            "--truth",
            path_str(&t_pass),
            "--stride",
            "20",
            "--out",
            path_str(out_alias),
            "--overwrite",
        ]);
        assert_eq!(exit_code(&o_alias), 2, "--out aliasing input must exit 2");
    }
    assert_eq!(fs::read(&b_pass).unwrap(), b_before, "--blender input must survive");
    assert_eq!(fs::read(&t_pass).unwrap(), t_before, "--truth input must survive");

    let _ = fs::remove_dir_all(&d);
}

#[test]
fn slices_that_cannot_apply_are_skip_not_pass_and_dt01_is_always_measured() {
    // stride 1: every tick is on a frame, no half-frame tick exists -> DT02 SKIP (no value), DT01/DT03 measured
    let (b1, t1) = synthetic_pair(1, 5, &["torso", "face_site"], 0.005, 0.0, 0.0);
    let d1 = check_dense_transfer(&b1, &t1, 1, BTreeMap::new()).unwrap();
    assert_eq!(gate(&d1, "DT01").status, Status::Pass);
    assert_eq!(gate(&d1, "DT02").status, Status::Skip);
    assert!(gate(&d1, "DT02").value.is_none());
    assert_eq!(gate(&d1, "DT03").status, Status::Pass);
    assert_eq!(d1.exit_code(), 0);
    assert_close(gate_value_f64(&d1, "DT01"), 0.005, 1e-9, "DT01 at stride 1");

    // odd stride: a half frame is not a whole tick, DT02 SKIP
    let (b3, t3) = synthetic_pair(3, 9, &["torso", "face_site"], 0.005, 0.0, 0.0);
    let d3 = check_dense_transfer(&b3, &t3, 3, BTreeMap::new()).unwrap();
    assert_eq!(gate(&d3, "DT02").status, Status::Skip);
    assert_eq!(gate(&d3, "DT03").status, Status::Pass);

    // no regular grid: DT02 and DT03 SKIP, DT01 still carries a number
    let (bn, tn) = synthetic_pair(1, 5, &["torso", "face_site"], 0.005, 0.0, 0.0);
    let dn = check_dense_transfer_slices(&bn, &tn, None, BTreeMap::new()).unwrap();
    assert_eq!(gate(&dn, "DT01").status, Status::Pass);
    assert_eq!(gate(&dn, "DT02").status, Status::Skip);
    assert_eq!(gate(&dn, "DT03").status, Status::Skip);
    assert_close(gate_value_f64(&dn, "DT01"), 0.005, 1e-9, "DT01 without slices");

    // a transfer where only DT01 could apply and it failed is never rescued by the SKIPs
    let (bf, tf) = synthetic_pair(1, 5, &["torso", "face_site"], 2.0, 0.0, 0.0);
    let df = check_dense_transfer_slices(&bf, &tf, None, BTreeMap::new()).unwrap();
    assert_eq!(gate(&df, "DT01").status, Status::Fail);
    assert_eq!(df.exit_code(), 1);
}

#[test]
fn slice_totals_come_from_the_tick_grid_not_from_what_was_compared() {
    // 45 ticks, stride 20, 2 objects: on-frame ticks 0, 20, 40; half-frame ticks 10, 30
    let (b, t) = synthetic_pair(20, 45, &["torso", "face_site"], 0.005, 0.005, 0.005);
    let s = measure_dense_transfer(&b, &t, 20).unwrap();
    assert_eq!((s.all_ticks.total, s.all_ticks.compared), (90, 90));
    assert_eq!((s.on_frame.total, s.on_frame.compared), (6, 6));
    assert_eq!((s.half_frame.total, s.half_frame.compared), (4, 4));
    // the half-frame tick 50 would be past the end of 45 ticks: stride 20, 41 ticks has half ticks 10, 30 only
    let (b2, t2) = synthetic_pair(20, 41, &["torso", "face_site"], 0.005, 0.005, 0.005);
    let s2 = measure_dense_transfer(&b2, &t2, 20).unwrap();
    assert_eq!((s2.half_frame.total, s2.on_frame.total), (4, 6));
}

#[test]
fn an_unknown_array_in_either_archive_is_rejected() {
    let (b, t) = synthetic_pair(20, 41, &["torso", "face_site"], 0.005, 0.005, 0.005);
    for which in ["blender", "truth"] {
        let (mut bb, mut tt) = (b.clone(), t.clone());
        let extra = NpyArray::from_f64(&[1], &[1.0]).unwrap();
        if which == "blender" {
            bb.insert("extra".to_string(), extra);
        } else {
            tt.insert("extra".to_string(), extra);
        }
        let e = measure_dense_transfer(&bb, &tt, 20).expect_err("an extra array must be refused");
        assert!(e.msg.contains("unexpected array"), "{which}: {}", e.msg);
    }
}
