#![allow(missing_docs)]
mod common;

use std::collections::BTreeMap;

use common::*;
use mjbx_blender::readback::verify_apply;
use mjbx_io::gate::{GateDoc, Status};
use serde_json::{Value, json};

fn run(rb: &Value, arrays: &BTreeMap<String, mjbx_io::npy::NpyArray>) -> GateDoc {
    verify_apply(&plan(12), &parse_rb(rb), arrays, BTreeMap::new()).unwrap()
}

fn status(d: &GateDoc, id: &str) -> Status {
    d.gates.iter().find(|g| g.id == id).unwrap().status
}

fn base() -> (Value, BTreeMap<String, mjbx_io::npy::NpyArray>) {
    perfect_readback(&plan(12))
}

#[test]
fn a_correct_write_passes_every_gate_with_full_coverage() {
    let (rb, a) = base();
    let d = run(&rb, &a);
    assert_eq!(d.exit_code(), 0);
    for id in ["W01", "W02", "W03", "W04", "W05", "W06", "W07", "W08"] {
        assert_eq!(status(&d, id), Status::Pass, "{id}");
    }
    // W10 is the writer's own statement of its order: INFO when as expected, never a measured PASS
    assert_eq!(status(&d, "W10"), Status::Info);
    let w3 = d.gates.iter().find(|g| g.id == "W03").unwrap();
    assert_eq!(w3.detail["compared"], 12 * 10);
    assert_eq!(w3.detail["total"], 12 * 10);
}

#[test]
fn one_float32_ulp_in_a_value_fails_w04() {
    let (rb, mut a) = base();
    let col = a.get_mut("c3_co").unwrap();
    let off = 4 * (2 * 5 + 1); // value of key 5
    let v = f32::from_le_bytes(col.data[off..off + 4].try_into().unwrap());
    col.data[off..off + 4].copy_from_slice(&f32::from_bits(v.to_bits() + 1).to_le_bytes());
    let d = run(&rb, &a);
    assert_eq!(status(&d, "W04"), Status::Fail);
    assert_eq!(d.exit_code(), 1);
}

#[test]
fn a_moved_key_frame_fails_w03() {
    let (rb, mut a) = base();
    let col = a.get_mut("c0_co").unwrap();
    let v = f32::from_le_bytes(col.data[0..4].try_into().unwrap());
    col.data[0..4].copy_from_slice(&(v + 0.25).to_le_bytes());
    assert_eq!(status(&run(&rb, &a), "W03"), Status::Fail);
}

#[test]
fn a_key_that_update_deleted_fails_w02() {
    let (mut rb, a) = base();
    rb["curves"][2]["n_keys"] = json!(11);
    let d = run(&rb, &a);
    assert_eq!(status(&d, "W02"), Status::Fail);
    // the curve is excluded from the value comparison, and the comparison says so
    assert_eq!(status(&d, "W03"), Status::Fail);
    assert!(d.gates.iter().find(|g| g.id == "W03").unwrap().detail["compared"].as_u64().unwrap() < 120);
}

#[test]
fn a_missing_or_reordered_curve_fails_w01() {
    let (mut rb, a) = base();
    rb["curves"].as_array_mut().unwrap().swap(0, 1);
    assert_eq!(status(&run(&rb, &a), "W01"), Status::Fail);
    let (mut rb, a) = base();
    rb["curves"].as_array_mut().unwrap().pop();
    assert_eq!(status(&run(&rb, &a), "W01"), Status::Fail);
}

#[test]
fn a_wrong_interpolation_value_fails_w05() {
    let (rb, mut a) = base();
    a.get_mut("c4_interp").unwrap().data[3] = 2; // BEZIER where LINEAR was written
    assert_eq!(status(&run(&rb, &a), "W05"), Status::Fail);
    let (rb, mut a) = base();
    a.get_mut("c4_interp").unwrap().data[3] = 255; // what a failed foreach_set leaves behind
    assert_eq!(status(&run(&rb, &a), "W05"), Status::Fail);
}

#[test]
fn a_renumbered_blender_enum_table_fails_w06() {
    let (mut rb, a) = base();
    rb["enum_tables"]["interpolation"][1] = json!(["LINEAR", 7]);
    assert_eq!(status(&run(&rb, &a), "W06"), Status::Fail);
    let (mut rb, a) = base();
    rb["enum_tables"].as_object_mut().unwrap().remove("easing");
    assert_eq!(status(&run(&rb, &a), "W06"), Status::Fail, "a table that was not reported is not a pass");
}

#[test]
fn scene_markers_and_write_order_are_compared() {
    let (mut rb, a) = base();
    rb["scene"]["fps"] = json!(24);
    assert_eq!(status(&run(&rb, &a), "W07"), Status::Fail);
    let (mut rb, a) = base();
    rb["scene"]["fps_base"] = json!(1.001);
    assert_eq!(status(&run(&rb, &a), "W07"), Status::Fail);
    let (mut rb, a) = base();
    rb["markers"].as_array_mut().unwrap().pop();
    assert_eq!(status(&run(&rb, &a), "W08"), Status::Fail);
    let (mut rb, a) = base();
    rb["write_order"] = json!(["co", "update", "interpolation", "handle_types", "handles", "readback"]);
    assert_eq!(status(&run(&rb, &a), "W10"), Status::Fail);
}

#[test]
fn nothing_read_back_is_notm_never_pass() {
    let (rb, mut a) = base();
    a.clear();
    let d = run(&rb, &a);
    for id in ["W03", "W04", "W05"] {
        assert_eq!(status(&d, id), Status::Notm, "{id}");
    }
    assert_eq!(d.exit_code(), 1);
}

#[test]
fn an_unknown_readback_field_is_an_error() {
    let (mut rb, _) = base();
    rb["surprise"] = json!(1);
    assert!(mjbx_blender::readback::parse_readback(&rb.to_string()).is_err());
}

#[test]
fn a_plan_without_markers_skips_w08() {
    let mut p = plan(12);
    p.markers.clear();
    let (mut rb, a) = perfect_readback(&p);
    rb["markers"] = json!([]);
    let d = verify_apply(&p, &parse_rb(&rb), &a, BTreeMap::new()).unwrap();
    assert_eq!(status(&d, "W08"), Status::Skip);
}

#[test]
fn an_extra_curve_in_blender_fails_w01() {
    // every planned curve is present, in order, and one more curve exists: W01 must not pass
    let (mut rb, a) = base();
    let extra = rb["curves"][0].clone();
    rb["curves"].as_array_mut().unwrap().push(extra);
    let d = run(&rb, &a);
    assert_eq!(status(&d, "W01"), Status::Fail);
    assert_eq!(d.gates.iter().find(|g| g.id == "W01").unwrap().detail["extra_curves"], 1);
    assert_eq!(d.exit_code(), 1);
}

#[test]
fn missing_or_partial_enum_tables_are_never_a_pass_w06() {
    // no table reported at all: not measured
    let (mut rb, a) = base();
    rb["enum_tables"] = json!({});
    let d = run(&rb, &a);
    assert_eq!(status(&d, "W06"), Status::Notm);
    assert_eq!(d.exit_code(), 1);
    // one of three reported: the others are errors
    let (mut rb, a) = base();
    let t = rb["enum_tables"]["interpolation"].clone();
    rb["enum_tables"] = json!({ "interpolation": t });
    assert_eq!(status(&run(&rb, &a), "W06"), Status::Fail);
}

#[test]
fn float32_frame_quantisation_above_a_tenth_of_a_tick_warns_w09() {
    use mjbx_blender::plan::plan_import;
    use mjbx_core::clipdata::REV_2;
    // a huge frame_start: float32 cannot hold the key frames closer than 0.25 frame, 8 ms at 30 fps
    let mut o = opts();
    o.frame_start = 4_000_000;
    o.scene_fps = mjbx_core::time::Fps::new(24, 1).unwrap(); // 0.8 frames per clip frame: not on the float32 grid
    let p = plan_import(&clip(12, REV_2, false), &rig(), &o).unwrap();
    let (rb, a) = perfect_readback(&p);
    let d = verify_apply(&p, &parse_rb(&rb), &a, BTreeMap::new()).unwrap();
    assert_eq!(status(&d, "W09"), Status::Warn);
    assert_eq!(d.exit_code(), 0, "W09 is a warning, the write itself is exact");
    // a small frame_start is INFO
    let (rb, a) = base();
    assert_eq!(status(&run(&rb, &a), "W09"), Status::Info);
}

#[test]
fn a_nan_in_the_dense_readback_fails_w03_and_w04_instead_of_reading_as_no_difference() {
    // f64::max(0.0, NaN) is 0.0: a NaN key frame or value used to leave the maximum at 0 and the gate at PASS
    let (rb, mut a) = base();
    let col = a.get_mut("c0_co").unwrap();
    col.data[0..4].copy_from_slice(&f32::NAN.to_le_bytes());
    let d = run(&rb, &a);
    assert_eq!(status(&d, "W03"), Status::Fail, "NaN key frame");
    assert_eq!(d.gates.iter().find(|g| g.id == "W03").unwrap().detail["non_finite_readback"], true);
    let (rb, mut a) = base();
    let col = a.get_mut("c2_co").unwrap();
    col.data[4..8].copy_from_slice(&f32::NAN.to_le_bytes());
    let d = run(&rb, &a);
    assert_eq!(status(&d, "W04"), Status::Fail, "NaN key value");
    assert_eq!(d.exit_code(), 1);
    // a NaN in the last key of the last curve (the fold must not forget it after a finite key)
    let (rb, mut a) = base();
    let col = a.get_mut("c9_co").unwrap();
    let last = col.data.len() - 4;
    col.data[last..].copy_from_slice(&f32::NAN.to_le_bytes());
    assert_eq!(status(&run(&rb, &a), "W04"), Status::Fail);
}
