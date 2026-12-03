//! `mjbx check` gate X04 on a clip the Blender exporter made: two readers of the same stored stance runs agree by
//! construction, so agreement is not a PASS (package B6, item 3 of issue 71). A difference is still a FAIL.

mod check_common;

use check_common::*;
use mjbx_io::gate::Status;
use serde_json::json;

fn exported(fx: &mut Fx) {
    fx.cf.meta_extra.insert("exporter".into(), json!("mjbx-blender"));
}

#[test]
fn x04_on_an_exported_clip_with_agreeing_flags_is_not_measured_never_pass() {
    let mut fx = Fx::good();
    exported(&mut fx);
    flags_mut(&mut fx)["origin"] = json!("stored_runs");
    let d = fx.doc();
    assert_eq!(st(&d, "X04"), Status::Notm, "{:?}", gate(&d, "X04").detail);
    let (compared, total) = cov(&d, "X04");
    assert!(compared < total, "the flag part must be uncovered: {compared}/{total}");
    assert!(gate(&d, "X04").detail["not_measured"].to_string().contains("not an independent check"));
    assert_eq!(gate(&d, "X04").detail["flags_origin"], json!("stored_runs"));
    assert_eq!(d.exit_code(), 1);
}

#[test]
fn x04_on_an_exported_clip_without_a_stated_origin_is_also_not_measured() {
    let mut fx = Fx::good();
    exported(&mut fx);
    let d = fx.doc();
    assert_eq!(st(&d, "X04"), Status::Notm, "{:?}", gate(&d, "X04").detail);
}

#[test]
fn x04_on_an_exported_clip_with_differing_flags_still_fails() {
    let mut fx = Fx::good();
    exported(&mut fx);
    let f = flags_mut(&mut fx)["foot_contact_left"].as_array_mut().unwrap();
    f[3] = json!(!f[3].as_bool().unwrap());
    let d = fx.doc();
    only_fails(&d, "X04");
}

#[test]
fn x04_on_an_exported_clip_with_an_independent_flag_source_passes() {
    let mut fx = Fx::good();
    exported(&mut fx);
    flags_mut(&mut fx)["origin"] = json!("independent");
    let d = fx.doc();
    assert_eq!(st(&d, "X04"), Status::Pass, "{:?}", gate(&d, "X04").detail);
}

#[test]
fn x04_on_a_clip_that_is_not_an_export_still_compares_and_passes() {
    let mut fx = Fx::good();
    flags_mut(&mut fx)["origin"] = json!("stored_runs");
    let d = fx.doc();
    assert_eq!(st(&d, "X04"), Status::Pass, "{:?}", gate(&d, "X04").detail);
}
