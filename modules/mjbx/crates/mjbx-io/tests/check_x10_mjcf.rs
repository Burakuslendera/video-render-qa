//! Targeted integration tests for X10 edge cases and MJCF model parsing (package D4).

mod check_common;

use check_common::*;
use mjbx_io::check::mjcf::Model;
use mjbx_io::gate::Status;
use serde_json::json;

#[test]
fn x10_axis_tool_fail_fails_even_when_worst_px_is_within_limit() {
    let mut fx = Fx::good();
    fx.axis["worst_px"] = json!(0.4);
    fx.axis["result"] = json!("FAIL");
    let d = fx.doc();
    only_fails(&d, "X10");
}

#[test]
fn x10_bin_longer_than_json_array_byte_sum_fails() {
    let mut fx = Fx::good();
    // bin_json holds one 2x3 f32 array (24 bytes); a 32-byte .bin passes bounds checks
    // (offset + size <= len) and fails only the exact total-size check.
    fx.bin = vec![0u8; 32];
    let d = fx.doc();
    only_fails(&d, "X10");
}

#[test]
fn x10_axis_notm_result_is_not_measured() {
    let mut fx = Fx::good();
    fx.axis["result"] = json!("NOTM");
    fx.axis["reason"] = json!("skipped in test");
    let d = fx.doc();
    assert_eq!(st(&d, "X10"), Status::Notm, "{:?}", gate(&d, "X10").detail);
    let (c, t) = cov(&d, "X10");
    assert!(c < t, "expected a coverage gap on X10, got {c}/{t}");
}

#[test]
fn x10_axis_wrong_tool_name_is_rejected() {
    let mut fx = Fx::good();
    fx.axis["tool"] = json!("other");
    let err = fx.run(&[]).expect_err("axis-test with wrong tool name must be rejected");
    assert!(err.to_string().contains("tool is not"), "unexpected error: {err}");
}

#[test]
fn x10_bin_json_without_bin_is_rejected() {
    let mut fx = Fx::good();
    fx.drop.push("bin");
    fx.keep_orphan_bin_json = true;
    let err = fx.run(&[]).expect_err("orphan .bin JSON without .bin must be rejected");
    assert!(err.to_string().contains("without the .bin"), "unexpected error: {err}");
}

#[test]
fn mjcf_default_class_inherits_attributes_from_parent() {
    let xml = r#"
<mujoco>
  <compiler angle="radian"/>
  <default>
    <joint range="-1 1"/>
    <default class="child"/>
  </default>
  <worldbody>
    <body name="root">
      <freejoint/>
      <body name="limb">
        <joint name="hip" type="hinge" class="child"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"#;
    let m = Model::parse(xml).expect("nested default class should parse");
    let hip = m.hinge("hip").expect("hip hinge should exist");
    assert_eq!(hip.range, Some([-1.0, 1.0]));
}

#[test]
fn mjcf_duplicate_joint_name_is_rejected() {
    let xml = r#"
<mujoco>
  <compiler angle="radian"/>
  <worldbody>
    <body name="root">
      <freejoint/>
      <body name="a">
        <joint name="hip" type="hinge" axis="0 1 0"/>
      </body>
      <body name="b">
        <joint name="hip" type="hinge" axis="0 1 0"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"#;
    let err = Model::parse(xml).expect_err("duplicate hinge joint name must be rejected");
    assert!(err.contains("appears twice"), "unexpected error: {err}");
}
