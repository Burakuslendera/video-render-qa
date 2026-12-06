//! `mjbx-blender`: the numeric half of the Blender bridge (package D5).
//!
//! The Blender glue (`modules/mjbx/blender/mjbx_blender`, Python inside Blender) only moves arrays: it
//! reads the scene into plain dictionaries and arrays and writes arrays into F-curves. Every decision and
//! every number comes from this crate:
//!
//! | step | here | glue |
//! | --- | --- | --- |
//! | import | [`plan::plan_import`]: key frames, hemisphere fix, `q - qpos0`, joint clamp, scene rate, markers, foot runs | writes the arrays, in the order `co`, types, handles, `update()`, read back |
//! | check the write | [`readback::verify_apply`]: compares what Blender holds with the plan, `compared/total` per group | reads the arrays back |
//! | export | [`bake::finish_export`]: root continuity, `+ qpos0`, joint clamp, time axis, flags, markers, clip rev 2 | samples the pose (`frame_set` with sub-frames) |
//!
//! Rules: no `unsafe`; strict inputs (an unknown field is an error); an output is never an input; a check
//! that could not run is `NOTM` or `SKIP`, never `PASS`; "not measured" is `null`, never `0.0`.
#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod adaptive;
pub mod atransfer;
pub mod bake;
pub mod cli;
pub mod fk;
pub mod gltf;
pub mod joint_range;
pub mod plan;
pub mod readback;
pub mod reduce;
pub mod rig;
pub mod transfer;
