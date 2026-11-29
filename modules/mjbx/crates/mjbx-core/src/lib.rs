//! `mjbx-core`: the pure numeric core of mjbx.
//!
//! No file, network, clock or environment access, no `unsafe` (`forbid`), all computation in `f64`.
//! - [`quat`]: w-first quaternions, hemisphere continuity (`physanim` rules), log/exp, slerp.
//! - [`time`]: exact rational frame rates and the 600 Hz tick grid.
//! - [`clipdata`]: `physanim-clip` rev 2 types and validation.
//! - [`blender_enum`]: the Blender 5.3 keyframe enum table and its write/verify rules.
#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod blender_enum;
pub mod clipdata;
pub mod error;
pub mod quat;
pub mod time;

pub use error::{CoreError, Result};
