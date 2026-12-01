//! `mjbx-io`: the file layer of mjbx.
//!
//! - [`npy`], [`npz`]: `.npy` and `.npz` reading (what NumPy writes) and one fixed byte layout for writing.
//! - [`clipfile`]: `physanim-clip` rev 1 is read, rev 2 is written; sidecar and arrays are cross-checked.
//! - [`json`]: strict JSON in (duplicate keys refused), deterministic ASCII JSON out.
//! - [`fileid`]: whether an output is one of the inputs, by file identity and not by spelling.
//! - [`check`]: `mjbx check`, gates X01 to X10.
//! - [`gate`]: `gate-result/1` documents and the exit-code rule.
//! - [`verify`], [`selftest`], [`rec`], [`synth`]: what the command line runs.
//!
//! Rules: no `unsafe`; every boundary returns an [`IoError`] that names its stage; nothing is read past a
//! size limit; nothing the reader could not check is reported as checked.
#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod check;
pub mod clipfile;
pub mod error;
pub mod fileid;
pub mod gate;
pub mod json;
pub mod limits;
pub mod npy;
pub mod npz;
pub mod rec;
pub mod selftest;
pub mod synth;
pub mod verify;

pub use error::{Class, IoError, Result, Stage};
pub use limits::Limits;
