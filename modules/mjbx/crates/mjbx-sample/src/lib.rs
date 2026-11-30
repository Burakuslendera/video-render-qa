//! `mjbx-sample`: the R8/R9 reference sampler of mjbx.
//!
//! Turns sparse keys (30 fps clip keys, or any strictly increasing key times) into a 600 Hz reference with the
//! fields of the `Reference600` contract (`modules/physanim/docs/REFERENCE600.md`):
//!
//! - scalar channels (root position, hinges): local C1 cubic Hermite, tangents by [`TangentRule`]
//!   ([`tangent`]): PCHIP (Fritsch-Carlson 1980), Akima 1970, or recorded velocities bounded by the
//!   Fritsch-Carlson region condition;
//! - root orientation: Kim-Kim-Shin 1995 cumulative cubic Bezier ([`kks`]), analytic body angular velocity
//!   and acceleration, tangents by the same rule applied to the geodesic body rates;
//! - phase knots at every contact-flag change (exactly on the 600 Hz tick; scalar curves unchanged);
//! - strict spans copied verbatim with C1 seams (tangent from the span itself);
//! - joint-range clamp after interpolation (rule `zero_clamped`), events and metadata in the contract format.
//!
//! No file, network, clock or environment access in the library; `#![forbid(unsafe_code)]`; `f64` throughout.
//! Every input that cannot be represented faithfully is an explicit [`SampleError`].
#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod error;
pub mod hermite;
pub mod kks;
pub mod request;
pub mod sampler;
pub mod tangent;

pub use error::{Result, SampleError};
pub use request::{EventIn, Pad, ProducerMeta, SampleRequest, StrictSpan, TangentRule};
pub use sampler::{Report, Sampled, SpanReport, sample};
