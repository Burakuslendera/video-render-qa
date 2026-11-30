//! Errors of the sampler. Every input the sampler cannot represent faithfully is refused with one of these;
//! nothing is clipped, normalised or smoothed silently.

use std::fmt;

use mjbx_core::CoreError;

/// Everything `mjbx-sample` can refuse. Messages carry the index or field that failed.
#[derive(Debug, Clone, PartialEq)]
pub enum SampleError {
    /// A NaN or infinity where a finite number is required.
    NonFinite(String),
    /// Key times are not strictly increasing (`index` is the first key that is not later than its predecessor).
    NonMonotonicTime {
        /// First offending key.
        index: usize,
    },
    /// Fewer knots than the interpolation needs.
    TooFewKnots(String),
    /// A key quaternion that is not unit within `UNIT_TOL`, or cannot be normalised.
    DegenerateQuat(String),
    /// Two consecutive key orientations about 180 degrees apart: the shortest path is not defined.
    AntipodalAmbiguous {
        /// Index of the first key of the pair.
        index: usize,
    },
    /// An event that claims to be a phase change but whose kind is not one the sampler knows.
    UnknownPhaseKind(String),
    /// A phase event that is known but does not match the contact flags (wrong foot, time or direction).
    PhaseMismatch(String),
    /// An event that breaks the `Reference600` event rules (grammar, range).
    BadEvent(String),
    /// Array shapes that disagree.
    Shape(String),
    /// The output grid reaches outside the keys (the sampler never extrapolates).
    OutOfKeyRange(String),
    /// A strict span that is malformed, overlaps another one or leaves the grid.
    BadSpan(String),
    /// The `qvel` tangent rule was asked for but the request has no key velocities.
    MissingQvel,
    /// A joint range that is not `lo <= hi` with finite bounds.
    BadRange(String),
    /// Producer metadata that the contract does not accept.
    BadMeta(String),
    /// An error from `mjbx-core`.
    Core(CoreError),
}

impl fmt::Display for SampleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SampleError::NonFinite(s) => write!(f, "non-finite value: {s}"),
            SampleError::NonMonotonicTime { index } => {
                write!(f, "key times must be strictly increasing; key {index} is not later than key {}", index - 1)
            }
            SampleError::TooFewKnots(s) => write!(f, "too few knots: {s}"),
            SampleError::DegenerateQuat(s) => write!(f, "degenerate quaternion: {s}"),
            SampleError::AntipodalAmbiguous { index } => {
                write!(f, "keys {index} and {} are about 180 degrees apart; the rotation path is ambiguous", index + 1)
            }
            SampleError::UnknownPhaseKind(s) => write!(f, "unknown phase kind: {s}"),
            SampleError::PhaseMismatch(s) => write!(f, "phase event does not match the contact flags: {s}"),
            SampleError::BadEvent(s) => write!(f, "bad event: {s}"),
            SampleError::Shape(s) => write!(f, "shape mismatch: {s}"),
            SampleError::OutOfKeyRange(s) => write!(f, "grid outside the keys: {s}"),
            SampleError::BadSpan(s) => write!(f, "bad strict span: {s}"),
            SampleError::MissingQvel => write!(f, "tangent rule `qvel` needs key velocities (`key_v`)"),
            SampleError::BadRange(s) => write!(f, "bad joint range: {s}"),
            SampleError::BadMeta(s) => write!(f, "bad producer metadata: {s}"),
            SampleError::Core(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for SampleError {}

impl From<CoreError> for SampleError {
    fn from(e: CoreError) -> Self {
        SampleError::Core(e)
    }
}

/// Result alias used across the crate.
pub type Result<T> = std::result::Result<T, SampleError>;
