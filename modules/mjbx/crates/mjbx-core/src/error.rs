//! Error type shared by the core modules. No panics on bad input: every check returns one of these.

use std::fmt;

/// Everything `mjbx-core` can refuse. Messages carry the index or field that failed.
#[derive(Debug, Clone, PartialEq)]
pub enum CoreError {
    /// A NaN or infinity where a finite number is required.
    NonFinite(String),
    /// A zero-length or otherwise unusable quaternion (cannot be normalised).
    DegenerateQuat(String),
    /// Two arrays that must agree in length do not.
    LengthMismatch(String),
    /// An empty input where at least one sample is required.
    Empty(String),
    /// The hemisphere rule is violated at this sample index.
    Hemisphere {
        /// Sample index that breaks the rule (0 means the sample-0 `w >= 0` rule).
        index: usize,
    },
    /// A frame rate that is not a positive rational, or does not map to a known one.
    BadFps(String),
    /// A time or tick value outside the range the contract can represent.
    TimeRange(String),
    /// A value that a narrower numeric type cannot hold (a magnitude above `f32::MAX`). Not a time problem.
    Range(String),
    /// A schema problem: wrong format string, unsupported revision, bad field.
    Schema(String),
    /// A Blender enum table problem (value outside the table, mismatch after write).
    Enum(String),
}

impl fmt::Display for CoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CoreError::NonFinite(s) => write!(f, "non-finite value: {s}"),
            CoreError::DegenerateQuat(s) => write!(f, "degenerate quaternion: {s}"),
            CoreError::LengthMismatch(s) => write!(f, "length mismatch: {s}"),
            CoreError::Empty(s) => write!(f, "empty input: {s}"),
            CoreError::Hemisphere { index } => write!(f, "hemisphere rule violated at sample {index}"),
            CoreError::BadFps(s) => write!(f, "bad frame rate: {s}"),
            CoreError::TimeRange(s) => write!(f, "time out of range: {s}"),
            CoreError::Range(s) => write!(f, "value out of range: {s}"),
            CoreError::Schema(s) => write!(f, "schema error: {s}"),
            CoreError::Enum(s) => write!(f, "enum error: {s}"),
        }
    }
}

impl std::error::Error for CoreError {}

/// Result alias used across the crate.
pub type Result<T> = std::result::Result<T, CoreError>;
