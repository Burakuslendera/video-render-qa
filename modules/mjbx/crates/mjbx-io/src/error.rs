//! Error type of the file layer. Every failure names the stage it happened in, so `verify` can say which
//! gate failed and which gates were never reached.

use std::fmt;

use mjbx_core::CoreError;

/// The stage of reading a clip, in the order the reader runs them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Stage {
    /// Opening the file and reading the zip container and every `.npy` entry.
    Container,
    /// Parsing the JSON sidecar (syntax, `format`, `rev`).
    Sidecar,
    /// Required arrays: names, dtypes, shapes.
    Structure,
    /// The clip rules of the revision (`Clip::validate` plus the io-level rules).
    Rules,
    /// Sidecar values against the arrays (fps, frames, contact_frame).
    Cross,
    /// Optional arrays (`qpos`, `site_world`, `joint_names`) and carried extras.
    Optional,
    /// Writing.
    Write,
}

/// What kind of failure it is. Decides the process exit code.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class {
    /// The operating system refused (missing file, permission, disk).
    Io,
    /// The content is malformed, truncated, unknown or breaks a rule.
    Data,
    /// A size limit was hit (decompression bomb guard, entry count, file size).
    Limit,
    /// Valid-looking input that this version does not support (dtype, npy version, rev).
    Unsupported,
    /// A broken invariant of this program (a bug), never caused by the input alone.
    Internal,
}

/// A failure of the file layer.
#[derive(Clone, Debug, PartialEq)]
pub struct IoError {
    /// Stage of the reader or writer.
    pub stage: Stage,
    /// Failure class.
    pub class: Class,
    /// Human-readable message with the field or index that failed.
    pub msg: String,
}

/// Result alias of this crate.
pub type Result<T> = std::result::Result<T, IoError>;

impl IoError {
    /// A malformed or rule-breaking input.
    pub fn data(stage: Stage, msg: impl Into<String>) -> IoError {
        IoError { stage, class: Class::Data, msg: msg.into() }
    }
    /// An OS-level failure.
    pub fn io(stage: Stage, msg: impl Into<String>) -> IoError {
        IoError { stage, class: Class::Io, msg: msg.into() }
    }
    /// A size limit.
    pub fn limit(stage: Stage, msg: impl Into<String>) -> IoError {
        IoError { stage, class: Class::Limit, msg: msg.into() }
    }
    /// Input that is not supported by this version.
    pub fn unsupported(stage: Stage, msg: impl Into<String>) -> IoError {
        IoError { stage, class: Class::Unsupported, msg: msg.into() }
    }
    /// A broken invariant of this program.
    pub fn internal(stage: Stage, msg: impl Into<String>) -> IoError {
        IoError { stage, class: Class::Internal, msg: msg.into() }
    }
    /// A core-crate error seen at `stage`.
    pub fn core(stage: Stage, e: CoreError) -> IoError {
        IoError { stage, class: Class::Data, msg: e.to_string() }
    }
    /// Process exit code of this failure: 3 for an OS-level failure, 1 for everything the input caused.
    pub fn exit_code(&self) -> i32 {
        match self.class {
            Class::Io => 3,
            Class::Internal => 4,
            _ => 1,
        }
    }
}

impl fmt::Display for IoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let class = match self.class {
            Class::Io => "io",
            Class::Data => "data",
            Class::Limit => "limit",
            Class::Unsupported => "unsupported",
            Class::Internal => "internal",
        };
        write!(f, "{class} error at {:?}: {}", self.stage, self.msg)
    }
}

impl std::error::Error for IoError {}
