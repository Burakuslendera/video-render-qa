//! Blender 5.3 keyframe enum table (measured in D0, audited by the D0 Opus review).
//!
//! `KeyframePoints.foreach_set` on `interpolation`, `handle_left_type`, `handle_right_type` and `easing`
//! stores the enum **value** as `uint8`, not the position in the RNA item list. This module owns the one
//! table of identifier and value pairs. The Blender bridge builds the runtime table from
//! `bpy.types.Keyframe.bl_rna.properties[p].enum_items[*].value`, passes it to
//! [`EnumProp::check_runtime_table`] and refuses to run if it differs. Hard-coded list indices are
//! forbidden.
//!
//! Failure modes this module guards against (Blender 5.3.0, Python 3.13.13):
//! - values in 0..255 outside the table are accepted silently and evaluate like a constant curve;
//! - a failed `foreach_set` is not atomic: `TypeError` leaves 255 from the first bad element on;
//! - a length mismatch raises `RuntimeError` and writes nothing.
//!
//! So: validate before writing ([`EnumProp::validate_values`]), read back after writing and compare
//! ([`EnumProp::verify_readback`]), and after any caught exception rewrite the whole array from the
//! known-good source, then fail loudly.

use crate::error::{CoreError, Result};

/// The write order the bridge must follow for one F-curve (`fcurve.update()` recomputes AUTO and
/// AUTO_CLAMPED handles, max delta 1.44 measured, aligns ALIGNED handles at 2.9e-4, and re-sorts
/// unsorted keys; FREE handles survive it unchanged).
pub const WRITE_ORDER: [&str; 6] = [
    "co (sorted)",
    "handle types (FREE when exact handles must survive)",
    "handle coordinates",
    "fcurve.update()",
    "read back and verify co, handles, enum arrays",
    "on any mismatch: rewrite from source, then fail",
];

/// An enum-valued keyframe property.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EnumProp {
    /// `handle_left_type` and `handle_right_type` (the same table).
    HandleType,
    /// `interpolation`.
    Interpolation,
    /// `easing`.
    Easing,
}

const HANDLE: [(&str, u8); 5] = [("FREE", 0), ("AUTO", 1), ("VECTOR", 2), ("ALIGNED", 3), ("AUTO_CLAMPED", 4)];
const INTERP: [(&str, u8); 13] = [
    ("CONSTANT", 0),
    ("LINEAR", 1),
    ("BEZIER", 2),
    ("BACK", 3),
    ("BOUNCE", 4),
    ("CIRC", 5),
    ("CUBIC", 6),
    ("ELASTIC", 7),
    ("EXPO", 8),
    ("QUAD", 9),
    ("QUART", 10),
    ("QUINT", 11),
    ("SINE", 12),
];
const EASING: [(&str, u8); 4] = [("AUTO", 0), ("EASE_IN", 1), ("EASE_OUT", 2), ("EASE_IN_OUT", 3)];

impl EnumProp {
    /// All properties, for iteration in tests and the runtime check.
    pub const ALL: [EnumProp; 3] = [EnumProp::HandleType, EnumProp::Interpolation, EnumProp::Easing];

    /// The compiled `(identifier, value)` table, in value order.
    pub fn table(self) -> &'static [(&'static str, u8)] {
        match self {
            EnumProp::HandleType => &HANDLE,
            EnumProp::Interpolation => &INTERP,
            EnumProp::Easing => &EASING,
        }
    }

    /// Value of an identifier.
    pub fn value_of(self, identifier: &str) -> Result<u8> {
        self.table()
            .iter()
            .find(|(n, _)| *n == identifier)
            .map(|(_, v)| *v)
            .ok_or_else(|| CoreError::Enum(format!("{self:?}: unknown identifier {identifier:?}")))
    }

    /// Identifier of a value; values outside the table are errors.
    pub fn identifier_of(self, value: i64) -> Result<&'static str> {
        self.table()
            .iter()
            .find(|(_, v)| i64::from(*v) == value)
            .map(|(n, _)| *n)
            .ok_or_else(|| CoreError::Enum(format!("{self:?}: value {value} is not in the table")))
    }

    /// Compare the table a running Blender reports (`(identifier, value)` pairs, any order) with the
    /// compiled one. Any missing, extra or re-numbered item is an error naming the item.
    pub fn check_runtime_table(self, runtime: &[(String, i64)]) -> Result<()> {
        let table = self.table();
        for (name, value) in table {
            if runtime.iter().filter(|(n, _)| n == name).count() > 1 {
                return Err(CoreError::Enum(format!("{self:?}: Blender lists {name} more than once")));
            }
            match runtime.iter().find(|(n, _)| n == name) {
                None => return Err(CoreError::Enum(format!("{self:?}: Blender has no item {name}"))),
                Some((_, v)) if *v != i64::from(*value) => {
                    return Err(CoreError::Enum(format!(
                        "{self:?}: {name} is {v} in Blender, {value} in the compiled table"
                    )));
                }
                Some(_) => {}
            }
        }
        if let Some((n, v)) = runtime.iter().find(|(n, _)| !table.iter().any(|(m, _)| m == n)) {
            return Err(CoreError::Enum(format!("{self:?}: Blender has extra item {n} = {v}")));
        }
        Ok(())
    }

    /// Check every value is in the table and return them as a contiguous `u8` array ready for
    /// `foreach_set` (the bridge converts to `int32` or `uint8`). Rejects 255, out-of-table values and
    /// anything outside 0..=255 instead of letting Blender accept them silently.
    pub fn validate_values(self, values: &[i64]) -> Result<Vec<u8>> {
        let mut out = Vec::with_capacity(values.len());
        for (i, v) in values.iter().enumerate() {
            let ok = u8::try_from(*v).ok().filter(|b| self.table().iter().any(|(_, t)| t == b));
            match ok {
                Some(b) => out.push(b),
                None => {
                    return Err(CoreError::Enum(format!("{self:?}: element {i} = {v} is not in the table")));
                }
            }
        }
        Ok(out)
    }

    /// Compare what `foreach_get` returned with what was written. Length mismatch, a value that differs
    /// or a value outside the table (255 after a failed write) is an error naming the first bad index.
    /// The caller must then rewrite the whole array from its source before failing.
    pub fn verify_readback(self, written: &[u8], read_back: &[i64]) -> Result<()> {
        if written.len() != read_back.len() {
            return Err(CoreError::Enum(format!(
                "{self:?}: wrote {} values, read back {}",
                written.len(),
                read_back.len()
            )));
        }
        for (i, (w, r)) in written.iter().zip(read_back).enumerate() {
            if i64::from(*w) != *r {
                return Err(CoreError::Enum(format!("{self:?}: element {i} wrote {w}, read back {r}")));
            }
        }
        Ok(())
    }
}

/// Round an `f64` to the `f32` Blender stores for `co` and handle coordinates (the single place the
/// bridge narrows). Errors on non-finite input and on a magnitude `f32` cannot hold
/// ([`CoreError::Range`]). The rounding error is not reported here; use [`to_blender_f32_checked`] when
/// the caller budgets it.
pub fn to_blender_f32(x: f64) -> Result<f32> {
    to_blender_f32_checked(x).map(|(f, _)| f)
}

/// Like [`to_blender_f32`], and also returns the quantization error `|x - f64::from(f)|` in the units of
/// `x` (exact: both operands are `f64`, and the difference of an `f64` and its nearest `f32` is
/// representable). `verify` records the maximum of this over every written `co` and budgets it in
/// position units (`v_max * dt` for a frame axis), so the error is never left implicit.
pub fn to_blender_f32_checked(x: f64) -> Result<(f32, f64)> {
    if !x.is_finite() {
        return Err(CoreError::NonFinite("keyframe value".into()));
    }
    let f = x as f32;
    if f.is_infinite() {
        return Err(CoreError::Range(format!("{x} does not fit in f32")));
    }
    Ok((f, (x - f64::from(f)).abs()))
}
