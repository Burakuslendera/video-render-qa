//! `physanim-model-digest` documents (package C4, `physanim.model`): the hash and the tolerance compare.
//!
//! `digest_hash` is recomputed here from the full digest, never taken from a file on trust; the bytes
//! hashed are exactly those of `physanim.model.digest_hash`. `compare` is `compare_digests`: an element
//! differs when `|d| > atol + rtol * max(|x|, |y|)`.

use std::collections::BTreeMap;

use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::error::Stage;
use crate::json;

/// Digest format string.
pub const FORMAT: &str = "physanim-model-digest";
/// Absolute tolerance of the compare.
// threshold-source: M (physanim.model.compare_digests float64 absolute tolerance)
pub const ATOL: f64 = 1e-12;
/// Relative tolerance of the compare.
// threshold-source: M (physanim.model.compare_digests float64 relative tolerance)
pub const RTOL: f64 = 1e-9;
const QUAT_FIELDS: [&str; 4] = ["body_iquat", "body_quat", "geom_quat", "site_quat"];

/// An array of a digest: shape and row-major values.
#[derive(Clone, Debug, PartialEq)]
pub struct Arr {
    shape: Vec<usize>,
    data: Vec<f64>,
}

/// A full digest.
#[derive(Clone, Debug, PartialEq)]
pub struct Digest3 {
    rev: i64,
    floats: BTreeMap<String, Arr>,
    exact: BTreeMap<String, Arr>,
    names: BTreeMap<String, Vec<String>>,
}

const KEYS: [&str; 6] = ["format", "rev", "mujoco", "floats", "exact", "names"];

fn arr_of(key: &str, v: &Value, ints: bool) -> Result<Arr, String> {
    let o = v.as_object().ok_or_else(|| format!("{key}: expected an object with shape and data"))?;
    if o.keys().any(|k| k != "shape" && k != "data") {
        return Err(format!("{key}: unknown key besides shape and data"));
    }
    let shape: Vec<usize> = o
        .get("shape")
        .and_then(Value::as_array)
        .ok_or_else(|| format!("{key}: shape missing"))?
        .iter()
        .map(|d| d.as_u64().map(|x| x as usize).ok_or_else(|| format!("{key}: bad shape entry")))
        .collect::<Result<_, _>>()?;
    let data: Vec<f64> = o
        .get("data")
        .and_then(Value::as_array)
        .ok_or_else(|| format!("{key}: data missing"))?
        .iter()
        .map(|x| match (ints, x.as_i64(), x.as_f64()) {
            (true, Some(i), _) => Ok(i as f64),
            (true, None, _) => Err(format!("{key}: not an integer")),
            (false, _, Some(f)) => Ok(f),
            _ => Err(format!("{key}: not a number")),
        })
        .collect::<Result<_, _>>()?;
    // checked: a hostile shape such as [2^32, 2^32] must not wrap to 0 and match an empty data list
    let want: usize = shape
        .iter()
        .try_fold(1usize, |a, &d| a.checked_mul(d))
        .ok_or_else(|| format!("{key}: shape {shape:?} overflows"))?;
    if want != data.len() {
        return Err(format!("{key}: shape {shape:?} needs {want} values, found {}", data.len()));
    }
    Ok(Arr { shape, data })
}

impl Digest3 {
    /// Parse a full digest document (strict JSON: no `NaN` tokens, no duplicate keys, no unknown keys).
    pub fn parse(text: &str) -> Result<Digest3, String> {
        let v = json::parse_strict(text, Stage::Structure).map_err(|e| e.msg)?;
        let o = v.as_object().ok_or("a digest is a JSON object")?;
        if let Some(k) = o.keys().find(|k| !KEYS.contains(&k.as_str())) {
            return Err(format!("unknown digest key {k:?}"));
        }
        if o.get("format").and_then(Value::as_str) != Some(FORMAT) {
            return Err(format!("not a {FORMAT} document"));
        }
        let rev = o.get("rev").and_then(Value::as_i64).ok_or("rev must be an integer")?;
        let group = |name: &str, ints: bool| -> Result<BTreeMap<String, Arr>, String> {
            o.get(name)
                .and_then(Value::as_object)
                .ok_or_else(|| format!("{name} missing"))?
                .iter()
                .map(|(k, v)| Ok((k.clone(), arr_of(k, v, ints)?)))
                .collect()
        };
        let names = o
            .get("names")
            .and_then(Value::as_object)
            .ok_or("names missing")?
            .iter()
            .map(|(k, v)| {
                let l = v
                    .as_array()
                    .ok_or_else(|| format!("names.{k} is not a list"))?
                    .iter()
                    .map(|s| s.as_str().map(str::to_string).ok_or_else(|| format!("names.{k}: not a string")))
                    .collect::<Result<Vec<_>, _>>()?;
                Ok((k.clone(), l))
            })
            .collect::<Result<BTreeMap<_, _>, String>>()?;
        Ok(Digest3 { rev, floats: group("floats", false)?, exact: group("exact", true)?, names })
    }

    /// `physanim.model.digest_hash` of this digest.
    pub fn hash(&self) -> String {
        let mut h = Sha256::new();
        h.update(format!("{FORMAT}/{}", self.rev).as_bytes());
        for (kind, list) in &self.names {
            h.update(format!("{kind}\u{1f}{}\u{1e}", list.join("\u{1f}")).as_bytes());
        }
        let shape_repr = |s: &[usize]| match s {
            [] => "()".to_string(),
            [d] => format!("({d},)"),
            _ => format!("({})", s.iter().map(usize::to_string).collect::<Vec<_>>().join(", ")),
        };
        for (f, a) in &self.exact {
            h.update(f.as_bytes());
            h.update(shape_repr(&a.shape).as_bytes());
            for x in &a.data {
                h.update((*x as i64).to_le_bytes());
            }
        }
        for (f, a) in &self.floats {
            h.update(f.as_bytes());
            h.update(shape_repr(&a.shape).as_bytes());
            for x in &a.data {
                h.update((x + 0.0).to_le_bytes());
            }
        }
        let d = h.finalize();
        d.iter().map(|b| format!("{b:02x}")).collect()
    }

    /// `compare_digests`: the list of failures, empty when the digests agree within tolerance.
    pub fn compare(&self, other: &Digest3) -> Vec<String> {
        let mut fails = Vec::new();
        if self.rev != other.rev {
            fails.push(format!("rev: digest rev {} vs {}", self.rev, other.rev));
        }
        let kinds: std::collections::BTreeSet<&String> = self.names.keys().chain(other.names.keys()).collect();
        for k in kinds {
            match (self.names.get(k), other.names.get(k)) {
                (Some(a), Some(b)) if a == b => {}
                (Some(_), Some(_)) => fails.push(format!("names_{k}: names or count differ")),
                _ => fails.push(format!("names_{k}: present in only one digest")),
            }
        }
        for (group, a, b) in [("exact", &self.exact, &other.exact), ("floats", &self.floats, &other.floats)] {
            let keys: std::collections::BTreeSet<&String> = a.keys().chain(b.keys()).collect();
            for f in keys {
                let (Some(x), Some(y)) = (a.get(f), b.get(f)) else {
                    fails
                        .push(format!("{f}: missing in {} digest", if a.contains_key(f) { "second" } else { "first" }));
                    continue;
                };
                if x.shape != y.shape {
                    fails.push(format!("{f}: shape {:?} vs {:?}", x.shape, y.shape));
                } else if group == "exact" {
                    if x.data != y.data {
                        fails.push(format!("{f}: integer field differs"));
                    }
                } else if x.data.iter().chain(&y.data).any(|v| !v.is_finite()) {
                    fails.push(format!("{f}: non-finite values"));
                } else {
                    let mut yd = y.data.clone();
                    if QUAT_FIELDS.contains(&f.as_str()) && !x.data.is_empty() {
                        for (xr, yr) in x.data.chunks(4).zip(yd.chunks_mut(4)) {
                            let dot: f64 = xr.iter().zip(yr.iter()).map(|(p, q)| p * q).sum();
                            if dot < 0.0 {
                                yr.iter_mut().for_each(|v| *v = -*v);
                            }
                        }
                    }
                    let worst = x.data.iter().zip(&yd).map(|(p, q)| (p - q).abs()).fold(0.0f64, f64::max);
                    let bad = x.data.iter().zip(&yd).any(|(p, q)| (p - q).abs() > ATOL + RTOL * p.abs().max(q.abs()));
                    if bad {
                        fails.push(format!("{f}: max|delta|={worst:.3e} exceeds {ATOL:.0e} + {RTOL:.0e}*|x|"));
                    }
                }
            }
        }
        fails
    }
}

/// True when `s` is 64 lowercase hex characters.
pub fn is_hash(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}
