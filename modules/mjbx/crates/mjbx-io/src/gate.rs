//! `gate-result/1` documents (`docs/GATE_RESULT.md`): build, validate, verdict, exit code.
//!
//! The exit code follows the repository rule: 0 only for PASS or WARN, 1 for FAIL, NOTM, nothing measured
//! and SKIP-only documents. A non-finite measurement can never become a PASS: [`Gate::measured`] turns it
//! into NOTM.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Map, Value, json};

use crate::error::{IoError, Result, Stage};
use crate::json;

/// The schema string.
pub const SCHEMA: &str = "gate-result/1";

/// Gate status.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    /// Measured and within the rule.
    Pass,
    /// Measured and outside the rule.
    Fail,
    /// Measured, acceptable, worth a look.
    Warn,
    /// Does not apply to this input.
    Skip,
    /// Applies but could not be measured. Never a pass.
    Notm,
    /// Information only.
    Info,
}

impl Status {
    /// The English status string of the schema.
    pub fn as_str(self) -> &'static str {
        match self {
            Status::Pass => "PASS",
            Status::Fail => "FAIL",
            Status::Warn => "WARN",
            Status::Skip => "SKIP",
            Status::Notm => "NOTM",
            Status::Info => "INFO",
        }
    }
}

/// One gate of the document.
#[derive(Clone, Debug, PartialEq)]
pub struct Gate {
    /// `^[A-Z]{1,3}[0-9]{2,3}$`, unique in the document.
    pub id: String,
    /// Short English name.
    pub name: String,
    /// Status.
    pub status: Status,
    /// Measured value (finite numbers only), if any.
    pub value: Option<Value>,
    /// The rule as text.
    pub threshold: Option<String>,
    /// Lesson tag (free text, for example `R7,B12`).
    pub lesson: Option<String>,
    /// Extra data.
    pub detail: Map<String, Value>,
}

impl Gate {
    /// A gate with no value.
    pub fn new(id: &str, name: &str, status: Status) -> Gate {
        Gate {
            id: id.into(),
            name: name.into(),
            status,
            value: None,
            threshold: None,
            lesson: None,
            detail: Map::new(),
        }
    }

    /// Set the rule text.
    pub fn rule(mut self, t: &str) -> Gate {
        self.threshold = Some(t.into());
        self
    }

    /// Set the lesson tag.
    pub fn lesson(mut self, t: &str) -> Gate {
        self.lesson = Some(t.into());
        self
    }

    /// Add one detail entry.
    pub fn with(mut self, k: &str, v: Value) -> Gate {
        self.detail.insert(k.into(), v);
        self
    }

    /// Attach an arbitrary JSON value as the measurement.
    pub fn value(mut self, v: Value) -> Gate {
        self.value = Some(v);
        self
    }

    /// A gate with a numeric measurement. A NaN or infinite value forces `NOTM` (the value is kept as a
    /// string in `detail.non_finite_value`), whatever status was asked for.
    pub fn measured(id: &str, name: &str, status: Status, v: f64) -> Gate {
        if v.is_finite() {
            let mut g = Gate::new(id, name, status);
            g.value = Some(json!(v));
            g
        } else {
            Gate::new(id, name, Status::Notm).with("non_finite_value", Value::String(format!("{v}")))
        }
    }
}

/// A `gate-result/1` document.
#[derive(Clone, Debug, PartialEq)]
pub struct GateDoc {
    /// Tool name.
    pub tool: String,
    /// Tool version.
    pub tool_version: String,
    /// File name to sha256.
    pub inputs: BTreeMap<String, String>,
    /// The gates in order.
    pub gates: Vec<Gate>,
}

impl GateDoc {
    /// Check the document against the schema rules.
    pub fn validate(&self) -> Result<()> {
        let bad = |m: String| IoError::data(Stage::Write, format!("gate-result: {m}"));
        if self.tool.is_empty() || self.tool_version.is_empty() {
            return Err(bad("tool and tool_version must be non-empty".into()));
        }
        let mut seen = BTreeSet::new();
        for g in &self.gates {
            if !valid_id(&g.id) {
                return Err(bad(format!("gate id {:?} does not match ^[A-Z]{{1,3}}[0-9]{{2,3}}$", g.id)));
            }
            if !seen.insert(g.id.as_str()) {
                return Err(bad(format!("duplicate gate id {}", g.id)));
            }
            if g.name.is_empty() || !g.name.is_ascii() {
                return Err(bad(format!("gate {} needs a non-empty ASCII name", g.id)));
            }
            if let Some(v) = &g.value
                && has_non_finite(v)
            {
                return Err(bad(format!("gate {} holds a non-finite value", g.id)));
            }
        }
        for (k, h) in &self.inputs {
            if k.is_empty() || h.is_empty() {
                return Err(bad("inputs need a name and a hash".into()));
            }
        }
        Ok(())
    }

    /// One verdict: FAIL, else NOTM (any NOTM, or nothing measured), else WARN, else PASS.
    pub fn overall(&self) -> Status {
        let has = |s: Status| self.gates.iter().any(|g| g.status == s);
        let measured =
            self.gates.iter().any(|g| matches!(g.status, Status::Pass | Status::Fail | Status::Warn | Status::Notm));
        if has(Status::Fail) {
            Status::Fail
        } else if has(Status::Notm) || !measured {
            Status::Notm
        } else if has(Status::Warn) {
            Status::Warn
        } else {
            Status::Pass
        }
    }

    /// 0 exactly when [`GateDoc::overall`] is PASS or WARN, else 1.
    pub fn exit_code(&self) -> i32 {
        match self.overall() {
            Status::Pass | Status::Warn => 0,
            _ => 1,
        }
    }

    /// The document as JSON. Validates first; the `overall` key is not part of the schema and is not written.
    pub fn to_json(&self) -> Result<Value> {
        self.validate()?;
        let gates: Vec<Value> = self
            .gates
            .iter()
            .map(|g| {
                let mut m = Map::new();
                m.insert("id".into(), json!(g.id));
                m.insert("name".into(), json!(g.name));
                m.insert("status".into(), json!(g.status.as_str()));
                if let Some(v) = &g.value {
                    m.insert("value".into(), v.clone());
                }
                if let Some(t) = &g.threshold {
                    m.insert("threshold".into(), json!(t));
                }
                if let Some(l) = &g.lesson {
                    m.insert("lesson".into(), json!(l));
                }
                if !g.detail.is_empty() {
                    m.insert("detail".into(), Value::Object(g.detail.clone()));
                }
                Value::Object(m)
            })
            .collect();
        let inputs: Map<String, Value> = self.inputs.iter().map(|(k, v)| (k.clone(), json!(v))).collect();
        Ok(json!({"schema": SCHEMA, "tool": self.tool, "tool_version": self.tool_version,
                  "inputs": inputs, "gates": gates}))
    }

    /// The document as deterministic ASCII text.
    pub fn to_text(&self) -> Result<String> {
        Ok(json::dumps(&self.to_json()?))
    }
}

fn has_non_finite(v: &Value) -> bool {
    match v {
        Value::Number(n) => n.as_f64().is_none_or(|x| !x.is_finite()),
        Value::Array(a) => a.iter().any(has_non_finite),
        Value::Object(m) => m.values().any(has_non_finite),
        _ => false,
    }
}

/// `^[A-Z]{1,3}[0-9]{2,3}$`
pub fn valid_id(id: &str) -> bool {
    let b = id.as_bytes();
    let letters = b.iter().take_while(|c| c.is_ascii_uppercase()).count();
    let digits = b.len() - letters;
    (1..=3).contains(&letters) && (2..=3).contains(&digits) && b[letters..].iter().all(|c| c.is_ascii_digit())
}
