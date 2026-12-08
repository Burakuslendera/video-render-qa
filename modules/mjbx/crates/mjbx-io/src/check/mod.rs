//! `mjbx check`: gates X01 to X10 on a clip, its rig and its scene.
//!
//! The rule that shaped this module ("unmeasurable silently passes"): every gate keeps a [`Tally`] of what
//! it compared against what it was asked to cover. A gate that could not compare something (an input is
//! missing, a field is absent) records a gap and ends NOTM, never PASS. The document verdict is derived
//! from the per-gate records in one place ([`GateDoc::overall`]); before it is built, [`finish`] checks that
//! no PASS or WARN record has a gap, and that every requested gate is present exactly once. A violation is
//! an internal error (exit 4), never a verdict.
//!
//! Inputs: the clip (`.npz` and sidecar) and, per gate, optional companions: the MJCF model, the model
//! digest, the scene document, the CoM track, the source record, the `.bin` render copy, the axis-test
//! result. A gate whose companion is not given is NOTM with the reason; `--checks` limits the gates run.

pub mod digest;
mod gates;
pub mod kink;
pub mod mjcf;
pub mod scene;
pub mod xml;

use std::collections::BTreeMap;

use serde_json::{Map, Value, json};

use crate::error::{IoError, Result, Stage};
use crate::gate::{Gate, GateDoc, Status};
use crate::limits::Limits;
use crate::npz::sha256_hex;

/// Tool name written into the document.
pub const TOOL: &str = "mjbx check";
/// Tool version written into the document.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Gate ids, names and lesson tags in order.
pub const GATES: [(&str, &str, &str); 10] = [
    ("X01", "clip range matches the rig range", "R7,A09"),
    ("X02", "clip and source hashes match the sidecar", "R7"),
    ("X03", "model digest matches", "R7,B12"),
    ("X04", "scene range and stance flags match the clip", "R7"),
    ("X05", "qpos0 equals ref and site_world matches the model", "R7,A10"),
    ("X06", "values inside the limits, limits away from the flip", "R7,A17"),
    ("X07", "rotation mode matches the key path", "R7"),
    ("X08", "CoM acceleration kink in flight", "R7,FZ-06"),
    ("X09", "time mapping and frame rate", "R7"),
    ("X10", "synthetic guard, time quantisation, axis test, .bin hash", "R7,R15"),
];

/// Tolerance of range and `qpos0` comparisons, radians: the exporter rounds ranges to 6 decimals
/// (`export_clip.py`), and `physanim.verify` counts range violations with `range_tol = 1e-6`.
// threshold-source: M (export_clip.py 6-decimal rounding and physanim.verify range_tol)
pub const RANGE_TOL: f64 = 1e-6;
/// `site_world` tolerance per frame, millimetres (`physanim.verify.DEFAULT_TOL_MM`).
// threshold-source: M (physanim.verify.DEFAULT_TOL_MM 1 mm site_world tolerance)
pub const SITE_TOL_MM: f64 = 1.0;
/// A limit this close to a half turn from `qpos0` flips in Blender's display (AKTARIM, gate G6).
// threshold-source: M (Blender half-turn display flip guard margin, gate G6)
pub const FLIP_MARGIN: f64 = 0.1;
/// The axis test passes up to this many pixels (`frame_metrics.py axis`).
// threshold-source: S (provisional, agent-set 2026-12-06, pending owner label; 1 px axis pass bound mirrored from the external frame metrics script)
pub const AXIS_TOL_PX: f64 = 1.0;

/// A named file given to the check.
pub struct NamedBytes<'a> {
    /// File name recorded in `inputs`.
    pub name: &'a str,
    /// The bytes.
    pub bytes: &'a [u8],
}

/// What `check` is given. Everything but the clip is optional; a gate that needs a missing input is NOTM.
#[derive(Default)]
pub struct CheckInput<'a> {
    /// The `.npz`.
    pub npz: Option<NamedBytes<'a>>,
    /// The sidecar.
    pub sidecar: Option<NamedBytes<'a>>,
    /// MJCF model text.
    pub model: Option<NamedBytes<'a>>,
    /// A full `physanim-model-digest` JSON document.
    pub model_digest: Option<NamedBytes<'a>>,
    /// Only the digest hash (64 hex), when the full digest is not at hand.
    pub model_digest_hash: Option<&'a str>,
    /// The `mjbx-scene/1` document.
    pub scene: Option<NamedBytes<'a>>,
    /// CoM track on the 600 Hz grid, a `.npy` of shape (n, 3), float64.
    pub com: Option<NamedBytes<'a>>,
    /// The source record the clip was made from (`rec.npz`).
    pub source: Option<NamedBytes<'a>>,
    /// The `.bin` render copy.
    pub bin: Option<NamedBytes<'a>>,
    /// The JSON beside the `.bin`.
    pub bin_json: Option<NamedBytes<'a>>,
    /// The result of `frame_metrics.py axis`.
    pub axis_test: Option<NamedBytes<'a>>,
    /// The frame the scene starts at, as the person who applied the clip says it (`--scene-frame-start`). A clip made by
    /// the Blender exporter says it in the sidecar (`scene_frame_start`); a sim clip applied to Blender has no such key
    /// (the apply-time start is not recorded in the clip), so X04 would not compare the scene start at all. When both
    /// are present they must agree (else X04 FAIL); the number is a claim compared with the scene's own `frame_start`,
    /// it unlocks nothing else (stance flags stay NOTM).
    pub scene_frame_start: Option<i64>,
    /// A synthetic clip is a WARN instead of a FAIL.
    pub allow_synthetic: bool,
    /// Gates to run, by id; empty means all ten.
    pub checks: Vec<String>,
}

/// What one gate compared: the extent it was asked to cover and the part it covered.
#[derive(Debug, Default)]
pub struct Tally {
    pub(crate) compared: u64,
    pub(crate) total: u64,
    pub(crate) fails: Vec<String>,
    pub(crate) gaps: Vec<String>,
    pub(crate) warns: Vec<String>,
    pub(crate) worst: Option<f64>,
    pub(crate) threshold: String,
    pub(crate) detail: Map<String, Value>,
}

impl Tally {
    /// A tally with the rule text of the gate.
    pub fn new(threshold: &str) -> Tally {
        Tally { threshold: threshold.into(), ..Tally::default() }
    }
    /// `n` units compared and within the rule.
    pub fn ok(&mut self, n: u64) {
        self.total += n;
        self.compared += n;
    }
    /// `n` units compared and outside the rule.
    pub fn fail(&mut self, n: u64, why: impl Into<String>) {
        self.total += n;
        self.compared += n;
        self.fails.push(why.into());
    }
    /// `n` units that should have been compared and were not.
    pub fn gap(&mut self, n: u64, why: impl Into<String>) {
        self.total += n;
        self.gaps.push(why.into());
    }
    /// `n` units compared, acceptable, worth a look.
    pub fn warn(&mut self, n: u64, why: impl Into<String>) {
        self.total += n;
        self.compared += n;
        self.warns.push(why.into());
    }
    /// Keep the largest measured value.
    pub fn value(&mut self, v: f64) {
        if v.is_finite() {
            self.worst = Some(self.worst.map_or(v, |w| w.max(v)));
        }
    }
    /// One detail entry.
    pub fn note(&mut self, k: &str, v: Value) {
        self.detail.insert(k.into(), v);
    }
}

/// One finished gate.
#[derive(Debug)]
pub struct Record {
    pub(crate) id: &'static str,
    pub(crate) name: &'static str,
    pub(crate) lesson: &'static str,
    pub(crate) status: Status,
    pub(crate) compared: u64,
    pub(crate) total: u64,
    pub(crate) gate: Gate,
}

/// Close a tally: FAIL if anything failed, else NOTM if anything was not compared, else SKIP if there was
/// nothing to compare, else WARN or PASS.
pub(crate) fn close(id: &'static str, mut t: Tally) -> Record {
    let (name, lesson) = GATES.iter().find(|g| g.0 == id).map_or(("", ""), |g| (g.1, g.2));
    let status = if !t.fails.is_empty() {
        Status::Fail
    } else if !t.gaps.is_empty() {
        Status::Notm
    } else if t.total == 0 {
        Status::Skip
    } else if !t.warns.is_empty() {
        Status::Warn
    } else {
        Status::Pass
    };
    let mut g = Gate::new(id, name, status).rule(&t.threshold).lesson(lesson);
    if let Some(v) = t.worst {
        g.value = Some(json!(v));
    }
    t.detail.insert("coverage".into(), json!({"compared": t.compared, "total": t.total}));
    for (k, l) in [("failed", &t.fails), ("not_measured", &t.gaps), ("warnings", &t.warns)] {
        if !l.is_empty() {
            t.detail.insert(k.into(), json!(l));
        }
    }
    g.detail = t.detail;
    Record { id, name, lesson, status, compared: t.compared, total: t.total, gate: g }
}

/// The invariant before the verdict, and the document. A PASS or WARN record must have compared its whole
/// extent; a SKIP record must have had nothing to compare; every requested gate appears once, in order.
pub(crate) fn finish(
    inputs: BTreeMap<String, String>,
    records: Vec<Record>,
    requested: &[&'static str],
) -> Result<GateDoc> {
    let bug = |m: String| IoError::internal(Stage::Write, format!("check: {m}"));
    let ids: Vec<&str> = records.iter().map(|r| r.id).collect();
    if ids != requested {
        return Err(bug(format!("records {ids:?} differ from the requested gates {requested:?}")));
    }
    for r in &records {
        if r.compared > r.total {
            return Err(bug(format!("{} compared {} of {}", r.id, r.compared, r.total)));
        }
        let bad = match r.status {
            Status::Pass | Status::Warn => r.compared != r.total || r.total == 0,
            Status::Skip => r.compared != 0 || r.total != 0,
            _ => false,
        };
        if bad {
            return Err(bug(format!(
                "{} is {} with coverage {} of {}: a passing gate must be measured over its full extent",
                r.id,
                r.status.as_str(),
                r.compared,
                r.total
            )));
        }
        if r.gate.status != r.status || r.gate.id != r.id || r.name.is_empty() || r.lesson.is_empty() {
            return Err(bug(format!("{} record and gate disagree", r.id)));
        }
    }
    Ok(GateDoc {
        tool: TOOL.into(),
        tool_version: VERSION.into(),
        inputs,
        gates: records.into_iter().map(|r| r.gate).collect(),
    })
}

/// Which gates run: the ids asked for (all when none), each known and listed once.
pub fn requested(list: &[String]) -> Result<Vec<&'static str>> {
    if list.is_empty() {
        return Ok(GATES.iter().map(|g| g.0).collect());
    }
    let mut out: Vec<&'static str> = Vec::new();
    for s in list {
        let Some(g) = GATES.iter().find(|g| g.0 == s) else {
            return Err(IoError::data(Stage::Structure, format!("unknown gate {s:?}; gates are X01 to X10")));
        };
        if out.contains(&g.0) {
            return Err(IoError::data(Stage::Structure, format!("gate {s} requested twice")));
        }
        out.push(g.0);
    }
    out.sort_unstable();
    Ok(out)
}

/// Run the requested gates. Malformed or unsupported input is an error; input that is absent is a gap in
/// the gate that needs it.
pub fn check(inp: &CheckInput<'_>, limits: &Limits) -> Result<GateDoc> {
    let req = requested(&inp.checks)?;
    let ctx = gates::Ctx::build(inp, limits)?;
    let mut inputs = BTreeMap::new();
    for (role, f) in [
        ("npz", &inp.npz),
        ("sidecar", &inp.sidecar),
        ("model", &inp.model),
        ("model_digest", &inp.model_digest),
        ("scene", &inp.scene),
        ("com", &inp.com),
        ("source", &inp.source),
        ("bin", &inp.bin),
        ("bin_json", &inp.bin_json),
        ("axis_test", &inp.axis_test),
    ] {
        if let Some(f) = f {
            let key = if inputs.contains_key(f.name) { format!("{role}/{}", f.name) } else { f.name.to_string() };
            inputs.insert(key, sha256_hex(f.bytes));
        }
    }
    let records = req.iter().map(|id| gates::run_gate(id, &ctx)).collect::<Vec<_>>();
    finish(inputs, records, &req)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rec(id: &'static str, status: Status, compared: u64, total: u64) -> Record {
        let (name, lesson) = GATES.iter().find(|g| g.0 == id).map_or(("", ""), |g| (g.1, g.2));
        Record { id, name, lesson, status, compared, total, gate: Gate::new(id, name, status) }
    }

    #[test]
    fn tally_status_rules() {
        let mut t = Tally::new("r");
        t.ok(3);
        assert_eq!(close("X01", t).status, Status::Pass);
        let mut t = Tally::new("r");
        t.ok(3);
        t.gap(1, "x");
        assert_eq!(close("X01", t).status, Status::Notm);
        let mut t = Tally::new("r");
        t.gap(1, "x");
        t.fail(1, "y");
        assert_eq!(close("X01", t).status, Status::Fail);
        assert_eq!(close("X01", Tally::new("r")).status, Status::Skip);
        let mut t = Tally::new("r");
        t.warn(2, "w");
        assert_eq!(close("X01", t).status, Status::Warn);
        // a warning never hides a gap: what was not compared is NOTM, whatever else was found
        let mut t = Tally::new("r");
        t.warn(2, "w");
        t.gap(1, "g");
        assert_eq!(close("X01", t).status, Status::Notm);
        let mut t = Tally::new("r");
        t.warn(2, "w");
        t.fail(1, "f");
        assert_eq!(close("X01", t).status, Status::Fail);
    }

    #[test]
    fn a_passing_record_with_a_gap_is_an_internal_error() {
        let e = finish(BTreeMap::new(), vec![rec("X01", Status::Pass, 2, 3)], &["X01"]).unwrap_err();
        assert_eq!(e.class, crate::error::Class::Internal);
        assert_eq!(e.exit_code(), 4);
        let e = finish(BTreeMap::new(), vec![rec("X01", Status::Warn, 0, 0)], &["X01"]).unwrap_err();
        assert_eq!(e.class, crate::error::Class::Internal);
        let e = finish(BTreeMap::new(), vec![rec("X01", Status::Skip, 1, 2)], &["X01"]).unwrap_err();
        assert_eq!(e.class, crate::error::Class::Internal);
        let e = finish(BTreeMap::new(), vec![rec("X01", Status::Notm, 5, 3)], &["X01"]).unwrap_err();
        assert_eq!(e.class, crate::error::Class::Internal, "compared more than the extent");
        assert!(finish(BTreeMap::new(), vec![rec("X01", Status::Pass, 3, 3)], &["X01"]).is_ok());
        assert!(finish(BTreeMap::new(), vec![rec("X01", Status::Notm, 0, 3)], &["X01"]).is_ok());
        assert!(finish(BTreeMap::new(), vec![rec("X01", Status::Skip, 0, 0)], &["X01"]).is_ok());
    }

    #[test]
    fn every_requested_gate_must_be_present() {
        let e = finish(BTreeMap::new(), vec![rec("X01", Status::Pass, 1, 1)], &["X01", "X02"]).unwrap_err();
        assert_eq!(e.class, crate::error::Class::Internal);
        let e = finish(BTreeMap::new(), vec![rec("X02", Status::Pass, 1, 1)], &["X01"]).unwrap_err();
        assert_eq!(e.class, crate::error::Class::Internal);
    }

    #[test]
    fn requested_gates_are_validated() {
        assert_eq!(requested(&[]).unwrap().len(), 10);
        assert_eq!(requested(&["X03".into(), "X01".into()]).unwrap(), vec!["X01", "X03"]);
        assert!(requested(&["X11".into()]).is_err());
        assert!(requested(&["X01".into(), "X01".into()]).is_err());
        assert!(requested(&["x01".into()]).is_err());
    }
}
