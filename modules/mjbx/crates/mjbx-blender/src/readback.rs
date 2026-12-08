//! `verify-apply`: compare what Blender holds after the write with the plan.
//!
//! The glue reads the curves back (`foreach_get`) into `readback.npz` and describes the scene in
//! `readback.json` (`mjbx-blender-readback/1`). Nothing is compared in Python. Every gate records
//! `compared` and `total`: a group that compared fewer items than it should is a `FAIL`, a group with no
//! items to compare is `NOTM`, never `PASS`.

use std::collections::BTreeMap;

use mjbx_core::blender_enum::EnumProp;
use mjbx_io::error::{IoError, Result, Stage};
use mjbx_io::gate::{Gate, GateDoc, Status};
use mjbx_io::json;
use mjbx_io::npy::NpyArray;
use serde::Deserialize;
use serde_json::{Value, json};

use crate::plan::{Marker, Plan, SceneSpec};

/// `max` that keeps a NaN: `f64::max` returns the other operand, which would let a NaN read back as "no difference".
pub fn nan_max(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() { f64::NAN } else { a.max(b) }
}

/// Schema string of `readback.json`.
pub const READBACK_SCHEMA: &str = "mjbx-blender-readback/1";
/// Frame quantisation above this fraction of a 600 Hz tick is a `WARN`.
// threshold-source: S (provisional, agent-set 2026-12-06, pending owner label; 10 percent of a 600 Hz tick warning threshold for W09 float32 frame quantisation)
pub const FRAME_WARN_TICK_FRACTION: f64 = 0.1;

/// Scene settings as Blender reports them (`fps_base` is `float32` there).
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SceneRead {
    /// `render.fps`.
    pub fps: u32,
    /// `render.fps_base`, read back.
    pub fps_base: f64,
    /// `frame_start`.
    pub frame_start: i64,
    /// `frame_end`.
    pub frame_end: i64,
}

/// One curve as found in the file.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CurveRead {
    /// Data path.
    pub path: String,
    /// Array index.
    pub index: u32,
    /// Number of keys.
    pub n_keys: usize,
}

/// `readback.json`.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Readback {
    /// Must be [`READBACK_SCHEMA`].
    pub schema: String,
    /// Blender version string.
    pub blender: String,
    /// `interpolation`, `handle_type`, `easing`: the `(identifier, value)` pairs Blender reports.
    pub enum_tables: BTreeMap<String, Vec<(String, i64)>>,
    /// Scene settings after the write.
    pub scene: SceneRead,
    /// Curves found, in file order (array names are `c<position>_co` and `c<position>_interp`).
    pub curves: Vec<CurveRead>,
    /// Timeline markers after the write.
    pub markers: Vec<Marker>,
    /// Seconds the F-curve write took (`null` when not timed).
    pub write_seconds: Option<f64>,
    /// The write order the glue followed.
    pub write_order: Vec<String>,
}

fn rules(msg: impl Into<String>) -> IoError {
    IoError::data(Stage::Rules, msg)
}

pub(crate) fn read_f32s(a: &NpyArray, what: &str) -> Result<Vec<f32>> {
    if a.descr != "<f4" {
        return Err(rules(format!("{what}: dtype {}, expected <f4", a.descr)));
    }
    Ok(a.data.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect())
}

pub(crate) fn read_u8s(a: &NpyArray, what: &str) -> Result<Vec<i64>> {
    if a.descr != "|u1" {
        return Err(rules(format!("{what}: dtype {}, expected |u1", a.descr)));
    }
    Ok(a.data.iter().map(|&b| i64::from(b)).collect())
}

/// Parse `readback.json` strictly.
pub fn parse_readback(text: &str) -> Result<Readback> {
    json::parse_strict(text, Stage::Sidecar)?;
    let r: Readback = serde_json::from_str(text).map_err(|e| rules(format!("readback.json: {e}")))?;
    if r.schema != READBACK_SCHEMA {
        return Err(rules(format!("readback schema {:?}, expected {READBACK_SCHEMA:?}", r.schema)));
    }
    Ok(r)
}

fn status_of(ok: bool) -> Status {
    if ok { Status::Pass } else { Status::Fail }
}

pub(crate) fn gate_enum_tables(rb: &Readback) -> Gate {
    let mut table_errors = Vec::new();
    let mut tables_checked = 0usize;
    for (key, prop) in [
        ("interpolation", EnumProp::Interpolation),
        ("handle_type", EnumProp::HandleType),
        ("easing", EnumProp::Easing),
    ] {
        match rb.enum_tables.get(key) {
            None => table_errors.push(format!("{key}: not reported")),
            Some(t) => {
                tables_checked += 1;
                if let Err(e) = prop.check_runtime_table(t) {
                    table_errors.push(e.to_string());
                }
            }
        }
    }

    Gate::new(
        "W06",
        "enum tables equal the compiled table",
        if tables_checked == 0 { Status::Notm } else { status_of(table_errors.is_empty()) },
    )
    .rule("the table Blender reports at run time equals mjbx-core::blender_enum")
    .with("compared", json!(tables_checked))
    .with("total", json!(3))
    .with("errors", json!(table_errors))
}

pub(crate) fn gate_scene(plan: &SceneSpec, rb: &Readback) -> Gate {
    let s: &SceneSpec = plan;
    let base32_ok = (rb.scene.fps_base as f32) == (s.fps_base as f32);
    let scene_diffs: Vec<&str> = [
        ("fps", rb.scene.fps == s.fps),
        ("fps_base", base32_ok),
        ("frame_start", rb.scene.frame_start == s.frame_start),
        ("frame_end", rb.scene.frame_end == s.frame_end),
    ]
    .iter()
    .filter(|(_, ok)| !ok)
    .map(|(n, _)| *n)
    .collect();

    Gate::new("W07", "scene rate and range", status_of(scene_diffs.is_empty()))
        .rule("fps, fps_base (as float32), frame_start and frame_end equal the plan")
        .with("compared", json!(4))
        .with("total", json!(4))
        .with("differs", json!(scene_diffs))
}

pub(crate) fn gate_markers(plan_markers: &[Marker], rb: &Readback) -> Gate {
    let mut want: Vec<(&str, i64)> = plan_markers.iter().map(|m| (m.name.as_str(), m.frame)).collect();
    let mut have: Vec<(&str, i64)> = rb.markers.iter().map(|m| (m.name.as_str(), m.frame)).collect();
    want.sort_unstable();
    have.sort_unstable();
    if want.is_empty() && have.is_empty() {
        Gate::new("W08", "timeline markers", Status::Skip)
            .rule("every planned marker exists at its frame")
            .with("reason", json!("the plan has no markers"))
    } else {
        Gate::new("W08", "timeline markers", status_of(want == have))
            .rule("the markers in Blender equal the planned ones (name and frame)")
            .with("compared", json!(want.iter().filter(|w| have.contains(w)).count()))
            .with("total", json!(want.len()))
    }
}

pub(crate) fn gate_write_order(rb: &Readback) -> Gate {
    let want_order = ["co", "interpolation", "handle_types", "handles", "update", "readback"];

    Gate::new("W10", "write order", if rb.write_order == want_order { Status::Info } else { Status::Fail })
            .rule("self-attested by the writer, not measured: a different order FAILs, the expected one is INFO.                    Expected: co, interpolation, handle types, handle coordinates, update(), read back (the handle                    steps do not run for LINEAR curves)")
            .with("reported", json!(rb.write_order))
}

/// Compare. `inputs` maps file names to sha256 for the document.
pub fn verify_apply(
    plan: &Plan,
    rb: &Readback,
    arrays: &BTreeMap<String, NpyArray>,
    inputs: BTreeMap<String, String>,
) -> Result<GateDoc> {
    let nc = plan.curves.len();
    let n = plan.frames.len();
    let mut gates = Vec::new();

    // W01 curves present, in plan order
    let found = plan.curves.iter().zip(&rb.curves).filter(|(p, r)| p.path == r.path && p.index == r.index).count();
    let extra = rb.curves.len().saturating_sub(nc);
    gates.push(
        Gate::new("W01", "curves present in plan order", status_of(found == nc && rb.curves.len() == nc))
            .rule("every planned curve exists once, in plan order, and Blender has no other curve")
            .with("compared", json!(found))
            .with("total", json!(nc))
            .with("extra_curves", json!(extra)),
    );

    // W02 key counts
    let counts_ok = plan.curves.iter().zip(&rb.curves).filter(|(_, r)| r.n_keys == n).count();
    gates.push(
        Gate::new("W02", "key count survives update()", status_of(counts_ok == nc && rb.curves.len() == nc))
            .rule("update() may sort but must not delete or merge keys: every curve holds the planned key count")
            .with("compared", json!(counts_ok))
            .with("total", json!(nc))
            .with("planned_keys", json!(n)),
    );

    // W03 / W04 / W05 per-key comparison, only for curves W01 and W02 accepted
    let mut cmp_frames = 0usize;
    let mut cmp_values = 0usize;
    let mut cmp_enum = 0usize;
    let mut max_df = 0.0f64;
    let mut max_dv = 0.0f64;
    let mut bad_enum = 0usize;
    let mut missing = Vec::new();
    for (c, (p, r)) in plan.curves.iter().zip(&rb.curves).enumerate() {
        if p.path != r.path || p.index != r.index || r.n_keys != n {
            continue;
        }
        let (Some(co), Some(ip)) = (arrays.get(&format!("c{c}_co")), arrays.get(&format!("c{c}_interp"))) else {
            missing.push(c);
            continue;
        };
        let co = read_f32s(co, &format!("c{c}_co"))?;
        let ip = read_u8s(ip, &format!("c{c}_interp"))?;
        if co.len() != 2 * n || ip.len() != n {
            missing.push(c);
            continue;
        }
        let lin = EnumProp::Interpolation.value_of("LINEAR").map_err(|e| IoError::core(Stage::Rules, e))?;
        let want_ip = vec![lin; n];
        let want_u8 = EnumProp::Interpolation
            .validate_values(&want_ip.iter().map(|&v| i64::from(v)).collect::<Vec<_>>())
            .map_err(|e| IoError::core(Stage::Rules, e))?;
        if EnumProp::Interpolation.verify_readback(&want_u8, &ip).is_err() {
            bad_enum += 1;
        }
        cmp_enum += 1;
        for i in 0..n {
            let wf = f64::from(plan.frames[i] as f32);
            let wv = f64::from(plan.values[i * nc + c] as f32);
            max_df = nan_max(max_df, (f64::from(co[2 * i]) - wf).abs());
            max_dv = nan_max(max_dv, (f64::from(co[2 * i + 1]) - wv).abs());
            cmp_frames += 1;
            cmp_values += 1;
        }
    }
    let total_items = n * nc;
    gates.push(
        Gate::new(
            "W03",
            "key frames equal float32(plan)",
            if cmp_frames == 0 { Status::Notm } else { status_of(cmp_frames == total_items && max_df == 0.0) },
        )
        .rule("Blender holds exactly the float32 of every planned frame")
        .with("compared", json!(cmp_frames))
        .with("total", json!(total_items))
        .with("max_abs_diff_frames", if cmp_frames == 0 { Value::Null } else { json!(max_df) })
        .with("non_finite_readback", json!(max_df.is_nan()))
        .with("curves_without_arrays", json!(missing)),
    );
    gates.push(
        Gate::new(
            "W04",
            "key values equal float32(plan)",
            if cmp_values == 0 { Status::Notm } else { status_of(cmp_values == total_items && max_dv == 0.0) },
        )
        .rule("Blender holds exactly the float32 of every planned value")
        .with("compared", json!(cmp_values))
        .with("total", json!(total_items))
        .with("max_abs_diff", if cmp_values == 0 { Value::Null } else { json!(max_dv) })
        .with("non_finite_readback", json!(max_dv.is_nan())),
    );
    gates.push(
        Gate::new(
            "W05",
            "interpolation enum read back",
            if cmp_enum == 0 { Status::Notm } else { status_of(cmp_enum == nc && bad_enum == 0) },
        )
        .rule("every key of every curve reads back LINEAR (table value), nothing outside the table")
        .with("compared", json!(cmp_enum))
        .with("total", json!(nc))
        .with("curves_with_wrong_values", json!(bad_enum)),
    );

    gates.push(gate_enum_tables(rb));

    gates.push(gate_scene(&plan.scene, rb));

    gates.push(gate_markers(&plan.markers, rb));

    // W09 float32 cost
    let st = plan.f32_stats();
    let tick_s = 1.0 / 600.0;
    let s: &SceneSpec = &plan.scene;
    let frame_err_s = st.frame_max_abs * f64::from(s.fps_den) / f64::from(s.fps_num);
    let warn = frame_err_s > FRAME_WARN_TICK_FRACTION * tick_s;
    gates.push(
        Gate::new("W09", "float32 storage cost", if warn { Status::Warn } else { Status::Info })
            .rule("WARN when the key-frame quantisation exceeds 10 percent of a 600 Hz tick [T]")
            .with("frame_max_abs_frames", json!(st.frame_max_abs))
            .with("frame_max_abs_seconds", json!(frame_err_s))
            .with("value_max_abs", json!(st.value_max_abs))
            .with("compared", json!(n * nc))
            .with("total", json!(n * nc)),
    );

    gates.push(gate_write_order(rb));

    let doc = GateDoc {
        tool: "mjbx-blender verify-apply".into(),
        tool_version: env!("CARGO_PKG_VERSION").into(),
        inputs,
        gates,
    };
    doc.validate()?;
    Ok(doc)
}
