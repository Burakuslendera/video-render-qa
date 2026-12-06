//! `check-transfer`: dense position transfer error gates (`DT01`, `DT02`, `DT03`).
//!
//! Compares dense world-space positions sampled from Blender against reference ground-truth
//! positions (`names` `[k]` Unicode strings and `pos` `[n, k, 3]` float64 metres) over all ticks,
//! half-frame ticks, and on-frame ticks.

use std::collections::BTreeMap;

use mjbx_io::error::{IoError, Result, Stage};
use mjbx_io::gate::{Gate, GateDoc, Status};
use mjbx_io::npy::NpyArray;
use serde_json::{Value, json};

/// Maximum dense transfer error (mm) above which a slice produces `WARN`.
// threshold-source: M (Blender float32 dense evaluation ceiling, measured ~0.011 mm)
pub const DENSE_TRANSFER_WARN_MM: f64 = 0.02;
/// Maximum dense transfer error (mm) above which a slice produces `FAIL`.
// threshold-source: M (1 mm world-space acceptance bound across DT01-DT03)
pub const DENSE_TRANSFER_FAIL_MM: f64 = 1.0;
/// Human-readable threshold text recorded on `DT01`-`DT03`.
pub const DENSE_TRANSFER_THRESHOLD_TEXT: &str = "<= 1.0 mm (FAIL > 1.0 mm; WARN > 0.02 mm)";

/// Position error statistics for one tick slice of a dense transfer comparison.
#[derive(Clone, Debug, PartialEq)]
pub struct SliceStats {
    /// Maximum Euclidean position error in millimetres, or `None` if no samples were compared.
    pub max_mm: Option<f64>,
    /// Mean Euclidean position error in millimetres, or `None` if no samples were compared.
    pub mean_mm: Option<f64>,
    /// Number of `(tick, object)` pairs compared.
    pub compared: usize,
    /// Total number of `(tick, object)` pairs expected in this slice, computed from the tick count, the object
    /// count and the stride, not from what was compared.
    pub total: usize,
    /// `false` when the slice does not exist for this transfer (for example no half-frame ticks at stride 1).
    /// A slice that applies but has no data is `NOTM`; one that cannot apply is `SKIP`.
    pub applicable: bool,
}

/// Dense transfer error statistics across all ticks, half-frame ticks, and on-frame ticks.
#[derive(Clone, Debug, PartialEq)]
pub struct DenseTransferStats {
    /// Tick stride between on-frame samples; 0 when the ticks do not fall on a regular grid of whole ticks per
    /// frame (then the half-frame and on-frame slices do not apply).
    pub stride: usize,
    /// Total number of ticks compared.
    pub ticks: usize,
    /// Number of tracked objects per tick.
    pub objects: usize,
    /// Statistics across every tick `0..ticks`.
    pub all_ticks: SliceStats,
    /// Statistics across half-frame ticks (`stride >= 2 && t % stride == stride / 2`).
    pub half_frame: SliceStats,
    /// Statistics across on-frame ticks (`t % stride == 0`).
    pub on_frame: SliceStats,
}

fn rules(msg: impl Into<String>) -> IoError {
    IoError::data(Stage::Rules, msg)
}

fn structure(msg: impl Into<String>) -> IoError {
    IoError::data(Stage::Structure, msg)
}

fn cross(msg: impl Into<String>) -> IoError {
    IoError::data(Stage::Cross, msg)
}

pub(crate) fn extract_pair<'a>(
    archive: &'a BTreeMap<String, NpyArray>,
    label: &str,
) -> Result<(&'a NpyArray, &'a NpyArray)> {
    for key in archive.keys() {
        if key != "names" && key != "pos" {
            return Err(structure(format!("{label}: unexpected array {key:?}, expected only \"names\" and \"pos\"")));
        }
    }
    let names = archive.get("names").ok_or_else(|| structure(format!("{label}: missing required array \"names\"")))?;
    let pos = archive.get("pos").ok_or_else(|| structure(format!("{label}: missing required array \"pos\"")))?;
    Ok((names, pos))
}

pub(crate) fn parse_names(arr: &NpyArray, label: &str) -> Result<Vec<String>> {
    if arr.shape.len() != 1 {
        return Err(structure(format!("{label}.names: shape {:?}, expected 1D [k]", arr.shape)));
    }
    let names = arr.strings().map_err(|e| structure(format!("{label}.names: {}", e.msg)))?;
    if names.len() != arr.shape[0] {
        return Err(structure(format!("{label}.names: decoded {} strings for shape {:?}", names.len(), arr.shape)));
    }
    Ok(names)
}

pub(crate) fn parse_pos(arr: &NpyArray, expected_k: usize, label: &str) -> Result<(usize, Vec<f64>)> {
    if arr.shape.len() != 3 {
        return Err(structure(format!("{label}.pos: shape {:?}, expected 3D [n, k, 3]", arr.shape)));
    }
    let n = arr.shape[0];
    let k = arr.shape[1];
    let xyz = arr.shape[2];
    if xyz != 3 {
        return Err(structure(format!("{label}.pos: last axis is {xyz}, expected 3")));
    }
    if k != expected_k {
        return Err(structure(format!("{label}.pos: object axis is {k}, expected {expected_k}")));
    }
    if n < 1 {
        return Err(rules(format!("{label}.pos: must contain at least 1 tick")));
    }
    let expected_elems = n
        .checked_mul(k)
        .and_then(|v| v.checked_mul(3))
        .ok_or_else(|| structure(format!("{label}.pos: shape {:?} overflows", arr.shape)))?;
    let expected_bytes = expected_elems
        .checked_mul(8)
        .ok_or_else(|| structure(format!("{label}.pos: byte size overflows for shape {:?}", arr.shape)))?;
    let vals = arr.f64s().map_err(|e| structure(format!("{label}.pos: {}", e.msg)))?;
    if arr.data.len() != expected_bytes || vals.len() != expected_elems {
        return Err(structure(format!(
            "{label}.pos: data has {} bytes ({} values), expected {expected_bytes} bytes ({expected_elems} values) for shape {:?}",
            arr.data.len(),
            vals.len(),
            arr.shape
        )));
    }
    if let Some((idx, &val)) = vals.iter().enumerate().find(|(_, v)| !v.is_finite()) {
        return Err(rules(format!("{label}.pos: non-finite float {val} at flat index {idx}")));
    }
    Ok((n, vals))
}

struct SliceAccum {
    max_mm: f64,
    sum_mm: f64,
    compared: usize,
    total: usize,
    applicable: bool,
}

impl SliceAccum {
    fn new(applicable: bool, total: usize) -> SliceAccum {
        SliceAccum { max_mm: 0.0, sum_mm: 0.0, compared: 0, total, applicable }
    }

    fn push(&mut self, err_mm: f64) {
        if self.compared == 0 || err_mm > self.max_mm {
            self.max_mm = err_mm;
        }
        self.sum_mm += err_mm;
        self.compared += 1;
    }

    fn finish(self) -> SliceStats {
        let (applicable, total, compared) = (self.applicable, self.total, self.compared);
        if compared == 0 {
            SliceStats { max_mm: None, mean_mm: None, compared: 0, total, applicable }
        } else {
            SliceStats {
                max_mm: Some(self.max_mm),
                mean_mm: Some(self.sum_mm / (compared as f64)),
                compared,
                total,
                applicable,
            }
        }
    }
}

/// Ticks `t` in `0..n` with `t % stride == phase`.
fn count_ticks(n: usize, stride: usize, phase: usize) -> usize {
    if n > phase { (n - phase - 1) / stride + 1 } else { 0 }
}

/// Classify one dense transfer error slice into a [`Status`].
pub fn classify_error_mm(max_mm: Option<f64>, compared: usize, total: usize) -> Status {
    if total == 0 || compared != total {
        return Status::Notm;
    }
    match max_mm {
        Some(v) if !v.is_finite() || v < 0.0 => Status::Notm,
        Some(v) if v > DENSE_TRANSFER_FAIL_MM => Status::Fail,
        Some(v) if v > DENSE_TRANSFER_WARN_MM => Status::Warn,
        Some(_) => Status::Pass,
        None => Status::Notm,
    }
}

/// Measure Euclidean position error (in millimetres) between Blender and truth dense position archives.
///
/// `stride` is the number of ticks per scene frame (at least 1). A half-frame tick exists only for an even
/// stride of 2 or more; at any other stride `DT02` does not apply and is `SKIP`.
pub fn measure_dense_transfer(
    blender: &BTreeMap<String, NpyArray>,
    truth: &BTreeMap<String, NpyArray>,
    stride: usize,
) -> Result<DenseTransferStats> {
    if stride < 1 {
        return Err(rules("stride must be at least 1"));
    }
    measure_dense_transfer_slices(blender, truth, Some(stride))
}

/// Like [`measure_dense_transfer`]; `stride` is `None` when the ticks do not fall on a regular grid of whole
/// ticks per scene frame (a clip rate that is not an integer multiple of the scene rate). Only the all-ticks
/// slice (`DT01`) is then measured; `DT02` and `DT03` do not apply.
pub fn measure_dense_transfer_slices(
    blender: &BTreeMap<String, NpyArray>,
    truth: &BTreeMap<String, NpyArray>,
    stride: Option<usize>,
) -> Result<DenseTransferStats> {
    let (b_names_arr, b_pos_arr) = extract_pair(blender, "blender")?;
    let (t_names_arr, t_pos_arr) = extract_pair(truth, "truth")?;

    let b_names = parse_names(b_names_arr, "blender")?;
    let t_names = parse_names(t_names_arr, "truth")?;

    if b_names.is_empty() {
        return Err(rules("names array must not be empty"));
    }
    if b_names != t_names {
        return Err(cross("blender and truth object names do not match"));
    }

    let k = b_names.len();
    let (b_n, b_pos) = parse_pos(b_pos_arr, k, "blender")?;
    let (t_n, t_pos) = parse_pos(t_pos_arr, k, "truth")?;
    if b_pos_arr.shape != t_pos_arr.shape || b_n != t_n {
        return Err(cross(format!(
            "blender pos shape {:?} does not match truth pos shape {:?}",
            b_pos_arr.shape, t_pos_arr.shape
        )));
    }

    let n = b_n;
    let st = stride.unwrap_or(0);
    let half_ok = st >= 2 && st.is_multiple_of(2);
    let mut all_ticks = SliceAccum::new(true, n * k);
    let mut half_frame = SliceAccum::new(half_ok, if half_ok { count_ticks(n, st, st / 2) * k } else { 0 });
    let mut on_frame = SliceAccum::new(st >= 1, if st >= 1 { count_ticks(n, st, 0) * k } else { 0 });

    for t in 0..n {
        let is_half = half_ok && t % st == st / 2;
        let is_on = st >= 1 && t % st == 0;
        let tick_base = t * k * 3;
        for obj in 0..k {
            let base = tick_base + obj * 3;
            let dx = b_pos[base] - t_pos[base];
            let dy = b_pos[base + 1] - t_pos[base + 1];
            let dz = b_pos[base + 2] - t_pos[base + 2];
            let err_mm = (dx * dx + dy * dy + dz * dz).sqrt() * 1000.0;
            if !err_mm.is_finite() {
                return Err(rules(format!("non-finite position error at tick {t}, object {obj}")));
            }
            all_ticks.push(err_mm);
            if is_half {
                half_frame.push(err_mm);
            }
            if is_on {
                on_frame.push(err_mm);
            }
        }
    }

    Ok(DenseTransferStats {
        stride: st,
        ticks: n,
        objects: k,
        all_ticks: all_ticks.finish(),
        half_frame: half_frame.finish(),
        on_frame: on_frame.finish(),
    })
}

fn stride_json(stride: usize) -> Value {
    if stride == 0 { Value::Null } else { json!(stride) }
}

fn opt_f64_json(v: Option<f64>) -> Value {
    match v {
        Some(x) if x.is_finite() => json!(x),
        _ => Value::Null,
    }
}

fn build_gate(id: &str, name: &str, s: &SliceStats, extra_detail: BTreeMap<String, Value>) -> Gate {
    if !s.applicable {
        // not applicable is not "measured fine": the gate is SKIP, has no value, and says why
        let mut g = Gate::new(id, name, Status::Skip);
        g.threshold = Some(DENSE_TRANSFER_THRESHOLD_TEXT.to_string());
        g.detail.insert("reason".into(), json!("slice does not exist for this tick grid (see stride)"));
        for (k, v) in extra_detail {
            g.detail.insert(k, v);
        }
        return g;
    }
    let status = classify_error_mm(s.max_mm, s.compared, s.total);
    let mut g = match s.max_mm {
        Some(v) if v.is_finite() && v >= 0.0 => Gate::measured(id, name, status, v),
        _ => Gate::new(id, name, status),
    };
    g.threshold = Some(DENSE_TRANSFER_THRESHOLD_TEXT.to_string());
    g.detail.insert("compared".into(), json!(s.compared));
    g.detail.insert("total".into(), json!(s.total));
    if let Some(m) = s.mean_mm
        && m.is_finite()
    {
        g.detail.insert("mean_mm".into(), json!(m));
    }
    g.detail.insert("unit".into(), json!("mm"));
    g.detail.insert("warn_mm".into(), json!(DENSE_TRANSFER_WARN_MM));
    g.detail.insert("fail_mm".into(), json!(DENSE_TRANSFER_FAIL_MM));
    for (k, v) in extra_detail {
        g.detail.insert(k, v);
    }
    g
}

/// Evaluate dense transfer statistics into a validated `gate-result/1` document (`DT01`-`DT03`).
pub fn evaluate_dense_transfer(stats: &DenseTransferStats, inputs: BTreeMap<String, String>) -> Result<GateDoc> {
    let mut dt01_extra = BTreeMap::new();
    dt01_extra.insert("stride".into(), stride_json(stats.stride));
    dt01_extra.insert("ticks".into(), json!(stats.ticks));
    dt01_extra.insert("objects".into(), json!(stats.objects));
    dt01_extra.insert("all_ticks_max_mm".into(), opt_f64_json(stats.all_ticks.max_mm));
    dt01_extra.insert("half_frame_max_mm".into(), opt_f64_json(stats.half_frame.max_mm));
    dt01_extra.insert("on_frame_max_mm".into(), opt_f64_json(stats.on_frame.max_mm));

    let mut dt02_extra = BTreeMap::new();
    dt02_extra.insert("stride".into(), stride_json(stats.stride));

    let mut dt03_extra = BTreeMap::new();
    dt03_extra.insert("stride".into(), stride_json(stats.stride));

    let gates = vec![
        build_gate("DT01", "dense transfer all-ticks max error (mm)", &stats.all_ticks, dt01_extra),
        build_gate("DT02", "dense transfer half-frame max error (mm)", &stats.half_frame, dt02_extra),
        build_gate("DT03", "dense transfer on-frame max error (mm)", &stats.on_frame, dt03_extra),
    ];

    let doc = GateDoc {
        tool: "mjbx-blender check-transfer".into(),
        tool_version: env!("CARGO_PKG_VERSION").into(),
        inputs,
        gates,
    };
    doc.validate()?;
    Ok(doc)
}

/// Measure dense transfer error and evaluate the `DT01`-`DT03` gate document in one call.
pub fn check_dense_transfer(
    blender: &BTreeMap<String, NpyArray>,
    truth: &BTreeMap<String, NpyArray>,
    stride: usize,
    inputs: BTreeMap<String, String>,
) -> Result<GateDoc> {
    let stats = measure_dense_transfer(blender, truth, stride)?;
    evaluate_dense_transfer(&stats, inputs)
}

/// As [`check_dense_transfer`] with `stride` `None` for ticks that are not on a regular whole-tick frame grid.
pub fn check_dense_transfer_slices(
    blender: &BTreeMap<String, NpyArray>,
    truth: &BTreeMap<String, NpyArray>,
    stride: Option<usize>,
    inputs: BTreeMap<String, String>,
) -> Result<GateDoc> {
    let stats = measure_dense_transfer_slices(blender, truth, stride)?;
    evaluate_dense_transfer(&stats, inputs)
}
