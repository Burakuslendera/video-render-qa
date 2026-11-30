//! `mjbx verify`: check a clip file and report a `gate-result/1` document.
//!
//! The rule that shaped this module: a gate that could not be measured says `NOTM`, never `PASS`, and the
//! coverage gate counts only items that a passing check actually touched. A file with no sidecar, a `qpos`
//! array without `joint_names`, or an unreadable container therefore cannot come out green.

use std::collections::BTreeMap;

use serde_json::{Value, json};

use crate::clipfile::{
    CROSS_CHECKED_META_KEYS, Check, ClipFile, KNOWN_META_KEYS, OPTIONAL_ARRAYS, REQUIRED, REV2_ARRAYS, arrays_of,
    check_joint_names, check_qpos, check_site_world, clip_from_parts, sidecar_of, upgrade_to_rev2, write_clip,
};
use crate::error::{IoError, Stage};
use crate::gate::{Gate, GateDoc, Status};
use crate::json;
use crate::limits::Limits;
use crate::npz::{content_sha256, read_npz, sha256_hex};

/// Tool name written into the document.
pub const TOOL: &str = "mjbx verify";
/// Tool version written into the document.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

const GATES: [(&str, &str); 10] = [
    ("V01", "npz container and arrays readable"),
    ("V02", "sidecar syntax, format and revision"),
    ("V03", "required arrays: names, dtypes, shapes"),
    ("V04", "clip rules of the revision"),
    ("V05", "sidecar agrees with the arrays"),
    ("V06", "optional arrays agree with the named arrays"),
    ("V07", "read then write then read keeps every array and key"),
    ("V08", "rev 1 to rev 2 upgrade keeps content"),
    ("V09", "write is deterministic"),
    ("V10", "coverage: every array and key was checked"),
];

/// What `verify` is given.
pub struct VerifyInput<'a> {
    /// Name recorded in `inputs` for the `.npz`.
    pub npz_name: &'a str,
    /// The `.npz` bytes.
    pub npz: &'a [u8],
    /// Name recorded in `inputs` for the sidecar.
    pub sidecar_name: Option<&'a str>,
    /// The sidecar bytes, when there is a sidecar.
    pub sidecar: Option<&'a [u8]>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Cov {
    Unchecked,
    Carried,
    Validated,
}

fn stage_index(s: Stage) -> usize {
    match s {
        Stage::Container => 0,
        Stage::Sidecar => 1,
        Stage::Structure => 2,
        Stage::Rules => 3,
        Stage::Cross => 4,
        Stage::Optional => 5,
        Stage::Write => 6,
    }
}

fn err_detail(e: &IoError) -> Value {
    json!({"stage": format!("{:?}", e.stage), "message": e.msg})
}

fn set(g: &mut [Gate], i: usize, status: Status) -> &mut Gate {
    g[i].status = status;
    g[i].detail.remove("reason");
    &mut g[i]
}

/// Verify a clip file. Never panics and always returns a document; the exit code is `doc.exit_code()`.
pub fn verify(inp: &VerifyInput<'_>, limits: &Limits) -> GateDoc {
    let mut inputs = BTreeMap::new();
    inputs.insert(inp.npz_name.to_string(), sha256_hex(inp.npz));
    if let (Some(n), Some(b)) = (inp.sidecar_name, inp.sidecar) {
        inputs.insert(n.to_string(), sha256_hex(b));
    }
    let mut g: Vec<Gate> =
        GATES.iter().map(|(id, name)| Gate::new(id, name, Status::Notm).with("reason", json!("not reached"))).collect();
    let mut cov: BTreeMap<String, Cov> = BTreeMap::new();

    let arrays = match read_npz(inp.npz, limits) {
        Ok(a) => a,
        Err(e) => {
            set(&mut g, 0, Status::Fail).detail.insert("error".into(), err_detail(&e));
            return finish(inputs, g, &cov, None);
        }
    };
    let orig_sha = content_sha256(&arrays);
    for k in arrays.keys() {
        cov.insert(format!("array:{k}"), Cov::Unchecked);
    }
    set(&mut g, 0, Status::Pass).detail.insert("content_sha256".into(), json!(orig_sha));
    g[0].value = Some(json!(arrays.len()));
    g[0].threshold = Some("every entry is a valid .npy with matching CRC and sizes".into());

    let text = match inp.sidecar.map(std::str::from_utf8) {
        Some(Err(e)) => {
            set(&mut g, 1, Status::Fail).detail.insert(
                "error".into(),
                err_detail(&IoError::data(Stage::Sidecar, format!("sidecar is not UTF-8: {e}"))),
            );
            return finish(inputs, g, &cov, None);
        }
        Some(Ok(t)) => Some(t),
        None => None,
    };
    let orig_obj = match text.map(|t| json::parse_strict(t, Stage::Sidecar)) {
        Some(Ok(Value::Object(o))) => Some(o),
        _ => None,
    };
    let cf = match clip_from_parts(arrays.clone(), text, limits) {
        Ok(cf) => cf,
        Err(e) => {
            let at = stage_index(e.stage).min(5);
            for (i, gate) in g.iter_mut().enumerate().take(at).skip(1) {
                let ok = !(i == 1 || i == 4) || text.is_some();
                gate.status = if ok { Status::Pass } else { Status::Notm };
                gate.detail.remove("reason");
                if !ok {
                    gate.detail.insert("reason".into(), json!("no sidecar was given"));
                }
            }
            set(&mut g, at, Status::Fail).detail.insert("error".into(), err_detail(&e));
            return finish(inputs, g, &cov, None);
        }
    };

    // stages 2 to 5 passed
    if cf.has_sidecar {
        set(&mut g, 1, Status::Pass).detail.insert("rev".into(), json!(cf.clip.rev));
        set(&mut g, 4, Status::Pass);
        g[4].threshold = Some("fps equal; frames and contact_frame equal when present".into());
    } else {
        g[1].detail
            .insert("reason".into(), json!("no sidecar was given; format and revision were not read, rev 1 assumed"));
        g[4].detail.insert(
            "reason".into(),
            json!("no sidecar was given; fps, frames and contact_frame were not cross-checked"),
        );
    }
    set(&mut g, 2, Status::Pass);
    g[2].value = Some(json!(cf.clip.joints.len()));
    g[2].detail.insert("hinge_arrays".into(), json!(cf.clip.joints.len()));
    set(&mut g, 3, Status::Pass);
    g[3].value = Some(json!(cf.clip.n()));
    g[3].detail.insert("rev".into(), json!(cf.clip.rev));
    g[3].threshold = Some("Clip::validate of the revision, qvel columns = 6 + hinges".into());
    for k in REQUIRED.iter().chain(REV2_ARRAYS.iter()) {
        if let Some(c) = cov.get_mut(&format!("array:{k}")) {
            *c = Cov::Validated;
        }
    }
    for k in cf.clip.joints.keys() {
        cov.insert(format!("array:q_{k}"), Cov::Validated);
    }
    for k in &cf.sidecar_keys {
        let known =
            KNOWN_META_KEYS.contains(&k.as_str()) || (cf.has_sidecar && CROSS_CHECKED_META_KEYS.contains(&k.as_str()));
        cov.insert(format!("sidecar:{k}"), if known { Cov::Validated } else { Cov::Carried });
    }
    for k in cf.arrays_extra.keys() {
        if !OPTIONAL_ARRAYS.contains(&k.as_str()) {
            cov.insert(format!("array:{k}"), Cov::Carried);
        }
    }

    // V06 optional arrays
    let checks: Vec<(&str, Option<Check>)> =
        vec![("joint_names", check_joint_names(&cf)), ("qpos", check_qpos(&cf)), ("site_world", check_site_world(&cf))];
    let present: Vec<_> = checks.iter().filter_map(|(n, c)| c.as_ref().map(|c| (*n, c))).collect();
    if present.is_empty() {
        set(&mut g, 5, Status::Skip).detail.insert("reason".into(), json!("no qpos, site_world or joint_names array"));
    } else {
        let mut status = Status::Pass;
        let mut worst = 0.0f64;
        let mut detail = serde_json::Map::new();
        for (name, c) in &present {
            match c {
                Check::Pass(w) => {
                    worst = worst.max(*w);
                    cov.insert(format!("array:{name}"), Cov::Validated);
                    detail.insert((*name).into(), json!({"status": "PASS", "max_abs_diff": w}));
                }
                Check::Fail(m) => {
                    status = Status::Fail;
                    detail.insert((*name).into(), json!({"status": "FAIL", "message": m}));
                }
                Check::NotMeasured(m) => {
                    if status != Status::Fail {
                        status = Status::Notm;
                    }
                    detail.insert((*name).into(), json!({"status": "NOTM", "message": m}));
                }
            }
        }
        set(&mut g, 5, status);
        g[5].value = Some(json!(worst));
        g[5].detail = detail;
        g[5].threshold =
            Some(format!("qpos <= {:e}; site_world <= {:e} m", crate::clipfile::QPOS_TOL, crate::clipfile::SITE_TOL_M));
    }

    // write path: rev 1 is upgraded first
    let was_rev1 = cf.clip.rev == 1;
    let (cf_w, report) = match upgrade_to_rev2(&cf) {
        Ok(x) => x,
        Err(e) => {
            set(&mut g, 7, Status::Fail).detail.insert("error".into(), err_detail(&e));
            return finish(inputs, g, &cov, Some(&cf));
        }
    };

    // V07 round trip
    let mut problems: Vec<String> = Vec::new();
    let mut byte_identical = Value::Null;
    if !was_rev1 {
        match arrays_of(&cf) {
            Ok(a) if content_sha256(&a) == orig_sha => {}
            _ => problems.push("the arrays of the read clip differ from the arrays of the file".into()),
        }
        if let (Some(o), Ok(s)) = (&orig_obj, sidecar_of(&cf))
            && Value::Object(o.clone()) != s
        {
            problems.push("the sidecar of the read clip differs from the sidecar of the file".into());
        }
    }
    let rt = write_clip(&cf_w).and_then(|(npz2, js2)| {
        let arrays2 = read_npz(&npz2, limits)?;
        let cf2 = clip_from_parts(arrays2.clone(), Some(&js2), limits)?;
        Ok((npz2, content_sha256(&arrays2), cf2))
    });
    let mut rewritten: Option<Vec<u8>> = None;
    match rt {
        Ok((npz2, sha2, cf2)) => {
            let want = arrays_of(&cf_w).map(|a| content_sha256(&a)).unwrap_or_default();
            if sha2 != want {
                problems.push(format!("content sha256 after write and read is {sha2}, expected {want}"));
            }
            if sidecar_of(&cf2).ok() != sidecar_of(&cf_w).ok() {
                problems.push("sidecar changed through write and read".into());
            }
            if cf2.clip != cf_w.clip {
                problems.push("the typed clip changed through write and read".into());
            }
            if !was_rev1 {
                byte_identical = json!(npz2 == inp.npz);
            }
            rewritten = Some(npz2);
        }
        Err(e) => problems.push(format!("write or re-read failed: {e}")),
    }
    let st = if problems.is_empty() { Status::Pass } else { Status::Fail };
    set(&mut g, 6, st);
    g[6].value = Some(json!(problems.len()));
    g[6].threshold = Some("0 differences (content sha256 and sidecar equal)".into());
    g[6].detail.insert("content_sha256_in".into(), json!(orig_sha));
    g[6].detail.insert("npz_byte_identical_to_input".into(), byte_identical);
    if !problems.is_empty() {
        g[6].detail.insert("problems".into(), json!(problems));
    }

    // V08 upgrade fidelity
    if was_rev1 {
        let mut bad = Vec::new();
        match arrays_of(&cf_w) {
            Ok(up) => {
                if up.keys().ne(arrays.keys()) {
                    bad.push("the set of arrays changed".to_string());
                }
                for (k, a) in &arrays {
                    let Some(b) = up.get(k) else { continue };
                    if a.descr != b.descr || a.shape != b.shape {
                        bad.push(format!("array {k}: dtype or shape changed"));
                    } else if a.data != b.data && !(sign_only(k, a, b)) {
                        bad.push(format!("array {k}: content changed beyond a sign flip of whole quaternions"));
                    }
                }
            }
            Err(e) => bad.push(e.to_string()),
        }
        let mut added = Vec::new();
        if let (Some(o), Ok(Value::Object(s))) = (&orig_obj, sidecar_of(&cf_w)) {
            for (k, v) in o {
                if k != "rev" && s.get(k) != Some(v) {
                    bad.push(format!("sidecar key {k} changed or vanished"));
                }
            }
            added = s.keys().filter(|k| !o.contains_key(*k)).cloned().collect();
        }
        set(&mut g, 7, if bad.is_empty() { Status::Pass } else { Status::Fail });
        g[7].value = Some(json!(report.quat_flips));
        g[7].threshold = Some("arrays equal except whole-quaternion sign flips; sidecar keys kept".into());
        g[7].detail.insert("quat_flips".into(), json!(report.quat_flips));
        g[7].detail.insert("qpos_adjusted".into(), json!(report.qpos_adjusted));
        g[7].detail.insert("sidecar_keys_added".into(), json!(added));
        if !bad.is_empty() {
            g[7].detail.insert("problems".into(), json!(bad));
        }
    } else {
        set(&mut g, 7, Status::Skip).detail.insert("reason".into(), json!("the file is rev 2; nothing to upgrade"));
    }

    // V09 determinism
    let det = (|| -> Result<bool, IoError> {
        let a = write_clip(&cf_w)?;
        let b = write_clip(&cf_w)?;
        let c = write_clip(&clone_through(&cf_w, limits)?)?;
        Ok(a == b && a == c && rewritten.as_deref() == Some(a.0.as_slice()))
    })();
    match det {
        Ok(true) => {
            set(&mut g, 8, Status::Pass);
        }
        Ok(false) => {
            set(&mut g, 8, Status::Fail)
                .detail
                .insert("problem".into(), json!("two writes, or a write after a re-read, differ in bytes"));
        }
        Err(e) => {
            set(&mut g, 8, Status::Fail).detail.insert("error".into(), err_detail(&e));
        }
    }
    g[8].threshold = Some("3 writes byte-equal in this process (cross-process: see the test suite)".into());
    finish(inputs, g, &cov, Some(&cf))
}

fn clone_through(cf: &ClipFile, limits: &Limits) -> Result<ClipFile, IoError> {
    let (npz, js) = write_clip(cf)?;
    crate::clipfile::read_clip(&npz, Some(js.as_bytes()), limits)
}

/// True when `b` equals `a` except that whole quaternions were negated (`root_quat`, or the quaternion
/// columns 3..7 of `qpos`).
fn sign_only(key: &str, a: &crate::npy::NpyArray, b: &crate::npy::NpyArray) -> bool {
    if a.descr != "<f8" || b.descr != "<f8" || a.shape != b.shape || a.data.len() != b.data.len() {
        return false;
    }
    let (row, lo, hi) = match (key, a.shape.as_slice()) {
        ("root_quat", [_, 4]) => (4usize, 0usize, 4usize),
        ("qpos", [_, nq]) if *nq >= 7 => (*nq, 3, 7),
        _ => return false,
    };
    let w = |d: &[u8], i: usize| f64::from_le_bytes(d[i * 8..i * 8 + 8].try_into().unwrap_or([0; 8]));
    let rows = a.data.len() / 8 / row;
    for r in 0..rows {
        let same = (0..row).all(|c| {
            a.data[(r * row + c) * 8..(r * row + c) * 8 + 8] == b.data[(r * row + c) * 8..(r * row + c) * 8 + 8]
        });
        if same {
            continue;
        }
        let outside = (0..row).filter(|c| *c < lo || *c >= hi).all(|c| {
            a.data[(r * row + c) * 8..(r * row + c) * 8 + 8] == b.data[(r * row + c) * 8..(r * row + c) * 8 + 8]
        });
        let flipped = (lo..hi).all(|c| (-w(&a.data, r * row + c)).to_bits() == w(&b.data, r * row + c).to_bits());
        if !(outside && flipped) {
            return false;
        }
    }
    true
}

fn finish(
    inputs: BTreeMap<String, String>,
    mut g: Vec<Gate>,
    cov: &BTreeMap<String, Cov>,
    cf: Option<&ClipFile>,
) -> GateDoc {
    // V10: coverage is what the checks above actually touched
    let round_trip_passed = g[6].status == Status::Pass;
    let total = cov.len();
    let mut validated = 0usize;
    let mut carried = Vec::new();
    let mut unchecked = Vec::new();
    for (k, c) in cov {
        match c {
            Cov::Validated => validated += 1,
            Cov::Carried if round_trip_passed => carried.push(k.clone()),
            _ => unchecked.push(k.clone()),
        }
    }
    let status;
    if cf.is_none() || total == 0 {
        status = Status::Notm;
        g[9].detail.insert("reason".into(), json!("no clip was read, nothing was checked"));
    } else if !unchecked.is_empty() {
        status = Status::Notm;
    } else if !carried.is_empty() {
        status = Status::Warn;
    } else {
        status = Status::Pass;
    }
    if cf.is_some() && total > 0 {
        g[9].detail.remove("reason");
        let frac = validated as f64 / total as f64;
        g[9].value = Some(json!(frac));
        g[9].detail.insert("items".into(), json!(total));
        g[9].detail.insert("validated".into(), json!(validated));
        g[9].detail.insert("carried_round_trip_only".into(), json!(carried));
        g[9].detail.insert("not_checked".into(), json!(unchecked));
        g[9].threshold = Some(
            "validated / items = 1; items checked only by the round trip are WARN, unchecked items are NOTM".into(),
        );
    }
    g[9].status = status;
    GateDoc { tool: TOOL.into(), tool_version: VERSION.into(), inputs, gates: g }
}
