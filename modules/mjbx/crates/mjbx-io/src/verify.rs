//! `mjbx verify`: check a clip file and report a `gate-result/1` document.
//!
//! The rule that shaped this module: a gate that could not be measured says `NOTM`, never `PASS`, and the
//! coverage gate counts only items that a passing check actually touched. A file with no sidecar, a `qpos`
//! array without `joint_names`, or an unreadable container therefore cannot come out green.

use std::collections::BTreeMap;

use serde_json::{Value, json};

use crate::clipfile::{
    CROSS_CHECKED_META_KEYS, Check, ClipFile, KNOWN_META_KEYS, OPTIONAL_ARRAYS, REQUIRED, REV2_ARRAYS, arrays_of,
    canonical_sidecar, check_joint_names, check_qpos, check_site_world, clip_from_parts, sidecar_normalised_keys,
    sidecar_of, upgrade_to_rev2, write_clip,
};
use crate::error::{IoError, Result, Stage};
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

/// What `verify` actually compared, per item (an array or a sidecar key). Nothing is listed by hand:
/// an item counts as validated only when `checked == total`, i.e. a check compared it over its full extent.
#[derive(Clone, Debug)]
struct Item {
    /// Elements the item holds (1 for a sidecar key).
    total: u64,
    /// Elements a check compared.
    checked: u64,
    /// The item is not validated by design but is kept by the write path; allowed as carried when the
    /// round trip passes. Items that merely were not reached stay unchecked.
    carriable: bool,
}

#[derive(Default)]
struct Ledger {
    items: BTreeMap<String, Item>,
}

impl Ledger {
    fn add(&mut self, key: String, total: u64) {
        self.items.insert(key, Item { total: total.max(1), checked: 0, carriable: false });
    }
    fn add_array(&mut self, name: &str, a: &crate::npy::NpyArray) {
        self.add(format!("array:{name}"), a.shape.iter().map(|d| *d as u64).product());
    }
    fn full(&mut self, key: &str) {
        if let Some(i) = self.items.get_mut(key) {
            i.checked = i.total;
        }
    }
    fn compared(&mut self, key: &str, n: u64) {
        if let Some(i) = self.items.get_mut(key) {
            i.checked += n;
            i.carriable = true;
        }
    }
    fn carriable(&mut self, key: &str) {
        if let Some(i) = self.items.get_mut(key) {
            i.carriable = true;
        }
    }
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
/// A broken coverage invariant (a bug) comes back as a document with V10 FAIL; the command line uses
/// [`verify_checked`] and exits 4 instead.
pub fn verify(inp: &VerifyInput<'_>, limits: &Limits) -> GateDoc {
    match verify_inner(inp, limits) {
        Ok(d) => d,
        Err(e) => {
            let mut g: Vec<Gate> = GATES.iter().map(|(id, name)| Gate::new(id, name, Status::Notm)).collect();
            g[9].status = Status::Fail;
            g[9].detail.insert("error".into(), err_detail(&e));
            GateDoc { tool: TOOL.into(), tool_version: VERSION.into(), inputs: BTreeMap::new(), gates: g }
        }
    }
}

/// Like [`verify`], but a broken internal invariant is an `Internal` error (exit code 4).
pub fn verify_checked(inp: &VerifyInput<'_>, limits: &Limits) -> Result<GateDoc> {
    verify_inner(inp, limits)
}

fn verify_inner(inp: &VerifyInput<'_>, limits: &Limits) -> Result<GateDoc> {
    let mut inputs = BTreeMap::new();
    inputs.insert(inp.npz_name.to_string(), sha256_hex(inp.npz));
    if let (Some(n), Some(b)) = (inp.sidecar_name, inp.sidecar) {
        inputs.insert(n.to_string(), sha256_hex(b));
    }
    let mut g: Vec<Gate> =
        GATES.iter().map(|(id, name)| Gate::new(id, name, Status::Notm).with("reason", json!("not reached"))).collect();
    let mut cov = Ledger::default();

    let arrays = match read_npz(inp.npz, limits) {
        Ok(a) => a,
        Err(e) => {
            set(&mut g, 0, Status::Fail).detail.insert("error".into(), err_detail(&e));
            return finish(inputs, g, &cov, None);
        }
    };
    let orig_sha = content_sha256(&arrays);
    for (k, a) in &arrays {
        cov.add_array(k, a);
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
        cov.full(&format!("array:{k}"));
    }
    for k in cf.clip.joints.keys() {
        cov.full(&format!("array:q_{k}"));
    }
    for k in &cf.sidecar_keys {
        let known =
            KNOWN_META_KEYS.contains(&k.as_str()) || (cf.has_sidecar && CROSS_CHECKED_META_KEYS.contains(&k.as_str()));
        let key = format!("sidecar:{k}");
        cov.add(key.clone(), 1);
        if known {
            cov.full(&key);
        } else {
            cov.carriable(&key);
        }
    }
    for k in cf.arrays_extra.keys() {
        if !OPTIONAL_ARRAYS.contains(&k.as_str()) {
            cov.carriable(&format!("array:{k}"));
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
        let mut measured = false;
        let mut worst = 0.0f64;
        let mut detail = serde_json::Map::new();
        for (name, c) in &present {
            let key = format!("array:{name}");
            match c {
                Check::Pass(w) => {
                    measured = true;
                    worst = worst.max(*w);
                    cov.full(&key);
                    detail.insert((*name).into(), json!({"status": "PASS", "max_abs_diff": w}));
                }
                Check::Partial { worst: w, compared, total } => {
                    measured = true;
                    worst = worst.max(*w);
                    cov.compared(&key, *compared as u64);
                    if status == Status::Pass {
                        status = Status::Warn;
                    }
                    detail.insert(
                        (*name).into(),
                        json!({"status": "PARTIAL", "max_abs_diff": w, "elements_compared": compared,
                               "elements_total": total,
                               "note": "only the contact frame has a rule; the other rows are kept, not validated"}),
                    );
                }
                Check::Fail(m) => {
                    measured = true;
                    status = Status::Fail;
                    detail.insert((*name).into(), json!({"status": "FAIL", "message": m}));
                }
                Check::NotMeasured(m) => {
                    measured = true;
                    if status != Status::Fail {
                        status = Status::Notm;
                    }
                    detail.insert((*name).into(), json!({"status": "NOTM", "message": m}));
                }
                Check::NotApplicable(m) => {
                    cov.carriable(&key);
                    detail.insert((*name).into(), json!({"status": "SKIP", "message": m}));
                }
            }
        }
        set(&mut g, 5, if measured { status } else { Status::Skip });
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
            && Value::Object(canonical_sidecar(o)) != s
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
        let mut normalised: Vec<String> = Vec::new();
        if let (Some(o), Ok(Value::Object(s))) = (&orig_obj, sidecar_of(&cf_w)) {
            let canon = canonical_sidecar(o);
            for (k, v) in &canon {
                if k != "rev" && s.get(k) != Some(v) {
                    bad.push(format!("sidecar key {k} changed or vanished"));
                }
            }
            added = s.keys().filter(|k| !canon.contains_key(*k)).cloned().collect();
            normalised = sidecar_normalised_keys(o);
        }
        set(&mut g, 7, if bad.is_empty() { Status::Pass } else { Status::Fail });
        g[7].value = Some(json!(report.quat_flips));
        g[7].threshold = Some("arrays equal except whole-quaternion sign flips; sidecar keys kept".into());
        g[7].detail.insert("quat_flips".into(), json!(report.quat_flips));
        g[7].detail.insert("qpos_adjusted".into(), json!(report.qpos_adjusted));
        g[7].detail.insert("sidecar_keys_added".into(), json!(added));
        g[7].detail.insert("sidecar_keys_normalised".into(), json!(normalised));
        if !bad.is_empty() {
            g[7].detail.insert("problems".into(), json!(bad));
        }
    } else {
        set(&mut g, 7, Status::Skip).detail.insert("reason".into(), json!("the file is rev 2; nothing to upgrade"));
    }

    // V09 determinism
    let det = (|| -> Result<bool> {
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

fn clone_through(cf: &ClipFile, limits: &Limits) -> Result<ClipFile> {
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

fn finish(inputs: BTreeMap<String, String>, mut g: Vec<Gate>, cov: &Ledger, cf: Option<&ClipFile>) -> Result<GateDoc> {
    // V10: coverage is what the checks above actually compared, item by item
    let round_trip_passed = g[6].status == Status::Pass;
    let total = cov.items.len();
    let mut validated: Vec<String> = Vec::new();
    let mut carried = Vec::new();
    let mut unchecked = Vec::new();
    let (mut el_checked, mut el_total) = (0u64, 0u64);
    for (k, i) in &cov.items {
        if i.checked > i.total {
            return Err(IoError::internal(
                Stage::Write,
                format!("coverage: item {k} compared {} of {}", i.checked, i.total),
            ));
        }
        el_checked += i.checked;
        el_total += i.total;
        if i.checked == i.total {
            validated.push(k.clone());
        } else if i.carriable && round_trip_passed {
            carried.push(k.clone());
        } else {
            unchecked.push(k.clone());
        }
    }
    // invariant before the verdict: validated means fully compared, carried means kept whole by a passing
    // round trip and never claimed as compared, and the three lists partition the items
    let listed = validated.len() + carried.len() + unchecked.len();
    let ok = listed == total
        && validated.iter().all(|k| cov.items.get(k).is_some_and(|i| i.checked == i.total))
        && carried.iter().all(|k| cov.items.get(k).is_some_and(|i| i.checked < i.total && i.carriable))
        && (carried.is_empty() || round_trip_passed);
    if !ok {
        return Err(IoError::internal(
            Stage::Write,
            "coverage: the validated, carried and unchecked lists do not partition the items",
        ));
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
        let frac = validated.len() as f64 / total as f64;
        g[9].value = Some(json!(frac));
        g[9].detail.insert("items".into(), json!(total));
        g[9].detail.insert("validated".into(), json!(validated.len()));
        g[9].detail.insert("elements_compared".into(), json!(el_checked));
        g[9].detail.insert("elements_total".into(), json!(el_total));
        g[9].detail.insert("carried_round_trip_only".into(), json!(carried));
        g[9].detail.insert("not_checked".into(), json!(unchecked));
        g[9].threshold = Some(
            "validated / items = 1 (an item is validated only when a check compared all of its elements); items kept only by the round trip are WARN, unchecked items are NOTM"
                .into(),
        );
    }
    g[9].status = status;
    Ok(GateDoc { tool: TOOL.into(), tool_version: VERSION.into(), inputs, gates: g })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synth::synthetic_clip;

    fn gates(round_trip: Status) -> Vec<Gate> {
        let mut g: Vec<Gate> = GATES.iter().map(|(id, name)| Gate::new(id, name, Status::Pass)).collect();
        g[6].status = round_trip;
        g
    }

    fn doc_for(ledger: &Ledger, round_trip: Status) -> Result<GateDoc> {
        let cf = synthetic_clip(8, 2, false, false)?;
        finish(BTreeMap::new(), gates(round_trip), ledger, Some(&cf))
    }

    fn ledger(items: &[(&str, u64, u64, bool)]) -> Ledger {
        let mut l = Ledger::default();
        for (k, total, checked, carriable) in items {
            l.items.insert((*k).into(), Item { total: *total, checked: *checked, carriable: *carriable });
        }
        l
    }

    // M21: items kept only by the round trip count as carried (WARN) only when the round trip passed.
    #[test]
    fn carried_items_need_a_passing_round_trip() {
        let l = ledger(&[("array:a", 4, 4, false), ("array:extra", 2, 0, true)]);
        let d = doc_for(&l, Status::Pass).unwrap();
        assert_eq!(d.gates[9].status, Status::Warn);
        assert_eq!(d.gates[9].detail["carried_round_trip_only"], json!(["array:extra"]));
        let d = doc_for(&l, Status::Fail).unwrap();
        assert_eq!(d.gates[9].status, Status::Notm, "a failed round trip keeps nothing");
        assert_eq!(d.gates[9].detail["carried_round_trip_only"], json!([]));
        assert_eq!(d.gates[9].detail["not_checked"], json!(["array:extra"]));
    }

    // B1 in miniature: a partly compared item is never validated.
    #[test]
    fn a_partly_compared_item_is_not_validated() {
        let l = ledger(&[("array:a", 4, 4, false), ("array:site_world", 24, 3, true)]);
        let d = doc_for(&l, Status::Pass).unwrap();
        assert_eq!(d.gates[9].detail["validated"], json!(1));
        assert_eq!(d.gates[9].detail["carried_round_trip_only"], json!(["array:site_world"]));
        assert_eq!(d.gates[9].detail["elements_compared"], json!(7));
        assert_eq!(d.gates[9].detail["elements_total"], json!(28));
        // not marked carriable and not fully compared: unchecked, NOTM
        let l = ledger(&[("array:a", 4, 4, false), ("array:b", 24, 3, false)]);
        let d = doc_for(&l, Status::Pass).unwrap();
        assert_eq!(d.gates[9].status, Status::Notm);
        assert_eq!(d.gates[9].detail["not_checked"], json!(["array:b"]));
    }

    // The invariant before the verdict: more elements compared than the item holds is a bug, exit 4.
    #[test]
    fn an_impossible_ledger_is_an_internal_error() {
        let l = ledger(&[("array:a", 4, 5, false)]);
        let e = doc_for(&l, Status::Pass).unwrap_err();
        assert_eq!(e.class, crate::error::Class::Internal);
        assert_eq!(e.exit_code(), 4);
        // verify() itself still answers with a document, V10 FAIL
        let ok = ledger(&[("array:a", 4, 4, false)]);
        assert_eq!(doc_for(&ok, Status::Pass).unwrap().gates[9].status, Status::Pass);
    }

    // O11: a row that differs outside the quaternion columns is not a sign flip, even when the quaternion
    // columns were negated as well.
    #[test]
    fn sign_only_rejects_changes_outside_the_quaternion_columns() {
        use crate::npy::NpyArray;
        let row = [0.0, 0.0, 0.9, 1.0, 0.0, 0.0, 0.0, 0.3];
        let a = NpyArray::from_f64(&[1, 8], &row).unwrap();
        let mut flipped = row;
        for v in &mut flipped[3..7] {
            *v = -*v;
        }
        assert!(sign_only("qpos", &a, &NpyArray::from_f64(&[1, 8], &flipped).unwrap()));
        let mut also_changed = flipped;
        also_changed[7] = 0.4;
        assert!(!sign_only("qpos", &a, &NpyArray::from_f64(&[1, 8], &also_changed).unwrap()));
        let mut half = row;
        half[3] = -half[3];
        assert!(!sign_only("qpos", &a, &NpyArray::from_f64(&[1, 8], &half).unwrap()), "half a quaternion");
    }
}
