//! `import-rec`: a studio `match-rec` record (`rec.npz`, 600 Hz, one `qpos_<label>` per player) to a
//! `physanim-clip` rev 2 file.
//!
//! What is taken: `qpos_<label>` (root position, root quaternion, hinge angles), `qvel_<label>` when the
//! record has it, `t_step` for the time offset. What is not: events (their meaning is scene specific and
//! belongs to the sampler, D3), the ball, bodies, foot arrays. Foot contact flags are not defined in
//! `match-rec`; the clip needs them, so the caller must say `none` explicitly and the sidecar records it.
//! The 600 Hz grid is kept (stride 1) or decimated by an integer divisor of 600 (the frames are samples,
//! nothing is interpolated); `t_tick` records the exact tick of every kept frame.

use std::collections::BTreeMap;

use mjbx_core::clipdata::{Clip, Event, Matrix, REV_2};
use mjbx_core::quat::{self, Quat};
use mjbx_core::time::Fps;
use serde_json::json;

use crate::clipfile::ClipFile;
use crate::error::{IoError, Result, Stage};
use crate::limits::Limits;
use crate::npy::NpyArray;
use crate::npz::{read_npz, sha256_hex};

/// Options of an import.
pub struct RecOptions<'a> {
    /// Player label, the suffix of `qpos_<label>`.
    pub label: &'a str,
    /// Hinge names in MuJoCo order (root free joint excluded).
    pub joint_names: Vec<String>,
    /// Where the joint names came from, recorded in the sidecar.
    pub joint_source: String,
    /// Keep every `stride`-th sample; must divide 600.
    pub stride: usize,
    /// Clip name.
    pub name: &'a str,
    /// The caller confirmed that foot contact flags are written as all false.
    pub foot_flags_none: bool,
    /// Text of the record's `events.json` (a list of objects with `tur`, `t_sim` and `oyuncu`), or `None` when the
    /// import was made without it. Without it the clip has no events and the sidecar says `events: "none"`: a
    /// consumer must not read "no events" as "no hits".
    pub events_json: Option<&'a str>,
}

/// What the import did.
#[derive(Clone, Debug, PartialEq)]
pub struct RecReport {
    /// Samples in the record.
    pub rec_frames: usize,
    /// Frames in the clip.
    pub clip_frames: usize,
    /// Record samples after the last kept frame.
    pub dropped_tail: usize,
    /// Frames whose quaternion was negated for sign continuity.
    pub quat_flips: usize,
    /// Whether `qvel_<label>` was imported.
    pub qvel_imported: bool,
    /// sha256 of the record file.
    pub rec_sha256: String,
    /// Events kept for this player.
    pub events_kept: usize,
    /// Events of the other players or without a player, left out.
    pub events_other: usize,
    /// Events of this player whose time lies outside the clip, left out.
    pub events_outside: usize,
    /// Events whose player could be read from neither the `oyuncu` field nor the id: they may be hits of this
    /// player, so a consumer must not read the clip's events as complete.
    pub events_unattributed: usize,
}

/// Kinds that are footsteps, not hits: the foot flags own them.
const STEP_KINDS: [&str; 1] = ["adim_inis"];

/// The player an event belongs to: its `oyuncu` field, else the second part of its id (`P1.A.itme` -> `A`).
/// An id whose second part is a ball segment (`S0`, `S12`: serve, bounces) names no player. `None`: neither
/// the field nor the id says.
fn event_player(o: &serde_json::Map<String, serde_json::Value>) -> Option<String> {
    if let Some(p) = o.get("oyuncu").and_then(serde_json::Value::as_str) {
        return Some(p.to_string());
    }
    let id = o.get("id").and_then(serde_json::Value::as_str)?;
    let mut parts = id.split('.');
    let (_, who, _) = (parts.next()?, parts.next()?, parts.next()?);
    let ball_segment = who.strip_prefix('S').is_some_and(|d| !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit()));
    // a ball segment is an event of the ball: reported as "other", never as this player's hit
    Some(if ball_segment { String::new() } else { who.to_string() })
}

/// The events of `label` from an `events.json` text: `(kept, other, outside_clip, unattributed)`.
///
/// `t_sim` is on the simulation axis; the clip axis starts at `t0` seconds. An event of this player is a record
/// of the match: kept as `kind = tur`, sorted by time. A malformed entry is an error, not a skipped event.
fn read_events(text: &str, label: &str, t0: f64, n: usize, fps: f64) -> Result<(Vec<Event>, usize, usize, usize)> {
    let v: serde_json::Value =
        serde_json::from_str(text).map_err(|e| bad(format!("events.json is not valid JSON: {e}")))?;
    let list = v.as_array().ok_or_else(|| bad("events.json is not a list"))?;
    let (mut keep, mut other, mut outside, mut unattributed) = (Vec::new(), 0usize, 0usize, 0usize);
    for (i, e) in list.iter().enumerate() {
        let o = e.as_object().ok_or_else(|| bad(format!("events.json entry {i} is not an object")))?;
        let tur = o
            .get("tur")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| bad(format!("events.json entry {i} has no 'tur'")))?;
        if STEP_KINDS.contains(&tur) {
            continue;
        }
        match event_player(o) {
            Some(p) if p == label => {}
            Some(_) => {
                other += 1;
                continue;
            }
            None => {
                unattributed += 1;
                continue;
            }
        }
        let ts = o
            .get("t_sim")
            .and_then(serde_json::Value::as_f64)
            .filter(|x| x.is_finite())
            .ok_or_else(|| bad(format!("events.json entry {i} ({tur}) has no finite 't_sim'")))?;
        let t = ts - t0;
        let tick = (t * fps + 1e-6).floor();
        if tick < 0.0 || tick >= n as f64 {
            outside += 1;
            continue;
        }
        let kind = tur.to_string();
        if !mjbx_core::clipdata::is_event_kind(&kind) {
            return Err(bad(format!("events.json entry {i}: kind {kind:?} is not an event kind")));
        }
        let frame_sub = mjbx_core::time::frame_sub_of(t, 0.0).map_err(|e| IoError::core(Stage::Structure, e))?;
        keep.push(Event { kind, t_sim: t, frame_sub });
    }
    keep.sort_by(|a, b| (a.t_sim, a.kind.as_str()).partial_cmp(&(b.t_sim, b.kind.as_str())).expect("finite"));
    Ok((keep, other, outside, unattributed))
}

fn bad(msg: impl Into<String>) -> IoError {
    IoError::data(Stage::Structure, msg)
}

fn floats(a: &NpyArray, what: &str) -> Result<Vec<f64>> {
    match a.descr.as_str() {
        "<f8" => a.f64s(),
        "<f4" => Ok(a.data.as_chunks::<4>().0.iter().map(|c| f64::from(f32::from_le_bytes(*c))).collect()),
        d => Err(bad(format!("{what} has dtype {d}; <f8 or <f4 is required"))),
    }
}

/// Import one player of a record.
pub fn import_rec(rec_npz: &[u8], opt: &RecOptions<'_>, limits: &Limits) -> Result<(ClipFile, RecReport)> {
    if !opt.foot_flags_none {
        return Err(IoError::unsupported(
            Stage::Structure,
            "match-rec has no foot contact flags; pass --foot-flags none to write them as all false (the sidecar records it)",
        ));
    }
    if opt.label.is_empty() || !opt.label.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
        return Err(bad(format!("label {:?} is not a plain name", opt.label)));
    }
    if opt.stride == 0 || 600 % opt.stride != 0 {
        return Err(bad(format!("stride {} must be a divisor of 600", opt.stride)));
    }
    if opt.name.is_empty() || !opt.name.is_ascii() {
        return Err(bad("the clip name must be non-empty ASCII"));
    }
    let arrays = read_npz(rec_npz, limits)?;
    let key = format!("qpos_{}", opt.label);
    let a = arrays.get(&key).ok_or_else(|| bad(format!("record has no array '{key}'")))?;
    if a.shape.len() != 2 {
        return Err(bad(format!("{key} has shape {:?}, expected (n, nq)", a.shape)));
    }
    let (rows, nq) = (a.shape[0], a.shape[1]);
    if rows == 0 {
        return Err(IoError::data(Stage::Structure, format!("{key} has no samples")));
    }
    if nq != 7 + opt.joint_names.len() {
        return Err(bad(format!(
            "{key} has {nq} columns but 7 + {} hinge names = {}",
            opt.joint_names.len(),
            7 + opt.joint_names.len()
        )));
    }
    let q = floats(a, &key)?;
    if q.iter().any(|v| !v.is_finite()) {
        return Err(IoError::core(Stage::Structure, mjbx_core::CoreError::NonFinite(key.clone())));
    }
    // time offset from t_step: must be a consecutive 600 Hz grid
    let t0_step = match arrays.get("t_step") {
        Some(ts) => {
            if ts.descr != "<i8" || ts.shape != [rows] {
                return Err(bad(format!("t_step is {} {:?}, expected <i8 ({rows},)", ts.descr, ts.shape)));
            }
            let v = ts.i64s()?;
            if v.windows(2).any(|w| w[1] != w[0] + 1) {
                return Err(bad("t_step is not consecutive; the record is not a plain 600 Hz grid"));
            }
            v[0]
        }
        None => 0,
    };
    let qvel_key = format!("qvel_{}", opt.label);
    let qvel_all = match arrays.get(&qvel_key) {
        Some(a) => {
            if a.shape != [rows, nq - 1] {
                return Err(bad(format!("{qvel_key} has shape {:?}, expected ({rows}, {})", a.shape, nq - 1)));
            }
            let v = floats(a, &qvel_key)?;
            if v.iter().any(|x| !x.is_finite()) {
                return Err(IoError::core(Stage::Structure, mjbx_core::CoreError::NonFinite(qvel_key.clone())));
            }
            Some(v)
        }
        None => None,
    };

    let n = (rows - 1) / opt.stride + 1;
    let fps_stored = 600.0 / opt.stride as f64;
    let (fps, _) = Fps::from_f64(fps_stored).map_err(|e| IoError::core(Stage::Structure, e))?;
    let idx: Vec<usize> = (0..n).map(|i| i * opt.stride).collect();
    let mut root_quat: Vec<Quat> =
        idx.iter().map(|&r| Quat::new(q[r * nq + 3], q[r * nq + 4], q[r * nq + 5], q[r * nq + 6])).collect();
    let quat_flips = quat::make_continuous(&mut root_quat).map_err(|e| IoError::core(Stage::Structure, e))?;
    let mut joints = BTreeMap::new();
    for (k, name) in opt.joint_names.iter().enumerate() {
        if joints.insert(name.clone(), idx.iter().map(|&r| q[r * nq + 7 + k]).collect::<Vec<f64>>()).is_some() {
            return Err(bad(format!("joint name {name:?} appears twice")));
        }
    }
    let qvel = qvel_all.map(|v| {
        let nv = nq - 1;
        Matrix { rows: n, cols: nv, data: idx.iter().flat_map(|&r| v[r * nv..(r + 1) * nv].iter().copied()).collect() }
    });
    let (events, events_other, events_outside, events_unattributed) = match opt.events_json {
        Some(text) => read_events(text, opt.label, t0_step as f64 / 600.0, n, fps_stored)?,
        None => (Vec::new(), 0, 0, 0),
    };
    let events_kept = events.len();
    let clip = Clip {
        rev: REV_2,
        fps_stored,
        fps,
        t: (0..n).map(|i| i as f64 / fps_stored).collect(),
        root_pos: idx.iter().map(|&r| [q[r * nq], q[r * nq + 1], q[r * nq + 2]]).collect(),
        root_quat,
        joints,
        contact_frame: -1,
        site_pos: None,
        foot_contact_left: vec![false; n],
        foot_contact_right: vec![false; n],
        t_tick: Some((0..n as i64).map(|i| i * opt.stride as i64).collect()),
        qvel,
        contact_flags: None,
        contact_names: vec![],
        events,
        model_digest: None,
        synthetic: false,
        sim_time_of_clip_zero_s: Some(t0_step as f64 / 600.0),
    };
    let rec_sha256 = sha256_hex(rec_npz);
    let mut meta_extra = BTreeMap::new();
    meta_extra.insert(
        "import".to_string(),
        json!({"source": "match-rec", "label": opt.label, "rec_sha256": rec_sha256, "rec_frames": rows, "stride": opt.stride,
               "foot_contact_flags": "none", "joint_names_source": opt.joint_source,
               "events": if opt.events_json.is_some() { "imported" } else { "none" },
               "events_kept": events_kept, "events_outside_clip": events_outside,
               "events_unattributed": events_unattributed,
               "events_sha256": opt.events_json.map(|t| sha256_hex(t.as_bytes())),
               "qvel_dtype": arrays.get(&qvel_key).map(|a| a.descr.clone()), "qpos_dtype": a.descr}),
    );
    let mut arrays_extra = BTreeMap::new();
    arrays_extra.insert("joint_names".to_string(), NpyArray::from_strings(&opt.joint_names)?);
    let cf = ClipFile {
        clip: qvel_check(clip)?,
        name: opt.name.to_string(),
        site: None,
        meta_extra,
        arrays_extra,
        has_sidecar: true,
        sidecar_keys: Default::default(),
    };
    cf.clip.validate().map_err(|e| IoError::core(Stage::Rules, e))?;
    let report = RecReport {
        rec_frames: rows,
        clip_frames: n,
        dropped_tail: rows - 1 - (n - 1) * opt.stride,
        quat_flips,
        qvel_imported: cf.clip.qvel.is_some(),
        rec_sha256,
        events_kept,
        events_other,
        events_outside,
        events_unattributed,
    };
    Ok((cf, report))
}

fn qvel_check(clip: Clip) -> Result<Clip> {
    crate::clipfile::check_io_rules(&clip)?;
    Ok(clip)
}

/// Write the joint ranges of the MJCF model into the sidecar of an imported clip, so that gate X01 of `mjbx check` can
/// compare them with the rig (#67 item 5).
///
/// The key is `joint_ranges` (name to `[lo, hi]` in radians, the form the Blender exporter writes and X01 reads).
/// A hinge with no range in the model (unlimited, or `limited="false"`) gets no entry: X01 then says the clip carries no
/// range for it (NOTM), which is true. The outcome is recorded in `import.joint_ranges` (`source`, the hinges
/// written and the hinges left out). A model the range reader cannot parse writes nothing and records why
/// (`import.joint_ranges.error`), never a partial table; a hinge name of the clip that the model does not define is
/// listed in `missing` and gets no entry. Nothing is guessed.
pub fn add_joint_ranges_from_mjcf(cf: &mut ClipFile, xml: &str) {
    use crate::check::mjcf::Model;
    let mut note = serde_json::Map::new();
    // `mjbx check` X01 compares these ranges with a rig only when the rig is not this very model
    note.insert("model_sha256".into(), json!(sha256_hex(xml.as_bytes())));
    match Model::parse(xml) {
        Err(e) => {
            note.insert("error".into(), json!(e));
        }
        Ok(model) => {
            let (mut ranges, mut unlimited, mut missing) = (serde_json::Map::new(), Vec::new(), Vec::new());
            for name in cf.clip.joints.keys() {
                match model.hinge(name).map(|h| h.range) {
                    None => missing.push(name.clone()),
                    Some(None) => unlimited.push(name.clone()),
                    Some(Some(r)) => {
                        ranges.insert(name.clone(), json!([r[0], r[1]]));
                    }
                }
            }
            note.insert("source".into(), json!("model"));
            note.insert("written".into(), json!(ranges.keys().collect::<Vec<_>>()));
            note.insert("unlimited".into(), json!(unlimited));
            note.insert("missing".into(), json!(missing));
            if !ranges.is_empty() {
                cf.meta_extra.insert("joint_ranges".to_string(), serde_json::Value::Object(ranges));
            }
        }
    }
    if let Some(serde_json::Value::Object(i)) = cf.meta_extra.get_mut("import") {
        i.insert("joint_ranges".into(), serde_json::Value::Object(note));
    }
}

/// Hinge names of an MJCF model in document order (MuJoCo's joint order), root free joint excluded.
///
/// This is a tag scanner, not an XML parser: it understands comments, CDATA, quoted attributes and element
/// nesting, and it refuses what it cannot name with certainty: an unnamed joint outside `<default>`, a
/// joint type other than hinge after the root, a `type` set inside a `<default>`, a model whose first joint
/// is not free.
pub fn joint_names_from_mjcf(xml: &str) -> Result<Vec<String>> {
    let unsup = |m: String| IoError::unsupported(Stage::Structure, format!("model.xml: {m}"));
    let b = xml.as_bytes();
    let mut i = 0;
    let mut stack: Vec<String> = Vec::new();
    let mut seen_root = false;
    let mut names = Vec::new();
    while i < b.len() {
        if b[i] != b'<' {
            i += 1;
            continue;
        }
        let rest = &xml[i..];
        if rest.starts_with("<!--") {
            i += rest.find("-->").ok_or_else(|| unsup("unterminated comment".into()))? + 3;
            continue;
        }
        if rest.starts_with("<![CDATA[") {
            i += rest.find("]]>").ok_or_else(|| unsup("unterminated CDATA".into()))? + 3;
            continue;
        }
        if rest.starts_with("<?") || rest.starts_with("<!") {
            i += rest.find('>').ok_or_else(|| unsup("unterminated declaration".into()))? + 1;
            continue;
        }
        // find the end of the tag, skipping quoted values
        let mut j = i + 1;
        let mut quote = 0u8;
        while j < b.len() {
            let c = b[j];
            if quote != 0 {
                if c == quote {
                    quote = 0;
                }
            } else if c == b'"' || c == 39 {
                quote = c;
            } else if c == b'>' {
                break;
            }
            j += 1;
        }
        if j >= b.len() {
            return Err(unsup("unterminated tag".into()));
        }
        let inner = &xml[i + 1..j];
        i = j + 1;
        if let Some(close) = inner.strip_prefix('/') {
            let nm = close.trim();
            if stack.pop().as_deref() != Some(nm) {
                return Err(unsup(format!("mismatched closing tag </{nm}>")));
            }
            continue;
        }
        let self_closing = inner.ends_with('/');
        let inner = inner.trim_end_matches('/');
        let name_end = inner.find(|c: char| c.is_whitespace()).unwrap_or(inner.len());
        let (tag, attrs) = (&inner[..name_end], &inner[name_end..]);
        let attr = parse_attrs(attrs).map_err(unsup)?;
        let in_default = stack.iter().any(|s| s == "default");
        // <joint> inside <equality> and <tendon> refers to a joint, it does not define one
        let is_reference = stack.iter().any(|s| s == "equality" || s == "tendon");
        if (tag == "joint" || tag == "freejoint") && !is_reference {
            if in_default {
                if attr.contains_key("type") {
                    return Err(unsup("a <default> sets a joint type; joint types by class are not resolved".into()));
                }
            } else {
                let ty = if tag == "freejoint" { "free" } else { attr.get("type").map_or("hinge", String::as_str) };
                if !seen_root {
                    if ty != "free" {
                        return Err(unsup(format!("the first joint is a {ty} joint; a free root joint is required")));
                    }
                    seen_root = true;
                } else {
                    if ty != "hinge" {
                        return Err(unsup(format!("joint type {ty:?} is not covered by rev 1 and rev 2 clips")));
                    }
                    let nm = attr.get("name").ok_or_else(|| unsup("a joint without a name cannot be mapped".into()))?;
                    names.push(nm.clone());
                }
            }
        }
        if !self_closing {
            stack.push(tag.to_string());
        }
    }
    if !stack.is_empty() {
        return Err(unsup("unclosed elements".into()));
    }
    if !seen_root {
        return Err(unsup("no joint found".into()));
    }
    Ok(names)
}

pub(crate) fn parse_attrs(s: &str) -> std::result::Result<BTreeMap<String, String>, String> {
    let b = s.as_bytes();
    let mut out = BTreeMap::new();
    let mut i = 0;
    while i < b.len() {
        while i < b.len() && b[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= b.len() {
            break;
        }
        let k0 = i;
        while i < b.len() && b[i] != b'=' && !b[i].is_ascii_whitespace() {
            i += 1;
        }
        let key = &s[k0..i];
        while i < b.len() && b[i].is_ascii_whitespace() {
            i += 1;
        }
        if b.get(i) != Some(&b'=') {
            return Err(format!("attribute {key:?} has no value"));
        }
        i += 1;
        while i < b.len() && b[i].is_ascii_whitespace() {
            i += 1;
        }
        let q = *b.get(i).ok_or("attribute value expected")?;
        if q != b'"' && q != 39 {
            return Err(format!("attribute {key:?} is not quoted"));
        }
        i += 1;
        let v0 = i;
        while i < b.len() && b[i] != q {
            i += 1;
        }
        if i >= b.len() {
            return Err("unterminated attribute value".into());
        }
        if out.insert(key.to_string(), s[v0..i].to_string()).is_some() {
            return Err(format!("duplicate attribute {key:?}"));
        }
        i += 1;
    }
    Ok(out)
}
