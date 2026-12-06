//! Reading `physanim-clip` rev 1 and rev 2, writing rev 2.
//!
//! A clip is an `.npz` plus an optional JSON sidecar. The reader runs these stages in order and the first
//! failure is an error that names its stage (`Stage`): container, sidecar, structure, rules, cross-check,
//! optional arrays. It never returns a partly read clip. Arrays and sidecar keys the format does not know
//! are carried verbatim, so a read-write cycle loses nothing.

use std::collections::{BTreeMap, BTreeSet};

use mjbx_core::clipdata::{Clip, ClipMeta, Event, FORMAT, FlagMatrix, Matrix, ModelDigest, REV_1, REV_2};
use mjbx_core::quat::{self, Quat};
use mjbx_core::time::Fps;
use serde_json::{Map, Value, json};

use crate::error::{IoError, Result, Stage};
use crate::json;
use crate::limits::Limits;
use crate::npy::NpyArray;
use crate::npz::{read_npz, write_npz};

/// Arrays every clip has.
pub const REQUIRED: [&str; 8] =
    ["fps", "t", "root_pos", "root_quat", "contact_frame", "site_pos", "foot_contact_left", "foot_contact_right"];
/// Arrays only rev 2 has.
pub const REV2_ARRAYS: [&str; 4] = ["t_tick", "qvel", "contact_flags", "contact_names"];
/// Optional rev 1 arrays (carried verbatim, checked by [`check_qpos`] and friends).
pub const OPTIONAL_ARRAYS: [&str; 3] = ["qpos", "site_world", "joint_names"];
/// Sidecar keys this crate interprets; every other key is carried verbatim.
pub const KNOWN_META_KEYS: [&str; 11] = [
    "format",
    "rev",
    "name",
    "fps",
    "frames",
    "contact_frame",
    "site",
    "events",
    "model_digest",
    "synthetic",
    "sim_time_of_clip_zero_s",
];
/// Sidecar keys outside [`KNOWN_META_KEYS`] that the cross-check stage validates against the arrays.
pub const CROSS_CHECKED_META_KEYS: [&str; 2] = ["duration_s", "joints"];
/// Tolerance of the `qpos` versus named-array cross-check.
// threshold-source: M (float64 cross-check precision between qpos and named arrays)
pub const QPOS_TOL: f64 = 1e-9;
/// Tolerance of the `site_world` versus `site_pos` cross-check, metres.
// threshold-source: M (CLIP_FORMAT.md contact-frame site_world vs root_pos + R*site_pos tolerance)
pub const SITE_TOL_M: f64 = 1e-6;

/// A clip as it sits in a file: the typed clip plus everything the format carries around it.
#[derive(Clone, Debug, PartialEq)]
pub struct ClipFile {
    /// The typed clip (revision in `clip.rev`).
    pub clip: Clip,
    /// Sidecar `name` (empty when absent).
    pub name: String,
    /// Sidecar `site`.
    pub site: Option<String>,
    /// Sidecar keys this crate does not interpret, verbatim.
    pub meta_extra: BTreeMap<String, Value>,
    /// Arrays this crate does not interpret (including the optional rev 1 arrays), verbatim.
    pub arrays_extra: BTreeMap<String, NpyArray>,
    /// Whether a sidecar was read.
    pub has_sidecar: bool,
    /// Every key the sidecar had, interpreted or not (for coverage accounting).
    pub sidecar_keys: BTreeSet<String>,
}

fn st(msg: String) -> IoError {
    IoError::data(Stage::Structure, msg)
}

fn take(map: &mut BTreeMap<String, NpyArray>, name: &str) -> Result<NpyArray> {
    map.remove(name).ok_or_else(|| {
        let hint = if name == "site_pos" && map.contains_key("face_site_pos") {
            " (found 'face_site_pos', a pre-rev-1 name that this reader does not map)"
        } else {
            ""
        };
        st(format!("required array '{name}' is missing{hint}"))
    })
}

fn want_shape(name: &str, a: &NpyArray, shape: &[usize]) -> Result<()> {
    if a.shape != shape {
        return Err(st(format!("array '{name}' has shape {:?}, expected {shape:?}", a.shape)));
    }
    Ok(())
}

fn f64s_of(name: &str, a: &NpyArray) -> Result<Vec<f64>> {
    if a.descr != "<f8" {
        return Err(st(format!("array '{name}' has dtype {}, expected <f8", a.descr)));
    }
    a.f64s()
}

fn vec3(v: &[f64]) -> Vec<[f64; 3]> {
    v.as_chunks::<3>().0.iter().map(|c| [c[0], c[1], c[2]]).collect()
}

/// Build a [`ClipFile`] from the arrays of an `.npz` and an optional sidecar text. Stages 2 to 6.
pub fn clip_from_parts(
    mut arrays: BTreeMap<String, NpyArray>,
    sidecar: Option<&str>,
    limits: &Limits,
) -> Result<ClipFile> {
    // ---- sidecar syntax and revision
    let mut meta_extra = BTreeMap::new();
    let mut sidecar_keys = BTreeSet::new();
    let mut meta = None;
    let mut raw_obj = None;
    if let Some(text) = sidecar {
        if text.len() as u64 > limits.max_sidecar_bytes {
            return Err(IoError::limit(Stage::Sidecar, format!("sidecar of {} bytes exceeds the limit", text.len())));
        }
        let value = json::parse_strict(text, Stage::Sidecar)?;
        let Value::Object(obj) = value else {
            return Err(IoError::data(Stage::Sidecar, "the sidecar must be a JSON object"));
        };
        for key in ["format", "rev", "fps"] {
            if !obj.contains_key(key) {
                return Err(IoError::data(Stage::Sidecar, format!("sidecar key '{key}' is missing")));
            }
        }
        let text = text.strip_prefix('\u{feff}').unwrap_or(text);
        let m = ClipMeta::from_json(text).map_err(|e| IoError::core(Stage::Sidecar, e))?;
        if m.rev == REV_2 {
            for key in ["name", "frames", "contact_frame"] {
                if !obj.contains_key(key) {
                    return Err(IoError::data(Stage::Sidecar, format!("rev 2 sidecar key '{key}' is missing")));
                }
            }
            if let Some(Value::Array(evs)) = obj.get("events") {
                for (i, e) in evs.iter().enumerate() {
                    let ok = e.as_object().is_some_and(|o| {
                        o.len() == 3 && ["kind", "t_sim", "frame_sub"].iter().all(|k| o.contains_key(*k))
                    });
                    if !ok {
                        return Err(IoError::data(
                            Stage::Sidecar,
                            format!("event {i} must have exactly the keys kind, t_sim, frame_sub"),
                        ));
                    }
                }
            }
        }
        for (k, v) in &obj {
            sidecar_keys.insert(k.clone());
            if !KNOWN_META_KEYS.contains(&k.as_str()) {
                meta_extra.insert(k.clone(), v.clone());
            }
        }
        meta = Some(m);
        raw_obj = Some(obj);
    }
    let rev = meta.as_ref().map_or(REV_1, |m| m.rev);

    // ---- structure
    let a_fps = take(&mut arrays, "fps")?;
    want_shape("fps", &a_fps, &[])?;
    let fps_stored = f64s_of("fps", &a_fps)?[0];
    let (fps, _) = Fps::from_f64(fps_stored).map_err(|e| IoError::core(Stage::Structure, e))?;
    let a_t = take(&mut arrays, "t")?;
    if a_t.shape.len() != 1 {
        return Err(st(format!("array 't' has shape {:?}, expected (N,)", a_t.shape)));
    }
    let n = a_t.shape[0];
    let t = f64s_of("t", &a_t)?;
    let a = take(&mut arrays, "root_pos")?;
    want_shape("root_pos", &a, &[n, 3])?;
    let root_pos = vec3(&f64s_of("root_pos", &a)?);
    let a = take(&mut arrays, "root_quat")?;
    want_shape("root_quat", &a, &[n, 4])?;
    let root_quat: Vec<Quat> =
        f64s_of("root_quat", &a)?.as_chunks::<4>().0.iter().map(|c| Quat::new(c[0], c[1], c[2], c[3])).collect();
    let a = take(&mut arrays, "contact_frame")?;
    want_shape("contact_frame", &a, &[])?;
    if a.descr != "<i8" {
        return Err(st(format!("array 'contact_frame' has dtype {}, expected <i8", a.descr)));
    }
    let contact_frame = a.i64s()?[0];
    let a = take(&mut arrays, "site_pos")?;
    want_shape("site_pos", &a, &[3])?;
    let sp = f64s_of("site_pos", &a)?;
    let site_pos = match sp.iter().filter(|v| v.is_nan()).count() {
        0 => Some([sp[0], sp[1], sp[2]]),
        3 => None,
        _ => return Err(st("array 'site_pos' mixes NaN and numbers (all NaN means no site)".into())),
    };
    let mut flags = Vec::new();
    for name in ["foot_contact_left", "foot_contact_right"] {
        let a = take(&mut arrays, name)?;
        want_shape(name, &a, &[n])?;
        flags.push(a.bools().map_err(|e| st(format!("array '{name}': {}", e.msg)))?);
    }
    let foot_contact_right = flags.pop().unwrap_or_default();
    let foot_contact_left = flags.pop().unwrap_or_default();
    let joint_keys: Vec<String> = arrays.keys().filter(|k| k.starts_with("q_")).cloned().collect();
    let mut joints = BTreeMap::new();
    for key in joint_keys {
        let a = arrays.remove(&key).unwrap_or_else(|| NpyArray { descr: String::new(), shape: vec![], data: vec![] });
        want_shape(&key, &a, &[n])?;
        joints.insert(key[2..].to_string(), f64s_of(&key, &a)?);
    }
    if joints.is_empty() {
        return Err(st("no q_<joint> arrays".into()));
    }

    // ---- rev 2 arrays (read for every revision; `Clip::validate` refuses them in rev 1)
    let t_tick = match arrays.remove("t_tick") {
        Some(a) => {
            want_shape("t_tick", &a, &[n])?;
            Some(a.i64s().map_err(|e| st(format!("array 't_tick': {}", e.msg)))?)
        }
        None => None,
    };
    let qvel = match arrays.remove("qvel") {
        Some(a) => {
            if a.shape.len() != 2 || a.shape[0] != n {
                return Err(st(format!("array 'qvel' has shape {:?}, expected (N, nv)", a.shape)));
            }
            Some(Matrix { rows: a.shape[0], cols: a.shape[1], data: f64s_of("qvel", &a)? })
        }
        None => None,
    };
    let contact_flags = match arrays.remove("contact_flags") {
        Some(a) => {
            if a.shape.len() != 2 {
                return Err(st(format!("array 'contact_flags' has shape {:?}, expected (n600, F)", a.shape)));
            }
            Some(FlagMatrix {
                rows: a.shape[0],
                cols: a.shape[1],
                data: a.bools().map_err(|e| st(format!("array 'contact_flags': {}", e.msg)))?,
            })
        }
        None => None,
    };
    let contact_names = match arrays.remove("contact_names") {
        Some(a) => {
            if a.shape.len() != 1 {
                return Err(st(format!("array 'contact_names' has shape {:?}, expected (F,)", a.shape)));
            }
            a.strings().map_err(|e| st(format!("array 'contact_names': {}", e.msg)))?
        }
        None => vec![],
    };

    let (events, model_digest, synthetic, sim_zero, name, site) = match &meta {
        Some(m) => (
            m.events.clone(),
            m.model_digest.clone(),
            m.synthetic,
            m.sim_time_of_clip_zero_s,
            m.name.clone(),
            m.site.clone(),
        ),
        None => (vec![], None, false, None, String::new(), None),
    };
    let clip = Clip {
        rev,
        fps_stored,
        fps,
        t,
        root_pos,
        root_quat,
        joints,
        contact_frame,
        site_pos,
        foot_contact_left,
        foot_contact_right,
        t_tick,
        qvel,
        contact_flags,
        contact_names,
        events,
        model_digest,
        synthetic,
        sim_time_of_clip_zero_s: sim_zero,
    };

    // ---- rules
    clip.validate().map_err(|e| IoError::core(Stage::Rules, e))?;
    check_io_rules(&clip)?;

    // ---- sidecar against arrays
    if let (Some(m), Some(obj)) = (&meta, &raw_obj) {
        let cross = |msg: String| IoError::data(Stage::Cross, msg);
        if m.fps != fps_stored {
            return Err(cross(format!("sidecar fps {} differs from array fps {fps_stored}", m.fps)));
        }
        if obj.contains_key("frames") && m.frames != n {
            return Err(cross(format!("sidecar frames {} differs from the {n} frames of the arrays", m.frames)));
        }
        if obj.contains_key("contact_frame") && m.contact_frame != contact_frame {
            return Err(cross(format!(
                "sidecar contact_frame {} differs from array contact_frame {contact_frame}",
                m.contact_frame
            )));
        }
        if let Some(d) = obj.get("duration_s") {
            let want = (n - 1) as f64 / fps_stored;
            match d.as_f64() {
                Some(x) if (x - want).abs() <= 1e-9 * want.abs().max(1.0) => {}
                _ => return Err(cross(format!("sidecar duration_s {d} differs from (frames - 1) / fps = {want}"))),
            }
        }
        if let Some(j) = obj.get("joints") {
            let listed: Option<BTreeSet<&str>> = match j {
                Value::Array(a) => a.iter().map(Value::as_str).collect(),
                Value::Object(o) => Some(o.keys().map(String::as_str).collect()),
                _ => None,
            };
            let have: BTreeSet<&str> = clip.joints.keys().map(String::as_str).collect();
            match listed {
                Some(l) if l == have => {}
                _ => return Err(cross("sidecar joints do not list the hinges of the q_<joint> arrays".into())),
            }
        }
    }

    // ---- optional arrays: structure only (values are checked by check_qpos and friends)
    let opt = |msg: String| IoError::data(Stage::Optional, msg);
    if let Some(a) = arrays.get("qpos")
        && (a.descr != "<f8" || a.shape.len() != 2 || a.shape[0] != n)
    {
        return Err(opt(format!("array 'qpos' is {} {:?}, expected <f8 (N, nq)", a.descr, a.shape)));
    }
    if let Some(a) = arrays.get("site_world")
        && (a.descr != "<f8" || a.shape != [n, 3])
    {
        return Err(opt(format!("array 'site_world' is {} {:?}, expected <f8 (N, 3)", a.descr, a.shape)));
    }
    if let Some(a) = arrays.get("joint_names") {
        if a.shape.len() != 1 {
            return Err(opt(format!("array 'joint_names' has shape {:?}, expected (J,)", a.shape)));
        }
        a.strings().map_err(|e| opt(format!("array 'joint_names': {}", e.msg)))?;
    }
    Ok(ClipFile { clip, name, site, meta_extra, arrays_extra: arrays, has_sidecar: meta.is_some(), sidecar_keys })
}

/// Rules that need more than the clip's own arrays or that `Clip::validate` leaves to the file layer.
pub fn check_io_rules(clip: &Clip) -> Result<()> {
    if clip.n() < 2 {
        return Err(IoError::data(
            Stage::Rules,
            format!("a clip needs at least 2 frames (physanim.clip.validate), this one has {}", clip.n()),
        ));
    }
    if clip.rev == REV_2
        && let Some(q) = &clip.qvel
        && q.cols != 6 + clip.joints.len()
    {
        return Err(IoError::data(
            Stage::Rules,
            format!("qvel has {} columns; nv is 6 + {} hinges = {}", q.cols, clip.joints.len(), 6 + clip.joints.len()),
        ));
    }
    Ok(())
}

/// Read a clip from the bytes of an `.npz` and, when there is one, the text of its sidecar.
pub fn read_clip(npz: &[u8], sidecar: Option<&[u8]>, limits: &Limits) -> Result<ClipFile> {
    let arrays = read_npz(npz, limits)?;
    let text = match sidecar {
        Some(b) => {
            if b.len() as u64 > limits.max_sidecar_bytes {
                return Err(IoError::limit(Stage::Sidecar, format!("sidecar of {} bytes exceeds the limit", b.len())));
            }
            Some(
                std::str::from_utf8(b)
                    .map_err(|e| IoError::data(Stage::Sidecar, format!("sidecar is not UTF-8: {e}")))?,
            )
        }
        None => None,
    };
    clip_from_parts(arrays, text, limits)
}

/// The arrays of a clip as they are written: known arrays, then the carried extras (a name clash is an error).
pub fn arrays_of(cf: &ClipFile) -> Result<BTreeMap<String, NpyArray>> {
    let c = &cf.clip;
    let n = c.n();
    let mut m = BTreeMap::new();
    m.insert("fps".to_string(), NpyArray::from_f64(&[], &[c.fps_stored])?);
    m.insert("t".into(), NpyArray::from_f64(&[n], &c.t)?);
    m.insert(
        "root_pos".into(),
        NpyArray::from_f64(&[n, 3], &c.root_pos.iter().flatten().copied().collect::<Vec<_>>())?,
    );
    m.insert(
        "root_quat".into(),
        NpyArray::from_f64(&[n, 4], &c.root_quat.iter().flat_map(|q| q.0).collect::<Vec<_>>())?,
    );
    m.insert("contact_frame".into(), NpyArray::from_i64(&[], &[c.contact_frame])?);
    let sp = c.site_pos.unwrap_or([f64::NAN; 3]);
    m.insert("site_pos".into(), NpyArray::from_f64(&[3], &sp)?);
    m.insert("foot_contact_left".into(), NpyArray::from_bool(&[n], &c.foot_contact_left)?);
    m.insert("foot_contact_right".into(), NpyArray::from_bool(&[n], &c.foot_contact_right)?);
    for (name, v) in &c.joints {
        m.insert(format!("q_{name}"), NpyArray::from_f64(&[n], v)?);
    }
    if let Some(tt) = &c.t_tick {
        m.insert("t_tick".into(), NpyArray::from_i64(&[n], tt)?);
    }
    if let Some(q) = &c.qvel {
        m.insert("qvel".into(), NpyArray::from_f64(&[q.rows, q.cols], &q.data)?);
    }
    if let Some(f) = &c.contact_flags {
        m.insert("contact_flags".into(), NpyArray::from_bool(&[f.rows, f.cols], &f.data)?);
    }
    if !c.contact_names.is_empty() || c.contact_flags.is_some() {
        m.insert("contact_names".into(), NpyArray::from_strings(&c.contact_names)?);
    }
    for (k, a) in &cf.arrays_extra {
        if m.insert(k.clone(), a.clone()).is_some() {
            return Err(IoError::data(Stage::Write, format!("carried array '{k}' clashes with a known array")));
        }
    }
    Ok(m)
}

/// Sidecar keys whose absence and `null` mean the same thing.
const NULLABLE_KEYS: [&str; 5] = ["site", "events", "model_digest", "synthetic", "sim_time_of_clip_zero_s"];
/// Sidecar keys that are real numbers: `30` and `30.0` are the same value.
const FLOAT_KEYS: [&str; 3] = ["fps", "duration_s", "sim_time_of_clip_zero_s"];

fn as_float_number(v: &Value) -> Value {
    match v {
        Value::Number(n) => n.as_f64().and_then(serde_json::Number::from_f64).map_or_else(|| v.clone(), Value::Number),
        other => other.clone(),
    }
}

/// The one canonical form of a sidecar object, used by the writer ([`sidecar_of`]) and by every comparison
/// of a sidecar read from a file with a rewrite. Semantically equal sidecars have equal canonical forms:
/// `null`, `[]` (events) and `false` (synthetic) are the same as an absent key, the real-number keys are
/// floats (`30` is `30.0`), event times are floats. Keys this crate does not interpret are kept verbatim.
pub fn canonical_sidecar(m: &Map<String, Value>) -> Map<String, Value> {
    let mut out = Map::new();
    for (k, v) in m {
        let key = k.as_str();
        if NULLABLE_KEYS.contains(&key) && v.is_null() {
            continue;
        }
        let v = match (key, v) {
            ("events", Value::Array(a)) if a.is_empty() => continue,
            ("synthetic", Value::Bool(false)) => continue,
            ("events", Value::Array(a)) => Value::Array(
                a.iter()
                    .map(|e| match e {
                        Value::Object(o) => Value::Object(
                            o.iter()
                                .map(|(ek, ev)| {
                                    (ek.clone(), if ek == "t_sim" { as_float_number(ev) } else { ev.clone() })
                                })
                                .collect(),
                        ),
                        other => other.clone(),
                    })
                    .collect(),
            ),
            (key, v) if FLOAT_KEYS.contains(&key) => as_float_number(v),
            (_, v) => v.clone(),
        };
        out.insert(k.clone(), v);
    }
    out
}

/// Keys of `m` that the canonical form drops or changes (reported by `upgrade`, never silent).
pub fn sidecar_normalised_keys(m: &Map<String, Value>) -> Vec<String> {
    let c = canonical_sidecar(m);
    m.iter().filter(|(k, v)| c.get(*k) != Some(*v)).map(|(k, _)| k.clone()).collect()
}

/// The sidecar of a clip as a JSON value (rev 2 keys, carried extras).
pub fn sidecar_of(cf: &ClipFile) -> Result<Value> {
    let c = &cf.clip;
    let mut m = Map::new();
    for (k, v) in &cf.meta_extra {
        if KNOWN_META_KEYS.contains(&k.as_str()) {
            return Err(IoError::data(Stage::Write, format!("carried sidecar key '{k}' clashes with a known key")));
        }
        m.insert(k.clone(), v.clone());
    }
    m.insert("format".into(), json!(FORMAT));
    m.insert("rev".into(), json!(c.rev));
    m.insert("name".into(), json!(cf.name));
    m.insert("fps".into(), json!(c.fps_stored));
    m.insert("frames".into(), json!(c.n()));
    m.insert("contact_frame".into(), json!(c.contact_frame));
    if let Some(s) = &cf.site {
        m.insert("site".into(), json!(s));
    }
    if !c.events.is_empty() {
        let evs: Vec<Value> =
            c.events.iter().map(|e| json!({"kind": e.kind, "t_sim": e.t_sim, "frame_sub": e.frame_sub})).collect();
        m.insert("events".into(), Value::Array(evs));
    }
    if let Some(d) = &c.model_digest {
        m.insert(
            "model_digest".into(),
            serde_json::to_value(d).map_err(|e| IoError::data(Stage::Write, format!("model_digest: {e}")))?,
        );
    }
    if c.synthetic {
        m.insert("synthetic".into(), json!(true));
    }
    if let Some(o) = c.sim_time_of_clip_zero_s {
        m.insert("sim_time_of_clip_zero_s".into(), json!(o));
    }
    Ok(Value::Object(canonical_sidecar(&m)))
}

/// Write a rev 2 clip: the `.npz` image and the sidecar text. The clip is validated first; a rev 1 clip is
/// refused (call [`upgrade_to_rev2`]). The output is a pure function of the clip.
pub fn write_clip(cf: &ClipFile) -> Result<(Vec<u8>, String)> {
    if cf.clip.rev != REV_2 {
        return Err(IoError::data(Stage::Write, "only rev 2 is written; upgrade the clip first"));
    }
    cf.clip.validate().map_err(|e| IoError::core(Stage::Write, e))?;
    check_io_rules(&cf.clip).map_err(|mut e| {
        e.stage = Stage::Write;
        e
    })?;
    let npz = write_npz(&arrays_of(cf)?)?;
    let text = json::dumps(&sidecar_of(cf)?);
    Ok((npz, text))
}

/// What [`upgrade_to_rev2`] changed.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct UpgradeReport {
    /// Frames whose root quaternion was negated to make the track sign-continuous.
    pub quat_flips: usize,
    /// Whether the carried `qpos` array had its quaternion columns negated in step.
    pub qpos_adjusted: bool,
}

/// Rev 1 to rev 2: the root quaternion track is made sign-continuous (the same rotations, `q` or `-q`),
/// and when a `qpos` array is carried its quaternion columns follow so it still agrees. Everything else is
/// unchanged. A rev 2 clip is returned as it is.
pub fn upgrade_to_rev2(cf: &ClipFile) -> Result<(ClipFile, UpgradeReport)> {
    let mut out = cf.clone();
    let mut rep = UpgradeReport::default();
    if cf.clip.rev == REV_2 {
        return Ok((out, rep));
    }
    let before = cf.clip.root_quat.clone();
    rep.quat_flips = quat::make_continuous(&mut out.clip.root_quat).map_err(|e| IoError::core(Stage::Write, e))?;
    if rep.quat_flips > 0
        && let Some(qp) = out.arrays_extra.get_mut("qpos")
        && qp.descr == "<f8"
        && qp.shape.len() == 2
        && qp.shape[1] >= 7
        && qp.shape[0] == before.len()
    {
        let nq = qp.shape[1];
        for (i, (b, a)) in before.iter().zip(out.clip.root_quat.iter()).enumerate() {
            if b != a {
                for c in 3..7 {
                    let off = (i * nq + c) * 8;
                    let v = f64::from_le_bytes(qp.data[off..off + 8].try_into().unwrap_or([0; 8]));
                    qp.data[off..off + 8].copy_from_slice(&(-v).to_le_bytes());
                }
            }
        }
        rep.qpos_adjusted = true;
    }
    out.clip.rev = REV_2;
    out.clip.validate().map_err(|e| IoError::core(Stage::Write, e))?;
    Ok((out, rep))
}

/// Outcome of a value-level check of an optional array.
#[derive(Clone, Debug, PartialEq)]
pub enum Check {
    /// Checked and within tolerance; carries the largest deviation.
    Pass(f64),
    /// Checked and within tolerance, but only `compared` of `total` elements could be compared.
    Partial {
        /// Largest deviation among the compared elements.
        worst: f64,
        /// Elements compared.
        compared: usize,
        /// Elements the array holds.
        total: usize,
    },
    /// Checked and outside tolerance.
    Fail(String),
    /// The check applies but its inputs are not in the file.
    NotMeasured(String),
    /// The check has nothing to compare for this clip (the array is kept, not validated).
    NotApplicable(String),
}

/// `joint_names` against the `q_<joint>` arrays: the same set, no duplicates. `None` when absent.
pub fn check_joint_names(cf: &ClipFile) -> Option<Check> {
    let a = cf.arrays_extra.get("joint_names")?;
    let names = match a.strings() {
        Ok(v) => v,
        Err(e) => return Some(Check::Fail(e.msg)),
    };
    let set: BTreeSet<&str> = names.iter().map(String::as_str).collect();
    if set.len() != names.len() {
        return Some(Check::Fail("joint_names holds a duplicate".into()));
    }
    let have: BTreeSet<&str> = cf.clip.joints.keys().map(String::as_str).collect();
    if set != have {
        return Some(Check::Fail(format!("joint_names ({}) and q_<joint> arrays ({}) differ", set.len(), have.len())));
    }
    Some(Check::Pass(0.0))
}

/// `qpos` against `root_pos`, `root_quat` and the named hinges (in `joint_names` order). `None` when absent.
pub fn check_qpos(cf: &ClipFile) -> Option<Check> {
    let a = cf.arrays_extra.get("qpos")?;
    let Some(jn) = cf.arrays_extra.get("joint_names") else {
        return Some(Check::NotMeasured(
            "qpos is present but joint_names is not, so its hinge columns cannot be assigned".into(),
        ));
    };
    let names = match jn.strings() {
        Ok(v) => v,
        Err(e) => return Some(Check::Fail(e.msg)),
    };
    let nq = a.shape[1];
    if nq != 7 + names.len() {
        return Some(Check::Fail(format!("qpos has {nq} columns, expected 7 + {} joints", names.len())));
    }
    let q = match a.f64s() {
        Ok(v) => v,
        Err(e) => return Some(Check::Fail(e.msg)),
    };
    let c = &cf.clip;
    let mut worst = 0.0f64;
    for i in 0..c.n() {
        let row = &q[i * nq..(i + 1) * nq];
        let mut upd = |x: f64, y: f64| worst = worst.max((x - y).abs());
        for k in 0..3 {
            upd(row[k], c.root_pos[i][k]);
        }
        for k in 0..4 {
            upd(row[3 + k], c.root_quat[i].0[k]);
        }
        for (k, nm) in names.iter().enumerate() {
            match c.joints.get(nm) {
                Some(v) => upd(row[7 + k], v[i]),
                None => return Some(Check::Fail(format!("joint_names lists '{nm}' but there is no q_{nm}"))),
            }
        }
        if row.iter().any(|v| !v.is_finite()) {
            return Some(Check::Fail(format!("qpos row {i} is not finite")));
        }
    }
    if worst > QPOS_TOL {
        return Some(Check::Fail(format!("qpos differs from the named arrays by {worst:e} (tolerance {QPOS_TOL:e})")));
    }
    Some(Check::Pass(worst))
}

/// `site_world` finite everywhere and, when the clip has a contact frame and a site, equal at that frame to
/// `root_pos + R(root_quat) * site_pos` (the rule of `CLIP_FORMAT.md`; [T] the convention is rotate by the
/// root quaternion, then translate). A gap above [`SITE_TOL_M`] is a `Fail`. `None` when absent.
pub fn check_site_world(cf: &ClipFile) -> Option<Check> {
    let a = cf.arrays_extra.get("site_world")?;
    let w = match a.f64s() {
        Ok(v) => v,
        Err(e) => return Some(Check::Fail(e.msg)),
    };
    if w.iter().any(|v| !v.is_finite()) {
        return Some(Check::Fail("site_world is not finite".into()));
    }
    let c = &cf.clip;
    let (Some(sp), cf_idx) = (c.site_pos, c.contact_frame) else {
        return Some(Check::NotApplicable(
            "site_world is present but the clip has no site_pos, so there is nothing to compare it with".into(),
        ));
    };
    if cf_idx < 0 {
        return Some(Check::NotApplicable(
            "site_world is present but the clip has no contact frame, so there is no row to compare".into(),
        ));
    }
    let i = cf_idx as usize;
    let q = c.root_quat[i];
    let rotated = q.mul(Quat::new(0.0, sp[0], sp[1], sp[2])).mul(q.conj());
    let mut worst = 0.0f64;
    for k in 0..3 {
        let expect = c.root_pos[i][k] + rotated.0[k + 1];
        worst = worst.max((w[i * 3 + k] - expect).abs());
    }
    if worst > SITE_TOL_M {
        return Some(Check::Fail(format!("site_world at the contact frame is {worst:e} m from root_pos + R*site_pos")));
    }
    // Only the contact frame has a rule (the site moves relative to the root at every other frame), so
    // one row of N was compared. The rest is reported as not compared, never as validated.
    if w.len() == 3 { Some(Check::Pass(worst)) } else { Some(Check::Partial { worst, compared: 3, total: w.len() }) }
}

/// Parse an `Event` list helper for callers that build clips.
pub fn event(kind: &str, t_sim: f64, t0: f64) -> Result<Event> {
    let frame_sub = mjbx_core::time::frame_sub_of(t_sim, t0).map_err(|e| IoError::core(Stage::Rules, e))?;
    Ok(Event { kind: kind.to_string(), t_sim, frame_sub })
}

/// A model digest value for callers that build clips.
pub fn digest(hash: &str) -> ModelDigest {
    ModelDigest { format: "physanim-model-digest".into(), rev: 1, hash: hash.into(), json: None }
}
