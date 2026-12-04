//! The ten gates. Each one builds a [`Tally`] of what it compared and closes it into a [`Record`].

use std::f64::consts::PI;

use mjbx_core::time::Fps;
use serde_json::{Map, Value, json};

use super::digest::{Digest3, is_hash};
use super::kink::{self, KinkStatus};
use super::mjcf::Model;
use super::scene::{Armature, Curves, Prop, Scene, Target, parse_data_path};
use super::{AXIS_TOL_PX, CheckInput, FLIP_MARGIN, RANGE_TOL, Record, SITE_TOL_MM, Tally, close};
use crate::clipfile::{ClipFile, read_clip};
use crate::error::{IoError, Result, Stage};
use crate::json;
use crate::limits::Limits;
use crate::npy::parse_npy;
use crate::npz::sha256_hex;

/// A model digest as given on the command line: the hash and, when a full digest was given, the digest.
pub(crate) struct Given {
    hash: String,
    full: Option<Digest3>,
}

/// Everything the gates read, parsed once. Malformed input is an error here, so a gate never sees it.
pub(crate) struct Ctx {
    cf: ClipFile,
    npz_sha: String,
    has_sidecar: bool,
    sidecar: Map<String, Value>,
    model: Option<Model>,
    given_digest: Option<Given>,
    scene: Option<Scene>,
    com: Option<Vec<[f64; 3]>>,
    source_sha: Option<String>,
    bin: Option<(String, usize)>,
    bin_json: Option<Value>,
    axis: Option<Value>,
    allow_synthetic: bool,
    /// `--scene-frame-start`: the scene start frame the caller states for a clip whose sidecar has no `scene_frame_start`.
    frame_start_arg: Option<i64>,
    /// Scene frames per clip step: the clip runs at `density` times the scene rate (`scene_density`).
    density: Option<u64>,
}

fn data(m: impl Into<String>) -> IoError {
    IoError::data(Stage::Structure, m)
}

fn text(f: &super::NamedBytes<'_>) -> Result<String> {
    String::from_utf8(f.bytes.to_vec()).map_err(|_| data(format!("{} is not UTF-8", f.name)))
}

/// Sidecar keys the gates read.
const SIDECAR_KEYS: [&str; 6] =
    ["joints", "joint_ranges", "clip_npz_sha256", "source_sha256", "scene_frame_start", "scene_density"];

fn edit_distance(a: &str, b: &str) -> usize {
    let (a, b): (Vec<char>, Vec<char>) = (a.chars().collect(), b.chars().collect());
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    for (i, ca) in a.iter().enumerate() {
        let mut cur = vec![i + 1];
        for (j, cb) in b.iter().enumerate() {
            cur.push((prev[j] + usize::from(ca != cb)).min(prev[j + 1] + 1).min(cur[j] + 1));
        }
        prev = cur;
    }
    prev[b.len()]
}

/// A sidecar key that is not one the gates read but looks like one (a typo), or that sits in the `scene_`
/// namespace the scene comparison owns, is an error: the comparison it was meant for would silently not
/// happen. Other keys belong to other tools and are left alone.
fn check_sidecar_keys(o: &Map<String, Value>) -> Result<()> {
    for k in o.keys() {
        if SIDECAR_KEYS.contains(&k.as_str()) {
            continue;
        }
        let near = SIDECAR_KEYS.iter().find(|w| edit_distance(k, w) <= if w.len() >= 8 { 2 } else { 1 });
        if let Some(w) = near {
            return Err(IoError::data(Stage::Sidecar, format!("sidecar key {k:?} is not known; did you mean {w:?}?")));
        }
        if k.starts_with("scene_") {
            return Err(IoError::data(
                Stage::Sidecar,
                format!(
                    "sidecar key {k:?} is not known; the scene_ keys are \"scene_frame_start\" and \"scene_density\""
                ),
            ));
        }
    }
    Ok(())
}

const AXIS_KEYS: [&str; 8] = ["tool", "criterion", "data", "worst_px", "result", "markers", "camera", "reason"];

impl Ctx {
    pub(crate) fn build(inp: &CheckInput<'_>, limits: &Limits) -> Result<Ctx> {
        let npz = inp.npz.as_ref().ok_or_else(|| data("no clip was given"))?;
        let sc = inp.sidecar.as_ref();
        let cf = read_clip(npz.bytes, sc.map(|s| s.bytes), limits)?;
        let mut sidecar = Map::new();
        if let Some(s) = sc {
            match json::parse_strict(&text(s)?, Stage::Sidecar)? {
                Value::Object(o) => {
                    check_sidecar_keys(&o)?;
                    sidecar = o;
                }
                _ => return Err(IoError::data(Stage::Sidecar, "the sidecar must be a JSON object")),
            }
        }
        let density = match sidecar.get("scene_density") {
            None | Some(Value::Null) => None,
            Some(v) => match v.as_u64() {
                Some(d) if d >= 1 => Some(d),
                _ => return Err(IoError::data(Stage::Sidecar, "scene_density must be a whole number of at least 1")),
            },
        };
        let model = match &inp.model {
            Some(m) => Some(
                Model::parse(&text(m)?)
                    .map_err(|e| IoError::unsupported(Stage::Structure, format!("model {}: {e}", m.name)))?,
            ),
            None => None,
        };
        let given_digest = match (&inp.model_digest, inp.model_digest_hash) {
            (None, None) => None,
            (d, h) => {
                if let Some(h) = h
                    && !is_hash(h)
                {
                    return Err(data("--model-digest-hash must be 64 lowercase hex characters"));
                }
                let full = match d {
                    Some(f) => {
                        Some(Digest3::parse(&text(f)?).map_err(|e| data(format!("model digest {}: {e}", f.name)))?)
                    }
                    None => None,
                };
                let hash = match (&full, h) {
                    (Some(d), Some(h)) if d.hash() != h => {
                        return Err(data("--model-digest-hash differs from the hash of the digest file"));
                    }
                    (Some(d), _) => d.hash(),
                    (None, Some(h)) => h.to_string(),
                    (None, None) => return Err(IoError::internal(Stage::Structure, "digest input vanished")),
                };
                Some(Given { hash, full })
            }
        };
        let scene = match &inp.scene {
            Some(s) => Some(Scene::parse(&text(s)?)?),
            None => None,
        };
        let com = match &inp.com {
            Some(f) => {
                let a = parse_npy(f.bytes, limits)?;
                if a.descr != "<f8" || a.shape.len() != 2 || a.shape[1] != 3 {
                    return Err(data(format!("{}: the CoM track must be float64 with shape (n, 3)", f.name)));
                }
                let v = a.f64s()?;
                Some(v.as_chunks::<3>().0.iter().map(|c| [c[0], c[1], c[2]]).collect())
            }
            None => None,
        };
        let bin = inp.bin.as_ref().map(|b| (b.name.to_string(), b.bytes.len()));
        let bin_json = match &inp.bin_json {
            Some(f) => Some(json::parse_strict(&text(f)?, Stage::Structure)?),
            None => None,
        };
        if bin.is_none() && bin_json.is_some() {
            return Err(data("a .bin JSON was given without the .bin"));
        }
        let axis = match &inp.axis_test {
            Some(f) => {
                let v = json::parse_strict(&text(f)?, Stage::Structure)?;
                let o = v.as_object().ok_or_else(|| data("the axis-test result must be a JSON object"))?;
                if let Some(k) = o.keys().find(|k| !AXIS_KEYS.contains(&k.as_str())) {
                    return Err(data(format!("axis-test result: unknown key {k:?}")));
                }
                if o.get("tool").and_then(Value::as_str) != Some("axis-test") {
                    return Err(data("axis-test result: tool is not \"axis-test\""));
                }
                Some(v)
            }
            None => None,
        };
        Ok(Ctx {
            cf,
            npz_sha: sha256_hex(npz.bytes),
            has_sidecar: sc.is_some(),
            sidecar,
            model,
            given_digest,
            scene,
            com,
            source_sha: inp.source.as_ref().map(|s| sha256_hex(s.bytes)),
            bin,
            bin_json,
            axis,
            allow_synthetic: inp.allow_synthetic,
            frame_start_arg: inp.scene_frame_start,
            density,
        })
    }
}

pub(crate) fn run_gate(id: &'static str, c: &Ctx) -> Record {
    let t = match id {
        "X01" => x01(c),
        "X02" => x02(c),
        "X03" => x03(c),
        "X04" => x04(c),
        "X05" => x05(c),
        "X06" => x06(c),
        "X07" => x07(c),
        "X08" => x08(c),
        "X09" => x09(c),
        _ => x10(c),
    };
    close(id, t)
}

fn n_frames(c: &Ctx) -> u64 {
    c.cf.clip.n() as u64
}

/// A `[min, max]` range of the sidecar: increasing, finite numbers.
fn range_pair(r: &Value, what: &str) -> std::result::Result<[f64; 2], String> {
    let a = r.as_array().filter(|a| a.len() == 2).ok_or_else(|| format!("{what} is not a pair"))?;
    match (a[0].as_f64(), a[1].as_f64()) {
        (Some(lo), Some(hi)) if lo.is_finite() && hi.is_finite() && lo < hi => Ok([lo, hi]),
        _ => Err(format!("{what} is not an increasing pair of finite numbers")),
    }
}

/// The range the sidecar states for a hinge: `joints[name].range_rad` (the clip format) and/or
/// `joint_ranges[name]` (what the Blender exporter writes). `None` when it says nothing; both present must agree.
fn sidecar_range(c: &Ctx, name: &str) -> std::result::Result<Option<[f64; 2]>, String> {
    let a = match c.sidecar.get("joints").and_then(|j| j.get(name)).and_then(|j| j.get("range_rad")) {
        Some(r) => Some(range_pair(r, &format!("range_rad of {name}"))?),
        None => None,
    };
    let b = match c.sidecar.get("joint_ranges") {
        None => None,
        Some(Value::Object(o)) => match o.get(name) {
            Some(r) => Some(range_pair(r, &format!("joint_ranges of {name}"))?),
            None => None,
        },
        Some(_) => return Err("joint_ranges is not an object".into()),
    };
    match (a, b) {
        (Some(x), Some(y)) if (x[0] - y[0]).abs().max((x[1] - y[1]).abs()) > RANGE_TOL => {
            Err(format!("{name}: range_rad {x:?} and joint_ranges {y:?} of the sidecar differ"))
        }
        (a, b) => Ok(a.or(b)),
    }
}

/// Scene frames per clip step. The clip rate is the scene rate times this number (the Blender exporter samples
/// `density` points per scene frame). The sidecar's `scene_density` says it; without it the rates must be equal
/// (density 1), else it is not known.
enum Density {
    Known(u64),
    Unknown(String),
}

fn density_of(c: &Ctx, s: &Scene) -> Density {
    if let Some(d) = c.density {
        return Density::Known(d);
    }
    match Fps::classify_blender(s.scene.fps, s.scene.fps_base) {
        Ok((f, _)) if f == c.cf.clip.fps => Density::Known(1),
        Ok(_) => Density::Unknown(
            "the clip rate differs from the scene rate and the sidecar has no scene_density to explain it".into(),
        ),
        Err(e) => Density::Unknown(format!("scene fps {} / fps_base {}: {e}", s.scene.fps, s.scene.fps_base)),
    }
}

fn why_no_sidecar(c: &Ctx) -> &'static str {
    if c.has_sidecar { "the sidecar does not say" } else { "no sidecar was given" }
}

// ---------------------------------------------------------------------------------------------- X01

/// True when the sidecar ranges are the table `import-rec` copied from an MJCF model: the import note says `source = "model"`
/// and no exporter has written the rig's ranges over it (`mjbx-blender finish` copies the `import` block and then writes the
/// rig's own `joint_ranges`, and marks the sidecar with `exporter`). For such ranges an agreeing MJCF is the file they came
/// from, or a copy of it: it is no evidence about the rig. A difference is still a FAIL; only the agreement stops counting.
fn ranges_are_the_import_copy(c: &Ctx) -> bool {
    let from_model = c
        .sidecar
        .get("import")
        .and_then(|i| i.get("joint_ranges"))
        .and_then(|n| n.get("source"))
        .and_then(Value::as_str)
        == Some("model");
    from_model && !c.sidecar.contains_key("exporter")
}

fn x01(c: &Ctx) -> Tally {
    let mut t = Tally::new("clip range_rad equals the rig range, |delta| <= 1e-6 rad, for every hinge");
    let hinges: Vec<&String> = c.cf.clip.joints.keys().collect();
    if hinges.is_empty() {
        t.note("reason", json!("the clip has no hinge arrays"));
        return t;
    }
    for h in hinges {
        let clip_r = match sidecar_range(c, h) {
            Ok(r) => r,
            Err(e) => {
                t.fail(1, e);
                continue;
            }
        };
        let model = c.model.as_ref().map(|m| m.hinge(h).map(|x| x.range));
        let scene = c.scene.as_ref().map(|s| s.bone(h).map(|b| b.range_rad));
        if model.is_none() && scene.is_none() {
            t.gap(1, format!("{h}: no rig range given (--model or --scene)"));
            continue;
        }
        let Some(clip_r) = clip_r else {
            t.gap(1, format!("{h}: {} a range_rad for this hinge", why_no_sidecar(c)));
            continue;
        };
        let mut fail = Vec::new();
        let mut gap = Vec::new();
        let mut evidence = false; // an agreeing leg that is not the import copy compared with its own source
        let copy = ranges_are_the_import_copy(c);
        for (src, found) in [("model", model), ("scene", scene)] {
            let Some(found) = found else { continue };
            match found {
                None => fail.push(format!("{h}: the {src} has no such joint")),
                Some(None) if src == "model" => {
                    fail.push(format!("{h}: the clip has a range, the model joint is unlimited"))
                }
                Some(None) => gap.push(format!("{h}: the scene bone carries no range_rad")),
                Some(Some(r)) => {
                    let d = (clip_r[0] - r[0]).abs().max((clip_r[1] - r[1]).abs());
                    t.value(d);
                    if d > RANGE_TOL {
                        fail.push(format!("{h}: clip {clip_r:?} vs {src} {r:?} differ by {d:.3e} rad"));
                    } else if !(src == "model" && copy) {
                        evidence = true;
                    }
                }
            }
        }
        if !fail.is_empty() {
            t.fail(1, fail.join("; "));
        } else if !gap.is_empty() {
            t.gap(1, gap.join("; "));
        } else if evidence {
            t.ok(1);
        } else {
            t.gap(
                1,
                format!(
                    "{h}: the clip ranges are the table import-rec copied from an MJCF model; an MJCF that agrees with them (this file or a copy of it) says nothing about the rig, give --scene"
                ),
            );
        }
    }
    t
}

// ---------------------------------------------------------------------------------------------- X02

fn hash_of(v: Option<&Value>) -> std::result::Result<Option<&str>, String> {
    match v {
        None => Ok(None),
        Some(Value::String(s)) if is_hash(s) => Ok(Some(s)),
        Some(_) => Err("is not 64 lowercase hex characters".into()),
    }
}

/// The source hash the sidecar states: `source_sha256`, or `import.rec_sha256`, which `mjbx import-rec`
/// writes. Both present must agree.
fn source_hash_of_sidecar(c: &Ctx) -> std::result::Result<Option<&str>, String> {
    let direct = hash_of(c.sidecar.get("source_sha256")).map_err(|e| format!("source_sha256 {e}"))?;
    let imported = hash_of(c.sidecar.get("import").and_then(|i| i.get("rec_sha256")))
        .map_err(|e| format!("import.rec_sha256 {e}"))?;
    match (direct, imported) {
        (Some(a), Some(b)) if a != b => Err("source_sha256 and import.rec_sha256 of the sidecar differ".into()),
        (a, b) => Ok(a.or(b)),
    }
}

fn x02(c: &Ctx) -> Tally {
    let mut t = Tally::new(
        "sidecar clip_npz_sha256 equals sha256 of the .npz; source_sha256 (or import.rec_sha256) equals sha256 of the source record",
    );
    match hash_of(c.sidecar.get("clip_npz_sha256")) {
        Err(e) => t.fail(1, format!("clip_npz_sha256 {e}")),
        Ok(None) => t.gap(1, format!("clip_npz_sha256: {} it", why_no_sidecar(c))),
        Ok(Some(h)) if h == c.npz_sha => t.ok(1),
        Ok(Some(h)) => {
            t.note("clip_npz_sha256_sidecar", json!(h));
            t.note("clip_npz_sha256_file", json!(c.npz_sha));
            t.fail(1, "the .npz does not match clip_npz_sha256 of the sidecar");
        }
    }
    match (source_hash_of_sidecar(c), &c.source_sha) {
        (Err(e), _) => t.fail(1, e),
        (Ok(None), None) => {}
        (Ok(None), Some(_)) => {
            t.gap(1, format!("source_sha256 / import.rec_sha256: a source was given but {} it", why_no_sidecar(c)))
        }
        (Ok(Some(_)), None) => {
            t.gap(1, "source_sha256 / import.rec_sha256: the sidecar names a source but --source was not given")
        }
        (Ok(Some(h)), Some(s)) if h == s => t.ok(1),
        (Ok(Some(h)), Some(s)) => {
            t.note("source_sha256_sidecar", json!(h));
            t.note("source_sha256_file", json!(s));
            t.fail(1, "the source record does not match source_sha256 of the sidecar");
        }
    }
    t
}

// ---------------------------------------------------------------------------------------------- X03

fn x03(c: &Ctx) -> Tally {
    let mut t = Tally::new(
        "clip model_digest.hash equals the digest hash of the model (full digests: every field within 1e-12 + 1e-9 relative)",
    );
    let Some(clip_d) = &c.cf.clip.model_digest else {
        t.gap(1, "the clip carries no model_digest");
        return t;
    };
    let Some(given) = &c.given_digest else {
        t.gap(1, "no model digest was given (--model-digest or --model-digest-hash)");
        return t;
    };
    t.note("clip_hash", json!(clip_d.hash));
    t.note("model_hash", json!(given.hash));
    let clip_full = match &clip_d.json {
        Some(v) => match Digest3::parse(&v.to_string()) {
            Ok(d) => Some(d),
            Err(e) => {
                t.fail(1, format!("model_digest.json of the clip is unreadable: {e}"));
                return t;
            }
        },
        None => None,
    };
    if let Some(d) = &clip_full
        && d.hash() != clip_d.hash
    {
        t.fail(1, "model_digest.json of the clip does not hash to model_digest.hash");
        return t;
    }
    if clip_d.hash == given.hash {
        t.ok(1);
        return t;
    }
    match (&clip_full, &given.full) {
        (Some(a), Some(b)) => {
            let f = b.compare(a);
            if f.is_empty() {
                t.warn(
                    1,
                    "the hashes differ but every digest field agrees within tolerance (another build or machine)",
                );
            } else {
                t.note("fields", json!(f));
                t.fail(1, "the model of the clip differs from the given model");
            }
        }
        _ => t.fail(1, "the digest hashes differ (no full digest on both sides for a tolerance compare)"),
    }
    t
}

// ---------------------------------------------------------------------------------------------- X04

fn x04(c: &Ctx) -> Tally {
    let mut t = Tally::new(
        "scene frame range has the clip's frame count and starts at scene_frame_start; stance flags equal frame by frame",
    );
    let n = n_frames(c);
    let meta_start = c.sidecar.get("scene_frame_start");
    let Some(s) = &c.scene else {
        t.gap(2 + 2 * n, "no scene was given (--scene)");
        return t;
    };
    let info = &s.scene;
    let count = s.frame_count();
    // the scene holds (n - 1) / density + 1 frames when the clip samples `density` points per scene frame
    let dens = density_of(c, s);
    let (expected, stride) = match &dens {
        Density::Known(d) if n.saturating_sub(1).is_multiple_of(*d) => {
            (Some(i128::from(n.saturating_sub(1) / d + 1)), *d)
        }
        Density::Known(d) => {
            t.fail(
                1,
                format!(
                    "the clip has {n} frames: {} steps are not a whole number of scene frames at density {d}",
                    n - 1
                ),
            );
            (None, *d)
        }
        Density::Unknown(why) => {
            t.gap(1, why.clone());
            (None, 1)
        }
    };
    if let Some(want) = expected {
        t.note("scene_density", json!(stride));
        if count == want {
            t.ok(1);
        } else {
            t.note("scene_frames", i64::try_from(count).map_or_else(|_| json!(count.to_string()), |v| json!(v)));
            t.note("clip_frames", json!(n));
            t.note("expected_scene_frames", json!(want.to_string()));
            t.fail(
                1,
                format!("the scene exports {count} frames, the clip of {n} frames at density {stride} needs {want}"),
            );
        }
    }
    // the claimed start: the sidecar (a clip made by the Blender exporter) and/or `--scene-frame-start` (a sim clip applied to
    // Blender, whose apply-time start is in no file). Two claims must agree; one claim is compared with the scene.
    let side = meta_start.map(Value::as_i64);
    let (claimed, source) = match (side, c.frame_start_arg) {
        (None, None) => {
            t.gap(
                1,
                format!(
                    "the sidecar has no scene_frame_start and --scene-frame-start was not given: {}, so the scene start was not compared",
                    why_no_sidecar(c)
                ),
            );
            (None, "none")
        }
        (Some(None), _) => {
            t.fail(1, "scene_frame_start of the sidecar is not an integer");
            (None, "sidecar")
        }
        (Some(Some(m)), Some(a)) if m != a => {
            t.fail(1, format!("scene_frame_start of the sidecar is {m}, --scene-frame-start says {a}"));
            (None, "sidecar and --scene-frame-start")
        }
        (Some(Some(m)), _) => (Some(m), "sidecar"),
        (None, Some(a)) => (Some(a), "--scene-frame-start"),
    };
    t.note("scene_frame_start_source", json!(source));
    if let Some(m) = claimed {
        t.note("scene_frame_start_claimed", json!(m));
        if m == info.frame_start {
            t.ok(1);
        } else {
            t.fail(1, format!("scene_frame_start of the {source} is {m}, the scene starts at {}", info.frame_start));
        }
    }
    // flags are per scene frame: one unit per scene frame and foot
    let m = expected.and_then(|e| u64::try_from(e).ok()).unwrap_or(n);
    let Some(f) = &info.flags else {
        t.gap(2 * m, "the scene reports no stance flags");
        return t;
    };
    if expected.is_none() {
        t.gap(2 * m, "the stance flags cannot be placed on clip frames: the scene frame count is not known");
        return t;
    }
    // A clip made by the Blender exporter (`mjbx-blender finish`) takes its flags from the stance runs stored on the
    // rig, and the scene reader reads the same runs back: two readers of the same stored runs. A difference is still
    // a FAIL (one of the readers is wrong), but agreement only shows that the readers agree, so it is not measured
    // evidence (NOTM), never a PASS.
    // Fail safe (B6 audit round 2): X04 has no reader of an independent flag source, so agreement of the scene flags
    // with the clip flags is never a measurement, whatever the scene or the sidecar say. `origin = independent` and
    // `source_sha256` only bind a claim to some file, not the flags to that file, so they unlock nothing. A difference
    // and a flag-count mismatch are still FAIL. A real reader (load the independent source, place its flags on the
    // scene frames, compare) is the follow-up.
    let exported = c.sidecar.contains_key("exporter")
        || c.sidecar.contains_key("scene_frame_start")
        || c.sidecar.contains_key("scene_density");
    let stored = f.origin.as_deref() == Some("stored_runs");
    t.note("flags_origin", json!(f.origin));
    t.note("flags_from_export_or_stored_runs", json!(exported || stored));
    for (name, scene_f, clip_all) in [
        ("foot_contact_left", &f.foot_contact_left, &c.cf.clip.foot_contact_left),
        ("foot_contact_right", &f.foot_contact_right, &c.cf.clip.foot_contact_right),
    ] {
        // one flag per scene frame: the clip frames that fall on scene frames
        let clip_f: Vec<bool> = clip_all.iter().step_by(stride as usize).copied().collect();
        let clip_f = &clip_f;
        if scene_f.len() != clip_f.len() {
            t.fail(
                m,
                format!("{name}: the scene has {} flags, the clip {} per scene frame", scene_f.len(), clip_f.len()),
            );
            continue;
        }
        let diff = scene_f.iter().zip(clip_f).filter(|(a, b)| a != b).count();
        if diff == 0 {
            t.gap(
                m,
                format!(
                    "{name}: {}",
                    concat!(
                        "no independent flag source reader; see follow-up: the scene flags are the stance runs the ",
                        "exporter read (or are not read from an independent source), so agreement is not an ",
                        "independent check"
                    )
                ),
            );
        } else {
            let shift = (-3i64..=3).filter(|s| *s != 0).find(|s| shifted_equal(scene_f, clip_f, *s));
            t.note(&format!("{name}_shift_frames"), json!(shift));
            t.fail(
                m,
                format!(
                    "{name}: {diff} of {m} flags differ{}",
                    shift.map_or(String::new(), |s| format!(" (equal when shifted by {s} frame)"))
                ),
            );
        }
    }
    t
}

fn shifted_equal(a: &[bool], b: &[bool], s: i64) -> bool {
    let n = a.len() as i64;
    let lo = s.max(0);
    let hi = n + s.min(0);
    hi > lo && (lo..hi).all(|i| a[i as usize] == b[(i - s) as usize])
}

// ---------------------------------------------------------------------------------------------- X05

fn x05(c: &Ctx) -> Tally {
    let mut t = Tally::new(
        "scene qpos0 equals the model ref per hinge (1e-6 rad); site_world equals model forward kinematics at every frame (1 mm)",
    );
    let clip = &c.cf.clip;
    // qpos0 = ref
    for h in clip.joints.keys() {
        let Some(m) = &c.model else {
            t.gap(1, format!("{h}: no model was given (--model)"));
            continue;
        };
        let Some(mh) = m.hinge(h) else {
            t.fail(1, format!("{h}: the clip has a hinge the model does not have"));
            continue;
        };
        let Some(sc) = &c.scene else {
            t.gap(1, format!("{h}: no scene was given (--scene)"));
            continue;
        };
        match sc.bone(h).map(|b| b.qpos0) {
            None => t.fail(1, format!("{h}: the scene has no such bone")),
            Some(None) => t.gap(1, format!("{h}: the scene bone carries no qpos0")),
            Some(Some(q0)) => {
                let d = (q0 - mh.reference).abs();
                t.value(d);
                if d > RANGE_TOL {
                    t.fail(1, format!("{h}: scene qpos0 {q0} vs model ref {} differ by {d:.3e} rad", mh.reference));
                } else {
                    t.ok(1);
                }
            }
        }
    }
    // a model hinge the clip does not carry: forward kinematics holds it at ref, nothing compares it
    if let Some(m) = &c.model {
        for mh in m.hinges() {
            if !clip.joints.contains_key(&mh.name) {
                t.gap(
                    1,
                    format!(
                        "{}: the model has this hinge and the clip does not carry it; forward kinematics holds it at ref {}",
                        mh.name, mh.reference
                    ),
                );
            }
        }
    }
    // site_world over every frame
    let n = n_frames(c);
    let Some(a) = c.cf.arrays_extra.get("site_world") else {
        t.note("site_world", json!("absent: not checked, nothing to compare"));
        return t;
    };
    let Some(m) = &c.model else {
        t.gap(n, "site_world is present but no model was given, so it was not compared (--model)");
        return t;
    };
    let Some(site) = c.cf.site.as_deref() else {
        t.gap(n, "site_world is present but the sidecar names no site");
        return t;
    };
    if a.shape != [n as usize, 3] || a.descr != "<f8" {
        t.fail(n, format!("site_world has shape {:?} and dtype {}, expected ({n}, 3) <f8", a.shape, a.descr));
        return t;
    }
    if !m.has_site(site) {
        t.fail(n, format!("the model has no site {site:?}"));
        return t;
    }
    let sw = match a.f64s() {
        Ok(v) => v,
        Err(e) => {
            t.fail(n, e.msg);
            return t;
        }
    };
    let (mut worst, mut bad, mut unmeasured, mut corrupt) = (None::<f64>, 0u64, 0u64, 0u64);
    for i in 0..n as usize {
        let q = |name: &str| clip.joints.get(name).map(|v| v[i]);
        let p = match m.site_world(site, clip.root_pos[i], clip.root_quat[i], &q) {
            Ok(p) => p,
            Err(e) => {
                t.fail(n, format!("frame {i}: {e}"));
                return t;
            }
        };
        // a non-finite value in the clip's own site_world is a corrupt clip (physanim.verify fails it too)
        if sw[i * 3..i * 3 + 3].iter().any(|v| !v.is_finite()) {
            corrupt += 1;
            bad += 1;
            continue;
        }
        let e = (0..3).map(|k| (p[k] - sw[i * 3 + k]).powi(2)).sum::<f64>().sqrt() * 1000.0;
        // the model side is not finite or the error overflows: it was not measured
        if e.is_nan() {
            unmeasured += 1;
            continue;
        }
        if e > SITE_TOL_MM {
            bad += 1;
        }
        worst = Some(worst.map_or(e, |w| w.max(e)));
    }
    // no finite error at all is "null", never 0.0
    t.note("site_world_err_max_mm", worst.map_or(Value::Null, |w| json!(w)));
    t.note("site_world_frames", json!(n));
    let measured = n - unmeasured;
    if bad > 0 {
        t.fail(
            measured,
            format!(
                "site_world differs from the model by more than {SITE_TOL_MM} mm at {bad} of {n} frames ({corrupt} not finite in the clip; worst {:.4} mm)",
                worst.unwrap_or(f64::NAN)
            ),
        );
    } else if measured > 0 {
        t.ok(measured);
    }
    if unmeasured > 0 {
        t.gap(unmeasured, format!("the forward kinematics is not finite at {unmeasured} of {n} frames"));
    }
    t
}

// ---------------------------------------------------------------------------------------------- X06

fn x06(c: &Ctx) -> Tally {
    let mut t = Tally::new("every value inside the joint range (1e-6 rad); |limit - qpos0| < pi - 0.1 for both limits");
    let n = n_frames(c);
    if c.cf.clip.joints.is_empty() {
        t.note("reason", json!("the clip has no hinge arrays"));
        return t;
    }
    for (h, vals) in &c.cf.clip.joints {
        let mut ranges: Vec<(&str, [f64; 2])> = Vec::new();
        match sidecar_range(c, h) {
            Ok(Some(r)) => ranges.push(("sidecar", r)),
            Ok(None) => {}
            Err(e) => {
                t.fail(n + 1, e);
                continue;
            }
        }
        let mut unlimited = false;
        let mut qpos0 = None;
        if let Some(mh) = c.model.as_ref().and_then(|m| m.hinge(h)) {
            qpos0 = Some(mh.reference);
            match mh.range {
                Some(r) => ranges.push(("model", r)),
                None => unlimited = true,
            }
        }
        if let Some(b) = c.scene.as_ref().and_then(|s| s.bone(h)) {
            if qpos0.is_none() {
                qpos0 = b.qpos0;
            }
            if let Some(r) = b.range_rad {
                ranges.push(("scene", r));
            }
        }
        // samples
        if ranges.is_empty() && !unlimited {
            t.gap(n, format!("{h}: no range known (sidecar, --model or --scene)"));
        } else {
            let mut worst = 0.0f64;
            let mut count = 0u64;
            for (_, [lo, hi]) in &ranges {
                for v in vals {
                    let out = (lo - v).max(v - hi);
                    if out > RANGE_TOL {
                        count += 1;
                        worst = worst.max(out);
                    }
                }
            }
            t.value(worst);
            if count > 0 {
                t.fail(n, format!("{h}: {count} value(s) outside the range, worst by {worst:.3e} rad"));
            } else {
                t.ok(n);
            }
        }
        // limits away from the display flip
        if ranges.is_empty() {
            if unlimited { t.ok(1) } else { t.gap(1, format!("{h}: no range known")) }
        } else if let Some(q0) = qpos0 {
            let flip = ranges.iter().any(|(_, r)| r.iter().any(|l| (l - q0).abs() >= PI - FLIP_MARGIN));
            if flip {
                t.fail(1, format!("{h}: a limit is within {FLIP_MARGIN} rad of a half turn from qpos0 {q0}; Blender shows it flipped"));
            } else {
                t.ok(1);
            }
        } else {
            t.gap(1, format!("{h}: qpos0 unknown (--model or --scene), so the limit distance was not measured"));
        }
    }
    t
}

// ---------------------------------------------------------------------------------------------- X07

/// The properties of a pose bone X07 can place; any other key path is "not measured", never a pass.
const KNOWN_PROPS: &str = "rotation_euler, rotation_quaternion, rotation_axis_angle, location, scale";

/// The keyed curves of one armature, placed on its bones.
struct Keys<'a> {
    /// Why the curves are unknown (no animation data for the armature, an unbound slot, ...).
    unknown: Option<String>,
    /// `bone -> [(data_path, property, keyed)]`; keyed = not muted and at least one key.
    by_bone: std::collections::BTreeMap<String, Vec<(&'a str, Prop, bool)>>,
    /// Curves that address a bone the armature does not have.
    fails: Vec<String>,
    /// Curves whose path this reader cannot place.
    gaps: Vec<String>,
    /// Transform curves of the armature object itself.
    object_curves: u64,
}

fn keys_of<'a>(s: &'a Scene, a: &Armature) -> Keys<'a> {
    let mut k =
        Keys { unknown: None, by_bone: Default::default(), fails: Vec::new(), gaps: Vec::new(), object_curves: 0 };
    let curves = match s.curves_of(a) {
        Curves::Found(c) => c,
        Curves::Unknown(why) => {
            k.unknown = Some(why);
            return k;
        }
    };
    for cv in curves {
        match parse_data_path(&cv.data_path) {
            Target::Bone { bone, prop } => {
                if a.bones.iter().any(|b| b.name == bone) {
                    let keyed = !cv.mute.unwrap_or(false) && cv.n_keys > 0;
                    k.by_bone.entry(bone).or_default().push((cv.data_path.as_str(), prop, keyed));
                } else {
                    k.fails.push(format!(
                        "key path `{}` addresses the bone `{bone}`, which the armature `{}` does not have",
                        cv.data_path, a.name
                    ));
                }
            }
            Target::Object => k.object_curves += 1,
            Target::Unreadable => k.gaps.push(format!(
                "key path `{}` of the armature `{}` is not a pose bone path X07 can read (pose.bones[\"<name>\"].<property>)",
                cv.data_path, a.name
            )),
        }
    }
    k
}

fn x07(c: &Ctx) -> Tally {
    let mut t = Tally::new(
        "every key path of a bone is readable and its rotation property matches the bone's rotation mode; no position keys on a connected bone",
    );
    let mut names: Vec<&str> = c.cf.clip.joints.keys().map(String::as_str).collect();
    if let Some(s) = &c.scene {
        for b in s.bones() {
            if !names.contains(&b.name.as_str()) {
                names.push(&b.name);
            }
        }
    }
    if names.is_empty() {
        t.note("reason", json!("no hinge and no bone"));
        return t;
    }
    let Some(s) = &c.scene else {
        t.gap(names.len() as u64, "no scene was given (--scene)");
        return t;
    };
    let keys: Vec<Keys<'_>> = s.armatures.iter().map(|a| keys_of(s, a)).collect();
    for name in names {
        let Some((ai, b)) =
            s.armatures.iter().enumerate().find_map(|(i, a)| a.bones.iter().find(|b| b.name == name).map(|b| (i, b)))
        else {
            t.gap(1, format!("{name}: the scene has no such bone"));
            continue;
        };
        let Some(mode) = b.rotation_mode else {
            t.gap(1, format!("{name}: the scene bone carries no rotation_mode"));
            continue;
        };
        let k = &keys[ai];
        if let Some(why) = &k.unknown {
            t.gap(1, format!("{name}: the key paths are unknown: {why}"));
            continue;
        }
        let paths = k.by_bone.get(name).map_or(&[][..], Vec::as_slice);
        let (mut fail, mut gap, mut loc, mut driving) = (Vec::new(), Vec::new(), false, false);
        for (path, prop, keyed) in paths {
            match prop {
                Prop::Euler | Prop::Quaternion | Prop::AxisAngle => {
                    driving |= *keyed;
                    if prop.rotation_path() != Some(mode.path()) {
                        fail.push(format!(
                            "{name}: key path {path} in rotation mode {mode:?}, which uses {}",
                            mode.path()
                        ));
                    }
                }
                Prop::Location => loc = true,
                Prop::Scale => {}
                Prop::Other(_) => gap.push(format!("{name}: key path {path} is not one X07 reads ({KNOWN_PROPS})")),
            }
        }
        if loc {
            match b.use_connect {
                Some(true) => fail.push(format!("{name}: position keys on a connected bone")),
                Some(false) => {}
                None => gap.push(format!(
                    "{name}: position keys exist and the scene does not say whether the bone is connected"
                )),
            }
        }
        // the clip rotates this hinge: the scene must have a rotation curve that is not muted and has keys
        if !driving && c.cf.clip.joints.contains_key(name) {
            gap.push(format!(
                "{name}: the clip animates this hinge and the scene has no unmuted rotation curve with keys for the bone"
            ));
        }
        if !fail.is_empty() {
            t.fail(1, fail.join("; "));
        } else if !gap.is_empty() {
            t.gap(1, gap.join("; "));
        } else {
            t.ok(1);
        }
    }
    // curves that belong to no listed bone, or whose path cannot be read, are findings of their own
    for (a, k) in s.armatures.iter().zip(&keys) {
        for f in &k.fails {
            t.fail(1, f.clone());
        }
        for g in &k.gaps {
            t.gap(1, g.clone());
        }
        if k.object_curves > 0 {
            t.note(&format!("object_curves_ignored_{}", a.name), json!(k.object_curves));
        }
    }
    t
}

// ---------------------------------------------------------------------------------------------- X08

fn x08(c: &Ctx) -> Tally {
    let mut t = Tally::new(
        "CoM acceleration kink in flights: accel <= 6 m/s^2, dv <= 0.3 m/s, spike <= 0.5 m/s (physanim.kinks, C3)",
    );
    let Some(flags) = &c.cf.clip.contact_flags else {
        t.gap(1, "the clip has no contact_flags (600 Hz stance flags, rev 2)");
        return t;
    };
    let Some(com) = &c.com else {
        t.gap(1, "no CoM track was given (--com): the Rust side has no mass model to compute it");
        return t;
    };
    let r = match kink::com_accel_kink(com, &flags.data, flags.cols) {
        Ok(r) if flags.rows == com.len() => r,
        Ok(_) => {
            t.gap(1, format!("the CoM track has {} rows, the contact flags {}", com.len(), flags.rows));
            return t;
        }
        Err(e) => {
            t.gap(1, e);
            return t;
        }
    };
    if let (Some(a), Some(d), Some(s)) = (&r.accel, &r.dv, &r.spike) {
        t.value(a.value);
        t.note(
            "terms",
            json!({
            "accel": {"value": a.value, "frame": a.frame, "threshold": a.threshold, "unit": "m/s^2"},
            "dv": {"value": d.value, "frame": d.frame, "threshold": d.threshold, "unit": "m/s"},
            "spike": {"value": s.value, "frame": s.frame, "threshold": s.threshold, "unit": "m/s"}}),
        );
    }
    t.note(
        "flights",
        json!(
            r.flights
                .iter()
                .map(|f| json!({"start": f.start, "end": f.end, "measured": f.measured}))
                .collect::<Vec<_>>()
        ),
    );
    if let Some(v) = r.raw_value {
        t.note("raw_value", json!(v));
    }
    for f in &r.flights {
        if f.measured > 0 {
            t.ok(1);
        } else {
            t.gap(1, format!("flight {}..{} has no judged sample", f.start, f.end));
        }
    }
    match r.status {
        KinkStatus::Fail => {
            // the flights were compared; the failing terms are the finding
            t.fails.push(format!("terms above their threshold: {}", r.failed.join(", ")));
        }
        KinkStatus::Skip => t.note("reason", json!("no flight in the record: nothing to judge")),
        KinkStatus::Pass | KinkStatus::Notm => {}
    }
    t
}

// ---------------------------------------------------------------------------------------------- X09

const SCENE_ODD: &str = "the rate matches but is neither a whole number nor an exact NTSC fraction (k * 1000 / 1001)";
const CLIP_DECIMAL: &str = "the rates match, but the clip stores its rate as a decimal (snapped to the exact fraction, up to 1e-5 relative away)";

fn x09(c: &Ctx) -> Tally {
    let mut t = Tally::new(
        "frame_map_old equals frame_map_new; scene fps / fps_base times scene_density equals the clip frame rate",
    );
    let Some(s) = &c.scene else {
        t.gap(2, "no scene was given (--scene)");
        return t;
    };
    match (s.scene.frame_map_old, s.scene.frame_map_new) {
        (Some(o), Some(n)) if o == n => t.ok(1),
        (Some(o), Some(n)) => {
            t.fail(1, format!("frame_map_old {o} differs from frame_map_new {n}: Blender retimes the clip"))
        }
        _ => t.gap(1, "the scene does not report frame_map_old and frame_map_new"),
    }
    // A rate Blender cannot give (a base below 1e-4, a pair that overflows) is a FAIL, never a PASS. A rate that is neither
    // a whole number nor an exact NTSC fraction (`RateSpelling::needs_report`) matches but is worth a WARN; 25/1.001,
    // 48/1.001 and 50/1.001 are exact NTSC fractions and are not reported (the legacy flag reported them).
    match Fps::classify_blender(s.scene.fps, s.scene.fps_base) {
        Err(e) => t.fail(1, format!("scene fps {} / fps_base {}: {e}", s.scene.fps, s.scene.fps_base)),
        Ok((f, spelling)) => {
            let approx = spelling.needs_report();
            t.note("scene_rate_spelling", json!(format!("{spelling:?}")));
            // The clip's own spelling of its rate: a decimal (29.97, 24.975) is 1e-6 relative away from the exact fraction it
            // was snapped to, so "the rates match" is true only up to that drift. Never a silent PASS: WARN.
            let clip_spelling = Fps::classify_f64(c.cf.clip.fps_stored).ok().map(|(_, k)| k);
            t.note("clip_rate_spelling", json!(clip_spelling.map(|k| format!("{k:?}"))));
            let clip_report = clip_spelling.is_some_and(|k| k.needs_report() && !approx);
            t.note("scene_rate", json!({"num": f.num(), "den": f.den()}));
            t.note("clip_rate", json!({"num": c.cf.clip.fps.num(), "den": c.cf.clip.fps.den()}));
            let clip = c.cf.clip.fps;
            let same = |d: u64| {
                u128::from(clip.num()) * u128::from(f.den())
                    == u128::from(f.num()) * u128::from(d) * u128::from(clip.den())
            };
            match (c.density, same(1)) {
                (None, true) => {
                    if approx || clip_report {
                        t.warn(1, if clip_report { CLIP_DECIMAL } else { SCENE_ODD });
                    } else {
                        t.ok(1);
                    }
                }
                (None, false) => t.gap(
                    1,
                    format!(
                        "the scene runs at {}/{} fps, the clip at {}/{}, and the sidecar has no scene_density to explain it",
                        f.num(),
                        f.den(),
                        clip.num(),
                        clip.den()
                    ),
                ),
                (Some(d), _) => {
                    t.note("scene_density", json!(d));
                    if !same(d) {
                        t.fail(
                            1,
                            format!(
                                "the scene runs at {}/{} fps and the sidecar density is {d}: the clip should run at {}/{} x {d}, it runs at {}/{}",
                                f.num(),
                                f.den(),
                                f.num(),
                                f.den(),
                                clip.num(),
                                clip.den()
                            ),
                        );
                    } else if approx || clip_report {
                        t.warn(1, if clip_report { CLIP_DECIMAL } else { SCENE_ODD });
                    } else {
                        t.ok(1);
                    }
                }
            }
        }
    }
    t
}

// ---------------------------------------------------------------------------------------------- X10

fn x10(c: &Ctx) -> Tally {
    let mut t = Tally::new(
        "clip not synthetic; f32 frame quantisation <= 1/1200 s; axis test <= 1 px; .bin name and source agree on sha8",
    );
    // synthetic record guard
    match (c.cf.clip.synthetic, c.allow_synthetic) {
        (false, _) => t.ok(1),
        (true, true) => t.warn(1, "the clip is synthetic (allowed by --allow-synthetic)"),
        (true, false) => t.fail(1, "the clip is marked synthetic: it is not a capture or a tracker output"),
    }
    // time quantisation of frame numbers stored as f32
    match &c.scene {
        None => t.gap(1, "no scene was given (--scene), so the frame range for the f32 quantisation is unknown"),
        Some(s) => {
            let top = s.scene.frame_start.unsigned_abs().max(s.scene.frame_end.unsigned_abs()) as f64;
            let ulp = if top < 1.0 { 0.0 } else { 2f64.powi(top.log2().floor() as i32 - 23) };
            let bound_s = 0.5 * ulp * f64::from(s.scene.fps_base as f32) / f64::from(s.scene.fps);
            t.note("quantisation_bound_s", json!(bound_s));
            if bound_s > 1.0 / 1200.0 {
                t.fail(
                    1,
                    format!(
                        "f32 frame numbers up to {top} quantise time by up to {bound_s:.3e} s, over half a 600 Hz tick"
                    ),
                );
            } else {
                t.ok(1);
            }
        }
    }
    // axis test
    match &c.axis {
        None => t.gap(1, "no axis-test result was given (--axis-test)"),
        Some(v) => {
            let result = v.get("result").and_then(Value::as_str).unwrap_or("");
            let worst = v.get("worst_px").and_then(Value::as_f64).filter(|w| w.is_finite());
            match (result, worst) {
                ("NOTM", _) => t.gap(
                    1,
                    format!(
                        "the axis test was not measured: {}",
                        v.get("reason").and_then(Value::as_str).unwrap_or("no reason given")
                    ),
                ),
                (_, None) => t.gap(1, "the axis-test result has no finite worst_px"),
                (r, Some(w)) => {
                    t.note("axis_worst_px", json!(w));
                    if w > AXIS_TOL_PX || r == "FAIL" {
                        t.fail(
                            1,
                            format!("axis test: worst marker error {w} px (limit {AXIS_TOL_PX}), tool result {r:?}"),
                        );
                    } else if r == "PASS" {
                        t.ok(1);
                    } else {
                        t.gap(1, format!("the axis-test result {r:?} is neither PASS, FAIL nor NOTM"));
                    }
                }
            }
        }
    }
    bin_part(c, &mut t);
    t
}

fn bin_part(c: &Ctx, t: &mut Tally) {
    let Some((name, len)) = &c.bin else {
        t.gap(1, "no .bin was given (--bin)");
        return;
    };
    let Some(src) = &c.source_sha else {
        t.gap(1, "a .bin was given without its source record (--source)");
        return;
    };
    let sha8 = name
        .strip_suffix(".bin")
        .and_then(|s| s.rsplit('.').next())
        .filter(|h| h.len() == 8 && h.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')));
    let Some(sha8) = sha8 else {
        t.fail(1, format!("the .bin name {name:?} does not end in .<sha8>.bin"));
        return;
    };
    let mut fail = Vec::new();
    if sha8 != &src[..8] {
        fail.push(format!("the .bin name carries {sha8}, the source record hashes to {}", &src[..8]));
    }
    let Some(j) = &c.bin_json else {
        if fail.is_empty() {
            t.gap(1, "the .bin name agrees with the source but its JSON was not given (--bin-json): size and source_sha256 not checked");
        } else {
            t.fail(1, fail.join("; "));
        }
        return;
    };
    for (key, want) in [("schema", json!("match-rec-bin")), ("rev", json!(1))] {
        if j.get(key) != Some(&want) {
            fail.push(format!(
                "the .bin JSON has {key} {}, expected {want}",
                j.get(key).map_or("nothing".into(), |v| v.to_string())
            ));
        }
    }
    match j.get("source_sha256").and_then(Value::as_str) {
        Some(h) if h == src => {}
        Some(h) if !is_hash(h) => fail.push("the .bin JSON source_sha256 is not 64 lowercase hex characters".into()),
        Some(h) => {
            fail.push(format!("the .bin JSON says source_sha256 {} but the source hashes to {}", &h[..12], &src[..12]))
        }
        None => fail.push("the .bin JSON has no source_sha256".into()),
    }
    match j.get("arrays").and_then(Value::as_object) {
        None => fail.push("the .bin JSON has no arrays table".into()),
        Some(arrays) => {
            // every array is 4 bytes per element; arrays tile the .bin from offset 0 without gap or overlap
            let mut spans: Vec<(u64, u64, &str)> = Vec::new();
            for (k, a) in arrays {
                let off = a.get("offset").and_then(Value::as_u64);
                let shape = a
                    .get("shape")
                    .and_then(Value::as_array)
                    .map(|s| s.iter().map(Value::as_u64).collect::<Option<Vec<u64>>>());
                match (off, shape) {
                    (Some(o), Some(Some(s))) => {
                        let end =
                            s.iter().try_fold(4u64, |acc, d| acc.checked_mul(*d)).and_then(|size| o.checked_add(size));
                        match end {
                            Some(e) => spans.push((o, e, k)),
                            None => fail.push(format!("array {k}: offset and shape overflow 64 bits")),
                        }
                    }
                    (Some(_), Some(None)) => {
                        fail.push(format!("array {k}: a shape entry is not a non-negative integer"))
                    }
                    _ => fail.push(format!("array {k} has no offset or shape")),
                }
            }
            spans.sort_by_key(|s| (s.0, s.1));
            let mut cursor = 0u64;
            let mut held = 0u64;
            for (o, e, k) in &spans {
                if *e > *len as u64 {
                    fail.push(format!("array {k} ends beyond the .bin"));
                }
                match (*o).cmp(&cursor) {
                    std::cmp::Ordering::Less => fail.push(format!("array {k} overlaps the array before it")),
                    std::cmp::Ordering::Greater => fail.push(format!("array {k} leaves a gap before it in the .bin")),
                    std::cmp::Ordering::Equal => {}
                }
                held = held.saturating_add(e - o);
                cursor = cursor.max(*e);
            }
            if held != *len as u64 {
                fail.push(format!("the arrays of the JSON hold {held} bytes, the .bin has {len}"));
            }
        }
    }
    if fail.is_empty() { t.ok(1) } else { t.fail(1, fail.join("; ")) }
}
