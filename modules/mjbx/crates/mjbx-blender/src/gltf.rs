//! glTF 2.0 `LINEAR` preview of a keyed clip, and its round-trip check (package D7).
//!
//! The preview is a binary glTF (`.glb`) whose node tree is the rig's own kinematic chain, so any glTF viewer
//! plays it, and so the writer needs no mesh and no skin:
//!
//! * `mjbx_yup`: a fixed node that turns the MuJoCo frame (Z up) into the glTF frame (Y up), `(x, y, z) -> (x, z, -y)`;
//! * `root`: translation and rotation animated (glTF quaternion order `x y z w`, the clip stores `w x y z`);
//! * one node per hinge: static translation `anchor - parent anchor`, animated rotation about the rest axis;
//! * one leaf per tracked geom or site (`extras.mjbx_key`): static translation `rest - last anchor`.
//!
//! Composing the nodes gives exactly the product of exponentials of [`crate::fk`]. The animation holds one sample per
//! render frame, every sampler `LINEAR` (between samples a viewer interpolates; at the samples the pose is exact).
//!
//! The check (`GT01`) does not trust the writer: it parses the bytes again with an independent reader, composes the
//! node matrices from the stored `float32` values and compares the leaf positions with forward kinematics of the
//! same poses. The bound is 1e-5 m.

use std::collections::BTreeMap;

use mjbx_io::error::{IoError, Result, Stage};
use mjbx_io::gate::{Gate, GateDoc, Status};
use serde_json::{Value, json};

use crate::adaptive::AdaptivePlan;
use crate::fk::{Fk, normalised};
use crate::plan::Plan;
use crate::reduce::{ROOT_CHANNELS, evaluate_curves};

/// The round trip may differ by at most this many metres.
// threshold-source: M (glTF float32 accessor quantisation round-trip bound for GT01 and GT04)
pub const ROUNDTRIP_TOL_M: f64 = 1e-5;
/// Threshold text of `GT01`.
pub const GT01_THRESHOLD_TEXT: &str = "<= 1e-5 m (FAIL above; no WARN band)";

const MAGIC: u32 = 0x4654_6C67; // "glTF"
const CHUNK_JSON: u32 = 0x4E4F_534A;
const CHUNK_BIN: u32 = 0x004E_4942;

fn rules(msg: impl Into<String>) -> IoError {
    IoError::data(Stage::Rules, msg)
}

fn structure(msg: impl Into<String>) -> IoError {
    IoError::data(Stage::Structure, format!("glTF: {}", msg.into()))
}

/// One pose of the clip at a render frame.
#[derive(Clone, Debug, PartialEq)]
pub struct PoseSample {
    /// Scene frame.
    pub frame: f64,
    /// Root position (MuJoCo frame).
    pub root_pos: [f64; 3],
    /// Unit root quaternion `w x y z`.
    pub quat: [f64; 4],
    /// Bone angle per hinge of the rig (value minus `qpos0`; clamped to the range unless the plan keeps the recording).
    pub theta: Vec<f64>,
}

/// Poses at every render frame of an adaptive plan: its curves as Blender holds them (`float32` rounded).
/// The clip rate must be a whole multiple of the scene rate.
pub fn samples_from_adaptive(plan: &AdaptivePlan, fk: &Fk) -> Result<Vec<PoseSample>> {
    let clip_fps = plan.report["clip_fps"].as_f64().ok_or_else(|| rules("plan report has no clip_fps"))?;
    let scene_fps = f64::from(plan.scene.fps_num) / f64::from(plan.scene.fps_den);
    let r = clip_fps / scene_fps;
    let stride = r.round();
    if stride < 1.0 || (r - stride).abs() > 1e-9 * r.max(1.0) {
        return Err(rules(format!(
            "the clip rate {clip_fps} is not a whole multiple of the scene rate {scene_fps}: render frames fall between ticks"
        )));
    }
    let stride = stride as usize;
    if plan.channels.len() != ROOT_CHANNELS + fk.hinges.len() {
        return Err(rules("the plan has a different number of channels than the rig has hinges"));
    }
    let y = evaluate_curves(&plan.channels, plan.n_ticks)?;
    let mut out = Vec::new();
    for t in (0..plan.n_ticks).step_by(stride) {
        out.push(PoseSample {
            frame: plan.scene.frame_start as f64 + (t / stride) as f64,
            root_pos: [y[0][t], y[1][t], y[2][t]],
            quat: normalised(&[y[3][t], y[4][t], y[5][t], y[6][t]])?,
            theta: (0..fk.hinges.len()).map(|h| fk.theta_of(h, y[ROOT_CHANNELS + h][t])).collect(),
        });
    }
    if out.is_empty() {
        return Err(rules("no render frame falls on a tick"));
    }
    Ok(out)
}

/// Poses of a dense plan at its keys that sit on whole scene frames. A plan made with `joint_range` `keep` holds the
/// recorded hinge values, so its bone angles are used as they are; any other plan is limited to the range.
pub fn samples_from_dense(plan: &Plan, fk: &Fk) -> Result<Vec<PoseSample>> {
    let keep = plan.props.joint_range == crate::plan::JointRange::Keep;
    let nc = plan.curves.len();
    if nc != ROOT_CHANNELS + fk.hinges.len() {
        return Err(rules("the plan has a different number of channels than the rig has hinges"));
    }
    let mut out = Vec::new();
    for (i, &f) in plan.frames.iter().enumerate() {
        if f.fract() != 0.0 {
            continue;
        }
        let r = &plan.values[i * nc..(i + 1) * nc];
        out.push(PoseSample {
            frame: f,
            root_pos: [r[0], r[1], r[2]],
            quat: normalised(&[r[3], r[4], r[5], r[6]])?,
            theta: (0..fk.hinges.len())
                .map(|h| if keep { r[ROOT_CHANNELS + h] } else { fk.theta_of(h, r[ROOT_CHANNELS + h]) })
                .collect(),
        });
    }
    if out.is_empty() {
        return Err(rules("the dense plan has no key on a whole scene frame"));
    }
    Ok(out)
}

/// Truth leaf positions (MuJoCo frame) `[sample][object]` of the poses.
pub fn expected_positions(fk: &Fk, samples: &[PoseSample]) -> Vec<Vec<[f64; 3]>> {
    samples
        .iter()
        .map(|s| (0..fk.objects.len()).map(|o| fk.world(o, s.root_pos, &s.quat, &s.theta)).collect())
        .collect()
}

// ------------------------------------------------------------------ writer

fn axis_angle(axis: [f64; 3], theta: f64) -> [f64; 4] {
    let (s, c) = (theta / 2.0).sin_cos();
    [axis[0] * s, axis[1] * s, axis[2] * s, c] // x y z w
}

fn wxyz_to_xyzw(q: &[f64; 4]) -> [f64; 4] {
    [q[1], q[2], q[3], q[0]]
}

/// The nodes of the hierarchy: index 0 is `mjbx_yup`, 1 is `root`, then one per used hinge, then one per object.
struct Layout {
    hinge_node: BTreeMap<usize, usize>,
    leaf_node: Vec<usize>,
    parent_of_hinge: BTreeMap<usize, Option<usize>>,
}

fn layout(fk: &Fk) -> Result<Layout> {
    let mut parent_of_hinge: BTreeMap<usize, Option<usize>> = BTreeMap::new();
    for o in &fk.objects {
        for (i, &h) in o.chain.iter().enumerate() {
            let p = if i == 0 { None } else { Some(o.chain[i - 1]) };
            if let Some(prev) = parent_of_hinge.insert(h, p)
                && prev != p
            {
                return Err(rules(format!(
                    "hinge {:?} has two different parents on two body chains",
                    fk.hinges[h].name
                )));
            }
        }
    }
    let mut hinge_node = BTreeMap::new();
    for (i, &h) in parent_of_hinge.keys().enumerate() {
        hinge_node.insert(h, 2 + i);
    }
    let base = 2 + hinge_node.len();
    Ok(Layout { hinge_node, leaf_node: (0..fk.objects.len()).map(|i| base + i).collect(), parent_of_hinge })
}

fn push_f32s(buf: &mut Vec<u8>, v: impl IntoIterator<Item = f64>) {
    for x in v {
        buf.extend_from_slice(&(x as f32).to_le_bytes());
    }
}

/// Write the preview. `fps` is the scene rate (times are `(frame - first frame) / fps`).
pub fn write_glb(fk: &Fk, name: &str, samples: &[PoseSample], fps: f64) -> Result<Vec<u8>> {
    if samples.is_empty() || !fps.is_finite() || fps <= 0.0 {
        return Err(rules("glTF: no samples or a bad frame rate"));
    }
    if samples.iter().any(|s| s.theta.len() != fk.hinges.len()) {
        return Err(rules("glTF: a sample does not hold one angle per hinge"));
    }
    let lay = layout(fk)?;
    let t0 = samples[0].frame;
    let times: Vec<f64> = samples.iter().map(|s| (s.frame - t0) / fps).collect();
    if times.windows(2).any(|w| (w[1] as f32) <= (w[0] as f32)) {
        return Err(rules("glTF: sample times are not strictly increasing in float32"));
    }
    let mut bin: Vec<u8> = Vec::new();
    let mut views: Vec<Value> = Vec::new();
    let mut accessors: Vec<Value> = Vec::new();
    let mut add = |bin: &mut Vec<u8>, data: Vec<f64>, kind: &str, comps: usize, minmax: bool| -> usize {
        let start = bin.len();
        push_f32s(bin, data.iter().copied());
        let count = data.len() / comps;
        views.push(json!({"buffer": 0, "byteOffset": start, "byteLength": bin.len() - start}));
        let mut acc = json!({"bufferView": views.len() - 1, "componentType": 5126, "count": count, "type": kind});
        if minmax {
            let (mn, mx) = data.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &x| (a.min(x), b.max(x)));
            acc["min"] = json!([f64::from(mn as f32)]);
            acc["max"] = json!([f64::from(mx as f32)]);
        }
        accessors.push(acc);
        accessors.len() - 1
    };
    let time_acc = add(&mut bin, times, "SCALAR", 1, true);
    let mut samplers: Vec<Value> = Vec::new();
    let mut channels: Vec<Value> = Vec::new();
    let mut anim = |bin: &mut Vec<u8>, node: usize, path: &str, kind: &str, comps: usize, data: Vec<f64>| {
        let out = add(bin, data, kind, comps, false);
        samplers.push(json!({"input": time_acc, "interpolation": "LINEAR", "output": out}));
        channels.push(json!({"sampler": samplers.len() - 1, "target": {"node": node, "path": path}}));
    };
    // root: translation and rotation
    anim(&mut bin, 1, "translation", "VEC3", 3, samples.iter().flat_map(|s| s.root_pos).collect());
    let mut prev: Option<[f64; 4]> = None;
    let mut rootq = Vec::new();
    for s in samples {
        let mut q = wxyz_to_xyzw(&s.quat);
        if prev.is_some_and(|p| p.iter().zip(&q).map(|(a, b)| a * b).sum::<f64>() < 0.0) {
            q = [-q[0], -q[1], -q[2], -q[3]];
        }
        prev = Some(q);
        rootq.extend_from_slice(&q);
    }
    anim(&mut bin, 1, "rotation", "VEC4", 4, rootq);
    for (&h, &node) in &lay.hinge_node {
        let mut prev: Option<[f64; 4]> = None;
        let mut data = Vec::new();
        for s in samples {
            let mut q = axis_angle(fk.hinges[h].axis, s.theta[h]);
            if prev.is_some_and(|p| p.iter().zip(&q).map(|(a, b)| a * b).sum::<f64>() < 0.0) {
                q = [-q[0], -q[1], -q[2], -q[3]];
            }
            prev = Some(q);
            data.extend_from_slice(&q);
        }
        anim(&mut bin, node, "rotation", "VEC4", 4, data);
    }
    // nodes
    let mut nodes: Vec<Value> = vec![Value::Null; 2 + lay.hinge_node.len() + fk.objects.len()];
    let mut children: Vec<Vec<usize>> = vec![Vec::new(); nodes.len()];
    children[0].push(1);
    let s0 = &samples[0];
    let anchor = |h: Option<usize>| h.map_or([0.0; 3], |h| fk.hinges[h].anchor);
    for (&h, &node) in &lay.hinge_node {
        let p = lay.parent_of_hinge[&h];
        let (a, pa) = (anchor(Some(h)), anchor(p));
        let parent_node = p.map_or(1, |p| lay.hinge_node[&p]);
        children[parent_node].push(node);
        nodes[node] = json!({"name": fk.hinges[h].name, "translation": [a[0] - pa[0], a[1] - pa[1], a[2] - pa[2]],
                             "rotation": axis_angle(fk.hinges[h].axis, s0.theta[h])});
    }
    for (i, o) in fk.objects.iter().enumerate() {
        let last = o.chain.last().copied();
        let a = anchor(last);
        let parent_node = last.map_or(1, |h| lay.hinge_node[&h]);
        children[parent_node].push(lay.leaf_node[i]);
        nodes[lay.leaf_node[i]] = json!({"name": o.key, "translation": [o.rest[0] - a[0], o.rest[1] - a[1], o.rest[2] - a[2]],
                                         "extras": {"mjbx_key": o.key}});
    }
    nodes[0] = json!({"name": "mjbx_yup", "rotation": [-std::f64::consts::FRAC_1_SQRT_2, 0.0, 0.0, std::f64::consts::FRAC_1_SQRT_2]});
    nodes[1] = json!({"name": "root", "translation": s0.root_pos, "rotation": wxyz_to_xyzw(&s0.quat)});
    for (i, ch) in children.iter().enumerate() {
        if !ch.is_empty() {
            nodes[i]["children"] = json!(ch);
        }
    }
    while !bin.len().is_multiple_of(4) {
        bin.push(0);
    }
    let doc = json!({
        "asset": {"version": "2.0", "generator": "mjbx-blender export-gltf"},
        "scene": 0, "scenes": [{"nodes": [0]}], "nodes": nodes,
        "animations": [{"name": name, "samplers": samplers, "channels": channels}],
        "accessors": accessors, "bufferViews": views, "buffers": [{"byteLength": bin.len()}],
    });
    let mut jtext = mjbx_io::json::dumps(&doc).trim_end().to_string().into_bytes();
    while !jtext.len().is_multiple_of(4) {
        jtext.push(b' ');
    }
    let total = 12 + 8 + jtext.len() + 8 + bin.len();
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(&MAGIC.to_le_bytes());
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&u32::try_from(total).map_err(|_| rules("glTF: file too large"))?.to_le_bytes());
    out.extend_from_slice(&(jtext.len() as u32).to_le_bytes());
    out.extend_from_slice(&CHUNK_JSON.to_le_bytes());
    out.extend_from_slice(&jtext);
    out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    out.extend_from_slice(&CHUNK_BIN.to_le_bytes());
    out.extend_from_slice(&bin);
    Ok(out)
}

// ------------------------------------------------------------------ independent reader

/// What the reader found in a `.glb`: leaf positions at every animation sample.
#[derive(Clone, Debug, PartialEq)]
pub struct GltfRead {
    /// Sample times, seconds.
    pub times: Vec<f64>,
    /// `mjbx_key` of every leaf found, sorted.
    pub keys: Vec<String>,
    /// World positions in the glTF frame (Y up), `[sample][key]`.
    pub positions: Vec<Vec<[f64; 3]>>,
    /// Interpolation of every sampler.
    pub interpolations: Vec<String>,
}

type Mat = [[f64; 4]; 4];

fn mat_mul(a: &Mat, b: &Mat) -> Mat {
    let mut r = [[0.0; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            r[i][j] = (0..4).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    r
}

fn trs(t: [f64; 3], q: [f64; 4]) -> Result<Mat> {
    let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if !n.is_finite() || n < 1e-9 {
        return Err(structure("a node rotation has no usable length"));
    }
    let (x, y, z, w) = (q[0] / n, q[1] / n, q[2] / n, q[3] / n);
    Ok([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w), t[0]],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w), t[1]],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y), t[2]],
        [0.0, 0.0, 0.0, 1.0],
    ])
}

fn num_array<const N: usize>(v: &Value, what: &str) -> Result<Option<[f64; N]>> {
    if v.is_null() {
        return Ok(None);
    }
    let a = v.as_array().filter(|a| a.len() == N).ok_or_else(|| structure(format!("{what} is not an array of {N}")))?;
    let mut out = [0.0; N];
    for (i, x) in a.iter().enumerate() {
        out[i] = x
            .as_f64()
            .filter(|x| x.is_finite())
            .ok_or_else(|| structure(format!("{what}[{i}] is not a finite number")))?;
    }
    Ok(Some(out))
}

/// Parse a `.glb` and compose its nodes at every animation sample.
pub fn read_glb(bytes: &[u8]) -> Result<GltfRead> {
    let u32_at = |o: usize| -> Result<u32> {
        bytes.get(o..o + 4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])).ok_or_else(|| structure("truncated"))
    };
    if u32_at(0)? != MAGIC || u32_at(4)? != 2 || u32_at(8)? as usize != bytes.len() {
        return Err(structure("not a glTF 2 binary of the length it declares"));
    }
    let jl = u32_at(12)? as usize;
    if u32_at(16)? != CHUNK_JSON {
        return Err(structure("the first chunk is not JSON"));
    }
    let jbytes = bytes.get(20..20 + jl).ok_or_else(|| structure("truncated JSON chunk"))?;
    let bo = 20 + jl;
    let bl = u32_at(bo)? as usize;
    if u32_at(bo + 4)? != CHUNK_BIN {
        return Err(structure("the second chunk is not BIN"));
    }
    let bin = bytes.get(bo + 8..bo + 8 + bl).ok_or_else(|| structure("truncated BIN chunk"))?;
    let doc: Value = serde_json::from_slice(jbytes).map_err(|e| structure(format!("json: {e}")))?;
    let accessor = |i: usize| -> Result<(Vec<f64>, usize)> {
        let a = doc["accessors"].get(i).ok_or_else(|| structure(format!("no accessor {i}")))?;
        let comps = match a["type"].as_str() {
            Some("SCALAR") => 1,
            Some("VEC3") => 3,
            Some("VEC4") => 4,
            other => return Err(structure(format!("accessor type {other:?} is not supported"))),
        };
        if a["componentType"].as_u64() != Some(5126) || a.get("sparse").is_some() {
            return Err(structure("only dense FLOAT accessors are supported"));
        }
        let count = a["count"].as_u64().ok_or_else(|| structure("accessor without count"))? as usize;
        let v = doc["bufferViews"]
            .get(a["bufferView"].as_u64().ok_or_else(|| structure("accessor without bufferView"))? as usize)
            .ok_or_else(|| structure("bad bufferView"))?;
        if v.get("byteStride").is_some_and(|s| !s.is_null()) {
            return Err(structure("strided buffer views are not supported"));
        }
        let off = v["byteOffset"].as_u64().unwrap_or(0) as usize + a["byteOffset"].as_u64().unwrap_or(0) as usize;
        let raw =
            bin.get(off..off + count * comps * 4).ok_or_else(|| structure("accessor reads outside the buffer"))?;
        let vals: Vec<f64> = raw.as_chunks::<4>().0.iter().map(|c| f64::from(f32::from_le_bytes(*c))).collect();
        if vals.iter().any(|x| !x.is_finite()) {
            return Err(structure("an accessor holds a non-finite number"));
        }
        Ok((vals, comps))
    };
    let nodes = doc["nodes"].as_array().ok_or_else(|| structure("no nodes"))?;
    let anim = doc["animations"].get(0).ok_or_else(|| structure("no animation"))?;
    let samplers = anim["samplers"].as_array().ok_or_else(|| structure("no samplers"))?;
    let mut times: Option<Vec<f64>> = None;
    let mut interpolations = Vec::new();
    let mut tracks: BTreeMap<(usize, String), (Vec<f64>, usize)> = BTreeMap::new();
    for ch in anim["channels"].as_array().ok_or_else(|| structure("no channels"))? {
        let sm = samplers
            .get(ch["sampler"].as_u64().ok_or_else(|| structure("channel without sampler"))? as usize)
            .ok_or_else(|| structure("bad sampler"))?;
        interpolations.push(sm["interpolation"].as_str().unwrap_or("LINEAR").to_string());
        let (t, _) = accessor(sm["input"].as_u64().ok_or_else(|| structure("sampler without input"))? as usize)?;
        match &times {
            None => times = Some(t),
            Some(prev) if *prev != t => return Err(structure("samplers do not share one time axis")),
            Some(_) => {}
        }
        let (o, comps) = accessor(sm["output"].as_u64().ok_or_else(|| structure("sampler without output"))? as usize)?;
        let node = ch["target"]["node"].as_u64().ok_or_else(|| structure("channel without node"))? as usize;
        let path = ch["target"]["path"].as_str().ok_or_else(|| structure("channel without path"))?.to_string();
        if path != "translation" && path != "rotation" {
            return Err(structure(format!("animation path {path:?} is not supported")));
        }
        tracks.insert((node, path), (o, comps));
    }
    let times = times.ok_or_else(|| structure("no animation channel"))?;
    let ns = times.len();
    for (k, (v, c)) in &tracks {
        if v.len() != ns * c {
            return Err(structure(format!("track {k:?} has {} values for {ns} samples", v.len())));
        }
    }
    let scene_nodes = doc["scenes"]
        .get(doc["scene"].as_u64().unwrap_or(0) as usize)
        .and_then(|s| s["nodes"].as_array())
        .ok_or_else(|| structure("no scene"))?;
    // leaves by key
    let mut keyed: Vec<(String, usize)> = Vec::new();
    for (i, n) in nodes.iter().enumerate() {
        if let Some(k) = n["extras"]["mjbx_key"].as_str() {
            keyed.push((k.to_string(), i));
        }
    }
    keyed.sort();
    let mut positions = vec![vec![[0.0; 3]; keyed.len()]; ns];
    for s in 0..ns {
        let mut world: BTreeMap<usize, Mat> = BTreeMap::new();
        let mut stack: Vec<(usize, Mat)> = Vec::new();
        for r in scene_nodes {
            stack.push((
                r.as_u64().ok_or_else(|| structure("bad scene node"))? as usize,
                trs([0.0; 3], [0.0, 0.0, 0.0, 1.0])?,
            ));
        }
        let mut guard = 0usize;
        while let Some((i, parent)) = stack.pop() {
            guard += 1;
            if guard > 1_000_000 {
                return Err(structure("the node tree has a cycle"));
            }
            let n = nodes.get(i).ok_or_else(|| structure(format!("no node {i}")))?;
            if n.get("scale").is_some_and(|s| !s.is_null()) || n.get("matrix").is_some_and(|m| !m.is_null()) {
                return Err(structure("nodes with scale or matrix are not supported"));
            }
            let mut t = num_array::<3>(&n["translation"], "translation")?.unwrap_or([0.0; 3]);
            let mut q = num_array::<4>(&n["rotation"], "rotation")?.unwrap_or([0.0, 0.0, 0.0, 1.0]);
            if let Some((v, _)) = tracks.get(&(i, "translation".into())) {
                t = [v[s * 3], v[s * 3 + 1], v[s * 3 + 2]];
            }
            if let Some((v, _)) = tracks.get(&(i, "rotation".into())) {
                q = [v[s * 4], v[s * 4 + 1], v[s * 4 + 2], v[s * 4 + 3]];
            }
            let m = mat_mul(&parent, &trs(t, q)?);
            world.insert(i, m);
            for c in n["children"].as_array().into_iter().flatten() {
                stack.push((c.as_u64().ok_or_else(|| structure("bad child"))? as usize, m));
            }
        }
        for (k, (_, node)) in keyed.iter().enumerate() {
            if let Some(m) = world.get(node) {
                positions[s][k] = [m[0][3], m[1][3], m[2][3]];
            } else {
                return Err(structure(format!("leaf {node} is not reachable from the scene")));
            }
        }
    }
    Ok(GltfRead { times, keys: keyed.into_iter().map(|(k, _)| k).collect(), positions, interpolations })
}

/// Back from the glTF frame (Y up) to the MuJoCo frame (Z up).
pub fn gltf_to_mujoco(p: [f64; 3]) -> [f64; 3] {
    [p[0], -p[2], p[1]]
}

/// The gates `GT01` (positions) and `GT02` (interpolation and time axis) of a `.glb` against the poses it should hold.
#[allow(clippy::needless_range_loop)]
pub fn check_gltf(
    read: &GltfRead,
    fk: &Fk,
    samples: &[PoseSample],
    fps: f64,
    inputs: BTreeMap<String, String>,
) -> Result<GateDoc> {
    let expect = expected_positions(fk, samples);
    let total = samples.len() * fk.objects.len();
    let mut compared = 0usize;
    let mut max_m = 0.0f64;
    let mut missing: Vec<&str> = Vec::new();
    let mut nonfinite = false;
    let col: BTreeMap<&str, usize> = read.keys.iter().enumerate().map(|(i, k)| (k.as_str(), i)).collect();
    for (o, obj) in fk.objects.iter().enumerate() {
        let Some(&c) = col.get(obj.key.as_str()) else {
            missing.push(&obj.key);
            continue;
        };
        for s in 0..samples.len().min(read.positions.len()) {
            let g = gltf_to_mujoco(read.positions[s][c]);
            let e = expect[s][o];
            let d = ((g[0] - e[0]).powi(2) + (g[1] - e[1]).powi(2) + (g[2] - e[2]).powi(2)).sqrt();
            if !d.is_finite() {
                nonfinite = true;
                continue;
            }
            max_m = max_m.max(d);
            compared += 1;
        }
    }
    let status = if total == 0 || compared != total || nonfinite {
        Status::Notm
    } else if max_m > ROUNDTRIP_TOL_M {
        Status::Fail
    } else {
        Status::Pass
    };
    let g01 = if compared == 0 || nonfinite {
        Gate::new("GT01", "glTF round-trip position error (m)", status)
    } else {
        Gate::measured("GT01", "glTF round-trip position error (m)", status, max_m)
    }
    .rule(GT01_THRESHOLD_TEXT)
    .with("compared", json!(compared))
    .with("total", json!(total))
    .with("unit", json!("m"))
    .with("tol_m", json!(ROUNDTRIP_TOL_M))
    .with("missing_objects", json!(missing))
    .with("samples_expected", json!(samples.len()))
    .with("samples_read", json!(read.positions.len()));
    // GT02: LINEAR everywhere and the time axis is the frame axis
    let want_t: Vec<f64> = samples.iter().map(|s| f64::from(((s.frame - samples[0].frame) / fps) as f32)).collect();
    let t_ok = read.times.len() == want_t.len() && read.times.iter().zip(&want_t).all(|(a, b)| (a - b).abs() <= 1e-9);
    let lin = !read.interpolations.is_empty() && read.interpolations.iter().all(|i| i == "LINEAR");
    let g02 = Gate::new(
        "GT02",
        "glTF samplers LINEAR on the frame axis",
        if read.interpolations.is_empty() {
            Status::Notm
        } else if lin && t_ok {
            Status::Pass
        } else {
            Status::Fail
        },
    )
    .rule("every sampler is LINEAR and the sample times are (frame - first frame) / fps")
    .with("compared", json!(read.interpolations.len()))
    .with("total", json!(read.interpolations.len()))
    .with("time_axis_ok", json!(t_ok));
    let doc = GateDoc {
        tool: "mjbx-blender check-gltf".into(),
        tool_version: env!("CARGO_PKG_VERSION").into(),
        inputs,
        gates: vec![g01, g02],
    };
    doc.validate()?;
    Ok(doc)
}

/// `GT04`: the leaf positions Blender's own glTF importer produced against forward kinematics of the same poses.
///
/// Both archives hold `names` and `pos` (`samples x objects x 3`, metres); an object the importer did not produce is
/// `NaN` in the Blender archive and counts as not compared (`NOTM`, never `PASS`).
#[allow(clippy::needless_range_loop)]
pub fn gate_import(
    blender: &BTreeMap<String, mjbx_io::npy::NpyArray>,
    truth: &BTreeMap<String, mjbx_io::npy::NpyArray>,
    inputs: BTreeMap<String, String>,
) -> Result<GateDoc> {
    let side =
        |a: &BTreeMap<String, mjbx_io::npy::NpyArray>, label: &str| -> Result<(Vec<String>, Vec<usize>, Vec<f64>)> {
            if a.keys().any(|k| k != "names" && k != "pos") {
                return Err(structure(format!("{label}: expected only names and pos")));
            }
            let names = a.get("names").ok_or_else(|| structure(format!("{label}: no names")))?.strings()?;
            let pos = a.get("pos").ok_or_else(|| structure(format!("{label}: no pos")))?;
            if pos.shape.len() != 3 || pos.shape[1] != names.len() || pos.shape[2] != 3 {
                return Err(structure(format!("{label}: pos shape {:?} for {} names", pos.shape, names.len())));
            }
            Ok((names, pos.shape.clone(), pos.f64s()?))
        };
    let (bn, bs, bp) = side(blender, "blender")?;
    let (tn, ts, tp) = side(truth, "truth")?;
    if bn != tn || bs != ts {
        return Err(IoError::data(Stage::Cross, "blender and truth archives differ in names or shape"));
    }
    if tp.iter().any(|v| !v.is_finite()) {
        return Err(rules("the truth positions hold a non-finite number"));
    }
    let total = bs[0] * bs[1];
    let (mut compared, mut max_m) = (0usize, 0.0f64);
    let mut absent: Vec<&str> = Vec::new();
    for s in 0..bs[0] {
        for o in 0..bs[1] {
            let i = (s * bs[1] + o) * 3;
            let d =
                ((bp[i] - tp[i]).powi(2) + (bp[i + 1] - tp[i + 1]).powi(2) + (bp[i + 2] - tp[i + 2]).powi(2)).sqrt();
            if d.is_finite() {
                compared += 1;
                max_m = max_m.max(d);
            } else if s == 0 {
                absent.push(&bn[o]);
            }
        }
    }
    let status = if total == 0 || compared != total {
        Status::Notm
    } else if max_m > ROUNDTRIP_TOL_M {
        Status::Fail
    } else {
        Status::Pass
    };
    let g = if compared == 0 {
        Gate::new("GT04", "Blender glTF import position error (m)", status)
    } else {
        Gate::measured("GT04", "Blender glTF import position error (m)", status, max_m)
    }
    .rule(GT01_THRESHOLD_TEXT)
    .with("compared", json!(compared))
    .with("total", json!(total))
    .with("unit", json!("m"))
    .with("tol_m", json!(ROUNDTRIP_TOL_M))
    .with("objects_not_imported", json!(absent));
    let doc = GateDoc {
        tool: "mjbx-blender check-gltf-import".into(),
        tool_version: env!("CARGO_PKG_VERSION").into(),
        inputs,
        gates: vec![g],
    };
    doc.validate()?;
    Ok(doc)
}
