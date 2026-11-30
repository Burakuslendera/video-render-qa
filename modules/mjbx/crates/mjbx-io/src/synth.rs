//! Deterministic synthetic clips for the self test and the unit tests. Pure arithmetic and `sqrt`, no
//! random numbers, so the same call gives the same bytes on a given platform.

use std::collections::BTreeMap;

use mjbx_core::clipdata::{Clip, Event, FlagMatrix, Matrix, ModelDigest, REV_1, REV_2};
use mjbx_core::quat::Quat;
use mjbx_core::time::{Fps, frame_sub_of};

use crate::clipfile::ClipFile;
use crate::error::Result;
use crate::npy::NpyArray;

/// Hinge names of the synthetic clip (sorted, as the writer sorts them).
pub const JOINTS: [&str; 3] = ["elbow", "hip", "knee"];

/// A 30 fps clip of `n >= 6` frames. `rev` 1 gives a rev 1 clip; with `flips` every third root quaternion
/// is negated (the same rotation, a rev 1 clip may do that). `rev` 2 adds the rev 2 fields. `optional`
/// adds `qpos`, `site_world` and `joint_names` that agree with the named arrays.
pub fn synthetic_clip(n: usize, rev: u32, flips: bool, optional: bool) -> Result<ClipFile> {
    let fps_stored = 30.0f64;
    let (fps, _) = Fps::from_f64(fps_stored).map_err(|e| crate::error::IoError::core(crate::error::Stage::Write, e))?;
    let t: Vec<f64> = (0..n).map(|i| i as f64 / fps_stored).collect();
    let root_pos: Vec<[f64; 3]> = (0..n).map(|i| [0.01 * i as f64, -0.02 * i as f64, 0.9 + 0.001 * i as f64]).collect();
    let mut root_quat: Vec<Quat> = (0..n)
        .map(|i| {
            let (z, norm) = (0.05 * i as f64, (1.0 + 0.05 * i as f64 * 0.05 * i as f64).sqrt());
            Quat::new(1.0 / norm, 0.0, 0.0, z / norm)
        })
        .collect();
    if flips && rev == REV_1 {
        for (i, q) in root_quat.iter_mut().enumerate() {
            if i % 3 == 2 {
                *q = q.neg();
            }
        }
    }
    let mut joints = BTreeMap::new();
    for (k, name) in JOINTS.iter().enumerate() {
        joints.insert(
            (*name).to_string(),
            (0..n).map(|i| 0.1 * (k + 1) as f64 * i as f64 / n as f64).collect::<Vec<f64>>(),
        );
    }
    let contact_frame = (n / 2) as i64;
    let mut clip = Clip {
        rev,
        fps_stored,
        fps,
        t,
        root_pos,
        root_quat,
        joints,
        contact_frame,
        site_pos: Some([0.1, 0.2, 0.3]),
        foot_contact_left: (0..n).map(|i| i % 4 < 2).collect(),
        foot_contact_right: (0..n).map(|i| i % 4 >= 2).collect(),
        t_tick: None,
        qvel: None,
        contact_flags: None,
        contact_names: vec![],
        events: vec![],
        model_digest: None,
        synthetic: false,
        sim_time_of_clip_zero_s: None,
    };
    if rev == REV_2 {
        let rows = (n - 1) * 20 + 1;
        clip.t_tick = Some((0..n as i64).map(|i| i * 20).collect());
        clip.qvel = Some(Matrix {
            rows: n,
            cols: 6 + JOINTS.len(),
            data: (0..n * (6 + JOINTS.len())).map(|i| 0.001 * i as f64).collect(),
        });
        clip.contact_flags =
            Some(FlagMatrix { rows, cols: 2, data: (0..rows * 2).map(|i| (i / 2 / 100 + i % 2) % 2 == 0).collect() });
        clip.contact_names = vec!["left".into(), "right".into()];
        let t0 = clip.t[0];
        for (kind, t_sim) in [("touchdown:left", 3.0 / 30.0), ("takeoff:right", 4.5 / 30.0)] {
            clip.events.push(Event {
                kind: kind.into(),
                t_sim,
                frame_sub: frame_sub_of(t_sim, t0)
                    .map_err(|e| crate::error::IoError::core(crate::error::Stage::Write, e))?,
            });
        }
        clip.model_digest =
            Some(ModelDigest { format: "physanim-model-digest".into(), rev: 1, hash: "ab".repeat(32), json: None });
        clip.synthetic = true;
        clip.sim_time_of_clip_zero_s = Some(0.25);
    }
    let mut arrays_extra = BTreeMap::new();
    let mut meta_extra = BTreeMap::new();
    if optional {
        let names: Vec<String> = JOINTS.iter().map(|s| (*s).to_string()).collect();
        let nq = 7 + names.len();
        let mut qpos = Vec::with_capacity(n * nq);
        for i in 0..n {
            qpos.extend_from_slice(&clip.root_pos[i]);
            qpos.extend_from_slice(&clip.root_quat[i].0);
            for nm in &names {
                qpos.push(clip.joints[nm][i]);
            }
        }
        arrays_extra.insert("qpos".to_string(), NpyArray::from_f64(&[n, nq], &qpos)?);
        arrays_extra.insert("joint_names".to_string(), NpyArray::from_strings(&names)?);
        let c = (n / 2).min(n - 1);
        let q = clip.root_quat[c];
        let rot = q.mul(Quat::new(0.0, 0.1, 0.2, 0.3)).mul(q.conj());
        let mut sw = Vec::with_capacity(n * 3);
        for i in 0..n {
            for k in 0..3 {
                sw.push(if i == c { clip.root_pos[c][k] + rot.0[k + 1] } else { clip.root_pos[i][k] });
            }
        }
        arrays_extra.insert("site_world".to_string(), NpyArray::from_f64(&[n, 3], &sw)?);
        meta_extra.insert("notes".to_string(), serde_json::json!("synthetic clip for tests \u{e9}"));
        meta_extra.insert(
            "joints".to_string(),
            serde_json::json!({"elbow": {"qposadr": 7}, "hip": {"qposadr": 8}, "knee": {"qposadr": 9}}),
        );
    }
    Ok(ClipFile {
        clip,
        name: "synthetic".into(),
        site: Some("tip".into()),
        meta_extra,
        arrays_extra,
        has_sidecar: true,
        sidecar_keys: Default::default(),
    })
}

/// Serialise a clip of any revision without validating it. For fixtures: the real writer is
/// [`crate::clipfile::write_clip`], which refuses rev 1 and invalid clips.
pub fn fixture_bytes(cf: &ClipFile) -> Result<(Vec<u8>, String)> {
    let npz = crate::npz::write_npz(&crate::clipfile::arrays_of(cf)?)?;
    let text = crate::json::dumps(&crate::clipfile::sidecar_of(cf)?);
    Ok((npz, text))
}
