//! Shared builders for the integration tests.
#![allow(dead_code, missing_docs)]

use mjbx_core::clipdata::{FlagMatrix, Matrix};
use mjbx_sample::{Pad, ProducerMeta, SampleRequest, TangentRule};
use serde_json::json;

pub const NQ: usize = 9; // free root (7) + 2 hinges

pub fn mat(rows: usize, cols: usize, f: impl Fn(usize, usize) -> f64) -> Matrix {
    let mut data = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        for c in 0..cols {
            data.push(f(r, c));
        }
    }
    Matrix { rows, cols, data }
}

pub fn quat_axis_angle(axis: [f64; 3], angle: f64) -> [f64; 4] {
    let n = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
    let (s, c) = (0.5 * angle).sin_cos();
    [c, s * axis[0] / n, s * axis[1] / n, s * axis[2] / n]
}

/// Smooth test motion at time t: qpos row.
pub fn motion(t: f64) -> Vec<f64> {
    let q = quat_axis_angle([0.3, -0.5, 0.8], 1.7 * t + 0.4 * (3.0 * t).sin());
    vec![
        0.5 * t,
        0.1 * (2.0 * t).sin(),
        0.9 + 0.05 * (5.0 * t).cos(),
        q[0],
        q[1],
        q[2],
        q[3],
        0.8 * (4.0 * t).sin(),
        -0.3 + 0.2 * t * t,
    ]
}

/// Keys every 1/30 s from 0 to `dur` seconds (inclusive), output grid over the same range.
pub fn request(dur_keys: usize, tangent: TangentRule) -> SampleRequest {
    let key_t: Vec<f64> = (0..=dur_keys).map(|i| i as f64 / 30.0).collect();
    let k = key_t.len();
    let key_q = mat(k, NQ, |r, c| motion(key_t[r])[c]);
    let n = dur_keys * 20 + 1;
    let mut flags = vec![true; n * 2];
    // a flight from sample 110 to 170 (both feet off; 110 and 170 are between 30 fps keys)
    if n > 180 {
        for s in 110..170 {
            flags[s * 2] = false;
            flags[s * 2 + 1] = false;
        }
    }
    SampleRequest {
        t0: 0.0,
        n,
        key_t,
        key_q,
        key_v: None,
        tangent,
        qvel_fc_limit: true,
        contact_flags: FlagMatrix { rows: n, cols: 2, data: flags },
        contact_names: vec!["foot_right".into(), "foot_left".into()],
        joint_range: None,
        strict_spans: vec![],
        phase_events: None,
        events: vec![],
        meta: ProducerMeta {
            clip: Some("test".into()),
            joint_names: vec!["h1".into(), "h2".into()],
            model_profile: json!({"legs": "athlete", "ranges": "tennis"}),
            model_digest: serde_json::Value::Null,
            clip_sha256: None,
            pad_s: Pad { pre: 0.0, post: 0.0 },
            sim_time_of_clip_zero_s: 0.0,
        },
    }
}

/// Analytic key velocities of `motion` (central difference with a tiny step; exact enough for tests).
pub fn key_velocities(req: &SampleRequest) -> Matrix {
    let eps = 1e-6;
    mat(req.key_t.len(), NQ - 1, |r, c| {
        let t = req.key_t[r];
        let (a, b) = (motion(t - eps), motion(t + eps));
        let q = motion(t);
        match c {
            0..=2 => (b[c] - a[c]) / (2.0 * eps),
            3..=5 => {
                // body rate 2 vec(q* dq)
                let dq: Vec<f64> = (3..7).map(|i| (b[i] - a[i]) / (2.0 * eps)).collect();
                let (w, x, y, z) = (q[3], -q[4], -q[5], -q[6]);
                let v = [
                    w * dq[1] + x * dq[0] + y * dq[3] - z * dq[2],
                    w * dq[2] - x * dq[3] + y * dq[0] + z * dq[1],
                    w * dq[3] + x * dq[2] - y * dq[1] + z * dq[0],
                ];
                2.0 * v[c - 3]
            }
            _ => (b[c + 1] - a[c + 1]) / (2.0 * eps),
        }
    })
}

pub fn get(m: &Matrix, r: usize, c: usize) -> f64 {
    m.data[r * m.cols + c]
}
