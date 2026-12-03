//! Forward kinematics of the rig description, in `f64`, in Rust (package D7).
//!
//! The same model as `mjbx_blender/transfer.py::fk_truth`: every geom and site of the rig is a rest point
//! (root-local), moved by the product of exponentials of the hinges on its body chain (rotation about the rest
//! anchor and rest axis, the innermost joint first), then by the root pose (`root_pos + R(q) p`, `q`
//! normalised). It uses neither Blender nor MuJoCo, so it can be the truth a reduced curve is measured against.
//! Objects are keyed as in the Python glue: a geom by its name, a site by `<name>_site`, sorted by key.

use std::collections::BTreeMap;

use mjbx_io::error::{IoError, Result, Stage};

use crate::rig::RigDesc;

/// One hinge, in the order of [`RigDesc::hinges`].
#[derive(Clone, Debug)]
pub struct Hinge {
    /// Joint name.
    pub name: String,
    /// Rest anchor, root-local.
    pub anchor: [f64; 3],
    /// Unit rest axis, root-local.
    pub axis: [f64; 3],
    /// Rest value of the hinge.
    pub qpos0: f64,
    /// MuJoCo range.
    pub range: [f64; 2],
}

/// One tracked point.
#[derive(Clone, Debug)]
pub struct Object {
    /// `geom` name or `<site>_site`.
    pub key: String,
    /// Rest position, root-local.
    pub rest: [f64; 3],
    /// Indices into [`Fk::hinges`], root-most first.
    pub chain: Vec<usize>,
}

/// The kinematic model of a rig.
#[derive(Clone, Debug)]
pub struct Fk {
    /// Hinges in MuJoCo order.
    pub hinges: Vec<Hinge>,
    /// Tracked objects, sorted by key.
    pub objects: Vec<Object>,
}

fn bad(msg: impl Into<String>) -> IoError {
    IoError::data(Stage::Rules, format!("fk: {}", msg.into()))
}

/// Rotate `v` by the unit quaternion `q` (`w x y z`).
pub fn quat_rotate(q: &[f64; 4], v: [f64; 3]) -> [f64; 3] {
    let u = [q[1], q[2], q[3]];
    let t = cross(u, v);
    let t = [2.0 * t[0], 2.0 * t[1], 2.0 * t[2]];
    let ut = cross(u, t);
    [v[0] + q[0] * t[0] + ut[0], v[1] + q[0] * t[1] + ut[1], v[2] + q[0] * t[2] + ut[2]]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Rotate the point `p` about the line through `a` with unit direction `u` by `theta`.
pub fn rodrigues(p: [f64; 3], a: [f64; 3], u: [f64; 3], theta: f64) -> [f64; 3] {
    let (s, c) = theta.sin_cos();
    let r = [p[0] - a[0], p[1] - a[1], p[2] - a[2]];
    let ur = cross(u, r);
    let k = dot(u, r) * (1.0 - c);
    [
        a[0] + r[0] * c + ur[0] * s + u[0] * k,
        a[1] + r[1] * c + ur[1] * s + u[1] * k,
        a[2] + r[2] * c + ur[2] * s + u[2] * k,
    ]
}

/// `q` normalised; an error for a zero or non-finite quaternion.
pub fn normalised(q: &[f64; 4]) -> Result<[f64; 4]> {
    let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if !n.is_finite() || n < 1e-12 {
        return Err(bad("a root quaternion has no usable length"));
    }
    Ok([q[0] / n, q[1] / n, q[2] / n, q[3] / n])
}

impl Fk {
    /// Build the model from a validated rig description.
    pub fn new(rig: &RigDesc) -> Result<Fk> {
        let hinges: Vec<Hinge> = rig
            .hinges()
            .iter()
            .map(|j| {
                let a = j.rest_axis;
                let n = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
                if !n.is_finite() || n < 1e-12 {
                    return Err(bad(format!("hinge {:?} has a zero rest axis", j.name)));
                }
                Ok(Hinge {
                    name: j.name.clone(),
                    anchor: j.rest_anchor,
                    axis: [a[0] / n, a[1] / n, a[2] / n],
                    qpos0: RigDesc::rest(j),
                    range: j.range,
                })
            })
            .collect::<Result<_>>()?;
        let hinge_index: BTreeMap<&str, usize> = hinges.iter().enumerate().map(|(i, h)| (h.name.as_str(), i)).collect();
        let bodies: BTreeMap<&str, &crate::rig::Body> = rig.bodies.iter().map(|b| (b.name.as_str(), b)).collect();
        let kinds: BTreeMap<&str, &str> = rig.joints.iter().map(|j| (j.name.as_str(), j.kind.as_str())).collect();
        let chain_of = |body: &str| -> Result<Vec<usize>> {
            let mut names = Vec::new();
            let mut cur = Some(body);
            let mut guard = 0;
            while let Some(b) = cur {
                let bd = bodies.get(b).ok_or_else(|| bad(format!("unknown body {b:?}")))?;
                let own: Vec<usize> = bd
                    .joints
                    .iter()
                    .filter(|j| kinds.get(j.as_str()) == Some(&"hinge"))
                    .map(|j| hinge_index[j.as_str()])
                    .collect();
                names.push(own);
                cur = bd.parent.as_deref();
                guard += 1;
                if guard > 10_000 {
                    return Err(bad("the body tree has a cycle"));
                }
            }
            names.reverse();
            Ok(names.into_iter().flatten().collect())
        };
        let mut objects = Vec::new();
        for g in &rig.geoms {
            objects.push(Object { key: g.name.clone(), rest: g.pos, chain: chain_of(&g.body)? });
        }
        for s in &rig.sites {
            objects.push(Object { key: format!("{}_site", s.name), rest: s.pos, chain: chain_of(&s.body)? });
        }
        objects.sort_by(|a, b| a.key.cmp(&b.key));
        if objects.windows(2).any(|w| w[0].key == w[1].key) {
            return Err(bad("two objects have the same key"));
        }
        if objects.is_empty() {
            return Err(bad("the rig has no geom and no site: nothing can be measured"));
        }
        Ok(Fk { hinges, objects })
    }

    /// World position of object `obj`. `theta[i]` is the bone angle of hinge `i` (value minus `qpos0`).
    /// `q` must be unit length (see [`normalised`]).
    pub fn world(&self, obj: usize, root_pos: [f64; 3], q: &[f64; 4], theta: &[f64]) -> [f64; 3] {
        let o = &self.objects[obj];
        let mut p = o.rest;
        for &h in o.chain.iter().rev() {
            let hg = &self.hinges[h];
            p = rodrigues(p, hg.anchor, hg.axis, theta[h]);
        }
        let r = quat_rotate(q, p);
        [root_pos[0] + r[0], root_pos[1] + r[1], root_pos[2] + r[2]]
    }

    /// The bone angle of hinge `h` for a (possibly out of range) bone value `y`: `clamp(y + qpos0) - qpos0`.
    pub fn theta_of(&self, h: usize, y: f64) -> f64 {
        let hg = &self.hinges[h];
        (y + hg.qpos0).clamp(hg.range[0], hg.range[1]) - hg.qpos0
    }

    /// Keys of the objects, in order.
    pub fn keys(&self) -> Vec<String> {
        self.objects.iter().map(|o| o.key.clone()).collect()
    }
}
