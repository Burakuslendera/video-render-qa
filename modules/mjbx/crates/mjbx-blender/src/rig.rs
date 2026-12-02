//! The rig description (`physanim dump-rig`, format `physanim-rig` rev 1), read strictly: an unknown field
//! anywhere is an error, so a producer that grows a field is noticed instead of silently ignored.

use std::collections::BTreeSet;

use mjbx_io::error::{IoError, Result, Stage};
use serde::Deserialize;

/// One body of the rig.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Body {
    /// Body name.
    pub name: String,
    /// Parent body, `None` for the root.
    pub parent: Option<String>,
    /// Rest position, root-local.
    pub pos: [f64; 3],
    /// Rest orientation, w x y z.
    pub quat: [f64; 4],
    /// Joint names in MuJoCo order.
    pub joints: Vec<String>,
}

/// One joint.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Joint {
    /// Joint name (`root` for the unnamed free joint).
    pub name: String,
    /// Owning body.
    pub body: String,
    /// `free` or `hinge`.
    #[serde(rename = "type")]
    pub kind: String,
    /// Address in `qpos`.
    pub qposadr: usize,
    /// Rest value of a hinge (`None` for the free joint).
    pub qpos0: Option<f64>,
    /// Absolute joint range, radians.
    pub range: [f64; 2],
    /// Local anchor.
    pub pos: [f64; 3],
    /// Local axis.
    pub axis: [f64; 3],
    /// Anchor at rest, root-local.
    pub rest_anchor: [f64; 3],
    /// Axis at rest, root-local.
    pub rest_axis: [f64; 3],
}

/// One geom (only the mannequin builder reads these).
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Geom {
    /// Geom name.
    pub name: String,
    /// Owning body.
    pub body: String,
    /// Geom type name.
    #[serde(rename = "type")]
    pub kind: String,
    /// Size vector.
    pub size: Vec<f64>,
    /// Colour.
    pub rgba: Vec<f64>,
    /// Rest position.
    pub pos: [f64; 3],
    /// Rest orientation.
    pub quat: [f64; 4],
    /// Local position.
    pub local_pos: [f64; 3],
    /// Local orientation.
    pub local_quat: [f64; 4],
}

/// One site.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Site {
    /// Site name.
    pub name: String,
    /// Owning body.
    pub body: String,
    /// Rest position.
    pub pos: [f64; 3],
    /// Rest orientation.
    pub quat: [f64; 4],
    /// Local position.
    pub local_pos: [f64; 3],
    /// Local orientation.
    pub local_quat: [f64; 4],
}

/// The whole description.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RigDesc {
    /// Must be `physanim-rig`.
    pub format: String,
    /// Must be 1.
    pub rev: u32,
    /// Free text naming the producer.
    pub source: String,
    /// Length of `qpos`.
    pub nq: usize,
    /// The model's `qpos0`.
    pub qpos0: Vec<f64>,
    /// Name of the root body.
    pub root_body: String,
    /// Rest height of the root.
    pub root_z_qpos0: f64,
    /// Bodies of the character.
    pub bodies: Vec<Body>,
    /// Joints in MuJoCo order.
    pub joints: Vec<Joint>,
    /// Geoms of the character.
    pub geoms: Vec<Geom>,
    /// Sites of the character.
    pub sites: Vec<Site>,
}

fn bad(msg: impl Into<String>) -> IoError {
    IoError::data(Stage::Structure, format!("rig: {}", msg.into()))
}

impl RigDesc {
    /// Parse and validate a rig description.
    pub fn from_json(text: &str) -> Result<RigDesc> {
        let text = text.strip_prefix('\u{feff}').unwrap_or(text);
        // duplicate keys and non-JSON numbers are refused by the strict parser first
        mjbx_io::json::parse_strict(text, Stage::Structure)?;
        let r: RigDesc = serde_json::from_str(text).map_err(|e| bad(format!("json: {e}")))?;
        r.validate()?;
        Ok(r)
    }

    /// Rules: format, one free joint at `qpos` 0, hinges at distinct addresses inside `nq`, finite values,
    /// `lo < hi` ranges, unique names.
    pub fn validate(&self) -> Result<()> {
        if self.format != "physanim-rig" || self.rev != 1 {
            return Err(bad(format!("format {:?} rev {}; physanim-rig rev 1 is required", self.format, self.rev)));
        }
        if self.nq < 7 || self.qpos0.len() != self.nq {
            return Err(bad(format!("nq {} with {} qpos0 values", self.nq, self.qpos0.len())));
        }
        if self.qpos0.iter().any(|v| !v.is_finite()) {
            return Err(bad("qpos0 holds a non-finite value"));
        }
        let mut names = BTreeSet::new();
        let mut addrs = BTreeSet::new();
        let mut frees = 0;
        for j in &self.joints {
            if j.name.is_empty() || !names.insert(j.name.as_str()) {
                return Err(bad(format!("joint name {:?} is empty or duplicated", j.name)));
            }
            match j.kind.as_str() {
                "free" => {
                    frees += 1;
                    if j.qposadr != 0 {
                        return Err(bad("the free joint must be at qpos address 0"));
                    }
                }
                "hinge" => {
                    if j.qposadr < 7 || j.qposadr >= self.nq || !addrs.insert(j.qposadr) {
                        return Err(bad(format!(
                            "hinge {:?}: qposadr {} is not a free address in 7..{}",
                            j.name, j.qposadr, self.nq
                        )));
                    }
                    let q0 = j.qpos0.ok_or_else(|| bad(format!("hinge {:?} has no qpos0", j.name)))?;
                    if !q0.is_finite() {
                        return Err(bad(format!("hinge {:?}: qpos0 is not finite", j.name)));
                    }
                }
                other => return Err(bad(format!("joint {:?}: type {other:?} is not free or hinge", j.name))),
            }
            if !(j.range[0].is_finite() && j.range[1].is_finite() && j.range[0] < j.range[1]) {
                return Err(bad(format!("joint {:?}: range {:?} is not finite with lo < hi", j.name, j.range)));
            }
        }
        if frees != 1 {
            return Err(bad(format!("{frees} free joints; exactly one is required")));
        }
        Ok(())
    }

    /// The hinges in MuJoCo order.
    pub fn hinges(&self) -> Vec<&Joint> {
        self.joints.iter().filter(|j| j.kind == "hinge").collect()
    }

    /// Rest value of a hinge.
    pub fn rest(j: &Joint) -> f64 {
        j.qpos0.unwrap_or(0.0)
    }
}
