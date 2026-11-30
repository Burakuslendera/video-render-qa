//! The scene document `mjbx-scene/1`: what the Blender side reports about the rig and the scene, in one
//! JSON file (the producer is the `scene_to_dict` reader of package D5). Strict: a key this reader does not
//! know is an error, as is a duplicate key, a wrong type or a value that cannot be a frame range.

use serde::Deserialize;
use serde_json::Value;

use crate::error::{IoError, Result, Stage};
use crate::json;

/// Schema string.
pub const SCHEMA: &str = "mjbx-scene/1";

/// Blender rotation modes.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
pub enum RotationMode {
    /// `rotation_quaternion`
    #[serde(rename = "QUATERNION")]
    Quaternion,
    /// `rotation_axis_angle`
    #[serde(rename = "AXIS_ANGLE")]
    AxisAngle,
    /// Euler XYZ
    #[serde(rename = "XYZ")]
    Xyz,
    /// Euler XZY
    #[serde(rename = "XZY")]
    Xzy,
    /// Euler YXZ
    #[serde(rename = "YXZ")]
    Yxz,
    /// Euler YZX
    #[serde(rename = "YZX")]
    Yzx,
    /// Euler ZXY
    #[serde(rename = "ZXY")]
    Zxy,
    /// Euler ZYX
    #[serde(rename = "ZYX")]
    Zyx,
}

impl RotationMode {
    /// The data path a key for this mode must use.
    pub fn path(self) -> &'static str {
        match self {
            RotationMode::Quaternion => "rotation_quaternion",
            RotationMode::AxisAngle => "rotation_axis_angle",
            _ => "rotation_euler",
        }
    }
}

/// One bone of the rig. Every field except `name` is optional; a check that needs a missing field reports
/// that bone as not measured.
#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Bone {
    /// Bone (joint) name.
    pub name: String,
    /// Joint range of the rig in radians (MuJoCo joint values).
    pub range_rad: Option<[f64; 2]>,
    /// Rest value the rig subtracts from the clip value (`qpos0`).
    pub qpos0: Option<f64>,
    /// Blender rotation mode.
    pub rotation_mode: Option<RotationMode>,
    /// Data paths of the keyed fcurves (`rotation_euler`, `location`, ...).
    pub key_paths: Option<Vec<String>>,
    /// The bone is connected to its parent.
    pub connected: Option<bool>,
    /// Position keys exist on this bone.
    pub location_keyed: Option<bool>,
}

/// Stance flags per exported frame as the scene holds them.
#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct SceneFlags {
    /// Left foot.
    pub foot_contact_left: Vec<bool>,
    /// Right foot.
    pub foot_contact_right: Vec<bool>,
}

/// The scene document.
#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Scene {
    /// `mjbx-scene/1`.
    pub schema: String,
    /// Blender `render.fps`.
    pub fps: u32,
    /// Blender `render.fps_base`.
    pub fps_base: f64,
    /// First exported frame.
    pub frame_start: i64,
    /// Last exported frame (inclusive).
    pub frame_end: i64,
    /// Blender `render.frame_map_old`.
    pub frame_map_old: Option<i64>,
    /// Blender `render.frame_map_new`.
    pub frame_map_new: Option<i64>,
    /// Stance flags of the scene, one per exported frame.
    pub flags: Option<SceneFlags>,
    /// Bones.
    pub bones: Vec<Bone>,
}

impl Scene {
    /// Parse and validate. Duplicate keys, unknown keys and impossible values are errors.
    pub fn parse(text: &str) -> Result<Scene> {
        let bad = |m: String| IoError::data(Stage::Structure, format!("scene: {m}"));
        let v: Value = json::parse_strict(text, Stage::Structure)?;
        let s: Scene = serde_json::from_value(v).map_err(|e| bad(e.to_string()))?;
        if s.schema != SCHEMA {
            return Err(bad(format!("schema {:?}, expected {SCHEMA:?}", s.schema)));
        }
        if s.fps == 0 || !s.fps_base.is_finite() || s.fps_base <= 0.0 {
            return Err(bad(format!("fps {} and fps_base {} must be positive and finite", s.fps, s.fps_base)));
        }
        if s.frame_end < s.frame_start {
            return Err(bad(format!("frame_end {} is before frame_start {}", s.frame_end, s.frame_start)));
        }
        if s.frame_map_old.is_some() != s.frame_map_new.is_some() {
            return Err(bad("frame_map_old and frame_map_new must be given together".into()));
        }
        let mut seen = std::collections::BTreeSet::new();
        for b in &s.bones {
            if !seen.insert(b.name.as_str()) {
                return Err(bad(format!("bone {:?} appears twice", b.name)));
            }
            if let Some(r) = b.range_rad
                && (!(r[0].is_finite() && r[1].is_finite()) || r[0] >= r[1])
            {
                return Err(bad(format!("bone {}: range_rad must be finite and increasing", b.name)));
            }
            if b.qpos0.is_some_and(|q| !q.is_finite()) {
                return Err(bad(format!("bone {}: qpos0 is not finite", b.name)));
            }
        }
        if let Some(f) = &s.flags
            && (f.foot_contact_left.len() != f.foot_contact_right.len())
        {
            return Err(bad("the two flag arrays differ in length".into()));
        }
        Ok(s)
    }

    /// Frames in the exported range.
    pub fn frame_count(&self) -> i64 {
        self.frame_end - self.frame_start + 1
    }
}
