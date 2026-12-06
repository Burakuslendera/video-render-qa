//! The scene document `mjbx-scene/1`: what the Blender side reports about the scene, the rig and the
//! animation, in one JSON file.
//!
//! This module is the single owner of the shape. The Blender scene reader (`scene_probe.py`,
//! `scene_to_dict`, package D5) writes exactly these types; the gates in `gates.rs` read them. There is no
//! adapter and no second shape under the same name. The field list is documented in `SCENE.md`.
//!
//! Strict: a key this reader does not know is an error, as is a duplicate key, a wrong type or a value
//! that cannot be a frame range. A field that is `Option` may be absent or `null`; a gate that needs it
//! then reports "not measured". What the gates derive (the key paths of a bone, whether a bone is
//! connected) comes from the same document: the keyed curves are the `data_path` of the F-curves of the
//! action bound to the armature, as Blender writes them (`pose.bones["name"].rotation_quaternion`).

use serde::Deserialize;
use serde_json::{Map, Value};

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
    /// The data path property a rotation key must use in this mode.
    pub fn path(self) -> &'static str {
        match self {
            RotationMode::Quaternion => "rotation_quaternion",
            RotationMode::AxisAngle => "rotation_axis_angle",
            _ => "rotation_euler",
        }
    }
}

/// Limits of one axis of a rotation-limit constraint.
#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct AxisLimit {
    /// The limit is enabled.
    #[serde(rename = "use")]
    pub used: bool,
    /// Minimum, radians.
    pub min: f64,
    /// Maximum, radians.
    pub max: f64,
}

/// A pose bone constraint. Only rotation limits carry the extra fields.
#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Constraint {
    /// Constraint name.
    pub name: String,
    /// Blender constraint type (`LIMIT_ROTATION`, ...).
    #[serde(rename = "type")]
    pub kind: String,
    /// The constraint is muted.
    pub mute: Option<bool>,
    /// `influence` when it is not 1 (a constraint that is kept on the bone but does not act).
    pub influence: Option<f64>,
    /// `owner_space` of a rotation limit.
    pub owner_space: Option<String>,
    /// `use_legacy_behavior` of a rotation limit.
    pub use_legacy_behavior: Option<bool>,
    /// Per axis (`x`, `y`, `z`) limits of a rotation limit.
    pub limits: Option<std::collections::BTreeMap<String, AxisLimit>>,
}

/// One pose bone of an armature.
#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Bone {
    /// Bone (joint) name.
    pub name: String,
    /// Parent bone name, `null` for a root.
    pub parent: Option<String>,
    /// Blender rotation mode.
    pub rotation_mode: Option<RotationMode>,
    /// The bone is connected to its parent (`bone.use_connect`).
    pub use_connect: Option<bool>,
    /// Location locks (x, y, z).
    pub lock_location: Option<[bool; 3]>,
    /// Rotation locks (x, y, z).
    pub lock_rotation: Option<[bool; 3]>,
    /// Constraints of the pose bone.
    pub constraints: Option<Vec<Constraint>>,
    /// Joint range of the rig in radians (MuJoCo joint values) about the one hinge axis of this bone.
    pub range_rad: Option<[f64; 2]>,
    /// Rest value of the hinge in radians that the rig subtracts from the clip value (`qpos0`).
    pub qpos0: Option<f64>,
}

/// An armature object and its pose bones.
#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Armature {
    /// Object name.
    pub name: String,
    /// Custom properties of the object (plain values; other types are `null`).
    pub properties: Option<Map<String, Value>>,
    /// Pose bones.
    pub bones: Vec<Bone>,
}

/// An empty (or other non-armature) object the reader lists.
#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Empty {
    /// Object name.
    pub name: String,
    /// Object type (`EMPTY`).
    #[serde(rename = "type")]
    pub kind: String,
    /// Custom properties.
    pub properties: Option<Map<String, Value>>,
}

/// A timeline marker.
#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Marker {
    /// Marker name.
    pub name: String,
    /// Frame.
    pub frame: i64,
}

/// Which action and slot an object is animated by.
#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Binding {
    /// Object name.
    pub object: String,
    /// Bound action name, `null` when none.
    pub action: Option<String>,
    /// Bound slot identifier, `null` when none.
    pub slot: Option<String>,
}

/// One F-curve.
#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Curve {
    /// `fcurve.data_path`, as Blender writes it.
    pub data_path: String,
    /// `fcurve.array_index`.
    pub array_index: i64,
    /// Number of keyframes.
    pub n_keys: u64,
    /// Sorted interpolation names used by the keys.
    pub interpolation: Vec<String>,
    /// `fcurve.extrapolation`.
    pub extrapolation: Option<String>,
    /// The curve is muted.
    pub mute: Option<bool>,
    /// First and last key frame, `null` for a curve without keys.
    pub frame_range: Option<[f64; 2]>,
}

/// A slot of an action with its curves.
#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Slot {
    /// Slot identifier (`OB...`).
    pub identifier: String,
    /// Display name.
    pub name_display: Option<String>,
    /// F-curves of the slot.
    pub curves: Vec<Curve>,
}

/// An action.
#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Action {
    /// Action name.
    pub name: String,
    /// Slots.
    pub slots: Vec<Slot>,
}

/// Stance flags per exported frame as the scene holds them.
#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct SceneFlags {
    /// Left foot.
    pub foot_contact_left: Vec<bool>,
    /// Right foot.
    pub foot_contact_right: Vec<bool>,
    /// Where the flags come from: `"stored_runs"` (the stance runs the importer stored on the rig, which is also what
    /// the exporter reads: the same data), `"independent"` (a source that is not the exporter's input). Absent: not
    /// stated, which is treated as not independent.
    #[serde(default)]
    pub origin: Option<String>,
    /// sha256 of the independent flag source when `origin` is `"independent"`: X04 trusts that word only when this
    /// hash equals the hash of the `--source` it was given. Nothing writes it today.
    #[serde(default)]
    pub source_sha256: Option<String>,
}

/// Scene settings.
#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct SceneInfo {
    /// Scene name.
    pub name: Option<String>,
    /// Blender `render.fps`.
    pub fps: u32,
    /// Blender `render.fps_base`.
    pub fps_base: f64,
    /// First exported frame.
    pub frame_start: i64,
    /// Last exported frame (inclusive).
    pub frame_end: i64,
    /// Current frame.
    pub frame_current: Option<i64>,
    /// Blender `render.frame_map_old`.
    pub frame_map_old: Option<i64>,
    /// Blender `render.frame_map_new`.
    pub frame_map_new: Option<i64>,
    /// Stance flags of the scene, one per exported frame.
    pub flags: Option<SceneFlags>,
}

/// The scene document.
#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Scene {
    /// `mjbx-scene/1`.
    pub schema: String,
    /// Blender version string.
    pub blender: Option<String>,
    /// Scene settings.
    pub scene: SceneInfo,
    /// Timeline markers.
    pub markers: Vec<Marker>,
    /// Armatures with their pose bones.
    pub armatures: Vec<Armature>,
    /// Empties.
    pub empties: Vec<Empty>,
    /// Animation data of every object.
    pub animation_data: Vec<Binding>,
    /// Actions with their slots and curves.
    pub actions: Vec<Action>,
}

/// What one F-curve addresses.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Target {
    /// A property of a pose bone: `pose.bones["name"].prop`.
    Bone {
        /// Bone name, unescaped.
        bone: String,
        /// The property.
        prop: Prop,
    },
    /// A transform property of the object itself (`location`, `rotation_euler`, ...); not a bone.
    Object,
    /// A path this reader cannot place: a typo, another datablock, a custom property of the object.
    Unreadable,
}

/// A pose bone property of an F-curve.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Prop {
    /// `rotation_euler`
    Euler,
    /// `rotation_quaternion`
    Quaternion,
    /// `rotation_axis_angle`
    AxisAngle,
    /// `location`
    Location,
    /// `scale`
    Scale,
    /// Anything else (`delta_rotation_euler`, a custom property `["x"]`, a typo): not measurable here.
    Other(String),
}

impl Prop {
    /// The rotation property, when this is one.
    pub fn rotation_path(&self) -> Option<&'static str> {
        match self {
            Prop::Euler => Some("rotation_euler"),
            Prop::Quaternion => Some("rotation_quaternion"),
            Prop::AxisAngle => Some("rotation_axis_angle"),
            _ => None,
        }
    }
}

/// Place a `data_path`. Pose bone paths are `pose.bones["<name>"].<prop>`; the name escapes `\` and `"`
/// with a backslash.
pub fn parse_data_path(p: &str) -> Target {
    const PREFIX: &str = "pose.bones[\"";
    let Some(rest) = p.strip_prefix(PREFIX) else {
        return match p {
            "location" | "rotation_euler" | "rotation_quaternion" | "rotation_axis_angle" | "scale" => Target::Object,
            _ => Target::Unreadable,
        };
    };
    let mut name = String::new();
    let mut chars = rest.char_indices();
    let end = loop {
        match chars.next() {
            None => return Target::Unreadable,
            Some((_, '\\')) => match chars.next() {
                Some((_, c @ ('\\' | '"'))) => name.push(c),
                _ => return Target::Unreadable,
            },
            Some((i, '"')) => break i + 1,
            Some((_, c)) => name.push(c),
        }
    };
    let Some(after) = rest[end..].strip_prefix(']') else { return Target::Unreadable };
    if name.is_empty() {
        return Target::Unreadable;
    }
    let prop = if let Some(id) = after.strip_prefix('.') {
        if id.is_empty() || !id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
            return Target::Unreadable;
        }
        match id {
            "rotation_euler" => Prop::Euler,
            "rotation_quaternion" => Prop::Quaternion,
            "rotation_axis_angle" => Prop::AxisAngle,
            "location" => Prop::Location,
            "scale" => Prop::Scale,
            other => Prop::Other(other.to_string()),
        }
    } else if after.starts_with('[') {
        Prop::Other(after.to_string())
    } else {
        return Target::Unreadable;
    };
    Target::Bone { bone: name, prop }
}

/// The curves that animate an armature, or the reason they cannot be listed.
pub enum Curves<'a> {
    /// The curves of the bound action slot (possibly none).
    Found(Vec<&'a Curve>),
    /// Nothing can be said about the keys; the text says why.
    Unknown(String),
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
        let i = &s.scene;
        if i.fps == 0 || !i.fps_base.is_finite() || i.fps_base <= 0.0 {
            return Err(bad(format!("fps {} and fps_base {} must be positive and finite", i.fps, i.fps_base)));
        }
        if i.frame_end < i.frame_start {
            return Err(bad(format!("frame_end {} is before frame_start {}", i.frame_end, i.frame_start)));
        }
        if i.frame_map_old.is_some() != i.frame_map_new.is_some() {
            return Err(bad("frame_map_old and frame_map_new must be given together".into()));
        }
        let mut arm_names = std::collections::BTreeSet::new();
        let mut seen = std::collections::BTreeSet::new();
        for a in &s.armatures {
            if !arm_names.insert(a.name.as_str()) {
                return Err(bad(format!("armature {:?} appears twice", a.name)));
            }
            for b in &a.bones {
                if !seen.insert(b.name.as_str()) {
                    return Err(bad(format!(
                        "bone {:?} appears twice (in one armature or two): one rig per check is supported",
                        b.name
                    )));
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
        }
        let mut action_names = std::collections::BTreeSet::new();
        for a in &s.actions {
            if !action_names.insert(a.name.as_str()) {
                return Err(bad(format!("action {:?} appears twice", a.name)));
            }
        }
        let mut bound = std::collections::BTreeSet::new();
        for b in &s.animation_data {
            if !bound.insert(b.object.as_str()) {
                return Err(bad(format!("animation_data lists object {:?} twice", b.object)));
            }
            if let Some(act) = &b.action {
                let Some(a) = s.actions.iter().find(|a| &a.name == act) else {
                    return Err(bad(format!(
                        "animation_data of {:?} names the action {act:?}, which is not listed",
                        b.object
                    )));
                };
                if let Some(sl) = &b.slot
                    && !a.slots.iter().any(|x| &x.identifier == sl)
                {
                    return Err(bad(format!("animation_data of {:?}: action {act:?} has no slot {sl:?}", b.object)));
                }
            }
        }
        if let Some(f) = &i.flags
            && (f.foot_contact_left.len() != f.foot_contact_right.len())
        {
            return Err(bad("the two flag arrays differ in length".into()));
        }
        Ok(s)
    }

    /// Frames in the exported range (wide arithmetic: no overflow for any pair of `i64`).
    pub fn frame_count(&self) -> i128 {
        i128::from(self.scene.frame_end) - i128::from(self.scene.frame_start) + 1
    }

    /// All pose bones, in armature order.
    pub fn bones(&self) -> impl Iterator<Item = &Bone> {
        self.armatures.iter().flat_map(|a| a.bones.iter())
    }

    /// The pose bone of this name.
    pub fn bone(&self, name: &str) -> Option<&Bone> {
        self.bones().find(|b| b.name == name)
    }

    /// The curves of the action and slot bound to `armature`.
    pub fn curves_of<'a>(&'a self, armature: &Armature) -> Curves<'a> {
        let Some(b) = self.animation_data.iter().find(|b| b.object == armature.name) else {
            return Curves::Unknown(format!("animation_data has no entry for the armature {:?}", armature.name));
        };
        let Some(act) = &b.action else { return Curves::Found(Vec::new()) };
        let Some(a) = self.actions.iter().find(|a| &a.name == act) else {
            return Curves::Unknown(format!("action {act:?} is not listed"));
        };
        let Some(slot) = &b.slot else {
            return Curves::Unknown(format!("action {act:?} is bound without a slot: its curves do not drive the rig"));
        };
        match a.slots.iter().find(|s| &s.identifier == slot) {
            Some(s) => Curves::Found(s.curves.iter().collect()),
            None => Curves::Unknown(format!("action {act:?} has no slot {slot:?}")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bone(name: &str, prop: Prop) -> Target {
        Target::Bone { bone: name.into(), prop }
    }

    fn minimal() -> String {
        r#"{"schema":"mjbx-scene/1","blender":"5.0.0",
            "scene":{"name":"S","fps":30,"fps_base":1.0,"frame_start":1,"frame_end":2,"frame_current":1,
                     "frame_map_old":1,"frame_map_new":1},
            "markers":[],"armatures":[],"empties":[],"animation_data":[],"actions":[]}"#
            .to_string()
    }

    #[test]
    fn blender_data_paths_are_placed() {
        assert_eq!(parse_data_path("pose.bones[\"elbow\"].rotation_quaternion"), bone("elbow", Prop::Quaternion));
        assert_eq!(parse_data_path("pose.bones[\"elbow\"].rotation_euler"), bone("elbow", Prop::Euler));
        assert_eq!(parse_data_path("pose.bones[\"a b\"].location"), bone("a b", Prop::Location));
        assert_eq!(parse_data_path("pose.bones[\"a\\\"b\\\\c\"].scale"), bone("a\"b\\c", Prop::Scale));
        assert_eq!(
            parse_data_path("pose.bones[\"x\"].delta_rotation_euler"),
            bone("x", Prop::Other("delta_rotation_euler".into()))
        );
        assert_eq!(parse_data_path("pose.bones[\"x\"][\"ik\"]"), bone("x", Prop::Other("[\"ik\"]".into())));
        assert_eq!(parse_data_path("location"), Target::Object);
    }

    #[test]
    fn paths_that_cannot_be_placed_are_unreadable() {
        for p in [
            "",
            "rotation_eulr",
            "bones[\"elbow\"].rotation_euler",
            "pose.bones[\"elbow\"]",
            "pose.bones[\"elbow\"].",
            "pose.bones[\"elbow\".rotation_euler",
            "pose.bones[\"elbow].rotation_euler",
            "pose.bones[\"\"].rotation_euler",
            "pose.bones[\"a\\nb\"].location",
            "pose.bones[\"elbow\"]rotation_euler",
            "pose.bones[\"elbow\"].rotation euler",
            "pose.bones['elbow'].rotation_euler",
        ] {
            assert_eq!(parse_data_path(p), Target::Unreadable, "{p:?}");
        }
    }

    #[test]
    fn the_frame_count_does_not_overflow() {
        let mut s = Scene::parse(&minimal()).unwrap();
        s.scene.frame_start = i64::MIN;
        s.scene.frame_end = i64::MAX;
        assert_eq!(s.frame_count(), i128::from(u64::MAX) + 1);
    }

    #[test]
    fn the_minimal_document_parses_and_a_stray_key_does_not() {
        assert!(Scene::parse(&minimal()).is_ok());
        assert!(Scene::parse(&minimal().replace("\"actions\":[]", "\"actions\":[],\"extra\":1")).is_err());
        assert!(Scene::parse(&minimal().replace("\"fps\":30", "\"fps\":30,\"fpss\":1")).is_err());
    }
}
