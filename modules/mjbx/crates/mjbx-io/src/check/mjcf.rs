//! The part of an MJCF model that the checks need: the joint list with ranges and reference angles, and
//! forward kinematics of a site. The kinematics follow `mj_kinematics`: a free joint replaces the body
//! frame, a hinge rotates about its anchor by `q - ref`, joints of one body apply in document order.
//!
//! Supported on purpose, and nothing more: bodies with `pos` and `quat`, free and hinge joints, sites with
//! `pos` and `quat`, `<default>` classes for joint and site attributes (`class` and `childclass`),
//! `<compiler angle>`. Everything else that would change the geometry (`euler`, `axisangle`, `xyaxes`,
//! `zaxis`, `fromto` on sites, `<include>`, `<frame>`, `<replicate>`, `<attach>`) is an error, so a model
//! this reader cannot follow is reported, never approximated.

use std::collections::BTreeMap;

use mjbx_core::quat::Quat;

use super::xml::{Element, parse_xml};

/// A hinge joint as the model defines it (angles in radians).
#[derive(Clone, Debug, PartialEq)]
pub struct Hinge {
    /// Joint name.
    pub name: String,
    /// Range, when the joint is limited.
    pub range: Option<[f64; 2]>,
    /// `ref`: the angle at which the body frame is given (`qpos0`).
    pub reference: f64,
}

#[derive(Clone, Debug)]
struct JointDef {
    name: String,
    free: bool,
    axis: [f64; 3],
    pos: [f64; 3],
    reference: f64,
}

#[derive(Clone, Debug)]
struct Body {
    parent: Option<usize>,
    pos: [f64; 3],
    quat: Quat,
    joints: Vec<JointDef>,
}

#[derive(Clone, Debug)]
struct Site {
    body: usize,
    pos: [f64; 3],
}

/// A parsed model.
#[derive(Clone, Debug)]
pub struct Model {
    bodies: Vec<Body>,
    sites: BTreeMap<String, Site>,
    hinges: Vec<Hinge>,
}

const UNSUPPORTED_TAGS: [&str; 6] = ["include", "frame", "replicate", "attach", "composite", "flexcomp"];
const ORIENTATION_ATTRS: [&str; 4] = ["euler", "axisangle", "xyaxes", "zaxis"];

type Attrs = BTreeMap<String, String>;

struct Class {
    parent: Option<usize>,
    joint: Attrs,
    site: Attrs,
}

fn nums<const N: usize>(what: &str, s: &str) -> Result<[f64; N], String> {
    let v: Vec<f64> = s
        .split_whitespace()
        .map(|t| t.parse::<f64>().map_err(|_| format!("{what}: {t:?} is not a number")))
        .collect::<Result<_, _>>()?;
    let a: [f64; N] = v.try_into().map_err(|v: Vec<f64>| format!("{what}: expected {N} numbers, got {}", v.len()))?;
    if a.iter().any(|x| !x.is_finite()) {
        return Err(format!("{what}: not finite"));
    }
    Ok(a)
}

struct Reader {
    classes: Vec<Class>,
    class_ids: BTreeMap<String, usize>,
    radians: bool,
    bodies: Vec<Body>,
    sites: BTreeMap<String, Site>,
    hinges: Vec<Hinge>,
    joint_count: usize,
}

impl Reader {
    fn read_defaults(&mut self, e: &Element, parent: Option<usize>, is_main: bool) -> Result<(), String> {
        let name = if is_main {
            "main".to_string()
        } else {
            e.attr("class").ok_or("a nested <default> needs a class")?.to_string()
        };
        if self.class_ids.contains_key(&name) {
            return Err(format!("default class {name:?} is defined twice"));
        }
        let id = self.classes.len();
        let mut c = Class { parent, joint: Attrs::new(), site: Attrs::new() };
        for ch in &e.children {
            match ch.tag.as_str() {
                "joint" => c.joint.extend(ch.attrs.clone()),
                "site" => c.site.extend(ch.attrs.clone()),
                _ => {}
            }
        }
        self.classes.push(c);
        self.class_ids.insert(name, id);
        for ch in e.children.iter().filter(|c| c.tag == "default") {
            self.read_defaults(ch, Some(id), false)?;
        }
        Ok(())
    }

    fn resolve(&self, class: Option<&str>, kind: &str, own: &Attrs, key: &str) -> Result<Option<String>, String> {
        if let Some(v) = own.get(key) {
            return Ok(Some(v.clone()));
        }
        let mut cur = match class {
            Some(c) => Some(*self.class_ids.get(c).ok_or_else(|| format!("unknown default class {c:?}"))?),
            None => self.class_ids.get("main").copied(),
        };
        while let Some(i) = cur {
            let c = &self.classes[i];
            let a = if kind == "joint" { &c.joint } else { &c.site };
            if let Some(v) = a.get(key) {
                return Ok(Some(v.clone()));
            }
            cur = c.parent;
        }
        Ok(None)
    }

    fn angle(&self, x: f64) -> f64 {
        if self.radians { x } else { x.to_radians() }
    }

    fn body(&mut self, e: &Element, parent: usize, class: Option<String>) -> Result<(), String> {
        if let Some(a) = ORIENTATION_ATTRS.iter().find(|a| e.attrs.contains_key(**a)) {
            return Err(format!("a body uses {a}; only pos and quat are supported"));
        }
        let pos = e.attr("pos").map_or(Ok([0.0; 3]), |s| nums("body pos", s))?;
        let quat = match e.attr("quat") {
            Some(s) => Quat(nums::<4>("body quat", s)?).normalized().map_err(|e| format!("body quat: {e}"))?,
            None => Quat::IDENTITY,
        };
        let class = e.attr("childclass").map(str::to_string).or(class);
        let idx = self.bodies.len();
        self.bodies.push(Body { parent: Some(parent), pos, quat, joints: Vec::new() });
        for ch in &e.children {
            match ch.tag.as_str() {
                "joint" | "freejoint" => self.joint(ch, idx, class.as_deref())?,
                "site" => self.site(ch, idx, class.as_deref())?,
                _ => {}
            }
        }
        for ch in e.children.iter().filter(|c| c.tag == "body") {
            self.body(ch, idx, class.clone())?;
        }
        Ok(())
    }

    fn joint(&mut self, e: &Element, body: usize, inherited: Option<&str>) -> Result<(), String> {
        let class = e.attr("class").or(inherited);
        let get = |k: &str| self.resolve(class, "joint", &e.attrs, k);
        let ty = if e.tag == "freejoint" { "free".to_string() } else { get("type")?.unwrap_or_else(|| "hinge".into()) };
        if self.joint_count == 0 {
            if ty != "free" {
                return Err(format!("the first joint is a {ty} joint; a free root joint is required"));
            }
            if self.bodies[body].parent != Some(0) {
                return Err("the free joint must sit on a direct child of the world body".into());
            }
            self.joint_count += 1;
            self.bodies[body].joints.push(JointDef {
                name: e.attr("name").unwrap_or_default().to_string(),
                free: true,
                axis: [0.0, 0.0, 1.0],
                pos: [0.0; 3],
                reference: 0.0,
            });
            return Ok(());
        }
        if ty != "hinge" {
            return Err(format!("joint type {ty:?} is not covered by rev 1 and rev 2 clips"));
        }
        let name = e.attr("name").ok_or("a joint without a name cannot be mapped")?.to_string();
        if self.hinges.iter().any(|h| h.name == name) {
            return Err(format!("joint name {name:?} appears twice"));
        }
        let axis = get("axis")?.map_or(Ok([0.0, 0.0, 1.0]), |s| nums("joint axis", &s))?;
        if axis.iter().map(|x| x * x).sum::<f64>().sqrt() <= 1e-300 {
            return Err(format!("joint {name}: zero axis"));
        }
        let pos = get("pos")?.map_or(Ok([0.0; 3]), |s| nums("joint pos", &s))?;
        let reference = match get("ref")? {
            Some(s) => self.angle(nums::<1>("joint ref", &s)?[0]),
            None => 0.0,
        };
        let limited = get("limited")?.unwrap_or_else(|| "auto".into());
        let range = match (limited.as_str(), get("range")?) {
            ("false", _) => None,
            (_, Some(s)) => {
                let r = nums::<2>("joint range", &s)?;
                let r = [self.angle(r[0]), self.angle(r[1])];
                if r[0] >= r[1] {
                    return Err(format!("joint {name}: range is not increasing"));
                }
                Some(r)
            }
            _ => None,
        };
        self.joint_count += 1;
        self.hinges.push(Hinge { name: name.clone(), range, reference });
        self.bodies[body].joints.push(JointDef { name, free: false, axis, pos, reference });
        Ok(())
    }

    fn site(&mut self, e: &Element, body: usize, inherited: Option<&str>) -> Result<(), String> {
        let class = e.attr("class").or(inherited);
        for a in ORIENTATION_ATTRS.iter().chain(["fromto"].iter()) {
            if self.resolve(class, "site", &e.attrs, a)?.is_some() {
                return Err(format!("a site uses {a}; only pos and quat are supported"));
            }
        }
        let Some(name) = e.attr("name") else { return Ok(()) };
        let pos = self.resolve(class, "site", &e.attrs, "pos")?.map_or(Ok([0.0; 3]), |s| nums("site pos", &s))?;
        if self.sites.insert(name.to_string(), Site { body, pos }).is_some() {
            return Err(format!("site name {name:?} appears twice"));
        }
        Ok(())
    }
}

fn find_unsupported(e: &Element) -> Option<String> {
    if UNSUPPORTED_TAGS.contains(&e.tag.as_str()) {
        return Some(e.tag.clone());
    }
    e.children.iter().find_map(find_unsupported)
}

fn rotate(q: Quat, v: [f64; 3]) -> [f64; 3] {
    let r = q.mul(Quat::new(0.0, v[0], v[1], v[2])).mul(q.conj());
    [r.0[1], r.0[2], r.0[3]]
}

fn add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

impl Model {
    /// Parse an MJCF document. An error names what the reader does not support.
    pub fn parse(xml: &str) -> Result<Model, String> {
        let root = parse_xml(xml)?;
        if root.tag != "mujoco" {
            return Err(format!("the root element is <{}>, expected <mujoco>", root.tag));
        }
        if let Some(t) = find_unsupported(&root) {
            return Err(format!("<{t}> is not supported by the model reader"));
        }
        // MuJoCo's default is degrees; only an explicit angle="radian" gives radians
        let radians = root
            .children
            .iter()
            .find(|c| c.tag == "compiler")
            .and_then(|c| c.attr("angle"))
            .is_some_and(|a| a == "radian");
        let mut r = Reader {
            classes: Vec::new(),
            class_ids: BTreeMap::new(),
            radians,
            bodies: Vec::new(),
            sites: BTreeMap::new(),
            hinges: Vec::new(),
            joint_count: 0,
        };
        if let Some(d) = root.children.iter().find(|c| c.tag == "default") {
            r.read_defaults(d, None, true)?;
        }
        // body 0 is the world
        r.bodies.push(Body { parent: None, pos: [0.0; 3], quat: Quat::IDENTITY, joints: Vec::new() });
        for wb in root.children.iter().filter(|c| c.tag == "worldbody") {
            for s in wb.children.iter().filter(|c| c.tag == "site") {
                r.site(s, 0, None)?;
            }
            for b in wb.children.iter().filter(|c| c.tag == "body") {
                r.body(b, 0, None)?;
            }
        }
        if r.joint_count == 0 {
            return Err("no free root joint found".into());
        }
        Ok(Model { bodies: r.bodies, sites: r.sites, hinges: r.hinges })
    }

    /// The hinges in joint order (the root's free joint excluded).
    pub fn hinges(&self) -> &[Hinge] {
        &self.hinges
    }

    /// The hinge named `name`.
    pub fn hinge(&self, name: &str) -> Option<&Hinge> {
        self.hinges.iter().find(|h| h.name == name)
    }

    /// True when the model has a site of this name.
    pub fn has_site(&self, name: &str) -> bool {
        self.sites.contains_key(name)
    }

    /// World position of a site for one pose. `q` gives the value of a hinge by name (`None` means the
    /// hinge rests at its `ref`); the root comes from `root_pos` and `root_quat`.
    pub fn site_world(
        &self,
        site: &str,
        root_pos: [f64; 3],
        root_quat: Quat,
        q: &dyn Fn(&str) -> Option<f64>,
    ) -> Result<[f64; 3], String> {
        let s = self.sites.get(site).ok_or_else(|| format!("the model has no site {site:?}"))?;
        let mut chain = vec![s.body];
        while let Some(p) = self.bodies[chain[chain.len() - 1]].parent {
            chain.push(p);
        }
        chain.reverse();
        let (mut xpos, mut xquat) = ([0.0; 3], Quat::IDENTITY);
        // chain[0] is the world
        for &bi in &chain[1..] {
            let b = &self.bodies[bi];
            xpos = add(xpos, rotate(xquat, b.pos));
            xquat = xquat.mul(b.quat);
            for j in &b.joints {
                if j.free {
                    xpos = root_pos;
                    xquat = root_quat.normalized().map_err(|e| format!("root quaternion: {e}"))?;
                    continue;
                }
                let anchor = add(xpos, rotate(xquat, j.pos));
                let angle = q(&j.name).unwrap_or(j.reference) - j.reference;
                let rot = Quat::from_axis_angle(j.axis, angle).map_err(|e| format!("joint {}: {e}", j.name))?;
                xquat = xquat.mul(rot);
                let back = rotate(xquat, j.pos);
                xpos = [anchor[0] - back[0], anchor[1] - back[1], anchor[2] - back[2]];
            }
        }
        Ok(add(xpos, rotate(xquat, s.pos)))
    }
}
