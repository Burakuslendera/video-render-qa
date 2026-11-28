"""MuJoCo model helpers: the articulated-character layout this package expects, clip <-> qpos, rig dump.

Expected layout: joint 0 is a free joint on the root body; every other joint is a hinge. Bodies without
joints (welded) are fine. Ball and slide joints are rejected (clip rev 1 has no arrays for them).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from .clip import JOINT_PREFIX, ClipError, continuous_quats, make_clip, root_local

GEOM_TYPES = {int(mujoco.mjtGeom.mjGEOM_PLANE): "plane", int(mujoco.mjtGeom.mjGEOM_SPHERE): "sphere",
              int(mujoco.mjtGeom.mjGEOM_CAPSULE): "capsule", int(mujoco.mjtGeom.mjGEOM_ELLIPSOID): "ellipsoid",
              int(mujoco.mjtGeom.mjGEOM_BOX): "box", int(mujoco.mjtGeom.mjGEOM_CYLINDER): "cylinder",
              int(mujoco.mjtGeom.mjGEOM_MESH): "mesh"}


class ModelError(ValueError):
    """The model does not have the expected layout."""


@dataclass(frozen=True)
class Layout:
    root_body: int
    hinges: tuple[str, ...]          # hinge joint names in MuJoCo order
    qposadr: dict                    # joint name -> qpos address
    dofadr: dict                     # joint name -> dof address


def load_model(path_or_xml) -> mujoco.MjModel:
    """MjModel from an MJCF path or an XML string."""
    s = str(path_or_xml)
    if s.lstrip().startswith("<"):
        return mujoco.MjModel.from_xml_string(s)
    return mujoco.MjModel.from_xml_path(str(Path(s)))


def layout(m: mujoco.MjModel) -> Layout:
    if m.njnt == 0 or m.jnt_type[0] != mujoco.mjtJoint.mjJNT_FREE:
        raise ModelError("joint 0 must be a free joint (the root)")
    hinges, qa, da = [], {}, {}
    for j in range(1, m.njnt):
        name = m.joint(j).name
        if m.jnt_type[j] != mujoco.mjtJoint.mjJNT_HINGE:
            raise ModelError(f"joint '{name}' is not a hinge; only one free root joint plus hinges are supported")
        if not name:
            raise ModelError(f"joint {j} has no name")
        hinges.append(name)
        qa[name] = int(m.jnt_qposadr[j])
        da[name] = int(m.jnt_dofadr[j])
    return Layout(int(m.jnt_bodyid[0]), tuple(hinges), qa, da)


def clip_qpos(m: mujoco.MjModel, clip, q_default=None) -> tuple[np.ndarray, list[str]]:
    """Per-frame qpos (N x nq). Joints without a ``q_<joint>`` array keep ``q_default`` (default: qpos0).
    Returns (Q, missing joint names). Unknown ``q_*`` arrays are an error."""
    lay = layout(m)
    n = len(clip["t"])
    q0 = np.array(m.qpos0 if q_default is None else q_default, float)
    Q = np.tile(q0, (n, 1))
    Q[:, 0:3] = clip["root_pos"]
    Q[:, 3:7] = continuous_quats(clip["root_quat"])
    unknown = [k for k in clip if k.startswith(JOINT_PREFIX) and k[len(JOINT_PREFIX):] not in lay.qposadr]
    if unknown:
        raise ClipError(f"clip has joints the model does not have: {', '.join(sorted(unknown))}")
    missing = []
    for name in lay.hinges:
        key = JOINT_PREFIX + name
        if key in clip:
            Q[:, lay.qposadr[name]] = clip[key]
        else:
            missing.append(name)
    return Q, missing


def clip_from_qpos(m: mujoco.MjModel, qpos, fps: float, *, site: str | None = None, contact_frame: int = -1,
                   foot_contact_left=None, foot_contact_right=None, with_extras: bool = True) -> dict:
    """Build a clip from a qpos table. With ``site``, ``face_world`` (per frame) and ``face_site_pos``
    (at ``contact_frame``) are computed by forward kinematics."""
    lay = layout(m)
    Q = np.asarray(qpos, float)
    joints = {name: Q[:, lay.qposadr[name]] for name in lay.hinges}
    extra = {}
    fsp = None
    if with_extras:
        extra["qpos"] = Q.copy()
        extra["joint_names"] = np.array(lay.hinges)
    if site is not None:
        sid = m.site(site).id
        d = mujoco.MjData(m)
        fw = np.zeros((len(Q), 3))
        for i, q in enumerate(Q):
            d.qpos[:] = q
            mujoco.mj_kinematics(m, d)
            fw[i] = d.site_xpos[sid]
        if with_extras:
            extra["face_world"] = fw
        if contact_frame >= 0:
            fsp = root_local(Q[contact_frame, 0:3], Q[contact_frame, 3:7], fw[contact_frame])
    return make_clip(fps, Q[:, 0:3], Q[:, 3:7], joints, foot_contact_left=foot_contact_left,
                     foot_contact_right=foot_contact_right, contact_frame=contact_frame, face_site_pos=fsp, **extra)


def _f(a):
    return [float(x) for x in a]


def dump_rig(m: mujoco.MjModel, source: str = "") -> dict:
    """Rig description for the Blender scripts. Rest pose = qpos0 with the root at the origin and identity
    orientation, so every rest coordinate is root-local.

    joints: name, body, type, qposadr, qpos0 (hinges: the rest value; the rest frames below are at it),
            range (rad, absolute joint value), local pos/axis, rest anchor/axis
    qpos0 : the model's qpos0 (hinges with ``ref`` != 0 rest at that value, not at 0)
    bodies: name, parent (None for the root), rest pos/quat (wxyz), joint names in order
    geoms : name, body, type, size, rgba, rest pos/quat, local pos/quat
    Only the root body's subtree is dumped (world geoms and other world bodies are skipped).
    sites : name, body, rest pos/quat, local pos/quat
    """
    lay = layout(m)
    d = mujoco.MjData(m)
    d.qpos[:] = m.qpos0
    d.qpos[0:3] = 0.0
    d.qpos[3:7] = [1, 0, 0, 0]
    mujoco.mj_kinematics(m, d)
    name = lambda kind, i, prefix: getattr(m, kind)(i).name or f"{prefix}{i}"
    in_rig = lambda b: int(m.body_rootid[b]) == lay.root_body   # the character only, not world props
    bodies = []
    for b in range(1, m.nbody):
        if not in_rig(b):
            continue
        parent = int(m.body_parentid[b])
        bodies.append(dict(name=name("body", b, "body"), parent=name("body", parent, "body") if parent else None,
                           pos=_f(d.xpos[b]), quat=_f(d.xquat[b]),
                           joints=[m.joint(j).name for j in range(m.body_jntadr[b], m.body_jntadr[b] + m.body_jntnum[b])]
                           if m.body_jntnum[b] > 0 else []))
    joints = []
    for j in range(m.njnt):
        free = int(m.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE)
        joints.append(dict(name=m.joint(j).name or "root", body=name("body", int(m.jnt_bodyid[j]), "body"),
                           type="free" if free else "hinge", qposadr=int(m.jnt_qposadr[j]),
                           qpos0=None if free else float(m.qpos0[m.jnt_qposadr[j]]),
                           range=_f(m.jnt_range[j]) if (m.jnt_limited[j] and not free) else [-np.pi * 4, np.pi * 4],
                           pos=_f(m.jnt_pos[j]), axis=_f(m.jnt_axis[j]),
                           rest_anchor=_f(d.xanchor[j]), rest_axis=_f(d.xaxis[j])))
    geoms = []
    for g in range(m.ngeom):
        if not in_rig(int(m.geom_bodyid[g])):
            continue
        qq = np.zeros(4)
        mujoco.mju_mat2Quat(qq, d.geom_xmat[g])
        geoms.append(dict(name=name("geom", g, "geom"), body=name("body", int(m.geom_bodyid[g]), "body"),
                          type=GEOM_TYPES.get(int(m.geom_type[g]), str(int(m.geom_type[g]))),
                          size=_f(m.geom_size[g]), rgba=_f(m.geom_rgba[g]), pos=_f(d.geom_xpos[g]), quat=_f(qq),
                          local_pos=_f(m.geom_pos[g]), local_quat=_f(m.geom_quat[g])))
    sites = []
    for s in range(m.nsite):
        if not in_rig(int(m.site_bodyid[s])):
            continue
        qq = np.zeros(4)
        mujoco.mju_mat2Quat(qq, d.site_xmat[s])
        sites.append(dict(name=name("site", s, "site"), body=name("body", int(m.site_bodyid[s]), "body"),
                          pos=_f(d.site_xpos[s]), quat=_f(qq), local_pos=_f(m.site_pos[s]),
                          local_quat=_f(m.site_quat[s])))
    return dict(format="physanim-rig", rev=1, source=source, nq=int(m.nq), qpos0=_f(m.qpos0),
                root_body=name("body", lay.root_body, "body"),
                root_z_qpos0=float(m.qpos0[2]), bodies=bodies, joints=joints, geoms=geoms, sites=sites)
