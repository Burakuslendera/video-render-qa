"""MuJoCo model helpers: the articulated-character layout this package expects, clip <-> qpos, rig dump.

Expected layout: joint 0 is a free joint on the root body; every other joint is a hinge. Bodies without
joints (welded) are fine. Ball and slide joints are rejected (clip rev 1 has no arrays for them).
"""
from __future__ import annotations

import hashlib
import math
import json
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
    """Build a clip from a qpos table. With ``site``, ``site_world`` (per frame) and ``site_pos``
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
            extra["site_world"] = fw
        if contact_frame >= 0:
            fsp = root_local(Q[contact_frame, 0:3], Q[contact_frame, 3:7], fw[contact_frame])
    return make_clip(fps, Q[:, 0:3], Q[:, 3:7], joints, foot_contact_left=foot_contact_left,
                     foot_contact_right=foot_contact_right, contact_frame=contact_frame, site_pos=fsp, **extra)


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


# --- model digest (C4) -------------------------------------------------------------------------------------
# Lesson: ``MjSpec.compile()`` is not ``MjModel.from_xml_string(spec.to_xml())``. to_xml writes numbers with
# limited precision (~1e-6 relative): timestep, contact solref, mass, inertia, limits all move. The digest
# collects the compiled arrays that decide the simulation so two models can be compared field by field.
#
# Covered: option (every numeric field of mjOption: timestep, gravity, integrator, cone, solver and its
# iterations/tolerances, impratio, noslip, enable/disable flags, the override values), body tree + mass + inertia + frames,
# joints/dofs (type, range, axis, stiffness, damping, armature, frictionloss, limit solref/solimp, margin,
# spring reference), geoms (type, size, pose, friction, solref/solimp/solmix, margin, gap, condim, priority,
# contype/conaffinity), actuators (transmission, gear, gain/bias, ctrl/force range and limits, count),
# equality constraints (type, objects, data), site poses, qpos0, and the names of bodies/joints/geoms/
# actuators/sites. NOT covered (add when a model needs them): tendons, sensors, cameras, lights, materials,
# meshes' vertex data, keyframes, plugins, contact exclusions/pairs.

DIGEST_FORMAT = "physanim-model-digest"
DIGEST_REV = 1                           # not bumped: Reference600.validate checks meta.model_digest.rev against it
# threshold-source: M (float64 compiled MjModel digest absolute round-off tolerance)
DIGEST_ATOL = 1e-12
# threshold-source: M (float64 compiled MjModel digest relative tolerance above XML ~1e-6 drift)
DIGEST_RTOL = 1e-9
# threshold-source: M (legacy alias of DIGEST_RTOL kept for importers)
DIGEST_TOL = 1e-9                        # old absolute tolerance name, kept for importers

# model attribute -> digest key (same as the attribute, except opt scalars)
_FLOAT_FIELDS = ("body_mass", "body_inertia", "body_ipos", "body_iquat", "body_pos", "body_quat",
                 "jnt_range", "jnt_pos", "jnt_axis", "jnt_stiffness", "jnt_margin", "jnt_solref", "jnt_solimp",
                 "dof_damping", "dof_armature", "dof_frictionloss", "qpos0", "qpos_spring",
                 "geom_size", "geom_pos", "geom_quat", "geom_friction", "geom_rbound", "geom_solref",
                 "geom_solimp", "geom_solmix", "geom_margin", "geom_gap",
                 "actuator_gear", "actuator_gainprm", "actuator_biasprm", "actuator_dynprm",
                 "actuator_ctrlrange", "actuator_forcerange",
                 "eq_data", "site_pos", "site_quat")
_OPT_FLOATS = ("timestep", "gravity", "impratio", "tolerance", "noslip_tolerance", "ccd_tolerance", "ls_tolerance",
               "sleep_tolerance", "density", "viscosity", "wind", "magnetic", "o_margin", "o_solref", "o_solimp",
               "o_friction")
_QUAT_FIELDS = ("body_iquat", "body_quat", "geom_quat", "site_quat")      # q and -q are the same rotation
_EXACT_FIELDS = ("body_parentid", "body_jntnum", "body_geomnum", "jnt_type", "jnt_limited", "jnt_bodyid",
                 "geom_type", "geom_bodyid", "geom_contype", "geom_conaffinity", "geom_condim", "geom_priority",
                 "actuator_trntype", "actuator_trnid", "actuator_dyntype", "actuator_gaintype",
                 "actuator_biastype", "actuator_ctrllimited", "actuator_forcelimited",
                 "eq_type", "eq_obj1id", "eq_obj2id", "site_bodyid")
_OPT_EXACT = ("integrator", "cone", "disableflags", "enableflags", "disableactuator", "solver", "jacobian",
              "iterations", "noslip_iterations", "ccd_iterations", "ls_iterations", "sdf_iterations", "sdf_initpoints")
_SIZE_FIELDS = ("nq", "nv", "nu", "neq", "nbody", "njnt", "ngeom", "nsite")
_NAME_KINDS = (("body", "nbody"), ("joint", "njnt"), ("geom", "ngeom"), ("actuator", "nu"), ("site", "nsite"))


def canonical_quats(q) -> np.ndarray:
    """Sign-canonical copy of an array of quaternions (last axis 4): the first nonzero component is positive."""
    q = np.array(q, float)
    flat = q.reshape(-1, 4)
    for row in flat:
        nz = np.flatnonzero(row)
        if nz.size and row[nz[0]] < 0:
            row *= -1.0
    return flat.reshape(q.shape) + 0.0                           # + 0.0 turns -0.0 into 0.0


def _canonical_qpos(m: mujoco.MjModel, q: np.ndarray) -> np.ndarray:
    """qpos-shaped vector with the quaternion slots of free (3..6) and ball (0..3) joints sign-canonical."""
    q = np.array(q, float)
    for j in range(m.njnt):
        t, a = int(m.jnt_type[j]), int(m.jnt_qposadr[j])
        if t == int(mujoco.mjtJoint.mjJNT_FREE):
            q[a + 3:a + 7] = canonical_quats(q[a + 3:a + 7])
        elif t == int(mujoco.mjtJoint.mjJNT_BALL):
            q[a:a + 4] = canonical_quats(q[a:a + 4])
    return q


def model_digest(m: mujoco.MjModel) -> dict:
    """Dynamics-relevant compiled arrays (see the coverage list above) plus ``format``/``rev``/``mujoco``.

    ``floats``: key -> float array; ``exact``: key -> int array; ``names``: kind -> list of names.
    Quaternion rows are sign-canonical, so q and -q give the same digest and the same hash.
    """
    floats = {f: np.array(getattr(m, f), float) for f in _FLOAT_FIELDS}
    for f in _QUAT_FIELDS:
        floats[f] = canonical_quats(floats[f])
    floats["qpos0"] = _canonical_qpos(m, floats["qpos0"])
    floats["qpos_spring"] = _canonical_qpos(m, floats["qpos_spring"])
    for f in _OPT_FLOATS:
        floats["opt_" + f] = np.array(getattr(m.opt, f), float)
    exact = {f: np.array(getattr(m, f), int) for f in _EXACT_FIELDS}
    for f in _OPT_EXACT:
        exact["opt_" + f] = np.array(int(getattr(m.opt, f)))
    for f in _SIZE_FIELDS:
        exact["size_" + f] = np.array(int(getattr(m, f)))
    names = {kind: [getattr(m, kind)(i).name for i in range(int(getattr(m, n)))] for kind, n in _NAME_KINDS}
    return dict(format=DIGEST_FORMAT, rev=DIGEST_REV, mujoco=str(mujoco.__version__),
                floats=floats, exact=exact, names=names)


def _arr_to_json(a) -> dict:
    a = np.asarray(a)
    return dict(shape=list(a.shape), data=a.reshape(-1).tolist())


def _arr_from_json(v, dtype):
    if isinstance(v, dict) and "shape" in v and "data" in v:
        return np.asarray(v["data"], dtype).reshape(v["shape"])
    return np.asarray(v, dtype)


def digest_to_json(dg: dict) -> str:
    """Strict JSON text of a digest (exact float round trip). A NaN/inf value is not JSON (serde_json in mjbx rejects
    the tokens), so it raises ``ModelError`` instead of writing a document that the other side cannot read."""
    try:
        return json.dumps(dict(format=dg["format"], rev=dg["rev"], mujoco=dg["mujoco"],
                               floats={k: _arr_to_json(v) for k, v in dg["floats"].items()},
                               exact={k: _arr_to_json(v) for k, v in dg["exact"].items()},
                               names={k: list(v) for k, v in dg["names"].items()}), sort_keys=True, allow_nan=False)
    except ValueError as e:
        raise ModelError(f"digest has a non-finite value, which is not valid JSON: {e}") from e


def _finite_float(tok):
    v = float(tok)
    if not math.isfinite(v):
        raise ModelError(f"digest JSON number {tok} is not finite")
    return v


def _reject_constant(tok):
    raise ModelError(f"digest JSON contains {tok}, which is not valid JSON")


def digest_from_json(text_or_obj) -> dict:
    """Digest dict from ``digest_to_json`` text (or the parsed object). Arrays come back as numpy arrays."""
    o = json.loads(text_or_obj, parse_constant=_reject_constant, parse_float=_finite_float) if isinstance(text_or_obj, (str, bytes)) else text_or_obj
    if not isinstance(o, dict) or o.get("format") != DIGEST_FORMAT:
        raise ModelError(f"not a {DIGEST_FORMAT} document")
    return dict(format=o["format"], rev=o.get("rev"), mujoco=o.get("mujoco", ""),
                floats={k: _arr_from_json(v, float) for k, v in o.get("floats", {}).items()},
                exact={k: _arr_from_json(v, int) for k, v in o.get("exact", {}).items()},
                names={k: list(v) for k, v in o.get("names", {}).items()})


def compare_digests(a: dict, b: dict, atol: float = DIGEST_ATOL, rtol: float = DIGEST_RTOL) -> dict:
    """Per-field comparison. An element differs when ``|d| > atol + rtol * max(|x|, |y|)`` 
    (atol = 1e-12, rtol = 1e-9).

    Returns ``{ok, atol, rtol, fields: {key: max_abs_delta}, failures: [..], warnings: [..], mujoco: (a, b)}``.
    ``warnings`` lists a MuJoCo version mismatch (not a failure: the digest is tolerance based). Structural
    problems (missing/extra field, shape, names, integer fields, rev, NaN/inf) are failures with delta inf; a
    missing field never raises. Quaternions are compared up to sign.
    """
    fields: dict[str, float] = {}
    failures: list[str] = []

    def fail(key, why):
        fields[key] = float("inf")
        failures.append(f"{key}: {why}")

    if a.get("rev") != b.get("rev"):
        fail("rev", f"digest rev {a.get('rev')} vs {b.get('rev')}")
    for kind in sorted(set(a.get("names", {})) | set(b.get("names", {}))):
        if kind not in a.get("names", {}) or kind not in b.get("names", {}):
            fail(f"names_{kind}", "present in only one digest")
        elif list(a["names"][kind]) != list(b["names"][kind]):
            fail(f"names_{kind}", "names or count differ")
    for group, dtype in (("exact", int), ("floats", float)):
        ga, gb = a.get(group, {}), b.get(group, {})
        for f in sorted(set(ga) | set(gb)):
            if f not in ga or f not in gb:
                fail(f, f"missing in {'first' if f not in ga else 'second'} digest")
                continue
            x, y = np.asarray(ga[f], dtype), np.asarray(gb[f], dtype)
            if x.shape != y.shape:
                fail(f, f"shape {x.shape} vs {y.shape}")
            elif group == "exact":
                if np.array_equal(x, y):
                    fields[f] = 0.0
                else:
                    fail(f, "integer field differs")
            elif not (np.isfinite(x).all() and np.isfinite(y).all()):
                fail(f, "non-finite values")
            else:
                if f in _QUAT_FIELDS and x.size:
                    sign = np.where(np.sum(x * y, axis=-1, keepdims=True) < 0, -1.0, 1.0)
                    y = sign * y
                diff = np.abs(x - y)
                fields[f] = float(diff.max()) if diff.size else 0.0
                bad = diff > atol + rtol * np.maximum(np.abs(x), np.abs(y))
                if bad.any():
                    failures.append(f"{f}: max|delta|={fields[f]:.3e} exceeds {atol:.0e} + {rtol:.0e}*|x|")
    warnings = []
    if a.get("mujoco") != b.get("mujoco"):
        warnings.append(f"MuJoCo version differs: {a.get('mujoco')!r} vs {b.get('mujoco')!r}")
    return dict(ok=not failures, atol=atol, rtol=rtol, fields=fields, failures=failures, warnings=warnings,
                mujoco=(a.get("mujoco"), b.get("mujoco")))


def digest_hash(m_or_digest) -> str:
    """sha256 of the digest, from a live model or a stored digest (same value for both of the same model).

    The float bytes are hashed as they are (no rounding; -0.0 normalised, quaternion signs canonical), so the
    hash is only comparable for the same MuJoCo build and platform: another build may differ in the last bit.
    Use ``compare_digests`` (tolerance) across builds or machines, the hash for same-build identity checks.
    """
    dg = model_digest(m_or_digest) if isinstance(m_or_digest, mujoco.MjModel) else m_or_digest
    h = hashlib.sha256()
    h.update(f"{dg['format']}/{dg['rev']}".encode())
    for kind in sorted(dg["names"]):
        h.update((kind + "\x1f" + "\x1f".join(dg["names"][kind]) + "\x1e").encode())
    for f in sorted(dg["exact"]):
        a = np.asarray(dg["exact"][f], int)
        h.update(f.encode() + repr(a.shape).encode() + a.astype("<i8").tobytes())
    for f in sorted(dg["floats"]):
        a = np.asarray(dg["floats"][f], float)
        h.update(f.encode() + repr(a.shape).encode() + (a + 0.0).astype("<f8").tobytes())
    return h.hexdigest()


def check_to_xml_equals_compile(spec: mujoco.MjSpec, **tol) -> dict:
    """Compare ``spec.compile()`` with ``MjModel.from_xml_string(spec.to_xml())`` (the round trip through XML)."""
    direct = spec.compile()
    via_xml = mujoco.MjModel.from_xml_string(spec.to_xml())
    return compare_digests(model_digest(direct), model_digest(via_xml), **tol)


def check_xml_matches_model(xml: str, reference: mujoco.MjModel, **tol) -> dict:
    """Compare a compiled XML string against a reference model (e.g. the one the simulation actually used)."""
    return compare_digests(model_digest(reference), model_digest(mujoco.MjModel.from_xml_string(xml)), **tol)
