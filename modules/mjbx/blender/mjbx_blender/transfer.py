"""The dense transfer measurement that every ``apply_clip`` and ``export_clip`` run makes (gates ``DT01``-``DT03``).

What is compared, for every clip tick:

* Blender side: the world position of every mannequin geom and every site empty of the rig, read with
  ``scene.frame_set(frame, subframe=...)`` at the scene frame of that tick (``apply_clip``: the keyed scene, ticks of
  the source clip; ``export_clip``: the sampled poses, ticks of the exported clip).
* Truth side: the same points from forward kinematics of the clip's ``qpos`` computed here with numpy from the rig
  description (product of exponentials about the rest anchors and rest axes the description holds). It uses neither
  Blender nor MuJoCo, so it checks the keys Blender evaluates and not Blender against itself.

The two position tables go to ``mjbx-blender check-transfer`` which owns the thresholds (FAIL above 1 mm, WARN above
0.02 mm) and prints the numeric value of every applicable gate. A transfer that cannot be measured is an error here,
never a pass.
"""
import json
import math
import os

import numpy as np

from mjbx_blender import bridge

# ticks per scene frame must be a whole number for the half-frame and on-frame slices to exist
_INT_TOL = 1e-9


def _quat_rotate(q, v):
    """Rotate the rows of ``v`` (n, 3) by the unit quaternions ``q`` (n, 4, w x y z)."""
    w, x, y, z = q[:, 0:1], q[:, 1:2], q[:, 2:3], q[:, 3:4]
    u = q[:, 1:4]
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def _rodrigues(p, a, u, theta):
    """Rotate the points ``p`` (n, 3) about the line through ``a`` with unit direction ``u`` by ``theta`` (n,)."""
    c = np.cos(theta)[:, None]
    s = np.sin(theta)[:, None]
    r = p - a
    return a + r * c + np.cross(u, r) * s + u * (r @ u)[:, None] * (1.0 - c)


def object_table(desc):
    """``{key: (rest_world_point, [hinge joint names, root-most first])}`` for every geom and site of the rig.

    A geom is keyed by its name, a site by ``<name>_site`` (the empty ``rig.build_rig`` makes for it).
    """
    bodies = {b["name"]: b for b in desc["bodies"]}
    joints = {j["name"]: j for j in desc["joints"]}
    chains = {}

    def chain(body):
        if body in chains:
            return chains[body]
        b = bodies[body]
        up = chain(b["parent"]) if b["parent"] is not None else []
        own = [j for j in b["joints"] if joints[j]["type"] == "hinge"]
        chains[body] = up + own
        return chains[body]

    table = {}
    for g in desc["geoms"]:
        table[g["name"]] = (np.asarray(g["pos"], float), chain(g["body"]))
    for s in desc["sites"]:
        table[s["name"] + "_site"] = (np.asarray(s["pos"], float), chain(s["body"]))
    return table, joints


def qpos_from_clip(z, desc, clamp=False):
    """Clip arrays (an open ``.npz``) to ``(root_pos, root_quat, {hinge name: values})`` for the rig.

    Hinges the clip has no ``q_<name>`` array for are taken from ``qpos`` when it exists, else rest at ``qpos0``.
    ``clamp`` limits every hinge to its MuJoCo range: the import clamps (gate ``IP03`` counts it), so the truth of
    an import is the clamped pose and ``DT01``-``DT03`` measure the transfer, not the declared clamp.
    """
    root_pos = np.asarray(z["root_pos"], float)
    root_quat = np.asarray(z["root_quat"], float)
    n = len(root_pos)
    qpos = np.asarray(z["qpos"], float) if "qpos" in z.files else None
    hinge = {}
    for j in desc["joints"]:
        if j["type"] != "hinge":
            continue
        key = "q_" + j["name"]
        if key in z.files:
            hinge[j["name"]] = np.asarray(z[key], float)
        elif qpos is not None:
            hinge[j["name"]] = qpos[:, j["qposadr"]]
        else:
            hinge[j["name"]] = np.full(n, float(j.get("qpos0") or 0.0))
        if clamp:
            hinge[j["name"]] = np.clip(hinge[j["name"]], j["range"][0], j["range"][1])
    return root_pos, root_quat, hinge


def fk_truth(desc, root_pos, root_quat, hinge, keys):
    """World positions ``(n, len(keys), 3)`` of the named geoms and sites for the given pose tables."""
    table, joints = object_table(desc)
    n = len(root_pos)
    q = np.asarray(root_quat, float)
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    out = np.empty((n, len(keys), 3))
    for k, key in enumerate(keys):
        rest, chain = table[key]
        p = np.tile(rest, (n, 1))
        for jn in reversed(chain):          # the innermost joint acts first
            j = joints[jn]
            u = np.asarray(j["rest_axis"], float)
            u = u / np.linalg.norm(u)
            theta = np.asarray(hinge[jn], float) - float(j.get("qpos0") or 0.0)
            p = _rodrigues(p, np.asarray(j["rest_anchor"], float), u, theta)
        out[:, k, :] = np.asarray(root_pos, float) + _quat_rotate(q, p)
    return out


def blender_objects(scene, desc):
    """``[(key, object)]`` of every geom and site empty of the rig, sorted by key.

    Every object of the rig description must be in the scene: a missing one raises (naming it) instead of being
    left out of the measurement.
    """
    table, _ = object_table(desc)
    found = {}
    for o in scene.objects:
        if "mujoco_geom" in o:
            key = str(o["mujoco_geom"])
        elif "mujoco_site" in o:
            key = str(o["mujoco_site"]) + "_site"
        else:
            continue
        if key in table:
            found[key] = o
    missing = sorted(set(table) - set(found))
    if missing:
        shown = ", ".join(missing[:8]) + (f" and {len(missing) - 8} more" if len(missing) > 8 else "")
        raise bridge.BridgeError(f"transfer check: {len(missing)} of {len(table)} rig objects are missing from the "
                                 f"scene and cannot be measured: {shown}")
    return [(k, found[k]) for k in sorted(found)]


def require_all_objects(names, desc):
    """Raise unless ``names`` are exactly the geoms and sites of the rig description (object coverage)."""
    table, _ = object_table(desc)
    short = sorted(set(table) - set(names))
    if short or len(names) != len(table):
        raise bridge.BridgeError(f"transfer check: {len(names)} objects measured, the rig has {len(table)}"
                                 + (f"; not measured: {', '.join(short[:8])}" if short else ""))


def read_world(objs):
    return np.array([o.matrix_world.translation[:] for _, o in objs], float)


def sample_world(scene, frames, objs):
    """Blender world positions ``(n, k, 3)`` at the (sub)frames; restores the current frame."""
    saved = (scene.frame_current, scene.frame_subframe)
    pos = np.empty((len(frames), len(objs), 3))
    try:
        for i, f in enumerate(frames):
            fi = math.floor(f)
            scene.frame_set(fi, subframe=float(f - fi))
            pos[i] = read_world(objs)
    finally:
        scene.frame_set(saved[0], subframe=saved[1])
    return pos


def ticks_per_frame(clip_fps, scene_fps):
    """Whole ticks per scene frame (``clip_fps / scene_fps``), or ``None`` when that is not a whole number >= 1."""
    r = float(clip_fps) / float(scene_fps)
    k = round(r)
    return int(k) if k >= 1 and abs(r - k) <= _INT_TOL * max(1.0, r) else None


def require_measured(doc):
    """Raise unless DT01 was measured and no applicable DT gate failed or is unmeasured.

    DT02 and DT03 may be ``SKIP`` (the slice does not exist for the tick grid); DT01 may not, and a
    PASS / WARN / FAIL without a finite numeric value is refused.
    """
    bridge.format_transfer_summary(doc)               # ids present, numeric values on measured gates
    by_id = {g["id"]: g for g in doc["gates"]}
    if by_id["DT01"]["status"] not in ("PASS", "WARN", "FAIL"):
        raise bridge.BridgeError(f"transfer check: DT01 was not measured ({by_id['DT01']['status']})")
    bad = [f"{g}={by_id[g]['status']}({by_id[g].get('value')} mm)" for g in bridge.TRANSFER_GATE_IDS
           if by_id[g]["status"] in ("FAIL", "NOTM")]
    if bad:
        raise bridge.BridgeError("transfer check failed: " + " ".join(bad) + " [" + bridge.format_transfer_summary(doc)
                                 + "]")


def check_positions(exe, work, names, blender_pos, truth_pos, stride):
    """Write the two tables, run ``check-transfer`` and return its gate document (exit 0 or 1 accepted)."""
    os.makedirs(work, exist_ok=True)
    width = max(1, max(len(n) for n in names))
    names_arr = np.asarray(list(names), dtype=f"<U{width}")
    b_npz = os.path.join(work, "transfer_blender.npz")
    t_npz = os.path.join(work, "transfer_truth.npz")
    np.savez(b_npz, names=names_arr, pos=np.asarray(blender_pos, "<f8"))
    np.savez(t_npz, names=names_arr, pos=np.asarray(truth_pos, "<f8"))
    rc, doc = bridge.check_transfer(exe, b_npz, t_npz, stride=stride, out=os.path.join(work, "transfer_gates.json"),
                                    overwrite=True, ok_codes=(0, 1))
    return doc


def measure_apply(exe, work, scene, desc, clip_npz, head):
    """After keying: Blender positions at every tick of the source clip against FK of the source clip."""
    with np.load(clip_npz, allow_pickle=False) as z:
        clip_fps = float(z["fps"])
        root_pos, root_quat, hinge = qpos_from_clip(z, desc, clamp=True)
    s = head["scene"]
    scene_fps = s["fps_num"] / s["fps_den"]
    n = len(root_pos)
    start = s["frame_start"]
    frames = start + np.arange(n) * (scene_fps / clip_fps)
    objs = blender_objects(scene, desc)
    names = [k for k, _ in objs]
    require_all_objects(names, desc)
    blender_pos = sample_world(scene, frames, objs)
    truth_pos = fk_truth(desc, root_pos, root_quat, hinge, names)
    stride = ticks_per_frame(clip_fps, scene_fps)
    doc = check_positions(exe, work, names, blender_pos, truth_pos, stride)
    require_measured(doc)
    return doc


def _fcurve_lookup(arm):
    """``{(data_path, index): fcurve}`` of the action keyed on ``arm`` (layered action, its slot's channelbags)."""
    ad = arm.animation_data
    if ad is None or ad.action is None or ad.action_slot is None:
        raise bridge.BridgeError("transfer check: the rig has no keyed action to take the source pose from")
    found = {}
    for layer in ad.action.layers:
        for strip in layer.strips:
            if strip.type != "KEYFRAME":
                continue
            bag = strip.channelbag(ad.action_slot)
            if bag is None:
                continue
            for fc in bag.fcurves:
                found[(fc.data_path, int(fc.array_index))] = fc
    return found


def fcurve_pose(arm, desc, frames, joint_order):
    """The pose of the keyed action at ``frames``, from ``fcurve.evaluate`` only (no ``frame_set``, no depsgraph).

    Returns ``(root_pos, root_quat, hinge)`` in the form ``fk_truth`` takes: a hinge value is the keyed Euler x
    plus the hinge rest (``qpos0``), clamped to the joint range as the import and the export do. A channel with no
    F-curve keeps the value the pose bone holds. This is what the exporter is measured against: it does not depend on
    when the exporter read the pose, so a mistimed read shows.
    """
    curves = _fcurve_lookup(arm)
    frames = np.asarray(frames, float)
    bones = arm.pose.bones

    def channel(bone, prop, size, idx_attr=None):
        out = np.empty((len(frames), size))
        for i in range(size):
            fc = curves.get((f'pose.bones["{bone}"].{prop}', i))
            if fc is None:
                out[:, i] = float(getattr(bones[bone], prop)[i])
            else:
                out[:, i] = [fc.evaluate(float(f)) for f in frames]
        return out
    joints = {j["name"]: j for j in desc["joints"]}
    root_pos = channel("root", "location", 3)
    root_quat = channel("root", "rotation_quaternion", 4)
    hinge = {}
    for name in joint_order:
        j = joints[name]
        q0 = float(j.get("qpos0") or 0.0)
        v = channel(name, "rotation_euler", 3)[:, 0] + q0
        hinge[name] = np.clip(v, j["range"][0], j["range"][1])
    return root_pos, root_quat, hinge


def measure_export(exe, work, names, blender_pos, desc, clip_npz, density, source_pose):
    """After finish, two measurements; both must be made and neither may fail.

    1. ``DT01``-``DT03``: Blender positions at the export samples against FK of the exported clip.
    2. The same gates on the exported clip against FK of the source pose (``source_pose`` = ``fcurve_pose`` at the
       planned frames). The pose and the Blender positions of (1) are read at the same ``frame_set``, so (1) alone
       cannot see a mistimed read; (2) takes its truth from the F-curves at the frames the plan asked for.

    Returns ``(doc, source_doc)``.
    """
    require_all_objects(names, desc)
    with np.load(clip_npz, allow_pickle=False) as z:
        root_pos, root_quat, hinge = qpos_from_clip(z, desc)
    if len(root_pos) != len(blender_pos):
        raise bridge.BridgeError(
            f"transfer check: the exported clip has {len(root_pos)} frames, {len(blender_pos)} were sampled")
    clip_pos = fk_truth(desc, root_pos, root_quat, hinge, names)
    doc = check_positions(exe, work, names, blender_pos, clip_pos, int(density))
    require_measured(doc)
    src_root, src_quat, src_hinge = source_pose
    if len(src_root) != len(root_pos):
        raise bridge.BridgeError(
            f"transfer check: the exported clip has {len(root_pos)} frames, the source pose {len(src_root)}")
    src_pos = fk_truth(desc, src_root, src_quat, src_hinge, names)
    sdoc = check_positions(exe, os.path.join(work, "source_check"), names, clip_pos, src_pos, int(density))
    try:
        require_measured(sdoc)
    except bridge.BridgeError as e:
        raise bridge.BridgeError("exported clip against the keyed source pose: " + str(e)) from e
    return doc, sdoc


# ---------------------------------------------------------------------------------------------------------------
# Adaptive (sparse) mode: gates AT01-AT03 and MB01 (``mjbx-blender check-adaptive``)
# ---------------------------------------------------------------------------------------------------------------

#: shutter samples per render frame the measurement takes when motion blur is on (window ends included)
MB_MEASURE_STEPS = 9


def motion_blur_state(scene, steps=MB_MEASURE_STEPS):
    """What the scene says about motion blur, as ``mb.json``. A field Blender does not report stays ``None``: the Rust
    gate turns an unreadable state into ``NOTM`` and never into a pass."""
    r = scene.render

    def get(name, kind):
        try:
            v = getattr(r, name)
        except AttributeError:
            return None
        return v if isinstance(v, kind) and not (kind is float and isinstance(v, bool)) else None
    shutter = get("motion_blur_shutter", float)
    return {"use_motion_blur": get("use_motion_blur", bool),
            "shutter": None if shutter is None or not math.isfinite(shutter) else float(shutter),
            "position": get("motion_blur_position", str), "steps": int(steps), "engine": get("engine", str)}


def interp_pose(root_pos, root_quat, hinge, ticks):
    """The dense clip at fractional ticks: linear hinges and root position, normalised linear root quaternion
    (the neighbour is flipped into the hemisphere of the first). Ticks outside the clip hold the end pose."""
    ticks = np.clip(np.asarray(ticks, float), 0.0, len(root_pos) - 1)
    i0 = np.minimum(np.floor(ticks).astype(int), len(root_pos) - 2)
    u = (ticks - i0)[:, None]
    rp = root_pos[i0] * (1 - u) + root_pos[i0 + 1] * u
    q0, q1 = root_quat[i0], root_quat[i0 + 1]
    q1 = np.where((q0 * q1).sum(axis=1, keepdims=True) < 0, -q1, q1)
    q = q0 * (1 - u) + q1 * u
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    h = {k: v[i0] * (1 - u[:, 0]) + v[i0 + 1] * u[:, 0] for k, v in hinge.items()}
    return rp, q, h


def require_measured_adaptive(doc):
    """Raise unless the adaptive transfer was measured and passed.

    ``AT01`` must be ``PASS``. ``AT02`` and ``MB01`` may be ``SKIP`` only with a stated reason (no contact source and
    foot flags known or accepted; motion blur read as off). Any ``FAIL`` or ``NOTM`` raises; there is no ``WARN``.
    """
    bridge.format_adaptive_summary(doc)
    by_id = {g["id"]: g for g in doc["gates"]}
    bad = [f"{g}={by_id[g]['status']}({by_id[g].get('value')} mm)" for g in bridge.ADAPTIVE_GATE_IDS
           if by_id[g]["status"] in ("FAIL", "NOTM", "WARN")]
    if by_id["AT01"]["status"] != "PASS":
        bad.append(f"AT01 is {by_id['AT01']['status']}, PASS is required")
    if by_id["AT03"]["status"] != "INFO":
        bad.append(f"AT03 is {by_id['AT03']['status']}, INFO (a measured all-tick error) is required")
    for gid in ("AT02", "MB01"):
        g = by_id[gid]
        if g["status"] == "SKIP" and not (g.get("detail") or {}).get("reason"):
            bad.append(f"{gid} is SKIP without a reason")
        if g["status"] not in ("PASS", "SKIP") and f"{gid}=" not in " ".join(bad):
            bad.append(f"{gid}={g['status']}")
    if bad:
        raise bridge.BridgeError("adaptive transfer check failed: " + " ".join(bad) + " ["
                                 + bridge.format_adaptive_summary(doc) + "]")


def measure_shutter(exe, work, scene, desc, names, objs, clip_pose, clip_fps, scene_fps, start, end, mb):
    """Blender and truth positions at the shutter samples of every render frame, or ``None`` when the scene has no
    usable motion blur (the Rust gate then says ``SKIP`` or ``NOTM``). Returns ``(blender_npz, truth_npz)``."""
    sp = os.path.join(work, "shutter_samples.json")
    mb_json = os.path.join(work, "motion_blur.json")
    rc, _ = bridge.run(exe, ["shutter-plan", "--motion-blur", mb_json, "--frame-start", start, "--frame-end", end,
                             "--out", sp, "--overwrite"], ok_codes=(0, 1))
    with open(sp, encoding="utf-8") as f:
        frames = json.load(f)["frames"]
    if rc != 0 or not frames:
        return None
    frames = np.asarray(frames, float)
    ticks = (frames - start) * (clip_fps / scene_fps)
    rp, q, h = interp_pose(*clip_pose, ticks)
    truth = fk_truth(desc, rp, q, h, names)
    blender = sample_world(scene, frames, objs)
    width = max(1, max(len(n) for n in names))
    arr = np.asarray(list(names), dtype=f"<U{width}")
    b_npz = os.path.join(work, "shutter_blender.npz")
    t_npz = os.path.join(work, "shutter_truth.npz")
    np.savez(b_npz, names=arr, pos=np.asarray(blender, "<f8"), frames=frames)
    np.savez(t_npz, names=arr, pos=np.asarray(truth, "<f8"), frames=frames)
    return b_npz, t_npz


def measure_apply_adaptive(exe, work, scene, desc, clip_npz, head, plan_dir, *, allow_unknown_contacts=False):
    """After keying an adaptive plan: Blender at every clip tick and at the shutter samples against FK of the clip.

    The verdict (``AT01`` render frames, ``AT02`` pinned ticks, ``MB01`` shutter samples) comes from
    ``mjbx-blender check-adaptive``; a FAIL or a NOTM is an error here, so the script stops before the .blend is saved.
    """
    with np.load(clip_npz, allow_pickle=False) as z:
        clip_fps = float(z["fps"])
        root_pos, root_quat, hinge = qpos_from_clip(z, desc, clamp=True)
    s = head["scene"]
    scene_fps = s["fps_num"] / s["fps_den"]
    n = len(root_pos)
    start = s["frame_start"]
    frames = start + np.arange(n) * (scene_fps / clip_fps)
    objs = blender_objects(scene, desc)
    names = [k for k, _ in objs]
    require_all_objects(names, desc)
    blender_pos = sample_world(scene, frames, objs)
    truth_pos = fk_truth(desc, root_pos, root_quat, hinge, names)
    os.makedirs(work, exist_ok=True)
    width = max(1, max(len(k) for k in names))
    arr = np.asarray(list(names), dtype=f"<U{width}")
    b_npz = os.path.join(work, "transfer_blender.npz")
    t_npz = os.path.join(work, "transfer_truth.npz")
    np.savez(b_npz, names=arr, pos=np.asarray(blender_pos, "<f8"))
    np.savez(t_npz, names=arr, pos=np.asarray(truth_pos, "<f8"))
    mb = motion_blur_state(scene)
    mb_json = os.path.join(work, "motion_blur.json")
    with open(mb_json, "w", encoding="utf-8", newline="\n") as f:
        json.dump(mb, f, sort_keys=True)
    shut = None
    if mb["use_motion_blur"] is True:
        shut = measure_shutter(exe, work, scene, desc, names, objs, (root_pos, root_quat, hinge), clip_fps, scene_fps,
                               start, s["frame_end"], mb)
    doc = bridge.check_adaptive(exe, plan_dir, b_npz, t_npz, stride=ticks_per_frame(clip_fps, scene_fps),
                                motion_blur=mb_json, blender_shutter=shut[0] if shut else None,
                                truth_shutter=shut[1] if shut else None,
                                allow_unknown_contacts=allow_unknown_contacts,
                                out=os.path.join(work, "adaptive_gates.json"), overwrite=True)
    require_measured_adaptive(doc)
    return doc
