# SPDX-License-Identifier: GPL-3.0-or-later
"""Read the scene into a plain dictionary (``mjbx-scene/1``); nothing is decided here.

This is the scene reader of the bridge (the plan's ``scene_probe`` / ``scene_to_dict``). It writes exactly the
shape that ``mjbx check --scene`` (package D4, ``crates/mjbx-io/src/check/scene.rs``, ``modules/mjbx/SCENE.md``)
reads: the check gates take their scene facts from this dictionary. ``apply_clip`` and ``export_clip`` do not use
it; they read the few scene values they need themselves. Rules:

* only plain JSON types come out (str, int, float, bool, None, list, dict);
* a value Blender does not have is ``None``, never ``0``;
* actions are walked slot -> layer -> strip -> ``strip.channelbag(slot)``; the Blender 4 action-level fcurve list and
  positional channelbag indices do not exist in Blender 5 and are not used.
"""
import json

import bpy

SCHEMA = "mjbx-scene/1"
_FRAME_TOL = 1e-6


def _enum_names(owner, prop):
    return {int(e.value): e.identifier for e in owner.bl_rna.properties[prop].enum_items}


def _constraint(c):
    d = {"name": c.name, "type": c.type, "mute": bool(c.mute)}
    if c.influence != 1.0:      # a keep scene: the limit stays on the bone but does not act (written only then)
        d["influence"] = float(c.influence)
    if c.type == "LIMIT_ROTATION":
        d.update(owner_space=c.owner_space, use_legacy_behavior=bool(c.use_legacy_behavior),
                 limits={ax: {"use": bool(getattr(c, f"use_limit_{ax}")), "min": float(getattr(c, f"min_{ax}")),
                              "max": float(getattr(c, f"max_{ax}"))} for ax in "xyz"})
    return d


def _json_prop(obj, key):
    """A JSON text custom property as a dict; ``{}`` when absent or not JSON."""
    raw = obj.get(key)
    try:
        v = json.loads(raw) if isinstance(raw, str) else None
    except ValueError:
        v = None
    return v if isinstance(v, dict) else {}


def _range_rad(pb, qpos0):
    """Joint range in radians: the enabled LIMIT_ROTATION limit on the one unlocked rotation axis.

    The rig stores ``range - qpos0`` in the constraint (the bone angle is the joint value minus its rest value),
    so the rest value is added back. ``None`` when the bone has no such constraint.
    """
    free = [i for i, locked in enumerate(pb.lock_rotation) if not locked]
    if len(free) != 1:
        return None
    ax = "xyz"[free[0]]
    for c in pb.constraints:
        if c.type == "LIMIT_ROTATION" and not c.mute and getattr(c, f"use_limit_{ax}"):
            q0 = qpos0 or 0.0
            return [float(getattr(c, f"min_{ax}")) + q0, float(getattr(c, f"max_{ax}")) + q0]
    return None


def _bones(arm_obj):
    out = []
    q0s = _json_prop(arm_obj, "mujoco_qpos0")
    for pb in arm_obj.pose.bones:
        q0 = q0s.get(pb.name)
        q0 = float(q0) if isinstance(q0, (int, float)) and not isinstance(q0, bool) else None
        out.append({"name": pb.name, "parent": pb.parent.name if pb.parent else None,
                    "rotation_mode": pb.rotation_mode, "use_connect": bool(pb.bone.use_connect),
                    "lock_location": [bool(x) for x in pb.lock_location],
                    "lock_rotation": [bool(x) for x in pb.lock_rotation],
                    "constraints": [_constraint(c) for c in pb.constraints],
                    "range_rad": _range_rad(pb, q0), "qpos0": q0})
    return out


def _flags(scene):
    """``{"foot_contact_left": [bool, ...], "foot_contact_right": [...]}``, one value per frame from frame_start
    to frame_end, from the stance runs the importer stored on the rig (``mjbx_props``); ``None`` when the rig
    carries no stance runs; ``origin`` says where they come from. Frames outside the stored span have no flag and are False, as the exporter pads."""
    for o in scene.objects:
        if o.type != "ARMATURE" or "mjbx_props" not in o:
            continue
        p = _json_prop(o, "mjbx_props")
        if p.get("foot_flags_known") is False:       # the source never measured them: unknown, not "no contact"
            return None
        left, right = p.get("foot_runs_left") or [], p.get("foot_runs_right") or []
        if not left and not right:
            continue
        span = p.get("foot_span") or [float("-inf"), float("inf")]
        frames = range(int(scene.frame_start), int(scene.frame_end) + 1)

        def track(runs):
            return [bool(span[0] - _FRAME_TOL <= f < span[1] - _FRAME_TOL
                         and any(r[0] - _FRAME_TOL <= f < r[1] - _FRAME_TOL for r in runs)) for f in frames]
        # "stored_runs": these are the runs the exporter reads too, so `mjbx check` X04 cannot count the agreement of an
        # export with them as independent evidence (it is NOTM there)
        return {"foot_contact_left": track(left), "foot_contact_right": track(right), "origin": "stored_runs"}
    return None


def _curves(action, slot, bag, names):
    out = []
    for fc in bag.fcurves:
        kp = fc.keyframe_points
        n = len(kp)
        interp = sorted({names[int(v)] if int(v) in names else f"unknown_{int(v)}"
                         for v in _interp_values(kp, n)})
        rng = fc.range() if n else None
        out.append({"data_path": fc.data_path, "array_index": int(fc.array_index), "n_keys": n,
                    "interpolation": interp, "extrapolation": fc.extrapolation, "mute": bool(fc.mute),
                    "frame_range": None if rng is None else [float(rng[0]), float(rng[1])]})
    return out


def _interp_values(kp, n):
    import numpy as np
    a = np.empty(n, np.int32)
    if n:
        kp.foreach_get("interpolation", a)
    return a.tolist()


def _actions():
    names = _enum_names(bpy.types.Keyframe, "interpolation")
    out = []
    for act in bpy.data.actions:
        slots = []
        for slot in act.slots:
            curves = []
            for layer in act.layers:
                for strip in layer.strips:
                    if strip.type != "KEYFRAME":
                        continue
                    bag = strip.channelbag(slot)
                    if bag is not None:
                        curves += _curves(act, slot, bag, names)
            slots.append({"identifier": slot.identifier, "name_display": slot.name_display, "curves": curves})
        out.append({"name": act.name, "slots": slots})
    return out


def _props(obj):
    return {k: (obj[k] if isinstance(obj[k], (str, int, float, bool)) else None) for k in obj.keys()
            if not k.startswith("_")}


def scene_to_dict(scene=None):
    """The scene as a dictionary of plain values."""
    sc = scene or bpy.context.scene
    r = sc.render
    arms = [{"name": o.name, "properties": _props(o), "bones": _bones(o)} for o in sc.objects
            if o.type == "ARMATURE"]
    empties = [{"name": o.name, "type": o.type, "properties": _props(o)} for o in sc.objects if o.type == "EMPTY"]
    anim = []
    for o in sc.objects:
        ad = o.animation_data
        anim.append({"object": o.name, "action": ad.action.name if ad and ad.action else None,
                     "slot": ad.action_slot.identifier if ad and ad.action_slot else None})
    scene_d = {"name": sc.name, "fps": int(r.fps), "fps_base": float(r.fps_base),
               "frame_start": int(sc.frame_start), "frame_end": int(sc.frame_end),
               "frame_current": int(sc.frame_current), "frame_map_old": int(r.frame_map_old),
               "frame_map_new": int(r.frame_map_new)}
    flags = _flags(sc)
    if flags is not None:
        scene_d["flags"] = flags
    return {"schema": SCHEMA, "blender": bpy.app.version_string, "scene": scene_d,
            "markers": [{"name": m.name, "frame": int(m.frame)} for m in sc.timeline_markers],
            "armatures": arms, "empties": empties, "animation_data": anim, "actions": _actions()}
