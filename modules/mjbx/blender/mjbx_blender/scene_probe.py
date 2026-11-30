"""Read the scene into a plain dictionary (``mjbx-scene/1``); nothing is decided here.

This is the scene reader of the bridge (the plan's ``scene_probe`` / ``scene_to_dict``). The check gates
(package D4) and the exporter take their scene facts from this dictionary, so there is no second scene
reader. Rules:

* only plain JSON types come out (str, int, float, bool, None, list, dict);
* a value Blender does not have is ``None``, never ``0``;
* actions are walked slot -> layer -> strip -> ``strip.channelbag(slot)``; the Blender 4 action-level fcurve list and
  positional channelbag indices do not exist in Blender 5 and are not used.
"""
import bpy

SCHEMA = "mjbx-scene/1"


def _enum_names(owner, prop):
    return {int(e.value): e.identifier for e in owner.bl_rna.properties[prop].enum_items}


def _constraint(c):
    d = {"name": c.name, "type": c.type, "mute": bool(c.mute)}
    if c.type == "LIMIT_ROTATION":
        d.update(owner_space=c.owner_space, use_legacy_behavior=bool(c.use_legacy_behavior),
                 limits={ax: {"use": bool(getattr(c, f"use_limit_{ax}")), "min": float(getattr(c, f"min_{ax}")),
                              "max": float(getattr(c, f"max_{ax}"))} for ax in "xyz"})
    return d


def _bones(arm_obj):
    out = []
    for pb in arm_obj.pose.bones:
        out.append({"name": pb.name, "parent": pb.parent.name if pb.parent else None,
                    "rotation_mode": pb.rotation_mode, "use_connect": bool(pb.bone.use_connect),
                    "lock_location": [bool(x) for x in pb.lock_location],
                    "lock_rotation": [bool(x) for x in pb.lock_rotation],
                    "constraints": [_constraint(c) for c in pb.constraints]})
    return out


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
    return {"schema": SCHEMA, "blender": bpy.app.version_string,
            "scene": {"name": sc.name, "fps": int(r.fps), "fps_base": float(r.fps_base),
                      "frame_start": int(sc.frame_start), "frame_end": int(sc.frame_end),
                      "frame_current": int(sc.frame_current), "frame_map_old": int(r.frame_map_old),
                      "frame_map_new": int(r.frame_map_new)},
            "markers": [{"name": m.name, "frame": int(m.frame)} for m in sc.timeline_markers],
            "armatures": arms, "empties": empties, "animation_data": anim, "actions": _actions()}
