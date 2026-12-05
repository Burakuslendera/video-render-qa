# SPDX-License-Identifier: GPL-3.0-or-later
"""The one place that writes keyframes into an F-curve (Blender 5.x layered actions).

Write order (measured in D0 and in the M3 finding: ``fc.update()`` recomputes AUTO and AUTO_CLAMPED handles,
re-aligns ALIGNED handles and re-sorts unsorted keys, while FREE handles survive it unchanged):

1. ``co`` (centre points only; ``foreach_set("co")`` does not move handles),
2. interpolation,
3. handle types,
4. handle coordinates,
5. ``fc.update()``,
6. read everything back.

Nothing is computed here: the arrays come from the Rust plan, and the read-back arrays go to
``mjbx-blender verify-apply``, which does the comparing. Enum properties are written with the *value* from
the table Blender reports at run time (never a list position); the same table is handed to Rust, which refuses
it when it differs from the compiled one.

Channelbags are found with ``strip.channelbag(slot)``; the Blender 4 action-level fcurve list (removed in Blender 5) and
positional channelbag indices are not used anywhere in the bridge (engine issue 43, enforced by a grep test).
"""
import numpy as np

import bpy

WRITE_ORDER = ["co", "interpolation", "handle_types", "handles", "update", "readback"]


def enum_table(owner, prop):
    """[(identifier, value), ...] of an enum property as the running Blender reports it."""
    return [(e.identifier, int(e.value)) for e in owner.bl_rna.properties[prop].enum_items]


def enum_tables():
    """The three tables Rust compares with its compiled one: interpolation, handle_type, easing."""
    k = bpy.types.Keyframe
    return {"interpolation": enum_table(k, "interpolation"), "handle_type": enum_table(k, "handle_left_type"),
            "easing": enum_table(k, "easing")}


def value_of(table, identifier):
    for name, v in table:
        if name == identifier:
            return v
    raise KeyError(f"{identifier!r} is not in the table Blender reports")


def new_action_for(obj, name):
    """A layered action with one slot, one layer and one keyframe strip, assigned to ``obj``.
    Returns (action, slot, channelbag)."""
    act = bpy.data.actions.new(name)
    slot = act.slots.new(id_type="OBJECT", name=obj.name)
    layer = act.layers.new("anim")
    strip = layer.strips.new(type="KEYFRAME")
    bag = strip.channelbag(slot, ensure=True)
    if obj.animation_data is None:
        obj.animation_data_create()
    obj.animation_data.action = act
    obj.animation_data.action_slot = slot
    return act, slot, bag


def write_curve(bag, path, index, frames, values, *, tables, interpolation="LINEAR", handle_type=None,
                handle_left=None, handle_right=None):
    """Create the F-curve ``path[index]`` in ``bag`` and write its keys. ``frames`` and ``values`` are the
    float arrays of the plan (any order: ``update()`` sorts). ``handle_left`` / ``handle_right`` are
    (n, 2) arrays and need ``handle_type`` (an identifier of the handle table, for example ``FREE``).
    Returns the read-back arrays (``co`` (n, 2), ``interp`` (m,), and the handle arrays when given)."""
    fc = bag.fcurves.new(path, index=index)
    kp = fc.keyframe_points
    n = len(frames)
    kp.add(n)
    co = np.empty(2 * n, np.float32)
    co[0::2] = frames
    co[1::2] = values
    kp.foreach_set("co", co)                                                             # 1
    kp.foreach_set("interpolation", np.full(n, value_of(tables["interpolation"], interpolation), np.int32))  # 2
    if handle_type is not None:
        hv = np.full(n, value_of(tables["handle_type"], handle_type), np.int32)
        kp.foreach_set("handle_left_type", hv)                                           # 3
        kp.foreach_set("handle_right_type", hv)
        kp.foreach_set("handle_left", np.asarray(handle_left, np.float32).reshape(-1))   # 4
        kp.foreach_set("handle_right", np.asarray(handle_right, np.float32).reshape(-1))
    fc.update()                                                                          # 5
    return fc, read_back(fc, with_handles=handle_type is not None)                       # 6


def read_back(fc, with_handles=False):
    kp = fc.keyframe_points
    n = len(kp)
    co = np.empty(2 * n, np.float32)
    kp.foreach_get("co", co)
    ip = np.empty(n, np.int32)
    kp.foreach_get("interpolation", ip)
    out = {"co": co.reshape(n, 2), "interp": ip.astype(np.uint8)}
    if with_handles:
        for name, key in (("handle_left", "hl"), ("handle_right", "hr")):
            a = np.empty(2 * n, np.float32)
            kp.foreach_get(name, a)
            out[key] = a.reshape(n, 2)
        for name, key in (("handle_left_type", "hlt"), ("handle_right_type", "hrt")):
            a = np.empty(n, np.int32)
            kp.foreach_get(name, a)
            out[key] = a.astype(np.uint8)
    return out
