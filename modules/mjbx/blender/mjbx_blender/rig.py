# SPDX-License-Identifier: GPL-3.0-or-later
"""Build a Blender rig from a MuJoCo rig description, joint for joint (run inside Blender 5.x).

Input: the rig description written by ``physanim dump-rig <model.xml> <rig.json>`` (MuJoCo environment).
Rig rules (a Blender pose maps 1:1 to MuJoCo joint angles):

* bone ``root`` = the free root joint: rest at the origin with identity orientation, quaternion rotation;
  pose location = ``root_pos``, pose rotation = ``root_quat``; the armature object stays at identity.
* one bone per hinge joint, named like the joint, head at the joint anchor (rest pose = qpos0), bone local X
  = the hinge axis. The bone angle is the joint value minus its rest value: ``rotation_euler.x = q - qpos0``
  (``qpos0`` differs from 0 for hinges with a ``ref``). Only ``rotation_euler.x`` is free (Y/Z and location
  locked); a Limit Rotation constraint ``mujoco_range`` (local space) carries the MuJoCo range minus qpos0. A body with several hinges gets a chain of bones
  in MuJoCo order (each later axis is carried by the earlier rotations, as in ``mj_kinematics``).
* mannequin = the MuJoCo geoms (sphere, capsule, ellipsoid, box, cylinder; others are skipped), parented to
  the last bone of their body, coloured by the geom's rgba.
* one empty ``<site>_site`` per MuJoCo site, custom property ``mujoco_site`` = the site name.

Usage: blender -b --python-exit-code 1 -P build_rig.py -- <rig.json> [<out.blend>]   (the physanim wrapper calls main())
   or: from mjbx_blender.rig import build_rig; build_rig(desc) from another Blender script.

This module is the single source of the rig builder; ``physanim/blender/build_rig.py`` only delegates here.
"""
import json
import os
import sys

import bmesh
import bpy
from mathutils import Matrix, Quaternion, Vector

if __package__:  # imported: as the installed extension (bl_ext.<repo>.mjbx) or as the mjbx_blender package
    from . import bridge
else:  # run as a script: blender -P rig.py
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from mjbx_blender import bridge  # noqa: E402

BONE_LEN = 0.05


def script_args():
    return sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []


def material(name, rgba, rough=0.6):
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes.get("Principled BSDF")
    if b:
        b.inputs["Base Color"].default_value = tuple(rgba[:3]) + (1.0,)
        b.inputs["Roughness"].default_value = rough
        if len(rgba) > 3 and rgba[3] < 1.0:
            b.inputs["Alpha"].default_value = rgba[3]
    m.diffuse_color = tuple(rgba[:3]) + (rgba[3] if len(rgba) > 3 else 1.0,)
    return m


def geom_mesh(g):
    t, s = g["type"], g["size"]
    bm = bmesh.new()
    if t == "box":
        bmesh.ops.create_cube(bm, size=2.0)
        for v in bm.verts:
            v.co.x *= s[0]
            v.co.y *= s[1]
            v.co.z *= s[2]
    elif t == "cylinder":
        bmesh.ops.create_cone(bm, cap_ends=True, segments=24, radius1=s[0], radius2=s[0], depth=2 * s[1])
    elif t in ("sphere", "capsule", "ellipsoid"):
        bmesh.ops.create_uvsphere(bm, u_segments=24, v_segments=14, radius=s[0])
        if t == "capsule":
            for v in bm.verts:
                v.co.z += s[1] if v.co.z > 1e-9 else (-s[1] if v.co.z < -1e-9 else 0.0)
        elif t == "ellipsoid":
            for v in bm.verts:
                v.co.y *= s[1] / s[0]
                v.co.z *= s[2] / s[0]
    else:
        bm.free()
        return None
    me = bpy.data.meshes.new("g_" + g["name"])
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = True
    return me


def frame_matrix(pos, quat_wxyz):
    return Matrix.Translation(Vector(pos)) @ Quaternion(quat_wxyz).to_matrix().to_4x4()


def bone_rest(head, axis):
    """Rest matrix (armature space) with local X = hinge axis; Y (bone direction) is any perpendicular."""
    x = Vector(axis).normalized()
    ref = Vector((0, 0, 1)) if abs(x.z) < 0.9 else Vector((1, 0, 0))
    y = (ref - x * ref.dot(x)).normalized()
    z = x.cross(y)
    M = Matrix((x, y, z)).transposed().to_4x4()
    M.translation = Vector(head)
    return M


MATERIALS = ("rgba", "none")


def build(desc, *, materials="rgba", name="mujoco_rig", collection=None):
    """Build the rig. ``materials="rgba"`` (default) gives every mannequin mesh a material coloured by the geom's
    rgba; ``materials="none"`` builds the texture-free rig of the motion archive: no material, image or node
    data block at all."""
    return build_rig(desc, name=name, collection=collection, materials=materials)


def build_rig(desc, name="mujoco_rig", collection=None, materials="rgba"):
    if materials not in MATERIALS:
        raise ValueError(f"build_rig: materials must be one of {MATERIALS}, not {materials!r}")
    col = collection or bpy.context.scene.collection
    arm_data = bpy.data.armatures.new(name)
    arm = bpy.data.objects.new(name, arm_data)
    col.objects.link(arm)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm_data.edit_bones
    root = eb.new("root")
    root.head = (0, 0, 0)
    root.tail = (0, BONE_LEN * 2, 0)
    root.roll = 0.0
    joints = {j["name"]: j for j in desc["joints"]}
    attach = {}                                   # body -> bone name carrying it
    order = []
    for b in desc["bodies"]:
        parent_bone = "root" if b["parent"] is None else attach[b["parent"]]
        last = parent_bone
        for jn in b["joints"]:
            j = joints[jn]
            if j["type"] != "hinge":
                continue                          # the free joint is the root bone
            e = eb.new(jn)
            e.head = (0, 0, 0)
            e.tail = (0, BONE_LEN, 0)
            e.matrix = bone_rest(j["rest_anchor"], j["rest_axis"])
            e.length = BONE_LEN
            e.parent = eb[last]
            e.use_connect = False
            e.use_deform = False
            last = jn
            order.append(jn)
        attach[b["name"]] = last
    bpy.ops.object.mode_set(mode="OBJECT")
    for pb in arm.pose.bones:
        if pb.name == "root":
            pb.rotation_mode = "QUATERNION"
            continue
        j = joints[pb.name]
        pb.rotation_mode = "XYZ"
        pb.lock_location = (True, True, True)
        pb.lock_rotation = (False, True, True)
        pb.lock_scale = (True, True, True)
        c = pb.constraints.new("LIMIT_ROTATION")
        c.name = "mujoco_range"
        c.owner_space = "LOCAL"
        c.use_limit_x = True
        q0 = float(j.get("qpos0") or 0.0)
        c.min_x, c.max_x = j["range"][0] - q0, j["range"][1] - q0
        c.use_limit_y = True
        c.min_y = c.max_y = 0.0
        c.use_limit_z = True
        c.min_z = c.max_z = 0.0
    # check: bone X axis and head match the MuJoCo rest axis and anchor
    worst = 0.0
    for jn in order:
        bm = arm.data.bones[jn].matrix_local
        ax = Vector((bm[0][0], bm[1][0], bm[2][0]))
        worst = max(worst, (ax - Vector(joints[jn]["rest_axis"])).length,
                    (bm.translation - Vector(joints[jn]["rest_anchor"])).length)

    def parent_to(obj, bone_name, M_world):
        obj.parent = arm
        obj.parent_type = "BONE"
        obj.parent_bone = bone_name
        bone = arm.data.bones[bone_name]
        pw = arm.matrix_world @ bone.matrix_local @ Matrix.Translation((0, bone.length, 0))
        obj.matrix_parent_inverse = Matrix.Identity(4)
        obj.matrix_basis = pw.inverted() @ M_world

    mats = {}
    geoms, skipped = [], []
    for g in desc["geoms"]:
        me = geom_mesh(g)
        if me is None:
            skipped.append(g["name"])
            continue
        if materials == "rgba":
            rgba = tuple(round(float(x), 3) for x in g.get("rgba", (0.62, 0.62, 0.62, 1.0)))
            if rgba not in mats:
                mats[rgba] = material("mujoco_rgba_%d" % len(mats), rgba)
            me.materials.append(mats[rgba])
        ob = bpy.data.objects.new(g["name"], me)
        col.objects.link(ob)
        parent_to(ob, attach[g["body"]], frame_matrix(g["pos"], g["quat"]))
        ob["mujoco_geom"] = g["name"]
        ob["mujoco_body"] = g["body"]
        geoms.append(ob)
    for s in desc["sites"]:
        em = bpy.data.objects.new(s["name"] + "_site", None)
        em.empty_display_type = "SPHERE"
        em.empty_display_size = 0.02
        col.objects.link(em)
        parent_to(em, attach[s["body"]], frame_matrix(s["pos"], s["quat"]))
        em["mujoco_site"] = s["name"]
    arm["mujoco_hinges"] = json.dumps(order)
    arm["mujoco_qposadr"] = json.dumps({j["name"]: j["qposadr"] for j in desc["joints"]})
    arm["mujoco_nq"] = desc["nq"]
    arm["mujoco_qpos0"] = json.dumps({j["name"]: float(j.get("qpos0") or 0.0) for j in desc["joints"]
                                      if j["type"] == "hinge"})
    arm["mujoco_source"] = desc.get("source", "")
    arm["rig_axis_check_m"] = worst
    arm.data.display_type = "STICK"
    return arm, dict(bones=len(order) + 1, geoms=len(geoms), skipped_geoms=skipped, axis_anchor_check=worst,
                     materials=materials)


@bridge.exit_nonzero_on_error
def main():
    a = script_args()
    with open(a[0], encoding="utf-8") as f:
        desc = json.load(f)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    arm, info = build_rig(desc)
    print("rig", json.dumps(info))
    if len(a) > 1:
        bpy.ops.wm.save_as_mainfile(filepath=a[1])


if __name__ == "__main__":
    main()
