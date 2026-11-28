"""Key a clip or a key table onto a fresh rig and save the clip .blend (run inside Blender 5.x).

Input is either

* a clip ``<name>.npz`` (the physanim clip format; its ``<name>.json`` is read when present), or
* a key table ``<name>.json``: ``{"name", "fps", "qpos": [[nq floats] * N], "contact_frame" (or null),
  "foot_contact_left", "foot_contact_right", "markers": [{"frame", "name"}], "meta": {...}}``.

Every frame is keyed (frame index = clip frame, starting at 0): root location + quaternion and
``rotation_euler.x = q - qpos0`` of each hinge bone, LINEAR, in a Blender 5 layered action (slot -> layer -> keyframe
strip -> channelbag). Markers become timeline markers (plus ``contact`` at the contact frame); foot contact
flags, the contact frame and free-form metadata are custom properties of the rig object, so
``export_clip.py`` can write them back.

Usage: blender -b -P apply_clip.py -- <rig.json> <clip.npz | keys.json> <out.blend>
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy  # noqa: E402
import numpy as np  # noqa: E402

import build_rig  # noqa: E402


def keyed_action(obj, name, curves):
    """curves: list of (data_path, index, values[N]). Frames 0..N-1, LINEAR."""
    act = bpy.data.actions.new(name)
    slot = act.slots.new(id_type="OBJECT", name=obj.name)
    layer = act.layers.new("anim")
    strip = layer.strips.new(type="KEYFRAME")
    cb = strip.channelbag(slot, ensure=True)
    lin = bpy.types.Keyframe.bl_rna.properties["interpolation"].enum_items["LINEAR"].value
    for path, idx, vals in curves:
        fc = cb.fcurves.new(path, index=idx)
        n = len(vals)
        fc.keyframe_points.add(n)
        co = np.empty(2 * n, np.float32)
        co[0::2] = np.arange(n)
        co[1::2] = vals
        fc.keyframe_points.foreach_set("co", co)
        fc.keyframe_points.foreach_set("interpolation", [lin] * n)
        fc.update()
    if obj.animation_data is None:
        obj.animation_data_create()
    obj.animation_data.action = act
    obj.animation_data.action_slot = slot
    return act


def keys_from_clip(desc, path):
    """Turn a clip .npz into the key-table dict (qpos from root_pos, root_quat and q_<joint>)."""
    with np.load(path, allow_pickle=False) as z:
        clip = {k: z[k] for k in z.files}
    js = os.path.splitext(path)[0] + ".json"
    meta = {}
    if os.path.exists(js):
        with open(js, encoding="utf-8") as f:
            meta = json.load(f)
    n = len(clip["t"])
    if desc.get("qpos0"):
        q0 = np.array(desc["qpos0"], float)
    else:
        q0 = np.zeros(desc["nq"])
        for j in desc["joints"]:
            if j["type"] == "hinge":
                q0[j["qposadr"]] = float(j.get("qpos0") or 0.0)
    q0[3:7] = (1.0, 0.0, 0.0, 0.0)
    Q = np.tile(q0, (n, 1))             # joints missing from the clip keep their rest value
    Q[:, 0:3] = clip["root_pos"]
    Q[:, 3:7] = clip["root_quat"]
    for j in desc["joints"]:
        if j["type"] == "hinge" and ("q_" + j["name"]) in clip:
            Q[:, j["qposadr"]] = clip["q_" + j["name"]]
    cf = int(clip["contact_frame"])
    return dict(name=meta.get("name") or os.path.splitext(os.path.basename(path))[0], fps=float(clip["fps"]),
                qpos=Q.tolist(), contact_frame=None if cf < 0 else cf,
                foot_contact_left=clip["foot_contact_left"].astype(bool).tolist(),
                foot_contact_right=clip["foot_contact_right"].astype(bool).tolist(),
                markers=meta.get("markers", []), meta={k: v for k, v in meta.items() if k == "site"})


def apply(desc, keys, name=None):
    arm, info = build_rig.build(desc)
    Q = np.asarray(keys["qpos"], float)
    N = len(Q)
    qa = {j["name"]: j["qposadr"] for j in desc["joints"]}
    rest = json.loads(arm["mujoco_qpos0"])
    quat = Q[:, 3:7].copy()
    for i in range(1, N):                     # keep the quaternion on one hemisphere
        if quat[i] @ quat[i - 1] < 0:
            quat[i] = -quat[i]
    curves = [('pose.bones["root"].location', k, Q[:, k]) for k in range(3)]
    curves += [('pose.bones["root"].rotation_quaternion', k, quat[:, k]) for k in range(4)]
    for jn in json.loads(arm["mujoco_hinges"]):
        curves.append((f'pose.bones["{jn}"].rotation_euler', 0, Q[:, qa[jn]] - rest[jn]))   # bone = q - qpos0
    clip_name = name or keys.get("name", "clip")
    keyed_action(arm, clip_name, curves)
    sc = bpy.context.scene
    fps = float(keys["fps"])
    sc.render.fps = int(round(fps))
    sc.render.fps_base = sc.render.fps / fps
    sc.frame_start = 0
    sc.frame_end = N - 1
    for mk in keys.get("markers", []):
        sc.timeline_markers.new(mk["name"], frame=int(mk["frame"]))
    cf = keys.get("contact_frame")
    if cf is not None:
        sc.timeline_markers.new("contact", frame=int(cf))
    arm["clip_name"] = clip_name
    arm["clip_meta"] = json.dumps(keys.get("meta", {}))
    arm["contact_frame"] = -1 if cf is None else int(cf)
    arm["foot_contact_right"] = [int(v) for v in keys.get("foot_contact_right", [0] * N)]
    arm["foot_contact_left"] = [int(v) for v in keys.get("foot_contact_left", [0] * N)]
    return arm, info


def main():
    a = build_rig.script_args()
    with open(a[0], encoding="utf-8") as f:
        desc = json.load(f)
    if a[1].endswith(".npz"):
        keys = keys_from_clip(desc, a[1])
    else:
        with open(a[1], encoding="utf-8") as f:
            keys = json.load(f)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    arm, info = apply(desc, keys)
    print("applied", keys.get("name"), json.dumps(info), "frames", len(keys["qpos"]))
    bpy.ops.wm.save_as_mainfile(filepath=a[2])


if __name__ == "__main__":
    main()
