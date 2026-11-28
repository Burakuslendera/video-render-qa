"""Export the animation on a physanim rig to a clip ``<name>.npz`` + ``<name>.json`` (run inside Blender 5.x).

Arrays (see docs/CLIP_FORMAT.md): ``fps``, ``t``, ``root_pos``, ``root_quat`` (wxyz), ``q_<joint>`` for every
hinge bone, ``contact_frame`` (rig property, -1 if none), ``site_pos`` (contact site at the contact frame,
root-local; NaN if none), ``foot_contact_left/right`` (rig properties; all False if missing). Extras: ``qpos``
(N x nq, MuJoCo order), ``site_world`` (N x 3, contact site per frame), ``joint_names``.

Values are read from the pose at each frame of the scene range ``frame_start..frame_end``; clip frame 0 is
``frame_start``, and the contact frame, foot flags and markers (stored per Blender frame) are shifted to it.
Flags the rig does not have for a frame are False (counted in ``foot_contact_padded``); a contact frame or a
marker outside the range is dropped (``contact_frame_outside_range``). A hinge value is the bone angle plus the
joint's rest value (``qpos0``, stored on the rig by build_rig.py). A hinge value outside its MuJoCo range is
clamped and counted in ``clamped_samples`` (the Limit Rotation constraint shows the clamped pose in Blender
too). The contact site is the empty whose ``mujoco_site`` property equals ``--site`` (default: the rig's
``clip_meta.site``); without a site, ``site_world`` is left out and ``site_pos`` is NaN.

Usage: blender -b <clip.blend> -P export_clip.py -- <out_dir> [clip_name] [--site NAME]
"""
import json
import os
import sys

import bpy
import numpy as np
from mathutils import Quaternion, Vector


def script_args():
    return sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []


def export(out_dir, name=None, site=None):
    sc = bpy.context.scene
    arm = next(o for o in sc.objects if o.type == "ARMATURE" and "mujoco_hinges" in o)
    clip_meta = json.loads(arm.get("clip_meta", "{}") or "{}")
    site = site or clip_meta.get("site")
    site_obj = next((o for o in sc.objects if site and o.get("mujoco_site") == site), None)
    if site and site_obj is None:
        raise RuntimeError(f"export_clip: no empty with mujoco_site = {site!r} on the rig")
    hinges = json.loads(arm["mujoco_hinges"])
    qa = json.loads(arm["mujoco_qposadr"])
    nq = int(arm["mujoco_nq"])
    rest = json.loads(arm.get("mujoco_qpos0", "{}") or "{}")      # joint value = bone angle + qpos0
    name = name or arm.get("clip_name", "clip")
    f0, f1 = sc.frame_start, sc.frame_end
    N = f1 - f0 + 1
    fps = sc.render.fps / sc.render.fps_base
    root_pos = np.zeros((N, 3))
    root_quat = np.zeros((N, 4))
    q = {j: np.zeros(N) for j in hinges}
    site_w = np.zeros((N, 3))
    clamped = {}
    ranges = {}
    for jn in hinges:
        c = arm.pose.bones[jn].constraints["mujoco_range"]
        r0 = float(rest.get(jn, 0.0))
        ranges[jn] = (c.min_x + r0, c.max_x + r0)
    for i in range(N):
        sc.frame_set(f0 + i)
        pr = arm.pose.bones["root"]
        root_pos[i] = pr.location
        root_quat[i] = pr.rotation_quaternion.normalized()
        for jn in hinges:
            v = arm.pose.bones[jn].rotation_euler.x + float(rest.get(jn, 0.0))
            lo, hi = ranges[jn]
            if v < lo - 1e-6 or v > hi + 1e-6:
                clamped[jn] = clamped.get(jn, 0) + 1
                v = min(max(v, lo), hi)
            q[jn][i] = v
        if site_obj is not None:
            site_w[i] = site_obj.matrix_world.translation
    # rig properties (contact frame, foot flags) and markers use Blender frame numbers; the clip starts at f0
    cf_scene = int(arm.get("contact_frame", -1))
    cf = cf_scene - f0 if cf_scene >= 0 and f0 <= cf_scene <= f1 else -1
    if cf >= 0 and site_obj is not None:
        R = Quaternion(root_quat[cf]).to_matrix()
        fsp = np.array(R.transposed() @ (Vector(site_w[cf]) - Vector(root_pos[cf])))
    else:
        fsp = np.full(3, np.nan)
    qpos = np.zeros((N, nq))
    qpos[:, 0:3] = root_pos
    qpos[:, 3:7] = root_quat
    for jn in hinges:
        qpos[:, qa[jn]] = q[jn]

    padded = {}

    def flags(key):
        """Foot flags of the scene range [f0, f1] from the rig's per-Blender-frame list; frames the list does not
        cover are False and counted in foot_contact_padded (entries outside the range are ignored)."""
        v = np.array(arm[key], bool) if key in arm else np.zeros(0, bool)
        out = np.zeros(N, bool)
        frames = np.arange(f0, f0 + N)
        have = (frames >= 0) & (frames < len(v))
        out[have] = v[frames[have]]
        if (~have).any():
            padded[key] = int((~have).sum())
        return out
    fl, fr = flags("foot_contact_left"), flags("foot_contact_right")
    arrays = dict(fps=np.float64(fps), t=np.arange(N) / fps, root_pos=root_pos, root_quat=root_quat,
                  contact_frame=np.int64(cf), site_pos=fsp, foot_contact_left=fl, foot_contact_right=fr,
                  qpos=qpos, joint_names=np.array(hinges))
    if site_obj is not None:
        arrays["site_world"] = site_w
    for jn in hinges:
        arrays[f"q_{jn}"] = q[jn]
    os.makedirs(out_dir, exist_ok=True)
    np.savez(os.path.join(out_dir, f"{name}.npz"), **dict(sorted(arrays.items())))
    markers = sorted(((m.frame - f0, m.name) for m in sc.timeline_markers if f0 <= m.frame <= f1))
    meta = dict(format="physanim-clip", rev=1, name=name, fps=fps, frames=N, duration_s=(N - 1) / fps,
                contact_frame=cf, scene_frame_start=f0,
                contact_frame_outside_range=bool(cf_scene >= 0 and cf < 0),
                site=site if site_obj is not None else None,
                site_pos_root_local=None if cf < 0 or site_obj is None else [round(float(x), 6) for x in fsp],
                root="free root joint qpos: root_pos m, root_quat wxyz",
                joints={jn: dict(qposadr=qa[jn], range_rad=[round(ranges[jn][0], 6), round(ranges[jn][1], 6)])
                        for jn in hinges},
                foot_contact_frames=dict(left=int(fl.sum()), right=int(fr.sum())),
                markers=[dict(frame=int(f), name=n) for f, n in markers],
                clamped_samples=clamped, foot_contact_padded=padded, rig_source=arm.get("mujoco_source", ""),
                exporter="physanim blender/export_clip.py", meta=clip_meta)
    with open(os.path.join(out_dir, f"{name}.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(meta, f, indent=1, sort_keys=True)
    return meta


def main():
    a = script_args()
    site = None
    if "--site" in a:
        i = a.index("--site")
        site = a[i + 1]
        a = a[:i] + a[i + 2:]
    m = export(a[0], a[1] if len(a) > 1 else None, site)
    print("exported", m["name"], m["frames"], "frames, contact", m["contact_frame"], "clamped",
          json.dumps(m["clamped_samples"]))


if __name__ == "__main__":
    main()
