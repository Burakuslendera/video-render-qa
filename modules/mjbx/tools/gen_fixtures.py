"""Write the committed `.npz` fixtures of `mjbx-io` with NumPy and the physanim clip writer.

The files are produced by the tools the format came from, not by mjbx, so the reader is tested against
real producer output: `np.savez` (stored, zip64 extras), `np.savez_compressed` (deflate) and
`physanim.clip.save_clip` (rev 1 sidecar). Run with `python -I` in an environment that has NumPy:

    python -I modules/mjbx/tools/gen_fixtures.py

The fixtures are committed; regenerate only with a reason (zip time stamps make the bytes differ).
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "crates", "mjbx-io", "tests", "fixtures")
sys.path.insert(0, os.path.join(HERE, "..", "..", "physanim", "src"))

from physanim import clip as pclip  # noqa: E402

N = 12
FPS = 30.0
JOINTS = ["elbow", "hip", "knee"]


def build():
    # a rotation about z that passes through q and -q: rev 1 allows the sign to change between frames
    ang = np.linspace(0.0, 2.6, N)
    quat = np.stack([np.cos(ang / 2), np.zeros(N), np.zeros(N), np.sin(ang / 2)], axis=1)
    quat[3::4] *= -1.0
    pos = np.stack([0.02 * np.arange(N), -0.01 * np.arange(N), 0.9 + 0.001 * np.arange(N)], axis=1)
    joints = {n: 0.1 * (k + 1) * np.linspace(0, 1, N) for k, n in enumerate(JOINTS)}
    c = N // 2
    site_pos = np.array([0.1, 0.2, 0.3])
    rot = pclip.quat_to_mat(quat[c])
    site_world = pos.copy()
    site_world[c] = pos[c] + rot @ site_pos
    qpos = np.concatenate([pos, quat, np.stack([joints[n] for n in JOINTS], axis=1)], axis=1)
    return pclip.make_clip(
        FPS, pos, quat, joints,
        foot_contact_left=np.arange(N) % 4 < 2, foot_contact_right=np.arange(N) % 4 >= 2,
        contact_frame=c, site_pos=site_pos,
        qpos=qpos, site_world=site_world, joint_names=np.array(JOINTS),
    )


def main():
    os.makedirs(OUT, exist_ok=True)
    clip = build()
    pclip.save_clip(os.path.join(OUT, "rev1_physanim.npz"), clip, {"site": "tip", "note": "fixture written by physanim.clip.save_clip"})
    arrays = pclip.arrays_of(clip)
    np.savez_compressed(os.path.join(OUT, "rev1_compressed.npz"), **dict(sorted(arrays.items())))
    np.savez(os.path.join(OUT, "object_array.npz"), good=np.arange(3.0), bad=np.array([{"a": 1}], dtype=object))
    print("wrote", sorted(os.listdir(OUT)))


if __name__ == "__main__":
    main()
