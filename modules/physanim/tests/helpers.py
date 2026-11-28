import mujoco
import numpy as np

from physanim.model import clip_from_qpos, layout


def pose_table(m, n, **joints):
    """n frames of qpos0 with the given hinge angles (scalars or arrays of length n)."""
    lay = layout(m)
    Q = np.tile(np.array(m.qpos0, float), (n, 1))
    for name, v in joints.items():
        Q[:, lay.qposadr[name]] = v
    return Q


def lowest_sole(m, q):
    from physanim.geometry import geom_extreme_points
    d = mujoco.MjData(m)
    d.qpos[:] = q
    mujoco.mj_kinematics(m, d)
    return min(geom_extreme_points(m, d, m.geom(g).id)[:, 2].min() for g in ("sole_r", "sole_l"))


def grounded(m, Q):
    """Shift the root height of every frame so the lowest sole point is on the floor."""
    Q = Q.copy()
    for k in range(len(Q)):
        Q[k, 2] -= lowest_sole(m, Q[k])
    return Q


def clip(m, Q, fps=30.0, left=True, right=True, **kw):
    n = len(Q)
    return clip_from_qpos(m, Q, fps, foot_contact_left=np.full(n, left), foot_contact_right=np.full(n, right), **kw)
