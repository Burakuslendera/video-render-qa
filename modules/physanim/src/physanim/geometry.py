"""Small 2-D/3-D helpers: convex hull, signed point-polygon distance, extreme points of MuJoCo geoms."""
from __future__ import annotations

import mujoco
import numpy as np


def convex_hull(pts) -> list[np.ndarray]:
    """Counter-clockwise convex hull of 2-D points (monotone chain)."""
    pts = sorted(set(map(tuple, np.round(np.asarray(pts, float), 6))))
    if len(pts) <= 2:
        return [np.array(p) for p in pts]

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lo, up = [], []
    for p in pts:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], p) <= 0:
            lo.pop()
        lo.append(p)
    for p in reversed(pts):
        while len(up) >= 2 and cross(up[-2], up[-1], p) <= 0:
            up.pop()
        up.append(p)
    return [np.array(p) for p in lo[:-1] + up[:-1]]


def point_poly_dist(p, poly) -> float:
    """Signed distance of p to a counter-clockwise convex polygon (negative inside)."""
    p = np.asarray(p, float)
    if not poly:
        return float("inf")
    if len(poly) < 3:
        return float(min(np.linalg.norm(p - q) for q in poly))
    inside = True
    best = float("inf")
    for a, b in zip(poly, poly[1:] + poly[:1]):
        e = b - a
        t = np.clip((p - a) @ e / (e @ e), 0, 1)
        best = min(best, float(np.linalg.norm(p - (a + t * e))))
        if e[0] * (p[1] - a[1]) - e[1] * (p[0] - a[0]) < 0:
            inside = False
    return -best if inside else best


_XY = np.array([(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, -1)], float)


def geom_extreme_points(m: mujoco.MjModel, d: mujoco.MjData, g: int) -> np.ndarray:
    """World points that bound the geom's footprint and lowest point (after mj_kinematics).

    Exact for spheres, capsules and boxes; cylinders use 8 rim points, ellipsoids their 6 axis points, other
    types (meshes) the bounding sphere radius around the centre."""
    t = int(m.geom_type[g])
    c = d.geom_xpos[g]
    R = d.geom_xmat[g].reshape(3, 3)
    s = m.geom_size[g]
    G = mujoco.mjtGeom
    if t == G.mjGEOM_SPHERE:
        return c + s[0] * _XY
    if t == G.mjGEOM_CAPSULE:
        ends = [c + R[:, 2] * s[1], c - R[:, 2] * s[1]]
        return np.vstack([e + s[0] * _XY for e in ends])
    if t == G.mjGEOM_BOX:
        corners = np.array([(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float) * s[:3]
        return c + corners @ R.T
    if t == G.mjGEOM_CYLINDER:
        ang = np.linspace(0, 2 * np.pi, 8, endpoint=False)
        rim = np.stack([np.cos(ang), np.sin(ang), np.zeros_like(ang)], 1) * s[0]
        return np.vstack([c + (rim + (0, 0, z)) @ R.T for z in (-s[1], s[1])])
    if t == G.mjGEOM_ELLIPSOID:
        axes = np.vstack([np.diag(s[:3]), -np.diag(s[:3])])
        return c + axes @ R.T
    r = float(m.geom_rbound[g])
    return c + r * _XY
