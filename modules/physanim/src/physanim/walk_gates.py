"""Walk gates WK01 - WK03 (package F4h): stance foot slide, no flight phase, loop over a full stride pair.

NumPy only (no MuJoCo, no Blender). Rules, thresholds and reasons: ``docs/WALK_GATES.md`` (pre-registered
before the first measurement). Every function returns one ``gate-result/1`` gate row; :func:`check_walk`
wraps rows into a document. A value that cannot be measured is ``NOTM``, never ``PASS``.
"""
from __future__ import annotations

import math
import numbers

import numpy as np

SCHEMA = "gate-result/1"
TOOL = "physanim.walk"
TOOL_VERSION = "0.1.0"
PASS, FAIL, WARN, SKIP, NOTM = "PASS", "FAIL", "WARN", "SKIP", "NOTM"

# WK01 (pre-registered, docs/WALK_GATES.md)
# threshold-source: S (provisional, agent-set 2026-12-06, pending owner label; pre-registered WK01/WK03 stance foot slide WARN gate, docs/WALK_GATES.md)
SLIDE_WARN_MM = 2.0
# threshold-source: S (provisional, agent-set 2026-12-06, pending owner label; pre-registered WK01/WK03 stance foot slide FAIL gate, docs/WALK_GATES.md)
SLIDE_FAIL_MM = 10.0
# threshold-source: M (minimum 2 samples required to define a pairwise horizontal run diameter in WK01)
MIN_RUN_SAMPLES = 2
# threshold-source: S (provisional, agent-set 2026-12-06, pending owner label; pre-registered WK01 Amendment 2 brief stance-flag dropout bridge, docs/WALK_GATES.md)
DROPOUT_S = 0.1            # Amendment 2: a False gap this short between two stance runs of one foot is bridged
# WK03 (the compute_loop defaults of motion_archive.reuse, issue #79)
# threshold-source: S (provisional, agent-set 2026-12-06, pending owner label; WK03 loop lateral/height tolerance from motion_archive.reuse issue #79, docs/WALK_GATES.md)
LOOP_POS_TOL_M = 0.05
# threshold-source: S (provisional, agent-set 2026-12-06, pending owner label; WK03 loop root-yaw tolerance from motion_archive.reuse issue #79, docs/WALK_GATES.md)
LOOP_ROT_TOL_RAD = 0.1
# threshold-source: S (provisional, agent-set 2026-12-06, pending owner label; WK03 loop hinge-angle tolerance from motion_archive.reuse issue #79, docs/WALK_GATES.md)
LOOP_HINGE_TOL_RAD = 0.1


def gate(gid, name, status, value=None, threshold=None, lesson=None, detail=None) -> dict:
    return {"id": gid, "name": name, "status": status, "value": value, "threshold": threshold, "lesson": lesson,
            "detail": dict(detail) if detail else {}}


def overall(doc) -> str:
    """FAIL > NOTM > WARN > PASS; SKIP / INFO do not count; nothing counted is NOTM (as ``render_qa.gates``)."""
    st = [g.get("status") for g in doc.get("gates", [])]
    if FAIL in st:
        return FAIL
    if NOTM in st or not any(s in (PASS, WARN) for s in st):
        return NOTM
    return WARN if WARN in st else PASS


def _notm(gid, name, threshold, why, lesson=None):
    return gate(gid, name, NOTM, None, threshold, lesson, {"not_measured": why})


def _flags_problem(flags, min_feet=1):
    """None when ``flags`` is a (n >= 1, F >= min_feet) boolean array, else the reason."""
    if flags is None:
        return "no stance flags"
    a = np.asarray(flags)
    if a.dtype != np.bool_:
        return f"stance flags are not boolean (dtype {a.dtype})"
    if a.ndim != 2 or a.shape[0] < 1 or a.shape[1] < min_feet:
        return f"stance flags need shape (n >= 1, feet >= {min_feet}), got {a.shape}"
    return None


def _fps_problem(fps):
    if isinstance(fps, (bool, np.bool_)) or not isinstance(fps, numbers.Real) or not math.isfinite(float(fps)) or fps <= 0:
        return f"fps must be a positive finite number, got {fps!r}"
    return None


def stance_runs(col) -> list[tuple[int, int]]:
    """Maximal runs of True in a 1-D boolean array as [(start, stop_exclusive)]."""
    c = np.asarray(col, dtype=np.int8)
    e = np.diff(np.concatenate([[0], c, [0]]))
    return list(zip(np.flatnonzero(e == 1).tolist(), np.flatnonzero(e == -1).tolist()))


def bridge_dropouts(col, max_gap: int) -> np.ndarray:
    """Copy of a boolean column with every False gap of at most ``max_gap`` samples between two True samples set True."""
    out = np.array(col, bool)
    runs = stance_runs(out)
    for (a0, b0), (a1, b1) in zip(runs, runs[1:]):
        if a1 - b0 <= max_gap:
            out[b0:a1] = True
    return out


def _diameter(p: np.ndarray) -> float:
    """Largest pairwise distance of the rows of ``p`` (m x 2), computed in row chunks."""
    best = 0.0
    for s in range(0, len(p), 256):
        d = np.linalg.norm(p[s:s + 256, None, :] - p[None, :, :], axis=2)
        best = max(best, float(d.max()))
    return best


def wk01_stance_slide(pos, flags, fps, warn_mm=SLIDE_WARN_MM, fail_mm=SLIDE_FAIL_MM) -> dict:
    """WK01: largest horizontal diameter (mm) of a foot's contact point over one stance run.

    ``pos`` (n, F, 3) metres, the contact point of each foot; ``flags`` (n, F) bool stance."""
    gid, name = "WK01", "stance foot slide (run diameter)"
    thr = f"<= {warn_mm:g} mm PASS, <= {fail_mm:g} mm WARN, else FAIL"
    why = _flags_problem(flags) or _fps_problem(fps)
    if why:
        return _notm(gid, name, thr, why, "footskate")
    flags = np.asarray(flags)
    try:
        pos = np.asarray(pos, dtype=float)
    except (TypeError, ValueError):
        return _notm(gid, name, thr, "positions are not numeric", "footskate")
    n, nf = flags.shape
    if pos.ndim != 3 or pos.shape[0] != n or pos.shape[1] != nf or pos.shape[2] < 2:
        return _notm(gid, name, thr, f"positions need shape ({n}, {nf}, >= 2), got {pos.shape}", "footskate")
    total = compared = edge_cut = 0
    max_gap = int(math.floor(DROPOUT_S * float(fps) + 1e-9))
    bridged = 0
    gaps = []
    worst = None                                   # (diameter_mm, foot, start, stop)
    per_foot = []
    for f in range(nf):
        col = bridge_dropouts(flags[:, f], max_gap)
        bridged += int(col.sum() - flags[:, f].sum())
        runs = stance_runs(col)
        fmax = None
        for s, e in runs:
            if e - s < MIN_RUN_SAMPLES and (s == 0 or e == n):
                edge_cut += 1                      # a stance cut by the clip edge to one sample: no extent
                continue
            total += 1
            if e - s < MIN_RUN_SAMPLES:
                gaps.append(f"foot {f}: run {s}..{e - 1} has {e - s} sample (needs {MIN_RUN_SAMPLES})")
                continue
            p = pos[s:e, f, :2]
            if not np.all(np.isfinite(pos[s:e, f, :])):
                gaps.append(f"foot {f}: run {s}..{e - 1} has a non-finite position")
                continue
            d = round(_diameter(p) * 1000.0, 9)
            compared += 1
            fmax = d if fmax is None else max(fmax, d)
            if worst is None or d > worst[0]:
                worst = (d, f, s, e - 1)
        per_foot.append(fmax)
        if fmax is None:
            gaps.append(f"foot {f}: no stance run of at least {MIN_RUN_SAMPLES} samples")
    detail = {"coverage": {"total": total, "compared": compared}, "per_foot_max_mm": per_foot,
              "edge_cut_runs": edge_cut, "bridged_samples": bridged, "dropout_s": DROPOUT_S, "warn_mm": warn_mm, "fail_mm": fail_mm}
    if worst is not None:
        detail["worst"] = {"foot": worst[1], "first_sample": worst[2], "last_sample": worst[3],
                           "t_first_s": worst[2] / fps}
    if gaps:
        detail["not_measured"] = gaps[:20]
    val = None if worst is None else worst[0]
    if val is not None and val > fail_mm:
        st = FAIL
    elif gaps or compared == 0:
        st = NOTM
    elif val > warn_mm:
        st = WARN
    else:
        st = PASS
    return gate(gid, name, st, val, thr, "footskate", detail)


def wk02_no_flight(flags, fps) -> dict:
    """WK02: at every sample at least one foot is planted. Value = longest flight run in seconds."""
    gid, name = "WK02", "no flight phase (a foot is always planted)"
    thr = "0 samples without a planted foot"
    why = _flags_problem(flags, min_feet=2) or _fps_problem(fps)
    if why is None and np.asarray(flags).shape[1] != 2:
        why = f"stance flags need exactly 2 feet, got {np.asarray(flags).shape[1]}"
    if why:
        return _notm(gid, name, thr, why, "walk")
    flags = np.asarray(flags)
    air = ~flags.any(axis=1)
    runs = stance_runs(air)
    longest = max((e - s for s, e in runs), default=0)
    detail = {"samples": int(flags.shape[0]), "flight_samples": int(air.sum()), "flight_runs": len(runs)}
    if runs:
        s, e = max(runs, key=lambda r: r[1] - r[0])
        detail["longest_first_sample"] = s
        detail["longest_t_s"] = s / fps
    return gate(gid, name, FAIL if runs else PASS, longest / fps, thr, "walk", detail)


def _rising(col):
    c = np.asarray(col, bool)
    return np.flatnonzero(c[1:] & ~c[:-1]) + 1


def _to_heading_frame(v, yaw):
    """The horizontal vector ``v`` expressed in the frame that is rotated by ``yaw`` about the vertical axis."""
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([c * v[0] + s * v[1], -s * v[0] + c * v[1]])


def wk03_stride_loop(pos, flags, hinges, root_pos, root_yaw, i0, i1, stride_frames=None, pos_tol_m=LOOP_POS_TOL_M,
                     rot_tol_rad=LOOP_ROT_TOL_RAD, hinge_tol_rad=LOOP_HINGE_TOL_RAD, seam_warn_mm=SLIDE_WARN_MM,
                     seam_fail_mm=SLIDE_FAIL_MM, loop_placement=None) -> dict:
    """WK03: [i0, i1] closes a loop over a whole number of stride pairs (docs/WALK_GATES.md, Amendment 2).

    ``pos`` (n, 2, >= 2) contact points; ``flags`` (n, 2) bool, column 0 the first foot (right), column 1 the
    second (left); ``hinges`` (n, H) rad; ``root_pos`` (n, 3) m; ``root_yaw`` (n,) rad; ``stride_frames`` the
    producer's stride period in frames (the window must be exactly k times it). Without it the period is read from
    the touchdown spacing of the clip; with neither the gate is NOTM.

    ``loop_placement`` says how the loop is repeated: ``"translation"`` (the next cycle is the previous one moved by
    the root offset; the seam is the world offset of each planted foot), ``"rigid"`` (the next cycle is the previous
    one moved by the rigid motion that takes the root pose at i0 to the pose at i1; the seam is the offset in the
    root heading frame) or ``None`` (unknown: FAIL needs a jump under both, but a seam above the WARN threshold in
    either frame is at least WARN, because the seam then depends on how the loop is repeated)."""
    gid, name = "WK03", "loop closes over a full stride pair"
    thr = (f"same contact state, equal touchdown counts >= 1, window = k stride periods, lateral/height <= {pos_tol_m:g} m, "
           f"yaw <= {rot_tol_rad:g} rad, hinge <= {hinge_tol_rad:g} rad, planted-foot seam <= {seam_warn_mm:g} mm "
           f"(WARN <= {seam_fail_mm:g})")
    why = _flags_problem(flags, min_feet=2)
    if why is None and loop_placement not in (None, "translation", "rigid"):
        why = f"loop_placement must be 'translation', 'rigid' or None, got {loop_placement!r}"
    if why is None and np.asarray(flags).shape[1] != 2:
        why = f"stance flags need exactly 2 feet, got {np.asarray(flags).shape[1]}"
    if why:
        return _notm(gid, name, thr, why, "loop")
    flags = np.asarray(flags)
    n = flags.shape[0]
    try:
        pos = np.asarray(pos, dtype=float)
        hinges = np.asarray(hinges, dtype=float)
        root_pos = np.asarray(root_pos, dtype=float)
        root_yaw = np.asarray(root_yaw, dtype=float)
    except (TypeError, ValueError):
        return _notm(gid, name, thr, "pose arrays are not numeric", "loop")
    if pos.ndim != 3 or pos.shape[0] != n or pos.shape[1] != 2 or pos.shape[2] < 2:
        return _notm(gid, name, thr, f"positions need shape ({n}, 2, >= 2), got {pos.shape}", "loop")
    if hinges.ndim != 2 or hinges.shape[0] != n or hinges.shape[1] < 1:
        return _notm(gid, name, thr, f"hinges need shape ({n}, H >= 1), got {hinges.shape}", "loop")
    if root_pos.shape != (n, 3) or root_yaw.shape != (n,):
        return _notm(gid, name, thr, f"root_pos {root_pos.shape} / root_yaw {root_yaw.shape} do not match {n} samples", "loop")
    if isinstance(i0, (bool, np.bool_)) or isinstance(i1, (bool, np.bool_)) or not isinstance(i0, (int, np.integer)) \
            or not isinstance(i1, (int, np.integer)):
        return _notm(gid, name, thr, "loop indices must be integers", "loop")
    if not (0 <= i0 < i1 < n):
        return _notm(gid, name, thr, f"need 0 <= i0 < i1 < {n}, got {i0}, {i1}", "loop")
    if stride_frames is not None and (isinstance(stride_frames, (bool, np.bool_)) or not isinstance(stride_frames, (int, np.integer))
                                      or stride_frames < 1):
        return _notm(gid, name, thr, "stride_frames must be a positive integer", "loop")
    for nm, a in (("hinges", hinges[[i0, i1]]), ("root_pos", root_pos[[i0, i1]]), ("root_yaw", root_yaw[[i0, i1]])):
        if not np.all(np.isfinite(a)):
            return _notm(gid, name, thr, f"{nm} is not finite at a loop end", "loop")
    edges = [_rising(flags[:, f]) for f in range(2)]
    obs = None
    if all(len(e) >= 2 for e in edges):
        obs = float(np.mean(np.concatenate([np.diff(e) for e in edges])))
    if stride_frames is None and obs is None:
        return _notm(gid, name, thr, "no stride period: pass stride_frames or give a clip with two touchdowns of each foot", "loop")
    td = [int(np.sum(flags[i0 + 1:i1 + 1, f] & ~flags[i0:i1, f])) for f in range(2)]
    same_state = bool(np.array_equal(flags[i0], flags[i1]))
    L = int(i1 - i0)
    d = root_pos[i1, :2] - root_pos[i0, :2]
    h = float(root_yaw[i0])
    lateral = abs(float(-math.sin(h) * d[0] + math.cos(h) * d[1]))
    vertical = abs(float(root_pos[i1, 2] - root_pos[i0, 2]))
    yaw = abs((float(root_yaw[i1] - root_yaw[i0]) + math.pi) % (2 * math.pi) - math.pi)
    hinge = float(np.abs(hinges[i1] - hinges[i0]).max())
    seam, seam_world, seam_head = [], [], []
    gaps = []
    for f in range(2):
        if flags[i0, f] and flags[i1, f]:
            a, b = pos[i0, f, :2], pos[i1, f, :2]
            if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
                gaps.append(f"foot {f}: non-finite position at a loop end")
                continue
            # Two ways to repeat the cycle: translation only (world offset) or the rigid motion that takes the root
            # pose at i0 to the one at i1 (offset in the root's heading frame). Which one applies is
            # loop_placement; unknown keeps both (Amendment 3, note of round 2).
            seam_world.append(float(np.linalg.norm((b - a) - d)))
            oa = _to_heading_frame(a - root_pos[i0, :2], float(root_yaw[i0]))
            ob = _to_heading_frame(b - root_pos[i1, :2], float(root_yaw[i1]))
            seam_head.append(float(np.linalg.norm(ob - oa)))
    sw = max(seam_world) * 1000.0 if seam_world else None
    sh = max(seam_head) * 1000.0 if seam_head else None
    if seam_world:
        # the worst foot first, then the frame: one frame must hold for the whole cycle, never one per foot
        pick = sw if loop_placement == "translation" else sh if loop_placement == "rigid" else min(sw, sh)
        seam = [round(pick, 9)]
    if not seam and not gaps:
        gaps.append("no foot is planted at both loop ends: the seam cannot be measured")
    broken = []
    if not same_state:
        broken.append("contact state differs at the two ends")
    if td[0] != td[1] or td[0] < 1:
        broken.append(f"touchdowns {td[0]} / {td[1]}: not a whole number of stride pairs")
    if stride_frames is not None and L % int(stride_frames) != 0:
        broken.append(f"window {L} frames is not a whole number of stride periods ({int(stride_frames)} frames)")
    if obs is not None and abs(L - max(1, round(L / obs)) * obs) >= 1.0:
        broken.append(f"window {L} frames is not within 1 frame of a whole number of observed stride periods ({obs:.2f})")
    if lateral > pos_tol_m or vertical > pos_tol_m:
        broken.append("root lateral or height error above tolerance")
    if yaw > rot_tol_rad:
        broken.append("root yaw error above tolerance")
    if hinge > hinge_tol_rad:
        broken.append("hinge error above tolerance")
    seam_max = max(seam) if seam else None
    if seam_max is not None and seam_max > seam_fail_mm:
        broken.append(f"planted foot jumps {seam_max:.1f} mm across the seam")
    val = {"touchdowns": td, "lateral_m": lateral, "vertical_m": vertical, "yaw_rad": yaw, "hinge_rad": hinge,
           "seam_mm": seam_max}
    detail = {"i0": int(i0), "i1": int(i1), "same_contact_state": same_state, "broken": broken,
              "loop_placement": loop_placement,
              "seam_world_mm": round(max(seam_world) * 1000.0, 9) if seam_world else None,
              "seam_heading_mm": round(max(seam_head) * 1000.0, 9) if seam_head else None,
              "stride_frames": None if stride_frames is None else int(stride_frames), "observed_period": obs,
              "tolerances": {"pos_m": pos_tol_m, "rot_rad": rot_tol_rad, "hinge_rad": hinge_tol_rad,
                             "seam_warn_mm": seam_warn_mm, "seam_fail_mm": seam_fail_mm}}
    if gaps:
        detail["not_measured"] = gaps
    if broken:
        st = FAIL
    elif gaps:
        st = NOTM
    elif seam_max > seam_warn_mm:
        st = WARN
    elif loop_placement is None and round(max(sw, sh), 9) > seam_warn_mm:
        st = WARN
        detail["placement_unknown"] = (f"seam is {sw:.1f} mm in the world frame and {sh:.1f} mm in the heading frame: "
                                       "the seam depends on how the loop is repeated; pass loop_placement")
    else:
        st = PASS
    return gate(gid, name, st, val, thr, "loop", detail)


def check_walk(pos, flags, fps, hinges=None, root_pos=None, root_yaw=None, loop=None, stride_frames=None, inputs=None,
               loop_placement=None) -> dict:
    """One ``gate-result/1`` document with WK01, WK02 and (when ``loop=(i0, i1)`` is given) WK03.

    A requested loop whose pose arrays are missing is a NOTM WK03, never absent."""
    gates = [wk01_stance_slide(pos, flags, fps), wk02_no_flight(flags, fps)]
    if loop is not None:
        i0, i1 = loop
        gates.append(wk03_stride_loop(pos, flags, hinges, root_pos, root_yaw, i0, i1, stride_frames=stride_frames,
                                      loop_placement=loop_placement))
    return {"schema": SCHEMA, "tool": TOOL, "tool_version": TOOL_VERSION, "inputs": dict(inputs or {}),
            "gates": gates}
