"""``preview``: 1 to 5 candidates on one numbered, same-camera grid video (AR34, AR36).

The batch rule (K13): ONE Blender process renders every cell (``render_preview.py``, Workbench, no materials, one
flat colour per object), under ONE lock acquisition when a GPU lock is configured (the lock is opt-in: nothing is
configured, nothing is taken), and ONE ffmpeg pass builds the grid (``xstack`` + ``drawtext``). Every cell goes
through the same export path as ``export --blender`` (``exportcmd._prepare_character``, ``archive_export``'s
measurements, ``exportcmd.evaluate``): there is no second exporter. A candidate whose export gates FAIL or are not
measured is not shown unless ``show_failed``; it is reported, never silently replaced, and the list is never padded.

The grid video does not enter the archive (it lives in the git-ignored ``archive/.pending/previews`` folder by
default). The ``preview`` event records what was shown: the candidates in cell order, the sha256 of the grid, the
camera profile hash, the per-cell display offsets (repr strings), the per-cell export receipts and the render receipt.
"""
from __future__ import annotations

import contextlib
import json
import math
import os
import re
import secrets
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from render_qa import gates as rq_gates

from . import __version__, catalog, exportcmd, human, ids, workflow
from .archive import Archive
from .errors import EXIT_FAIL, EXIT_OK, GateFailure, IOFailure, LockTimeout, UsageError
from .store import replace_with_retry
from .timebase import Fps

TOOL = "motion-archive preview"
SCRIPT = "render_preview.py"
DEFAULT_CELL = (480, 270)
DEFAULT_FPS = "30/1"
BUILTIN_CAMERA = {"location": [0.0, -6.0, 1.4], "rotation_euler": [math.pi / 2 - 0.02, 0.0, 0.0], "lens": 35.0}
GATE_NAMES = {**exportcmd.GATE_NAMES, "AR34": "preview grid matches its event", "AR36": "no per-item GPU calls"}
EXPORT_GATES = ("AR20", "AR21", "AR22", "AR23", "AR24", "AR25", "AR26", "AR28", "AR29", "AR31")
MAX_FILTER_TEXT = 60


def _g(gid, status, value=None, threshold=None, detail=None):
    return rq_gates.make_gate(gid, GATE_NAMES[gid], status, value, threshold, None, detail)


# ---------------------------------------------------------------- configuration

def camera_profile(arc: Archive, name: str | None) -> tuple[str, dict]:
    """``(name, profile)`` from ``[preview.cameras.<name>]`` or the built-in ``front`` camera."""
    pv = arc.cfg.section("preview")
    nm = name or pv.get("default_camera", "front")
    cams = pv.get("cameras", {})
    if nm in cams:
        prof = cams[nm]
    elif nm == "front" and not cams:
        prof = BUILTIN_CAMERA
    else:
        raise UsageError("the camera profile is not defined in [preview.cameras]")
    if not (isinstance(prof, dict) and set(prof) <= {"location", "rotation_euler", "lens"}
            and all(k in prof for k in ("location", "rotation_euler", "lens"))):
        raise UsageError("a camera profile needs exactly location, rotation_euler and lens")
    for k in ("location", "rotation_euler"):
        v = prof[k]
        if not (isinstance(v, list) and len(v) == 3 and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v)):
            raise UsageError(f"camera {k} must be three numbers")
    if not isinstance(prof["lens"], (int, float)) or isinstance(prof["lens"], bool) or prof["lens"] <= 0:
        raise UsageError("camera lens must be a positive number")
    return nm, {"location": [float(x) for x in prof["location"]],
                "rotation_euler": [float(x) for x in prof["rotation_euler"]], "lens": float(prof["lens"])}


def camera_sha256(name: str, prof: dict) -> str:
    """Hash of the canonical JSON of the profile; decimals are repr strings (no floats in hashed JSON)."""
    doc = {"name": name, "location": [repr(float(x)) for x in prof["location"]],
           "rotation_euler": [repr(float(x)) for x in prof["rotation_euler"]], "lens": repr(float(prof["lens"]))}
    return ids.sha256_bytes(ids.canonical_json(doc))


def cell_size(arc: Archive) -> tuple[int, int]:
    c = arc.cfg.section("preview").get("cell", list(DEFAULT_CELL))
    if not (isinstance(c, list) and len(c) == 2 and all(isinstance(x, int) and not isinstance(x, bool) and 64 <= x <= 1920
                                                         and x % 2 == 0 for x in c)):
        raise UsageError("[preview] cell must be two even integers between 64 and 1920")
    return int(c[0]), int(c[1])


def layout_for(n: int) -> tuple[int, int]:
    """(columns, rows): one row up to 3 cells, 3 x 2 for 4 and 5 (the empty cell is black)."""
    if not 1 <= n <= 5:
        raise UsageError("a grid shows 1 to 5 cells")
    return (n, 1) if n <= 3 else (3, 2)


def xstack_layout(n: int) -> str:
    cols, _rows = layout_for(n)
    out = []
    for i in range(n):
        c, r = i % cols, i // cols
        x = "0" if c == 0 else "+".join(f"w{k}" for k in range(c))
        y = "0" if r == 0 else "+".join(f"h{k * cols}" for k in range(r))
        out.append(f"{x}_{y}")
    return "|".join(out)


# ---------------------------------------------------------------- result types

@dataclass
class Cell:
    id: str
    number: int
    label: str
    n_frames: int
    status: str                        # PASS / WARN / FAIL / NOTM
    gates: list = field(default_factory=list)
    receipt_sha256: str | None = None
    offset: tuple = ("0.0", "0.0")
    caption: list = field(default_factory=list)
    reason: str = ""


@dataclass
class PreviewResult:
    exit_code: int
    doc: dict
    event: dict | None = None
    grid: Path | None = None
    receipt: Path | None = None
    cells: list = field(default_factory=list)
    dropped: list = field(default_factory=list)
    blender_runs: int = 0
    lock_acquisitions: int = 0
    lock_mode: str = "off"
    ffmpeg_builds: int = 0
    ffmpeg_checks: int = 0
    notes: list = field(default_factory=list)


# ---------------------------------------------------------------- candidate selection

def pick_ids(arc: Archive, f: catalog.Fold, video: str, slot: str, refs: list | None, from_generate: bool) -> list:
    top = workflow.max_per_round(arc)
    if refs:
        out = []
        for r in refs:
            try:
                st = f.resolve(r)
            except catalog.AmbiguousRef:
                raise UsageError("a candidate reference matches several entries; use an id") from None
            if st is None:
                raise GateFailure("no such entry in the archive")
            out.append(st.id)
    elif from_generate:
        gens = workflow.effective_for(f, "generate", video, slot)
        if not gens:
            raise UsageError("no effective generate event for this video and slot")
        out = list(workflow.newest(gens)["shown"])
    else:
        cands = workflow.newest(workflow.effective_for(f, "candidates", video, slot))
        if cands is None:
            raise UsageError("no candidates event for this video and slot; run 'motion-archive candidates' first")
        out = list(cands["listed"])
    if len(set(out)) != len(out):
        raise UsageError("a candidate appears twice")
    if not out:
        raise UsageError("there is nothing to preview (0 candidates)")
    if len(out) > top:
        raise UsageError(f"a grid shows at most {top} candidates ([workflow] max_per_round); got {len(out)}")
    return out


# ---------------------------------------------------------------- run

def _worst(statuses):
    return exportcmd._worst(statuses)


def _caption(f: catalog.Fold, cid: str, video: str, slot: str, number: int, status: str, n_frames: int, fps: Fps) -> list:
    st = f.entries[cid]
    gtxt, _fails = workflow._gate_counts(st)
    prior = sorted({f.events[e]["video"] for e in st.selected_in if e in f.effective})
    verdict, elsewhere = workflow._suit_state(st, video, slot)
    secs = (n_frames * fps.den * 10 + fps.num // 2) // fps.num
    lines = [f"dur {secs // 10}.{secs % 10}s", f"gates {gtxt}", f"used: {len(prior)} video" + ("" if len(prior) == 1 else "s")]
    if verdict == "unsuitable" or elsewhere:
        lines.append(f"unsuitable here: {'yes' if verdict == 'unsuitable' else 'no'} / elsewhere: {elsewhere}")
    if status in ("FAIL", "NOTM"):
        lines.append(status)
    return lines


def _ffmpeg_version(ffmpeg: str) -> str:
    try:
        r = subprocess.run([ffmpeg, "-version"], capture_output=True, text=True, timeout=60)
        return (r.stdout.splitlines() or ["unknown"])[0][:80]
    except (OSError, subprocess.SubprocessError):
        return "unknown"


FONT_ENV = "MOTION_ARCHIVE_FONT"      # explicit font file; otherwise the fixed per-OS list below


def _font_candidates() -> list:
    if FONT_ENV in os.environ:
        return [os.environ[FONT_ENV]]                  # an explicit choice is the only candidate: no silent fallback
    if os.name == "nt":
        root = (os.environ.get("SystemRoot") or "/Windows").replace("\\", "/")
        return [f"{root}/Fonts/arial.ttf", f"{root}/Fonts/consola.ttf"]
    if os.uname().sysname == "Darwin":
        return ["/System/Library/Fonts/Supplemental/Arial.ttf"]
    return ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]


_FONT_SHA: dict = {}


def font_info() -> dict:
    """The font every drawn label uses: ``{"file": basename, "path": str, "sha256": hex}``. drawtext without an explicit
    font file makes ffmpeg scan every system font through fontconfig in each process (seconds per call, and a face
    that can differ from one machine to the next), so the file is always named. No font found is an error, never a
    fall back to fontconfig."""
    cands = _font_candidates()
    for c in cands:
        if Path(c).is_file():
            path = str(Path(c)).replace("\\", "/")
            if path not in _FONT_SHA:
                _FONT_SHA[path] = ids.sha256_file(Path(c))
            return {"file": Path(c).name, "path": path, "sha256": _FONT_SHA[path]}
    raise IOFailure("no font file for the drawn labels: looked for " + ", ".join(cands)
                    + f"; set {FONT_ENV} to a .ttf file")


def receipt_font() -> dict:
    """What a receipt says about the font: the file name and its sha256, never the path (receipts carry no path)."""
    i = font_info()
    return {"file": i["file"], "sha256": i["sha256"]}


def _fontfile_opt() -> str:
    """The ``fontfile=...`` option of a drawtext filter: the path with ``\\:`` for the drive colon, in single quotes."""
    path = font_info()["path"]
    if "'" in path or "\\" in path:
        raise IOFailure("the font path cannot be written into a filter: " + path)
    return "fontfile='" + path.replace(":", "\\:") + "'"


def build_grid(work: Path, cells: list, fps: Fps, cell: tuple, out_tmp: Path, ffmpeg: str, timeout: float = 600.0) -> None:
    """ONE ffmpeg pass: every cell is an image sequence; captions come from text files (no escaping problems);
    shorter candidates hold their last frame; a failed cell gets a red frame."""
    n = len(cells)
    longest = max(c.n_frames for c in cells)
    w, h = cell
    fo = _fontfile_opt()
    args = [ffmpeg, "-v", "error", "-nostdin", "-y"]
    chains = []
    for i, c in enumerate(cells):
        args += ["-framerate", f"{fps.num}/{fps.den}", "-i", f"{c.label}/frames/%05d.png"]
        (work / f"cap_num_{i}.txt").write_text(str(c.number), encoding="ascii", newline="\n")
        (work / f"cap_txt_{i}.txt").write_text("\n".join(c.caption), encoding="ascii", newline="\n")
        (work / f"cap_id_{i}.txt").write_text(human.motion_prefix(c.id), encoding="ascii", newline="\n")
        flt = [f"tpad=stop_mode=clone:stop={longest - c.n_frames}"]
        flt.append(f"drawtext={fo}:textfile=cap_num_{i}.txt:fontcolor=white:fontsize={max(24, h // 5)}:x=8:y=6:"
                   f"box=1:boxcolor=black@0.55:boxborderw=6")
        flt.append(f"drawtext={fo}:textfile=cap_txt_{i}.txt:fontcolor=white:fontsize={max(11, h // 17)}:x=8:y=h-th-8:"
                   f"box=1:boxcolor=black@0.6:boxborderw=4")
        flt.append(f"drawtext={fo}:textfile=cap_id_{i}.txt:fontcolor=white:fontsize={_id_fontsize(cell)}:x=w-tw-8:y=6:"
                   f"box=1:boxcolor=black@0.75:boxborderw=4")
        if c.status in ("FAIL", "NOTM"):
            flt.append(f"drawbox=x=0:y=0:w=iw:h=ih:color=red:t=6")
        chains.append(f"[{i}:v]" + ",".join(flt) + f"[v{i}]")
    if n == 1:
        graph = ";".join(chains) + ";[v0]null[out]"
    else:
        graph = ";".join(chains) + ";" + "".join(f"[v{i}]" for i in range(n)) + \
            f"xstack=inputs={n}:layout={xstack_layout(n)}:fill=black[out]"
    args += ["-filter_complex", graph, "-map", "[out]", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
             "-r", f"{fps.num}/{fps.den}", "-fflags", "+bitexact", "-flags:v", "+bitexact", "-map_metadata", "-1",
             "-movflags", "+faststart", str(out_tmp.name)]
    try:
        r = subprocess.run(args, cwd=str(work), capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError) as e:
        raise IOFailure(f"ffmpeg could not run ({type(e).__name__})") from None
    if r.returncode != 0 or not out_tmp.is_file():
        tail = exportcmd._clean("\n".join(x for x in r.stderr.splitlines() if "Fontconfig" not in x and x.strip())[-300:])
        raise IOFailure("ffmpeg failed to build the grid: " + tail)


def _id_fontsize(cell: tuple) -> int:
    return max(14, cell[1] // 15)


# ---------------------------------------------------------------- cell order (AR34)
#
# Every cell is fingerprinted from the candidate's OWN rendered frame (a 24 x 12 block average of a middle band of
# the picture, in the same grey scale that decoding the grid gives). The fingerprints are written into the receipt,
# which the preview event hashes. The finished grid is then decoded at the same frame of every cell: cell k must
# be closest to fingerprint k. A reversed or shuffled grid fails. Candidates whose fingerprints are too close to
# tell apart cannot be ordered by picture: those cells are reported as not measured (WARN), never as ordered.

FP_ROWS, FP_COLS = 12, 24
FP_SAMPLES = 5
ORDER_OWN_TOL = 14.0         # largest mean absolute difference (0-255) between a cell and its own fingerprint
ORDER_MIN_SEP = 0.10         # fingerprints closer than this (grey levels) cannot tell two cells apart
ORDER_RATIO = 2.0            # the nearest other fingerprint must be at least this many times farther than the own one


def fp_frames(n_frames: int) -> list:
    """0-based frames at which a cell is fingerprinted: spread over the candidate's own length, never in a held tail."""
    last = max(0, n_frames - 1)
    return [min(last, max(0, n_frames * k // (FP_SAMPLES + 1))) for k in range(1, FP_SAMPLES + 1)]


def fingerprintable(cell: tuple) -> bool:
    """True when a cell of this size has at least one pixel in every fingerprint block. A smaller cell would divide
    by a zero block size (``reduceat`` then also repeats a neighbour value): it is never fingerprinted, never a pass."""
    w, h = cell
    return int(h * 0.66) - int(h * 0.36) >= FP_ROWS and w >= FP_COLS


def fingerprint(gray) -> bytes:
    """Block-average fingerprint of the middle band of a grey picture (2-D uint8): clear of the number box at the
    top left and the caption at the bottom left."""
    gray = np.asarray(gray)
    h, w = gray.shape
    if not fingerprintable((w, h)):
        raise ValueError(f"a {w}x{h} cell is too small to fingerprint ({FP_ROWS}x{FP_COLS} blocks)")
    reg = gray[int(h * 0.36):int(h * 0.66)].astype(np.float64)
    ri = np.linspace(0, reg.shape[0], FP_ROWS + 1).astype(int)
    ci = np.linspace(0, w, FP_COLS + 1).astype(int)
    sums = np.add.reduceat(np.add.reduceat(reg, ri[:-1], axis=0), ci[:-1], axis=1)
    cnt = np.outer(np.diff(ri), np.diff(ci)).astype(np.float64)
    return np.clip(np.rint(sums / cnt), 0, 255).astype(np.uint8).tobytes()


def _fp_dist(a: bytes, b: bytes) -> float:
    return float(np.mean(np.abs(np.frombuffer(a, np.uint8).astype(np.int16) - np.frombuffer(b, np.uint8).astype(np.int16))))


def cell_fingerprint(frames_dir: Path, n_frames: int, size: tuple, ffmpeg: str) -> bytes:
    """The fingerprint of a candidate: its rendered frames at ``fp_frames`` joined."""
    return b"".join(png_fingerprint(frames_dir / f"{k + 1:05d}.png", size, ffmpeg) for k in fp_frames(n_frames))


def png_fingerprint(png: Path, size: tuple, ffmpeg: str) -> bytes:
    """Fingerprint of a rendered frame, converted the way the grid is (RGB to yuv420p to grey)."""
    w, h = size
    r = subprocess.run([ffmpeg, "-v", "error", "-nostdin", "-i", str(png), "-vf", "format=yuv420p,format=gray",
                        "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True, timeout=120)
    if r.returncode != 0 or len(r.stdout) != w * h:
        raise IOFailure("a rendered frame could not be fingerprinted")
    return fingerprint(np.frombuffer(r.stdout, np.uint8).reshape(h, w))


def measure_order(frames: dict, n: int, cell: tuple, fps_list: list, mids: list) -> dict:
    """``frames`` maps a 0-based grid frame number to the decoded grey grid frame (2-D); ``mids[i]`` lists the frames
    at which cell i was fingerprinted. Returns the order verdict. A cell is ``PASS`` when its content is clearly the
    nearest to its own fingerprint, ``FAIL`` when it is not (or far from it), and ``NOTM`` when the candidates look
    too alike to be told apart."""
    cols, _rows = layout_for(n)
    w, h = cell
    if not fingerprintable(cell):
        return {"status": "WARN", "cells": [], "message": f"the cell size {w}x{h} is too small to fingerprint: the order was not measured"}
    d = [[0.0] * n for _ in range(n)]
    for i in range(n):
        r_, c_ = divmod(i, cols)
        g = b"".join(fingerprint(frames[k][r_ * h:(r_ + 1) * h, c_ * w:(c_ + 1) * w]) for k in mids[i])
        for j in range(n):
            d[i][j] = _fp_dist(g, fps_list[j])
    cells = []
    for i in range(n):
        own = d[i][i]
        sep = min((_fp_dist(fps_list[i], fps_list[j]) for j in range(n) if j != i), default=None)
        near = min((d[i][j] for j in range(n) if j != i), default=None)
        if own > ORDER_OWN_TOL:
            st = "FAIL"
        elif near is None:
            st = "PASS"
        elif sep < ORDER_MIN_SEP:
            st = "NOTM"
        elif near <= own:
            st = "FAIL"
        elif near >= ORDER_RATIO * own:
            st = "PASS"
        else:
            st = "NOTM"
        cells.append({"cell": i + 1, "status": st, "own": round(own, 3),
                      "nearest_other": None if near is None else round(near, 3),
                      "separation": None if sep is None else round(sep, 3)})
    sts = [c["status"] for c in cells]
    return {"status": "FAIL" if "FAIL" in sts else ("WARN" if "NOTM" in sts else "PASS"), "cells": cells}


DIGIT_LEVEL = 180            # the drawn digit is white on a darkened box; the scene behind it never gets this bright
DIGIT_OWN_MAX = 0.6          # share of a template's digit pixels that may differ before the digit is not that digit


def _digit_box(cell: tuple) -> tuple:
    w, h = cell
    fs = max(24, h // 5)
    return min(w, int(fs * 1.1) + 24), min(h, int(fs * 1.5) + 20)


_TEMPLATES: dict = {}        # (kind, text, cell, ffmpeg) -> read-only mask; a template is a pure function of these


def _cached_template(key: tuple):
    m = _TEMPLATES.get(key)
    return m


def _remember_template(key: tuple, m):
    if m is not None:                                   # a failure is never remembered: the next call tries again
        m.setflags(write=False)
        _TEMPLATES[key] = m
    return m


def digit_template(number: int, cell: tuple, ffmpeg: str):
    """The number box of a cell as ``build_grid`` draws it, rendered alone on black (a boolean mask), or ``None``."""
    fo = _fontfile_opt()
    key = ("digit", str(number), tuple(cell), str(ffmpeg), fo)
    hit = _cached_template(key)
    if hit is not None:
        return hit
    w, h = cell
    fs = max(24, h // 5)
    flt = (f"drawtext={fo}:text={number}:fontcolor=white:fontsize={fs}:x=8:y=6:box=1:boxcolor=black@0.55:boxborderw=6,"
           "format=gray")
    try:
        r = subprocess.run([ffmpeg, "-v", "error", "-nostdin", "-f", "lavfi", "-i", f"color=c=black:s={w}x{h}:d=1,format=yuv420p",
                            "-vf", flt, "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                           capture_output=True, timeout=120)
    except (OSError, subprocess.SubprocessError):
        return None
    if r.returncode != 0 or len(r.stdout) != w * h:
        return None
    bw, bh = _digit_box(cell)
    m = np.frombuffer(r.stdout, np.uint8).reshape(h, w)[:bh, :bw] > DIGIT_LEVEL
    return _remember_template(key, m if m.sum() > 0 else None)


def measure_digits(first, n: int, cell: tuple, ffmpeg: str) -> dict:
    """The number drawn into cell k must be k. The digit of every cell is compared with a template of each number
    1..n; the nearest template must be the cell's own position. ``WARN`` when the templates cannot be made."""
    cols, _rows = layout_for(n)
    w, h = cell
    bw, bh = _digit_box(cell)
    temps = [digit_template(k, cell, ffmpeg) for k in range(1, n + 1)]
    if any(t is None for t in temps):
        return {"status": "WARN", "cells": [], "message": "the digit templates could not be made: numbers not measured"}
    first = np.asarray(first)
    cells = []
    for i in range(n):
        r_, c_ = divmod(i, cols)
        m = first[r_ * h:r_ * h + bh, c_ * w:c_ * w + bw] > DIGIT_LEVEL
        d = [float(np.logical_xor(m, t).sum()) / float(t.sum()) for t in temps]
        own = d[i]
        near = min((d[j] for j in range(n) if j != i), default=None)
        ok = own <= DIGIT_OWN_MAX and (near is None or own < near)
        cells.append({"cell": i + 1, "status": "PASS" if ok else "FAIL", "own": round(own, 3),
                      "nearest_other": None if near is None else round(near, 3)})
    return {"status": "FAIL" if any(c["status"] == "FAIL" for c in cells) else "PASS", "cells": cells}


def _id_box(cell: tuple) -> tuple:
    """(x0, y1): the strip in the top right corner of a cell that holds the drawn motion id."""
    w, h = cell
    fs = _id_fontsize(cell)
    return max(0, w - int(fs * 0.75 * 12) - 28), min(h, int(fs * 1.6) + 14)


def id_template(label: str, cell: tuple, ffmpeg: str):
    """The motion id of a cell as ``build_grid`` draws it, rendered alone on black (a boolean mask), or ``None``."""
    fo = _fontfile_opt()
    key = ("id", str(label), tuple(cell), str(ffmpeg), fo)
    hit = _cached_template(key)
    if hit is not None:
        return hit
    w, h = cell
    fs = _id_fontsize(cell)
    flt = (f"drawtext={fo}:text={label}:fontcolor=white:fontsize={fs}:x=w-tw-8:y=6:box=1:boxcolor=black@0.75:boxborderw=4,"
           "format=gray")
    try:
        r = subprocess.run([ffmpeg, "-v", "error", "-nostdin", "-f", "lavfi", "-i", f"color=c=black:s={w}x{h}:d=1,format=yuv420p",
                            "-vf", flt, "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                           capture_output=True, timeout=120)
    except (OSError, subprocess.SubprocessError):
        return None
    if r.returncode != 0 or len(r.stdout) != w * h:
        return None
    x0, y1 = _id_box(cell)
    m = np.frombuffer(r.stdout, np.uint8).reshape(h, w)[:y1, x0:] > DIGIT_LEVEL
    return _remember_template(key, m if m.sum() > 0 else None)


def measure_ids(first, labels: list, cell: tuple, ffmpeg: str) -> dict:
    """The motion id drawn into cell k must be the id of the candidate at position k (``labels[k]``, the 12 hex
    characters of the recorded candidate). This is measured on the grid itself and compared with the event, not with
    any receipt: a preview event that lists the candidates in another order than the grid shows them fails here.
    ``WARN`` when the templates cannot be made or two labels cannot be told apart."""
    n = len(labels)
    cols, _rows = layout_for(n)
    w, h = cell
    x0, y1 = _id_box(cell)
    temps = [id_template(t, cell, ffmpeg) for t in labels]
    if any(t is None for t in temps):
        return {"status": "WARN", "cells": [], "message": "the id templates could not be made: ids not measured"}
    first = np.asarray(first)
    cells = []
    for i in range(n):
        r_, c_ = divmod(i, cols)
        m = first[r_ * h:r_ * h + y1, c_ * w + x0:(c_ + 1) * w] > DIGIT_LEVEL
        d = [float(np.logical_xor(m, t).sum()) / float(t.sum()) for t in temps]
        own = d[i]
        near = min((d[j] for j in range(n) if j != i), default=None)
        twin = any(j != i and np.array_equal(temps[i], temps[j]) for j in range(n))
        if twin:
            st = "WARN"
        else:
            st = "PASS" if own <= DIGIT_OWN_MAX and (near is None or own < near) else "FAIL"
        cells.append({"cell": i + 1, "status": st, "own": round(own, 3), "nearest_other": None if near is None else round(near, 3)})
    sts = [c["status"] for c in cells]
    return {"status": "FAIL" if "FAIL" in sts else ("WARN" if "WARN" in sts else "PASS"), "cells": cells}


def merge_labels(*statuses) -> str | None:
    """One status for the drawn labels (numbers and ids): ``None`` when none was asked for, ``PASS`` when every
    one asked for passed, otherwise ``WARN`` (``FAIL`` is handled by the caller as a failure)."""
    asked = [s for s in statuses if s is not None]
    if not asked:
        return None
    return "PASS" if all(s == "PASS" for s in asked) else "WARN"


def combine_order(failed: bool, order: str, digits: str | None) -> tuple:
    """AR34 status from the two order measurements (``digits`` is ``None`` when it was not asked for).

    FAIL when anything failed. The picture fingerprint verified the order: PASS (WARN when the drawn numbers were asked
    for and could not be measured). Fingerprints inconclusive: WARN only when the drawn numbers verified the order,
    otherwise NOTM, because an order nobody measured is never a pass."""
    if failed:
        return "FAIL", ""
    if order == "PASS":
        return ("WARN", "drawn numbers could not be measured") if digits == "WARN" else ("PASS", "")
    if digits == "PASS":
        return "WARN", "order verified by drawn labels only, image fingerprint inconclusive"
    return "NOTM", "the cell order could not be verified (image fingerprint inconclusive and drawn numbers not verified)"


def check_grid(grid: Path, cells: list, fps: Fps, cell: tuple, camera_hash: str, profile_hash: str, ffmpeg_checks: list,
               fingerprints: list | None = None, digits: bool = False, ffmpeg: str | None = None,
               labels: list | None = None) -> dict:
    """AR34: the grid matches what the event will say. Measured on the finished file:
    pixel size = layout x cell size, frame count = the longest candidate, empty cells black and filled cells not,
    cell count and order = the recorded list (the number drawn into every cell is that list's position), camera hash
    equals the hash of the configured profile. The order is measured against the fingerprints of the candidates' own
    rendered frames (``measure_order``); without fingerprints it is not measured (WARN)."""
    from render_qa import common
    n = len(cells)
    cols, rows = layout_for(n)
    w, h = cell
    bad: list = []
    try:
        info = common.video_info(grid, count=True)
        gw, gh = int(info["width"]), int(info["height"])
        nb = None
        for k in ("nb_read_packets", "nb_frames"):
            try:
                nb = int(info[k])
                break
            except (KeyError, ValueError, TypeError):
                pass
    except Exception as e:                                  # the file cannot be read: not measured, never a pass
        return {"status": "NOTM", "bad": [], "message": f"the grid cannot be probed ({type(e).__name__})"}
    if (gw, gh) != (cols * w, rows * h):
        bad.append({"problem": "pixel size", "got": [gw, gh], "want": [cols * w, rows * h]})
    longest = max(c.n_frames for c in cells)
    if nb != longest:
        bad.append({"problem": "frame count", "got": nb, "want": longest})
    if camera_hash != profile_hash:
        bad.append({"problem": "camera hash differs from the profile"})
    last_i = max(0, min(nb if nb is not None else longest, longest) - 1)
    try:
        ffmpeg_checks.append(1)
        mids = [[min(k, max(0, (nb or longest) - 1)) for k in fp_frames(c.n_frames)] for c in cells]
        fr = common.read_video_frames(grid, sorted({0, last_i} | {k for m in mids for k in m}), None, pix="gray")
    except Exception as e:
        return {"status": "NOTM", "bad": bad, "message": f"the grid frames cannot be decoded ({type(e).__name__})"}
    first, last = fr[0].reshape(gh, gw).astype(np.float64), fr[last_i].reshape(gh, gw).astype(np.float64)
    stats = []
    for pos in range(cols * rows):
        r_, c_ = divmod(pos, cols)
        for tag, fm in (("first", first), ("last", last)):
            reg = fm[r_ * h:(r_ + 1) * h, c_ * w:(c_ + 1) * w]
            if pos < n:
                if not (reg.std() > 1.0):
                    bad.append({"problem": "filled cell is flat", "cell": pos + 1, "frame": tag})
            elif reg.max() > 12:
                bad.append({"problem": "empty cell is not black", "cell": pos + 1, "frame": tag})
        stats.append(pos < n)
    if fingerprints is None or len(fingerprints) != n:
        order = {"status": "WARN", "cells": [], "message": "no fingerprints: the cell order was not measured"}
    else:
        order = measure_order({k: v.reshape(gh, gw) for k, v in fr.items()}, n, cell, fingerprints, mids)
        for c in order["cells"]:
            if c["status"] == "FAIL":
                bad.append({"problem": "cell content is not the candidate of that position", "cell": c["cell"],
                            "own": c["own"], "nearest_other": c["nearest_other"]})
    digit = None
    if digits:
        digit = measure_digits(first, n, cell, ffmpeg or common.ffmpeg_path())
        for c in digit["cells"]:
            if c["status"] == "FAIL":
                bad.append({"problem": "the number drawn in the cell is not its position", "cell": c["cell"]})
    idm = None
    if labels is not None:
        idm = measure_ids(first, labels, cell, ffmpeg or common.ffmpeg_path())
        for c in idm["cells"]:
            if c["status"] == "FAIL":
                bad.append({"problem": "the motion id drawn in the cell is not the candidate of that position", "cell": c["cell"]})
    status, why = combine_order(bool(bad), order["status"],
                                merge_labels(None if digit is None else digit["status"], None if idm is None else idm["status"]))
    res = {"status": status, "bad": bad, "cells": n, "size": [gw, gh], "frames": nb, "order": order}
    if idm is not None:
        res["ids"] = idm
    if why:
        res["message"] = why
    if digit is not None:
        res["digits"] = digit
    return res


def ar36_status(blender_runs: int, lock_acquisitions: int, ffmpeg_builds: int) -> str:
    """AR36 for ``preview``: ONE Blender process for all cells, at most one lock acquisition, ONE ffmpeg build.
    Nothing rendered is ``NOTM``, never a pass."""
    if blender_runs == 0 or ffmpeg_builds == 0:
        return "NOTM"
    return "PASS" if blender_runs == 1 and lock_acquisitions <= 1 and ffmpeg_builds == 1 else "FAIL"


def run_preview(arc: Archive, video: str, slot: str, *, refs: list | None = None, from_generate: bool = False,
                camera: str | None = None, out_dir: str | Path | None = None, show_failed: bool = False,
                lock: str | None = None, lock_max_wait: float = exportcmd.DEFAULT_LOCK_MAX_WAIT_S,
                blender: str | None = None, mjbx_bin: str | None = None, timeout: float = 900.0,
                ffmpeg: str | None = None, work_dir: str | Path | None = None, keep_work: bool = False,
                lock_wait: float = 60.0) -> PreviewResult:
    from render_qa import blender_run, common
    from render_qa.config import LockSetupError
    from render_qa.gpu_lock import gpu_lock, gpu_lock_dir, held_by_ancestor

    f = arc.fold()
    cand_ids = pick_ids(arc, f, video, slot, refs, from_generate)
    cam_name, prof = camera_profile(arc, camera)
    cam_hash = camera_sha256(cam_name, prof)
    cell = cell_size(arc)
    fps = Fps.parse(arc.cfg.section("preview").get("fps", DEFAULT_FPS))
    ffmpeg = ffmpeg or common.ffmpeg_path()
    res = PreviewResult(EXIT_FAIL, {})
    work_owned = work_dir is None
    work = Path(tempfile.mkdtemp(prefix="motion-preview-")) if work_dir is None else Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    try:
        # --- prepare every candidate (no Blender yet) -----------------------------------------------------
        preps: dict[str, dict] = {}
        verdicts: dict[str, tuple] = {}                  # id -> (status, why) for candidates that cannot be keyed
        for i, cid in enumerate(cand_ids, 1):
            st = f.entries.get(cid)
            if st is None or st.kind not in ("motion", "reference"):
                raise UsageError("a candidate is not an archived motion")
            try:
                ob = exportcmd._observation(st, None)
                if st.latest["entry"]["objects"] == "deferred":
                    raise exportcmd._NotMeasured("AR04", "objects deferred: the motion is in the catalog but its objects were not uploaded")
                preps[cid] = exportcmd._prepare_character(arc, st, ob, f"c{i}", work, fps, None)
            except exportcmd._NotMeasured as e:
                verdicts[cid] = ("NOTM", e.msg)
            except GateFailure as e:
                verdicts[cid] = ("FAIL", exportcmd._clean(str(e), 120))
            except UsageError as e:
                verdicts[cid] = ("FAIL", exportcmd._clean(str(e), 120))
        gates: list[dict] = []
        meas: dict = {}
        br = None
        if preps:
            exe, mbin = exportcmd._resolve_tools(blender, mjbx_bin)
            scripts = exportcmd.blender_scripts_dir()
            if not (scripts / SCRIPT).is_file():
                raise IOFailure("the Blender scripts folder has no render_preview.py")
            req = {"schema": "preview-request/1", "bin": mbin, "fps": fps.to_dict(), "cell": list(cell), "camera": prof,
                   "characters": [{"label": p["label"], "rig": str(p["rig_path"]), "clip": str(p["clip_path"]),
                                   "work": str(p["dir"] / "apply"), "export_dir": str(p["dir"] / "export"),
                                   "export_work": str(p["dir"] / "export_work"), "site": p["site"],
                                   "frames_dir": str(p["dir"] / "frames"),
                                   "offset": [float(p["qpos"][0][0]), float(p["qpos"][0][1])]}
                                  for p in preps.values()]}
            (work / "request.json").write_text(json.dumps(req), encoding="utf-8", newline="\n")
            meas_path = work / "measurements.json"
            try:
                lock_dir = Path(lock) if lock else gpu_lock_dir()
            except LockSetupError as e:
                raise IOFailure(e.message) from None
            inherited = bool(lock_dir is not None and held_by_ancestor(lock_dir))
            try:
                with (contextlib.nullcontext(None) if inherited or lock_dir is None
                      else gpu_lock("motion-archive preview", wait_s=min(1.0, max(lock_max_wait, 0.05)),
                                    max_s=lock_max_wait, lock=lock_dir, required=True)) as lk:
                    if lk is not None:
                        res.lock_acquisitions += 1
                    res.lock_mode = "held" if lk is not None else ("inherited" if inherited else "off")
                    res.blender_runs += 1
                    br = blender_run.run_blender(
                        ["-P", str(scripts / SCRIPT), "--", str(work / "request.json"), str(meas_path)],
                        blender=exe, timeout=timeout, lock=lk, check_version=False)
            except LockSetupError as e:
                raise IOFailure(e.message) from None
            except blender_run.BlenderStartError as e:
                raise IOFailure(str(e)) from None
            except SystemExit as e:
                if isinstance(e.code, str):
                    raise LockTimeout("the GPU lock was not acquired in time") from None
                raise
            if meas_path.is_file():
                try:
                    meas = json.loads(meas_path.read_text(encoding="utf-8"))
                except ValueError:
                    meas = {}
        # --- per-candidate export gates (the same evaluate() as export) -----------------------------------
        cells_all: list[Cell] = []
        by_label = {c["label"]: c for c in (meas.get("characters") or [])}
        for number, cid in enumerate(cand_ids, 1):
            if cid in verdicts:
                status, why = verdicts[cid]
                cells_all.append(Cell(cid, number, f"c{number}", 0, status, [], None, reason=why))
                continue
            p = preps[cid]
            item = by_label.get(p["label"])
            m = {"blender": meas.get("blender"), "characters": [item] if item else [], "final": item["final"] if item else None}
            if item is None:
                g2, _rb = exportcmd.evaluate(None, [p], fps, rc=br.returncode if br else None,
                                             timed_out=bool(br and br.timed_out), stderr=(br.stderr + br.stdout) if br else "",
                                             take=False)
            else:
                g2, _rb = exportcmd.evaluate(m, [p], fps, rc=br.returncode, timed_out=br.timed_out, stderr="", take=False)
            cdoc = exportcmd._doc(g2)
            cdoc["inputs"] = {"candidate": cid}                 # the export receipt names its candidate (recheck compares it)
            rp = work / f"export_receipt_{number}.json"
            rq_gates.write(rp, cdoc)
            status = _worst([g["status"] for g in g2])
            frames_ok = item is not None and (p["dir"] / "frames" / f"{p['n']:05d}.png").is_file()
            if status in ("PASS", "WARN") and not frames_ok:
                status = "NOTM"
            ox, oy = repr(float(p["qpos"][0][0])), repr(float(p["qpos"][0][1]))
            cells_all.append(Cell(cid, number, p["label"], p["n"], status, g2, ids.sha256_file(rp), (ox, oy),
                                  reason="" if status in ("PASS", "WARN") else "gates"))
            cells_all[-1].receipt_path = rp                                 # type: ignore[attr-defined]
        shown = [c for c in cells_all if c.status in ("PASS", "WARN") or (show_failed and c.n_frames > 0)]
        res.dropped = [c for c in cells_all if c not in shown]
        res.cells = shown
        # aggregate export gates over all candidates (worst wins, detail says which)
        for gid in EXPORT_GATES:
            per = {}
            for c in cells_all:
                for g in c.gates:
                    if g["id"] == gid:
                        per[c.label] = g["status"]
                if gid == "AR20" and not c.gates and c.status in ("FAIL", "NOTM"):     # not even keyed: never silently absent
                    per[c.label] = c.status
            if per:
                gates.append(_g(gid, _worst(list(per.values())), len(per), None, {"per_candidate": per}))
        if not shown:
            res.notes.append("no candidate could be shown: nothing was padded, ask the person what to do")
            gates.append(_g("AR34", "NOTM", None, None, {"message": "no cell was rendered"}))
            gates.append(_g("AR36", "NOTM", res.blender_runs, None, {"message": "nothing rendered"}))
            res.doc = rq_gates.make_result(TOOL, __version__, sorted(gates, key=lambda g: g["id"]), {})
            res.exit_code = rq_gates.exit_code(res.doc)
            return res
        # --- the grid -------------------------------------------------------------------------------------------
        for k, c in enumerate(shown, 1):
            c.number = k                                               # the number drawn is the position in the list
            c.caption = _caption(f, c.id, video, slot, k, c.status, c.n_frames, fps)
        out_root = Path(out_dir) if out_dir else arc.cfg.archive_dir / ".pending" / "previews"
        out_root.mkdir(parents=True, exist_ok=True)
        tmp_grid = work / "grid.mp4"
        t_ff = time.monotonic()
        res.ffmpeg_builds += 1
        build_grid(work, shown, fps, cell, tmp_grid, ffmpeg)
        ff_s = round(time.monotonic() - t_ff, 3)
        checks: list = []
        fps_list = [cell_fingerprint(work / c.label / "frames", c.n_frames, cell, ffmpeg) for c in shown]
        ar34 = check_grid(tmp_grid, shown, fps, cell, cam_hash, camera_sha256(*camera_profile(arc, camera)), checks,
                          fingerprints=fps_list, digits=True, ffmpeg=ffmpeg,
                          labels=[human.motion_prefix(c.id) for c in shown])
        res.ffmpeg_checks = len(checks)
        gsha = ids.sha256_file(tmp_grid)
        grid_path = out_root / f"preview_{gsha[:16]}.mp4"
        tmp = out_root / f".{grid_path.name}.{secrets.token_hex(4)}.partial"
        try:
            shutil.copyfile(tmp_grid, tmp)
            if ids.sha256_file(tmp) != gsha:
                raise IOFailure("the grid changed while it was being copied")
            replace_with_retry(tmp, grid_path)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        ok27 = grid_path.is_file() and grid_path.stat().st_size > 0 and ids.sha256_file(grid_path) == gsha
        gates.append(_g("AR27", "PASS" if ok27 else "FAIL", int(grid_path.stat().st_size), "exists, non-empty, sha256 equals the receipt",
                        {"grid_sha256": gsha}))
        gates.append(_g("AR34", ar34["status"], len(shown), "cells and order equal the event (order measured against the candidates' own frames)",
                        {k: v for k, v in ar34.items() if k != "status"}))
        gates.append(_g("AR36", ar36_status(res.blender_runs, res.lock_acquisitions, res.ffmpeg_builds), res.blender_runs,
                        "== 1 Blender process, <= 1 lock, 1 ffmpeg build",
                        {"blender_runs": res.blender_runs, "lock_acquisitions": res.lock_acquisitions,
                         "ffmpeg_builds": res.ffmpeg_builds, "candidates": len(preps)}))
        if br is not None:
            for g in gates:
                if g["id"] == "AR20" and g["status"] == "PASS":
                    g["detail"] = {**g["detail"], "lock": {"mode": res.lock_mode, "acquisitions": res.lock_acquisitions},
                                   "blender_runs": res.blender_runs, "duration_s": round(br.duration_s, 2)}
        scripts_dir = exportcmd.blender_scripts_dir() if preps else None
        receipt_doc = {"blender_version": meas.get("blender"),
                       "render_preview_sha256": ids.sha256_file(scripts_dir / SCRIPT) if scripts_dir else None,
                       "ffmpeg_version": _ffmpeg_version(ffmpeg), "font": receipt_font(), "cells": len(shown), "render_s": round(float(meas.get("render_s", 0.0)), 2),
                       "ffmpeg_s": ff_s, "camera_sha256": cam_hash, "camera": cam_name, "grid_sha256": gsha,
                       "candidates": [c.id for c in shown],
                       "order_fingerprints": [b.hex() for b in fps_list],
                       "order_frames": [fp_frames(c.n_frames) for c in shown],
                       "lock": {"mode": res.lock_mode, "acquisitions": res.lock_acquisitions}}
        doc = rq_gates.make_result(TOOL, __version__, sorted(gates, key=lambda g: g["id"]), {})
        rdoc = rq_gates.make_result(TOOL + " receipt", __version__,
                                    [rq_gates.make_gate("AR34", GATE_NAMES["AR34"], ar34["status"], len(shown), None, None, receipt_doc)], {})
        rp = Path(str(grid_path) + ".receipt.json")
        rq_gates.write(rp, rdoc)
        res.receipt = rp
        res.grid = grid_path
        res.doc = doc
        hard = [g for g in doc["gates"] if g["id"] in ("AR34", "AR36", "AR27")
                and (g["status"] != "PASS" and not (g["id"] == "AR34" and g["status"] in ("WARN", "NOTM")))]
        res.exit_code = rq_gates.exit_code(doc)
        if not hard:
            offsets = {c.id: {"x": c.offset[0], "y": c.offset[1]} for c in shown}
            receipts = []
            for c in shown:
                receipts.append(c.receipt_sha256)
                src = getattr(c, "receipt_path", None)
                if src is not None:
                    shutil.copyfile(src, Path(str(grid_path) + f".cell{c.number}.json"))
            _keep_where_it_is_looked_for(arc, grid_path)
            with arc.lock(lock_wait):
                arc.clean_partials()
                res.event = arc.append("preview", {"video": video, "slot": slot, "candidates": [c.id for c in shown],
                                                   "grid_sha256": gsha, "camera_sha256": cam_hash, "display_offsets": offsets,
                                                   "export_receipts": receipts, "render_receipt_sha256": ids.sha256_file(rp),
                                                   "order_verified": ar34["status"] in ("PASS", "WARN")})
        else:
            res.exit_code = EXIT_FAIL
        if res.dropped:
            res.exit_code = EXIT_FAIL
        return res
    finally:
        if work_owned and not keep_work:
            shutil.rmtree(work, ignore_errors=True)


def pending_home(arc: Archive) -> Path:
    """The folder where the grid of a preview, its receipt and its cell receipts are looked for (local only)."""
    return arc.cfg.archive_dir / ".pending" / "previews"


def _keep_where_it_is_looked_for(arc: Archive, grid_path: Path) -> None:
    """``--out`` puts the grid in a folder the person chose; select, bind, export and ``verify`` look in the pending
    folder. The grid, its receipt and its cell receipts are copied there too (same names, no path is recorded
    anywhere), so a preview made with ``--out`` can be chosen and bound."""
    home = pending_home(arc)
    if grid_path.parent.resolve() == home.resolve():
        return
    home.mkdir(parents=True, exist_ok=True)
    for src in [grid_path, *sorted(grid_path.parent.glob(grid_path.name + ".*.json")), Path(str(grid_path) + ".receipt.json")]:
        if src.is_file():
            tmp = home / f".{src.name}.{secrets.token_hex(4)}.partial"
            try:
                shutil.copyfile(src, tmp)
                replace_with_retry(tmp, home / src.name)
            except BaseException:                              # a failed copy leaves no partial file behind
                tmp.unlink(missing_ok=True)
                raise


def recheck(arc: Archive, event_id: str, grid: str | Path | None = None) -> dict:
    """Re-measure AR34 for an existing ``preview`` event against its grid file: the hash of the file, the camera
    profile hash and the cell count. ``NOTM`` when the file is not on this machine (the grid is local only)."""
    f = arc.fold()
    ev = workflow.find_by_prefix(f, event_id, "preview")
    path = Path(grid) if grid else pending_home(arc) / f"preview_{ev['grid_sha256'][:16]}.mp4"
    if not path.is_file():
        return _g("AR34", "NOTM", None, None, {"message": "the grid file is not on this machine"})
    bad = []
    if ids.sha256_file(path) != ev["grid_sha256"]:
        bad.append("grid sha256 differs from the event")
    try:
        _nm, prof = camera_profile(arc, None)
    except UsageError:
        prof = None
    n = len(ev["candidates"])
    if not 1 <= n <= workflow.max_per_round(arc) or len(set(ev["candidates"])) != n:
        bad.append("cell count or order is invalid")
    if set(ev["display_offsets"]) != set(ev["candidates"]):
        bad.append("display offsets do not cover exactly the candidates")
    if len(ev["export_receipts"]) != n:
        bad.append("export receipts do not match the cell count")
    order = {"status": "WARN", "cells": [], "message": "the receipt with the cell fingerprints is not next to the grid"}
    font_note = ""
    dig = None
    idm = None
    missing: list = []
    try:
        from render_qa import common
        info = common.video_info(path, count=True)
        gw, gh = int(info["width"]), int(info["height"])
        cols, rows = layout_for(n)
        grid_cell = (gw // cols, gh // rows)
        f0 = common.read_video_frames(path, [0], None, pix="gray")[0].reshape(gh, gw)
        dig = measure_digits(f0, n, grid_cell, common.ffmpeg_path())
        bad += [f"cell {c['cell']} shows a number that is not its position" for c in dig["cells"] if c["status"] == "FAIL"]
        # the id drawn in each cell against the candidates the EVENT lists: no receipt is read for this, so a receipt
        # that was rewritten to agree with a permuted event cannot make the order pass
        idm = measure_ids(f0, [human.motion_prefix(c) for c in ev["candidates"]], grid_cell, common.ffmpeg_path())
        bad += [f"cell {c['cell']} shows the motion id of another candidate than the event lists at that position"
                for c in idm["cells"] if c["status"] == "FAIL"]
    except Exception:                                          # the grid cannot be decoded: nothing measured
        dig = idm = None
    rp = Path(str(path) + ".receipt.json")
    if rp.is_file():
        try:
            if ids.sha256_file(rp) != ev["render_receipt_sha256"]:
                bad.append("the receipt differs from the one the event hashed")
                raise ValueError("receipt hash")
            det = json.loads(rp.read_text(encoding="utf-8"))["gates"][0]["detail"]
            was = (det.get("font") or {}).get("sha256")
            try:
                here = font_info()["sha256"]
            except IOFailure:                                  # no font on this machine: only the font note is lost
                here = None
            if was != here:                                    # the labels are measured against templates drawn with THIS font
                font_note = (("this machine has no font file for the drawn labels" if here is None else
                              "the grid was drawn with another font than this machine uses") if was
                             else "the receipt does not name the font the grid was drawn with") + ": the drawn labels were measured with another typeface"
            if det.get("candidates") != ev["candidates"]:      # the receipt must list the event's candidates, in order
                bad.append("the receipt lists other candidates, or the same ones in another order, than the event")
            for k in range(1, n + 1):                           # and each cell's export receipt must be its candidate's
                cp = Path(str(path) + f".cell{k}.json")
                if not cp.is_file():
                    missing.append(k)                          # reported below: a missing cell receipt is never a PASS
                    continue
                if k > len(ev["export_receipts"]) or ids.sha256_file(cp) != ev["export_receipts"][k - 1]:
                    bad.append(f"the export receipt of cell {k} is not the one the event hashed")
                    continue
                try:
                    eid = (json.loads(cp.read_text(encoding="utf-8")).get("inputs") or {}).get("candidate")
                except (ValueError, AttributeError):
                    eid = None
                if eid != ev["candidates"][k - 1]:
                    bad.append(f"the export receipt of cell {k} belongs to another candidate")
            fps_list = [bytes.fromhex(x) for x in det["order_fingerprints"]]
            mids = [[int(k) for k in m] for m in det["order_frames"]]
            if len(fps_list) != n or len(mids) != n:
                raise ValueError("fingerprint count")
            frames = common.read_video_frames(path, sorted({k for m in mids for k in m}), None, pix="gray")
            order = measure_order({k: v.reshape(gh, gw) for k, v in frames.items()}, n, grid_cell, fps_list, mids)
            bad += [f"cell {c['cell']} does not show the candidate of that position" for c in order["cells"] if c["status"] == "FAIL"]
        except Exception as e:                                # unreadable receipt or grid: not measured, never a pass
            order = {"status": "WARN", "cells": [], "message": f"the cell order could not be measured ({type(e).__name__})"}
    status, why = combine_order(bool(bad), order["status"],
                                merge_labels("WARN" if dig is None else dig["status"], "WARN" if idm is None else idm["status"]))
    if status == "PASS" and font_note:
        status, why = "WARN", font_note
    if missing and status == "PASS":
        status, why = "WARN", "the export receipt of cell(s) " + ", ".join(map(str, missing)) + " is not next to the grid"
    detail = {"bad": bad, "order": order}
    if font_note:
        detail["font"] = font_note
    if idm is not None:
        detail["ids"] = idm
    if missing:
        detail["missing_cell_receipts"] = missing
    if dig is not None:
        detail["digits"] = dig
    if why:
        detail["message"] = why
    return _g("AR34", status, n, "cells and order equal the event", detail)


GRID_SKIP_ENV = "MOTION_ARCHIVE_TEST_NO_GRID"      # test hook (pytest only): previews built without a grid file


def grid_status_for_choice(arc: Archive, preview_id: str) -> tuple[str, str]:
    """``(status, why)``: is the preview a decision rests on really what its event says? The local grid is measured
    again (file hash, cell order, drawn numbers and the motion id drawn in every cell, all against the event). FAIL
    when it does not match; NOTM when it cannot be measured here (the grid is not on this machine or cannot be
    decoded, or the motion ids drawn in the cells could not be measured); PASS or WARN otherwise, and WARN only with the
    drawn ids verified. A select and a binding are written or accepted on PASS or WARN only."""
    if os.environ.get(GRID_SKIP_ENV) == "1" and "pytest" in __import__("sys").modules:
        return "PASS", "test hook: not measured"
    try:
        g = recheck(arc, preview_id)
    except Exception as e:                                     # never a silent pass
        return "NOTM", f"the grid could not be measured ({type(e).__name__})"
    det = g.get("detail") or {}
    if g["status"] in ("PASS", "WARN") and (det.get("ids") or {}).get("status") != "PASS":
        # the drawn motion id is the one measurement that does not rest on a receipt: without it (no font file here,
        # templates that could not be made, two labels that look alike) the order only agrees with the receipt, which
        # a forger rewrites. A choice is never accepted on that.
        return "NOTM", ("the drawn motion ids could not be measured (is there a font file? see " + FONT_ENV + "); "
                        "a choice is not accepted on a grid whose order nothing but a receipt vouches for")
    why = (det.get("bad") or [det.get("message")] or ["not measured"])
    return g["status"], "; ".join(str(x) for x in why if x)[:300] or g["status"]


def ar34_for_verify(arc: Archive, f: catalog.Fold, quick: bool = False) -> dict | None:
    """AR34 for ``verify``: every effective preview event is re-measured against its grid when the file is on this
    machine. The grid is local only, so a missing file is WARN (not measured here), never PASS. ``None`` when the
    archive has no effective preview event."""
    evs = f.effective_events("preview")
    if not evs:
        return None
    if quick:
        return _g("AR34", "NOTM", len(evs), None, {"message": "grid gates are not measured with --quick"})
    per: dict[str, str] = {}
    for e in evs:
        try:
            g = recheck(arc, e["event_id"])
        except Exception:                                # never a silent pass
            per[e["event_id"][:12]] = "NOTM"
            continue
        absent = g["status"] == "NOTM" and "not on this machine" in json.dumps(g.get("detail", {}))
        per[e["event_id"][:12]] = "ABSENT" if absent else g["status"]
        if e.get("order_verified") is not True:              # the preview was recorded without a verified order
            per[e["event_id"][:12]] = "NOTM" if per[e["event_id"][:12]] in ("PASS", "WARN", "ABSENT") else per[e["event_id"][:12]]
    sts = list(per.values())
    if "FAIL" in sts:
        st = "FAIL"
    elif "NOTM" in sts:
        st = "NOTM"
    elif "WARN" in sts or "ABSENT" in sts:
        st = "WARN"
    else:
        st = "PASS"
    return _g("AR34", st, len(evs), "cells and order equal the event",
              {"previews": per, "note": "a grid is local only: ABSENT per preview means the file is not on this machine "
                                        "(reported as WARN, never PASS); NOTM means the order could not be verified"})
