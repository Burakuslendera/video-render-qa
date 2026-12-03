"""Calling the numeric half of the bridge, the ``mjbx-blender`` executable (crate ``mjbx-blender``).

The executable is named with ``--bin`` or ``$MJBX_BLENDER_BIN``; there is no search of ``PATH`` and no
built-in location, so a missing or wrong path is an error and never a different program.
"""
import json
import math
import os
import subprocess

ENV_VAR = "MJBX_BLENDER_BIN"
TRANSFER_GATE_IDS = ("DT01", "DT02", "DT03")
ADAPTIVE_GATE_IDS = ("AT01", "AT02", "AT03", "MB01")


class BridgeError(RuntimeError):
    """The executable is missing or rejected its input."""


def find_bin(explicit=None):
    path = explicit or os.environ.get(ENV_VAR)
    if not path:
        raise BridgeError(f"mjbx-blender executable not given: pass --bin or set ${ENV_VAR}")
    if not os.path.isfile(path):
        raise BridgeError(f"mjbx-blender executable does not exist: {path}")
    return path


def run(exe, args, *, ok_codes=(0,)):
    """Run the executable; returns (returncode, parsed gate-result/1 document or None). A return code outside
    ``ok_codes`` raises BridgeError with the document's failing gates (or stderr)."""
    r = subprocess.run([exe, *[str(a) for a in args]], capture_output=True, text=True, encoding="utf-8")
    doc = None
    try:
        doc = json.loads(r.stdout) if r.stdout.strip() else None
    except ValueError:
        doc = None
    if r.returncode not in ok_codes:
        bad = []
        if isinstance(doc, dict):
            bad = [f"{g['id']} {g['name']} [{g['status']}]" for g in doc.get("gates", [])
                   if g.get("status") in ("FAIL", "NOTM")]
        raise BridgeError(f"mjbx-blender {args[0]} exited {r.returncode}: " + ("; ".join(bad) or r.stderr.strip()[:2000]))
    return r.returncode, doc


def mark_stale(paths):
    """Rename every existing file of ``paths`` to ``<path>.stale`` (replacing an older ``.stale``), so a failed run
    does not leave the output of an earlier run looking current. Returns the renamed paths."""
    moved = []
    for p in paths:
        if os.path.isfile(p):
            os.replace(p, p + ".stale")
            moved.append(p)
    return moved


def script_args(argv):
    return argv[argv.index("--") + 1:] if "--" in argv else []


def split_options(args, valued, flags=()):
    """Split ``args`` into positionals and options (``--name value`` and bare flags)."""
    pos, opt, flg = [], {}, []
    i = 0
    while i < len(args):
        a = args[i]
        if a.startswith("--"):
            k = a[2:]
            if k in valued:
                i += 1
                if i >= len(args):
                    raise SystemExit(f"--{k} needs a value")
                opt[k] = args[i]
            elif k in flags:
                flg.append(k)
            else:
                raise SystemExit(f"unknown option --{k}")
        else:
            pos.append(a)
        i += 1
    return pos, opt, flg


def check_transfer(exe, blender_npz, truth_npz, *, stride, out=None, overwrite=False, ok_codes=(0,)):
    """Run ``mjbx-blender check-transfer``; returns ``(returncode, parsed gate-result/1 doc)``.

    Raises BridgeError (a RuntimeError subclass) when the exit code is outside ``ok_codes`` or stdout is not a
    JSON object.
    """
    cmd = [
        str(exe),
        "check-transfer",
        "--blender", str(blender_npz),
        "--truth", str(truth_npz),
    ]
    # stride None: the ticks are not on a whole-tick frame grid, only DT01 (all ticks) applies
    cmd += ["--no-frame-slices"] if stride is None else ["--stride", str(int(stride))]
    if out is not None:
        cmd += ["--out", str(out)]
    if overwrite:
        cmd.append("--overwrite")
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
    doc = None
    if r.stdout.strip():
        try:
            doc = json.loads(r.stdout)
        except ValueError:
            doc = None
    if r.returncode not in ok_codes:
        bad = []
        if isinstance(doc, dict):
            bad = [f"{g.get('id')} {g.get('name')} [{g.get('status')}]" for g in doc.get("gates", [])
                   if isinstance(g, dict) and g.get("status") in ("FAIL", "NOTM")]
        parts = []
        if bad:
            parts.append("; ".join(bad))
        if r.stderr.strip():
            parts.append(f"stderr={r.stderr.strip()[:2000]}")
        if r.stdout.strip():
            parts.append(f"stdout={r.stdout.strip()[:2000]}")
        detail = " | ".join(parts) or "no output"
        raise BridgeError(f"mjbx-blender check-transfer exited {r.returncode}: {detail}")
    if not isinstance(doc, dict):
        raise BridgeError(
            f"mjbx-blender check-transfer returned non-JSON stdout (exit {r.returncode}): "
            f"stderr={r.stderr.strip()[:1000]!r} stdout={r.stdout.strip()[:1000]!r}"
        )
    return r.returncode, doc


def _is_finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def format_transfer_summary(doc):
    """Format DT01/DT02/DT03 from a ``gate-result/1`` document as a single ASCII line with numeric mm values.

    Raises ValueError if any DT01..DT03 gate is missing or if a PASS/WARN/FAIL gate lacks a finite numeric value.
    """
    if not isinstance(doc, dict) or not isinstance(doc.get("gates"), list):
        raise ValueError("transfer gate document must be a dict with a 'gates' list")
    by_id = {}
    for g in doc["gates"]:
        if isinstance(g, dict) and isinstance(g.get("id"), str):
            by_id[g["id"]] = g
    parts = []
    for gid in TRANSFER_GATE_IDS:
        g = by_id.get(gid)
        if g is None:
            raise ValueError(f"missing transfer gate {gid}")
        status = g.get("status")
        if not isinstance(status, str) or not status or not status.isascii() or any(ch.isspace() for ch in status):
            raise ValueError(f"{gid}: invalid status {status!r}")
        val = g.get("value")
        if status in ("PASS", "WARN", "FAIL"):
            if not _is_finite_number(val):
                raise ValueError(f"{gid}: {status} gate requires a finite numeric value, got {val!r}")
            parts.append(f"{gid}={status}({float(val):.4f}mm)")
        elif val is None:
            parts.append(f"{gid}={status}(n/a)")
        elif _is_finite_number(val):
            parts.append(f"{gid}={status}({float(val):.4f}mm)")
        else:
            raise ValueError(f"{gid}: {status} gate has non-numeric value {val!r}")
    detail = by_id["DT01"].get("detail") or {}
    warn, fail = detail.get("warn_mm"), detail.get("fail_mm")
    if not (_is_finite_number(warn) and _is_finite_number(fail)):
        raise ValueError("DT01 detail lacks the numeric warn_mm / fail_mm thresholds")
    return " ".join(parts) + f" [warn>{warn}mm fail>{fail}mm]"


def check_adaptive(exe, plan_dir, blender_npz, truth_npz, *, stride, clip=None, motion_blur=None,
                   blender_shutter=None, truth_shutter=None, allow_unknown_contacts=False, out=None,
                   overwrite=False):
    """Run ``mjbx-blender check-adaptive``; returns the ``gate-result/1`` document (exit 0 or 1 accepted).

    The verdict is in the document: ``require_measured_adaptive`` (``transfer.py``) turns a FAIL or a NOTM into an error.
    """
    cmd = [str(exe), "check-adaptive", "--plan-dir", str(plan_dir), "--blender", str(blender_npz), "--truth",
           str(truth_npz)]
    cmd += ["--no-frame-slices"] if stride is None else ["--stride", str(int(stride))]
    if clip is not None:
        cmd += ["--clip", str(clip)]
    if motion_blur is not None:
        cmd += ["--motion-blur", str(motion_blur)]
    if blender_shutter is not None:
        cmd += ["--blender-shutter", str(blender_shutter), "--truth-shutter", str(truth_shutter)]
    if allow_unknown_contacts:
        cmd.append("--allow-unknown-contacts")
    if out is not None:
        cmd += ["--out", str(out)]
    if overwrite:
        cmd.append("--overwrite")
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
    doc = None
    if r.stdout.strip():
        try:
            doc = json.loads(r.stdout)
        except ValueError:
            doc = None
    if r.returncode not in (0, 1) or not isinstance(doc, dict):
        raise BridgeError(f"mjbx-blender check-adaptive exited {r.returncode}: stderr={r.stderr.strip()[:2000]!r} "
                          f"stdout={r.stdout.strip()[:1000]!r}")
    return doc


def format_adaptive_summary(doc):
    """AT01/AT02/AT03/MB01 of a ``check-adaptive`` document as one ASCII line with numeric mm values.

    Raises ValueError when a gate is missing or a PASS/FAIL/INFO gate has no finite numeric value.
    """
    if not isinstance(doc, dict) or not isinstance(doc.get("gates"), list):
        raise ValueError("adaptive gate document must be a dict with a 'gates' list")
    by_id = {g["id"]: g for g in doc["gates"] if isinstance(g, dict) and isinstance(g.get("id"), str)}
    parts = []
    for gid in ADAPTIVE_GATE_IDS:
        g = by_id.get(gid)
        if g is None:
            raise ValueError(f"missing adaptive gate {gid}")
        status, val = g.get("status"), g.get("value")
        if status in ("PASS", "FAIL", "INFO"):
            if not _is_finite_number(val):
                raise ValueError(f"{gid}: {status} gate requires a finite numeric value, got {val!r}")
            parts.append(f"{gid}={status}({float(val):.4f}mm)")
        elif val is None:
            parts.append(f"{gid}={status}(n/a)")
        elif _is_finite_number(val):
            parts.append(f"{gid}={status}({float(val):.4f}mm)")
        else:
            raise ValueError(f"{gid}: {status} gate has non-numeric value {val!r}")
    return " ".join(parts) + " [fail>1.0mm, no warn band]"
