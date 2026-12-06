# SPDX-License-Identifier: GPL-3.0-or-later
"""Calling the numeric half of the bridge: the ``mjbx-blender`` command line (crate ``mjbx-blender``).

Two backends run the same code (``mjbx_blender::cli::run``):

* ``cli``: the executable, named with ``--bin`` or ``$MJBX_BLENDER_BIN``; there is no search of ``PATH`` and no
  built-in location, so a missing or wrong path is an error and never a different program.
* ``native``: the extension module ``mjbx._native`` (the wheel of package D6), in process. It is used when no
  executable is named.

Neither is a fallback of the other: an executable that is named is the one that runs, and with none named the
module is required, so a missing module is an error (``BridgeError``). ``$MJBX_BACKEND`` (``native`` or ``cli``)
makes the choice strict: ``native`` ignores a named executable and refuses to run without the module.
"""
import hashlib
import json
import math
import os
import subprocess

ENV_VAR = "MJBX_BLENDER_BIN"
BACKEND_ENV_VAR = "MJBX_BACKEND"
# the version of mjbx._native this glue was written for; it equals the workspace version, the wheel version and the
# version of blender_manifest.toml (blender/tests/test_extension_d6.py compares all four)
EXPECTED_NATIVE_VERSION = "0.1.0"
TRANSFER_GATE_IDS = ("DT01", "DT02", "DT03")
ADAPTIVE_GATE_IDS = ("AT01", "AT02", "AT03", "MB01")


class BridgeError(RuntimeError):
    """The executable is missing or rejected its input."""


#: Exit code of a script that refused its input scene as unsupported (a keep-mode scene given to the exporter), apart
#: from 1 (failure) and 2 (usage).
UNSUPPORTED_EXIT = 5


class UnsupportedSceneError(BridgeError):
    """The scene is valid but this command does not support it yet; the process ends with ``UNSUPPORTED_EXIT``."""


class NativeBackend:
    """Stands where the executable path stood: the bridge functions below run the command in process."""

    def __init__(self, module):
        self.module = module

    def __str__(self):
        return "<mjbx._native " + str(getattr(self.module, "__version__", "?")) + ">"

    __repr__ = __str__


def native_module():
    """The ``mjbx._native`` extension module of the wheel, version checked; BridgeError when it cannot be had."""
    try:
        from mjbx import _native
    except ImportError as e:
        raise BridgeError(f"the mjbx._native module is not installed ({e})") from e
    got = getattr(_native, "__version__", None)
    if got != EXPECTED_NATIVE_VERSION:
        raise BridgeError(f"mjbx._native is version {got!r}, this glue needs {EXPECTED_NATIVE_VERSION!r}")
    return _native


def find_bin(explicit=None):
    """The backend to run: a ``NativeBackend`` or the path of the executable (see the module docstring)."""
    if isinstance(explicit, NativeBackend):
        return explicit
    mode = os.environ.get(BACKEND_ENV_VAR)
    if mode not in (None, "", "native", "cli"):
        raise BridgeError(f"${BACKEND_ENV_VAR} is {mode!r}: expected native or cli")
    path = explicit or os.environ.get(ENV_VAR)
    if mode == "native":
        return NativeBackend(native_module())
    if mode == "cli" and not path:
        raise BridgeError(f"${BACKEND_ENV_VAR}=cli needs the executable: pass --bin or set ${ENV_VAR}")
    if not path:
        try:
            return NativeBackend(native_module())
        except BridgeError as e:
            raise BridgeError(f"mjbx-blender executable not given (pass --bin or set ${ENV_VAR}) and {e}") from e
    if not os.path.isfile(path):
        raise BridgeError(f"mjbx-blender executable does not exist: {path}")
    return path


def backend_name(exe):
    """``native`` or ``cli``: which backend ``find_bin`` returned."""
    return "native" if isinstance(exe, NativeBackend) else "cli"


def backend_record(exe):
    """What actually runs, for the receipt of an apply or an export: ``{"backend": "native", "native_version": ...,
    "native_file": ...}`` or ``{"backend": "cli", "exe": <path>, "exe_sha256": <hash of the file>}``. A named executable
    is an explicit choice (see the module docstring); this record is how a reader of the result can tell which one ran."""
    if isinstance(exe, NativeBackend):
        mod = exe.module
        return {"backend": "native", "native_version": getattr(mod, "__version__", None),
                "native_file": getattr(mod, "__file__", None)}
    h = hashlib.sha256()
    with open(exe, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return {"backend": "cli", "exe": str(exe), "exe_sha256": h.hexdigest()}


def invoke(exe, args):
    """Run one command; returns ``(returncode, stdout, stderr)`` whichever backend runs it."""
    argv = [str(a) for a in args]
    if isinstance(exe, NativeBackend):
        code, out, err = exe.module.blender_run(argv)
        return code, out, err
    r = subprocess.run([str(exe), *argv], capture_output=True, text=True, encoding="utf-8")
    return r.returncode, r.stdout, r.stderr


def run(exe, args, *, ok_codes=(0,)):
    """Run the executable; returns (returncode, parsed gate-result/1 document or None). A return code outside
    ``ok_codes`` raises BridgeError with the document's failing gates (or stderr)."""
    rc, stdout, stderr = invoke(exe, args)
    doc = None
    try:
        doc = json.loads(stdout) if stdout.strip() else None
    except ValueError:
        doc = None
    if rc not in ok_codes:
        bad = []
        if isinstance(doc, dict):
            bad = [f"{g['id']} {g['name']} [{g['status']}]" for g in doc.get("gates", [])
                   if g.get("status") in ("FAIL", "NOTM")]
        raise BridgeError(f"mjbx-blender {args[0]} exited {rc}: " + ("; ".join(bad) or stderr.strip()[:2000]))
    return rc, doc


def mark_stale(paths):
    """Rename every existing file of ``paths`` to ``<path>.stale`` (replacing an older ``.stale``), so a failed run
    does not leave the output of an earlier run looking current. Returns the renamed paths."""
    moved = []
    for p in paths:
        if os.path.isfile(p):
            os.replace(p, p + ".stale")
            moved.append(p)
    return moved


def exit_nonzero_on_error(main):
    """Make a script ``main`` fail the process: a failure prints its traceback and ends with ``SystemExit(1)``.

    ``blender -b -P script.py`` exits 0 when the script raises, unless ``--python-exit-code 1`` is given (measured:
    plain run 0, with the flag 1, ``sys.exit(3)`` 3). A caller that checks only the exit code must not be able to
    miss a FAIL whichever command line it used, so the entry points of the bridge end the process themselves.
    ``SystemExit`` (usage errors, an explicit exit) passes through unchanged.
    """
    import functools
    import traceback

    @functools.wraps(main)
    def wrapper(*args, **kwargs):
        try:
            return main(*args, **kwargs)
        except SystemExit:
            raise
        except UnsupportedSceneError:
            traceback.print_exc()
            raise SystemExit(UNSUPPORTED_EXIT) from None
        except BaseException:
            traceback.print_exc()
            raise SystemExit(1) from None
    return wrapper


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
    rc, r_stdout, r_stderr = invoke(exe, cmd)
    doc = None
    if r_stdout.strip():
        try:
            doc = json.loads(r_stdout)
        except ValueError:
            doc = None
    if rc not in ok_codes:
        bad = []
        if isinstance(doc, dict):
            bad = [f"{g.get('id')} {g.get('name')} [{g.get('status')}]" for g in doc.get("gates", [])
                   if isinstance(g, dict) and g.get("status") in ("FAIL", "NOTM")]
        parts = []
        if bad:
            parts.append("; ".join(bad))
        if r_stderr.strip():
            parts.append(f"stderr={r_stderr.strip()[:2000]}")
        if r_stdout.strip():
            parts.append(f"stdout={r_stdout.strip()[:2000]}")
        detail = " | ".join(parts) or "no output"
        raise BridgeError(f"mjbx-blender check-transfer exited {rc}: {detail}")
    if not isinstance(doc, dict):
        raise BridgeError(
            f"mjbx-blender check-transfer returned non-JSON stdout (exit {rc}): "
            f"stderr={r_stderr.strip()[:1000]!r} stdout={r_stdout.strip()[:1000]!r}"
        )
    return rc, doc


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
    cmd = ["check-adaptive", "--plan-dir", str(plan_dir), "--blender", str(blender_npz), "--truth",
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
    rc, r_stdout, r_stderr = invoke(exe, cmd)
    doc = None
    if r_stdout.strip():
        try:
            doc = json.loads(r_stdout)
        except ValueError:
            doc = None
    if rc not in (0, 1) or not isinstance(doc, dict):
        raise BridgeError(f"mjbx-blender check-adaptive exited {rc}: stderr={r_stderr.strip()[:2000]!r} "
                          f"stdout={r_stdout.strip()[:1000]!r}")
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
