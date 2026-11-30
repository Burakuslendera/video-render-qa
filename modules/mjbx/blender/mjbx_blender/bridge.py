"""Calling the numeric half of the bridge, the ``mjbx-blender`` executable (crate ``mjbx-blender``).

The executable is named with ``--bin`` or ``$MJBX_BLENDER_BIN``; there is no search of ``PATH`` and no
built-in location, so a missing or wrong path is an error and never a different program.
"""
import json
import os
import subprocess

ENV_VAR = "MJBX_BLENDER_BIN"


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
