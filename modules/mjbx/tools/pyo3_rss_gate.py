#!/usr/bin/env python3
"""pyo3_rss_gate.py: memory and reference-count growth of the PyO3 boundary of ``mjbx._native`` (package D8).

    python -I pyo3_rss_gate.py --module-dir <dir that holds the mjbx package> --wheel <the .whl it was unpacked from>
                               --out <evidence.json> [--calls 100000] [--warmup 2000] [--shapes a,b,...]

The wheel is bound to a commit by ``d8_prov.py stamp-wheel`` (run right after ``maturin build``): the evidence records the
wheel sha256, the head it was built from, and whether the imported ``_native`` is byte-identical to the one in the wheel.

For every CALL SHAPE of every exported function (the happy path, the error paths of each exception class, wrong
argument types, large arguments) the gate runs ``--warmup`` calls, then ``--calls`` calls in ``--samples`` blocks. After
every block it collects garbage and records the resident set (``rss``) and the private bytes, so that the evidence holds
``--samples`` + 1 points per run, not two. It also records the change of ``sys.getrefcount`` of every tracked object and
the change of the number of objects the collector knows. The two-point fields (``rss_delta``, ``private_delta`` and the
second-half deltas) are kept as information only; the process memory of a large call moves in steps of about 1 MiB
(the allocator keeps or returns a block), which a two-point difference reads as growth and a slope does not.

Every shape runs ``--reps`` times (default 3), each time in its own interpreter, so that one run cannot hide in the heap
another one grew and one noisy run cannot decide alone (the repetition rule of CPython's ``regrtest -R``). Four SELFCHECK
shapes run the same way: a leak of 16 bytes per call (``malloc`` without ``free``: it measures about 35 B/call, the allocator's chunk size), a
leak of exactly 12 bytes per call (pages committed one by one), a
reference taken and never released, and a NOISE shape that takes and returns 1 MiB on every call and holds 900 KiB for
13 000 calls at a time (it must not be called a leak). The verdicts (Theil-Sen slope of the private bytes, refcount drift 0,
selfchecks that did detect and did not false-alarm) are made by ``d8_gate_report.py``.

Limit that the numbers cannot remove: 1 MiB over 100 000 calls is about 10 bytes per call, so a leak smaller than that
is below what this gate can show; the selfchecks show a ``malloc`` leak (about 35 B/call measured) and an exact 12 B/call
leak (the measured slope is in the evidence).

Standard library only; ``mjbx`` is imported from ``--module-dir`` (an unpacked wheel or a build tree), never from the
interpreter's site-packages, and the file that was imported is recorded with its sha256.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import d8_prov  # noqa: E402

SCHEMA = "d8-evidence/1"
SELFCHECK_LEAK_BYTES = 16
SELFCHECK_SMALL_LEAK_BYTES = 12
NOISE_BLOCK_BYTES = 1 << 20     # taken and returned on every call
NOISE_HELD_BYTES = 900 * 1024   # held for NOISE_HOLD_CALLS calls at a time, then returned
NOISE_HOLD_CALLS = 13_000
DEFAULT_SAMPLES = 20
DEFAULT_REPS = 3


# ------------------------------------------------------------------------------------------------ memory

_WIN: dict = {}


def _win_api():
    """The Windows memory API, built once. ``ctypes`` keeps every Structure class (and its pointer type) alive, so a class
    defined on each call adds objects the collector knows on each sample: 21 samples read as 560 leaked objects."""
    if _WIN:
        return _WIN
    import ctypes
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t), ("PrivateUsage", ctypes.c_size_t)]
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    _WIN.update(ctypes=ctypes, Counters=Counters, k32=k32, psapi=psapi)
    return _WIN


def _memory() -> dict[str, int]:
    """Resident set and private bytes of this process, in bytes."""
    if os.name == "nt":
        w = _win_api()
        c = w["Counters"]()
        c.cb = w["ctypes"].sizeof(c)
        if not w["psapi"].GetProcessMemoryInfo(w["k32"].GetCurrentProcess(), w["ctypes"].byref(c), c.cb):
            raise OSError(w["ctypes"].get_last_error(), "GetProcessMemoryInfo failed")
        return {"rss": int(c.WorkingSetSize), "private": int(c.PrivateUsage)}
    rss = priv = None
    with open("/proc/self/status", encoding="ascii") as fh:
        for line in fh:
            if line.startswith("VmRSS:"):
                rss = int(line.split()[1]) * 1024
            elif line.startswith("RssAnon:"):
                priv = int(line.split()[1]) * 1024
    if rss is None or priv is None:
        raise OSError("no VmRSS/RssAnon in /proc/self/status")
    return {"rss": rss, "private": priv}


# ------------------------------------------------------------------------------------------------ requests

def make_request(keys: int, hinges: int, spacing: float = 0.05) -> dict:
    """A valid ``SampleRequest``: a free root plus ``hinges`` hinges, ``keys`` keys, on the 600 Hz grid."""
    import math
    nq = 7 + hinges
    t_end = spacing * (keys - 1)
    n = int(round(t_end * 600)) + 1
    rows = []
    for i in range(keys):
        rows.append([0.1 * i, 0.02 * i, 0.9, 1.0, 0.0, 0.0, 0.0] + [0.3 * math.sin(i + h) for h in range(hinges)])
    return {"t0": 0.0, "n": n, "key_t": [round(spacing * i, 12) for i in range(keys)],
            "key_q": {"rows": keys, "cols": nq, "data": [x for r in rows for x in r]},
            "tangent": "bessel", "qvel_fc_limit": True,
            "contact_flags": {"rows": n, "cols": 1, "data": [True] * n}, "contact_names": ["foot"],
            "meta": {"joint_names": [f"j{h}" for h in range(hinges)], "model_profile": {"legs": "unknown", "ranges": "unknown"},
                     "model_digest": None, "clip_sha256": None, "pad_s": {"pre": 0.0, "post": 0.0},
                     "sim_time_of_clip_zero_s": 0.0}}


class Shape:
    """One call shape: a name, the function it exercises, a zero-argument callable, the outcome it must have."""

    def __init__(self, name: str, fn: str, kind: str, call, expect: str, args_bytes: int, quiet_stderr: bool = False,
                 tracked=()):
        self.name, self.fn, self.kind, self.call, self.expect = name, fn, kind, call, expect
        self.args_bytes, self.quiet_stderr, self.tracked = args_bytes, quiet_stderr, list(tracked)


def build_shapes(native) -> list[Shape]:
    small = json.dumps(make_request(3, 1))
    large = json.dumps(make_request(11, 8))
    unknown_field = json.dumps({**make_request(3, 1), "surprise": 1})
    reversed_keys = make_request(3, 1)
    reversed_keys["key_t"] = reversed_keys["key_t"][::-1]
    reversed_text = json.dumps(reversed_keys)
    bad_big = "{" + '"k":"' + "x" * 8000 + '"'  # a 8 KB text that is not JSON
    scratch = tempfile.mkdtemp(prefix="d8_pyo3_")  # a readable rig that is not a rig: exit 1 (rejected input)
    bad_rig, bad_clip = os.path.join(scratch, "rig.json"), os.path.join(scratch, "clip.npz")
    with open(bad_rig, "w") as fh:
        fh.write("{}")
    with open(bad_clip, "wb") as fh:
        fh.write(b"not a zip")
    long_args = ["--help"] + ["x" * 120 for _ in range(40)]  # about 4.8 KB of arguments
    sj, br = native.sample_json, native.blender_run
    schema, sampler, internal = native.SchemaError, native.SamplerError, native.InternalError

    def expect_raises(fn, exc, *a):
        def call():
            try:
                fn(*a)
            except exc:
                return
            raise AssertionError(f"{fn.__name__} did not raise {exc.__name__}")
        return call

    def expect_result(fn, check, *a):
        def call():
            r = fn(*a)
            if not check(r):
                raise AssertionError(f"{fn.__name__}: unexpected result {str(r)[:80]!r}")
        return call

    is_json = lambda r: isinstance(r, str) and r.startswith("{")
    is_tuple = lambda code: (lambda r: isinstance(r, tuple) and len(r) == 3 and r[0] == code and isinstance(r[1], str)
                             and isinstance(r[2], str))
    s = []
    s.append(Shape("sample_json.ok_small", "sample_json", "ok", expect_result(sj, is_json, small), "JSON text", len(small),
                   tracked=[small]))
    s.append(Shape("sample_json.ok_large", "sample_json", "ok", expect_result(sj, is_json, large), "JSON text", len(large),
                   tracked=[large]))
    s.append(Shape("sample_json.err_not_json", "sample_json", "error", expect_raises(sj, schema, "{not json"), "SchemaError", 9))
    s.append(Shape("sample_json.err_not_json_8kb", "sample_json", "error", expect_raises(sj, schema, bad_big), "SchemaError",
                   len(bad_big), tracked=[bad_big]))
    s.append(Shape("sample_json.err_unknown_field", "sample_json", "error", expect_raises(sj, schema, unknown_field),
                   "SchemaError", len(unknown_field), tracked=[unknown_field]))
    s.append(Shape("sample_json.err_sampler_refuses", "sample_json", "error", expect_raises(sj, sampler, reversed_text),
                   "SamplerError", len(reversed_text), tracked=[reversed_text]))
    s.append(Shape("sample_json.err_wrong_type", "sample_json", "error", expect_raises(sj, TypeError, 123), "TypeError", 0))
    s.append(Shape("sample_json.err_surrogate", "sample_json", "error", expect_raises(sj, UnicodeEncodeError, "\ud800"),
                   "UnicodeEncodeError", 1))
    s.append(Shape("sample_json.err_no_argument", "sample_json", "error", expect_raises(sj, TypeError), "TypeError", 0))
    s.append(Shape("blender_run.ok_help", "blender_run", "ok", expect_result(br, is_tuple(0), ["--help"]), "(0, str, str)", 6,
                   tracked=[]))
    s.append(Shape("blender_run.ok_large_args", "blender_run", "ok", expect_result(br, lambda r: isinstance(r, tuple) and r[0] in (0, 2), long_args),
                   "(0 or 2, str, str)", sum(map(len, long_args)), tracked=[long_args]))
    s.append(Shape("blender_run.err_usage_exit2", "blender_run", "error", expect_result(br, is_tuple(2), ["no-such-subcommand"]),
                   "exit code 2", 18))
    s.append(Shape("blender_run.err_io_exit3", "blender_run", "error",
                   expect_result(br, is_tuple(3), ["plan", "--rig", "nowhere.json", "--clip", "nowhere.npz", "--out-dir", "o"]),
                   "exit code 3", 50))
    s.append(Shape("blender_run.err_data_exit1", "blender_run", "error",
                   expect_result(br, is_tuple(1), ["plan", "--rig", bad_rig, "--clip", bad_clip, "--out-dir", os.path.join(scratch, "o")]),
                   "exit code 1", 100))
    s.append(Shape("blender_run.err_panic_exit4", "blender_run", "error", expect_result(br, is_tuple(4), ["selftest-panic"]),
                   "exit code 4 (panic caught)", 14, quiet_stderr=True))
    s.append(Shape("blender_run.err_str_instead_of_list", "blender_run", "error", expect_raises(br, TypeError, "--help"),
                   "TypeError", 6))
    s.append(Shape("blender_run.err_item_not_str", "blender_run", "error", expect_raises(br, TypeError, [1]), "TypeError", 1))
    s.append(Shape("blender_run.err_no_argument", "blender_run", "error", expect_raises(br, TypeError), "TypeError", 0))
    s.append(Shape("_selftest_panic.internal_error", "_selftest_panic", "error", expect_raises(native._selftest_panic, internal),
                   "InternalError", 0, quiet_stderr=True))
    return s


# ------------------------------------------------------------------------------------------------ one shape

def _refcounts(objs: list) -> list[int]:
    return [sys.getrefcount(o) for o in objs]


def run_shape(shape: Shape, module, native, calls: int, warmup: int, samples: int = DEFAULT_SAMPLES) -> dict:
    tracked = [module, native, native.sample_json, native.blender_run, native._selftest_panic, native.MjbxError,
               native.SchemaError, native.SamplerError, native.InternalError, *shape.tracked]
    names = ["mjbx", "mjbx._native", "sample_json", "blender_run", "_selftest_panic", "MjbxError", "SchemaError", "SamplerError",
             "InternalError"] + [f"arg{i}" for i in range(len(shape.tracked))]
    saved_fd = None
    if shape.quiet_stderr:  # a caught panic prints its message once per call: keep it out of the log
        sys.stderr.flush()
        saved_fd = os.dup(2)
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, 2)
        os.close(devnull)
    try:
        call = shape.call
        shape.call()  # the first call proves the outcome; a wrong outcome stops the shape
        for _ in range(warmup):
            call()
        gc.collect()
        m0, r0, g0 = _memory(), _refcounts(tracked), len(gc.get_objects())
        points = [{"n": 0, "rss": m0["rss"], "private": m0["private"]}]
        done = 0
        t0 = time.perf_counter()
        for k in range(1, samples + 1):
            upto = calls * k // samples
            for _ in range(upto - done):
                call()
            done = upto
            gc.collect()
            m = _memory()
            points.append({"n": done, "rss": m["rss"], "private": m["private"]})
        seconds = time.perf_counter() - t0
        gc.collect()
        m1, r1, g1 = _memory(), _refcounts(tracked), len(gc.get_objects())
    finally:
        if saved_fd is not None:
            os.dup2(saved_fd, 2)
            os.close(saved_fd)
    drift = {n: b - a for n, a, b in zip(names, r0, r1) if b != a}
    mid = next((p for p in points if p["n"] >= calls // 2), points[-1])
    return {"name": shape.name, "function": shape.fn, "kind": shape.kind, "expect": shape.expect, "calls": calls,
            "warmup": warmup, "arg_bytes": shape.args_bytes, "seconds": round(seconds, 2), "samples": points,
            "rss_before": m0["rss"], "rss_after": m1["rss"], "rss_delta": m1["rss"] - m0["rss"],
            "rss_second_half_delta": m1["rss"] - mid["rss"],
            "private_delta": m1["private"] - m0["private"], "private_second_half_delta": m1["private"] - mid["private"],
            "refcount_tracked": len(tracked), "refcount_changes": drift, "refcount_delta": sum(abs(v) for v in drift.values()),
            "gc_objects_delta": g1 - g0}


# ------------------------------------------------------------------------------------------------ selfchecks

SELFCHECKS = ("selfcheck.rss_leak", "selfcheck.rss_leak_small", "selfcheck.refcount_leak", "selfcheck.noise_bimodal")


def _libc():
    import ctypes
    libc = ctypes.cdll.msvcrt if os.name == "nt" else ctypes.CDLL(None)
    libc.malloc.restype = ctypes.c_void_p
    libc.malloc.argtypes = [ctypes.c_size_t]
    libc.free.argtypes = [ctypes.c_void_p]
    libc.memset.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
    return libc


def _exact_leak(per_call: int):
    """A call that leaks exactly ``per_call`` bytes on average: it commits (Windows) or touches (Linux) one more page of a
    reserved region each time the calls so far have used up the pages already taken. ``malloc`` cannot do this: it rounds a
    12-byte request up to a 32-byte chunk, so a ``malloc`` leak measures about 35 B/call whatever the request."""
    page, size = 4096, 64 << 20
    state = {"k": 0, "pages": 0}
    if os.name == "nt":
        import ctypes
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.VirtualAlloc.restype = ctypes.c_void_p
        k32.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32, ctypes.c_uint32]
        base = k32.VirtualAlloc(None, size, 0x2000, 0x04)  # MEM_RESERVE, PAGE_READWRITE
        if not base:
            raise OSError("VirtualAlloc(reserve) failed")

        def take(i: int) -> None:
            if not k32.VirtualAlloc(base + i * page, page, 0x1000, 0x04):  # MEM_COMMIT
                raise OSError("VirtualAlloc(commit) failed")
    else:
        import mmap
        region = mmap.mmap(-1, size)

        def take(i: int) -> None:
            region[i * page] = 1  # the first touch makes the page resident

    def call() -> None:
        state["k"] += 1
        while state["pages"] * page < state["k"] * per_call:
            take(state["pages"])
            state["pages"] += 1
    return call


def run_selfcheck(kind: str, module, native, calls: int, warmup: int, samples: int = DEFAULT_SAMPLES) -> dict:
    """Inject a leak (or a harmless one-off memory pattern) per call and measure it with the same code path as a real shape."""
    if kind == "selfcheck.rss_leak":
        libc = _libc()

        def call():
            p = libc.malloc(SELFCHECK_LEAK_BYTES)  # never freed; touched so that the page is resident
            libc.memset(p, 1, SELFCHECK_LEAK_BYTES)
        sh = Shape(kind, "(injected)", "selfcheck", call, "leak", 0)
    elif kind == "selfcheck.rss_leak_small":
        call = _exact_leak(SELFCHECK_SMALL_LEAK_BYTES)
        sh = Shape(kind, "(injected)", "selfcheck", call, "leak", 0)
    elif kind == "selfcheck.noise_bimodal":
        libc = _libc()
        state = {"n": 0, "held": None}

        def call():
            # a block taken and returned on every call (the allocator keeps or returns it: steps of about 1 MiB), and a
            # 900 KiB block held for 13 000 calls at a time: the memory toggles between two levels and has no trend
            p = libc.malloc(NOISE_BLOCK_BYTES)
            libc.memset(p, 1, NOISE_BLOCK_BYTES)
            libc.free(p)
            state["n"] += 1
            if state["n"] % NOISE_HOLD_CALLS == 0:
                if state["held"] is None:
                    state["held"] = libc.malloc(NOISE_HELD_BYTES)
                    libc.memset(state["held"], 1, NOISE_HELD_BYTES)
                else:
                    libc.free(state["held"])
                    state["held"] = None
        sh = Shape(kind, "(injected)", "selfcheck", call, "no leak", 0)
    else:
        import ctypes
        victim = ["a reference that is taken and never released"]
        inc = ctypes.pythonapi.Py_IncRef
        inc.argtypes = [ctypes.py_object]

        def call():
            inc(victim)
        sh = Shape(kind, "(injected)", "selfcheck", call, "leak", 0, tracked=[victim])
    return run_shape(sh, module, native, calls, warmup, samples)


# ------------------------------------------------------------------------------------------------ main

def _import(module_dir: str):
    sys.path.insert(0, module_dir)
    import importlib
    mod = importlib.import_module("mjbx")
    native = mod._native
    return mod, native


def child(a: argparse.Namespace) -> int:
    module, native = _import(a.module_dir)
    if a.shape.startswith("selfcheck."):
        rec = run_selfcheck(a.shape, module, native, a.calls, a.warmup, a.samples)
    else:
        shape = next(s for s in build_shapes(native) if s.name == a.shape)
        rec = run_shape(shape, module, native, a.calls, a.warmup, a.samples)
    sys.stdout.write("RESULT " + json.dumps(rec) + "\n")
    return 0


def _wheel_block(a: argparse.Namespace, native_sha: str) -> dict:
    """What binds the measured module to a wheel and the wheel to a commit (empty when no wheel was given)."""
    if not a.wheel:
        return {}
    wheel = Path(a.wheel)
    try:
        data = wheel.read_bytes()
        side = json.loads(Path(str(wheel) + ".d8-build.json").read_text(encoding="utf-8"))
        with zipfile.ZipFile(wheel) as z:
            members = [n for n in z.namelist() if n.rsplit("/", 1)[-1].startswith("_native.")]
            inside = hashlib.sha256(z.read(members[0])).hexdigest() if len(members) == 1 else ""
    except (OSError, ValueError, zipfile.BadZipFile, KeyError):
        return {"name": wheel.name, "readable": False}
    sha = hashlib.sha256(data).hexdigest()
    return {"name": wheel.name, "readable": True, "sha256": sha, "sidecar_sha256": side.get("sha256"),
            "git_head": side.get("git_head", ""), "tree": side.get("tree", ""), "dirty": side.get("dirty", True),
            "verified": bool(side.get("verified")), "native_in_wheel_sha256": inside, "native_matches_wheel": bool(inside) and inside == native_sha}


def parent(a: argparse.Namespace) -> int:
    mod, native = _import(a.module_dir)
    path = os.path.realpath(native.__file__)
    with open(path, "rb") as fh:
        sha = hashlib.sha256(fh.read()).hexdigest()
    under = os.path.realpath(path).startswith(os.path.realpath(a.module_dir))
    all_shapes = [s.name for s in build_shapes(native)]
    chosen = [x for x in a.shapes.split(",") if x] or all_shapes
    unknown = [x for x in chosen if x not in all_shapes]
    if unknown:
        raise SystemExit(f"unknown shapes: {unknown}")
    doc: dict = {"schema": SCHEMA, "check": "pyo3_rss",
                 "host": {"system": platform.system(), "machine": platform.machine(), "python": platform.python_version(),
                          "impl": platform.python_implementation()},
                 "module": {"file": os.path.basename(path), "sha256": sha, "version": mod.__version__, "from_module_dir": under,
                            "functions": sorted(n for n in dir(native) if not n.startswith("__") and callable(getattr(native, n))
                                                and not isinstance(getattr(native, n), type))},
                 "params": {"calls": a.calls, "warmup": a.warmup, "samples": a.samples, "reps": a.reps,
                            "selfcheck_leak_bytes_per_call": SELFCHECK_LEAK_BYTES,
                            "selfcheck_small_leak_bytes_per_call": SELFCHECK_SMALL_LEAK_BYTES},
                 "provenance": d8_prov.collect(Path(__file__).resolve().parent.parent),
                 "argv": sys.argv[1:],
                 "all_shapes": all_shapes, "shapes": [], "selfchecks": [], "errors": []}
    doc["module"]["wheel"] = _wheel_block(a, sha)
    jobs = [(n, False) for n in chosen] + [(n, True) for n in SELFCHECKS]
    for rep in range(1, a.reps + 1):
        for name, is_self in jobs:
            argv = [sys.executable, "-I", os.path.abspath(__file__), "--child", "--shape", name, "--module-dir", a.module_dir,
                    "--calls", str(a.calls), "--warmup", str(a.warmup), "--samples", str(a.samples)]
            r = subprocess.run(argv, capture_output=True, text=True)
            line = next((ln for ln in r.stdout.splitlines() if ln.startswith("RESULT ")), None)
            if r.returncode != 0 or line is None:
                doc["errors"].append({"shape": name, "rep": rep, "exit": r.returncode, "stderr": r.stderr[-600:],
                                      "stdout": r.stdout[-300:]})
                print(f"[pyo3_rss] {name} rep {rep}: ERROR exit {r.returncode}", flush=True)
                continue
            rec = json.loads(line[len("RESULT "):])
            rec["rep"] = rep
            (doc["selfchecks"] if is_self else doc["shapes"]).append(rec)
            print(f"[pyo3_rss] {name} rep {rep}: private {rec['private_delta']:+d} B (2nd half {rec['private_second_half_delta']:+d}), "
                  f"rss {rec['rss_delta']:+d} B, refcount drift {rec['refcount_delta']}, gc objects {rec['gc_objects_delta']:+d}, "
                  f"{rec['seconds']} s", flush=True)
    with open(a.out, "w", encoding="ascii") as fh:
        json.dump(doc, fh, indent=2)
        fh.write("\n")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--module-dir", required=True)
    ap.add_argument("--wheel", default="", help="the wheel the module dir was unpacked from (needs its .d8-build.json)")
    ap.add_argument("--out", default="")
    ap.add_argument("--calls", type=int, default=100_000)
    ap.add_argument("--warmup", type=int, default=2_000)
    ap.add_argument("--samples", type=int, default=DEFAULT_SAMPLES, help="blocks per run; samples + 1 memory points are recorded")
    ap.add_argument("--reps", type=int, default=DEFAULT_REPS, help="independent runs per shape (the verdict needs all of them)")
    ap.add_argument("--shapes", default="")
    ap.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--shape", default="", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.child:
        return child(a)
    if not a.out:
        ap.error("--out is required")
    return parent(a)


if __name__ == "__main__":
    sys.exit(main())
