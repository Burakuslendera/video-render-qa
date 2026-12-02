"""machine-idle: is the machine clean enough to measure? Never touches any process; only lists them."""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import psutil

from .common import (RESULT_FAIL, RESULT_PASS, envelope, gpu_lock_dir, lock_is_stale, read_lock_owner,
                     utf8_stdout, write_json)
from .gpu_lock import RC_LOCK_SETUP, UNREADABLE, LockSetupError

# Process names counted as render/measurement jobs (lower case)
RENDER_NAMES = {"ffmpeg.exe", "chrome-headless-shell.exe", "remotion.exe", "manim.exe", "ffprobe.exe",
                "ffmpeg", "chrome-headless-shell", "remotion", "manim", "ffprobe"}
GAME_ROOT_PATTERNS = (os.sep + "steamapps" + os.sep + "common", os.sep + "epic games" + os.sep)
GAME_EXCLUDE = {"blender.exe", "blender-launcher.exe", "blender"}
HOME = str(Path.home())
PYTHON_NAMES = {"python.exe", "pythonw.exe", "python", "python3"}
CMDLINE_NAMES = {"blender.exe", "blender", "chrome.exe", "chrome", "node.exe", "node"}
# this toolkit's own processes are never render jobs. Only the executable, the -m module and the script's
# file name are compared with these; directory names and other arguments never are.
OWN_PACKAGES = {"render_qa", "render-qa", "pytest", "_pytest"}
OWN_ENTRY_POINTS = {"frame-hash", "seek-parity", "resource-sampler", "audio-sync", "color-check", "cut-jump",
                    "head-angle-error", "summary", "machine-idle", "pytest", "py.test"}
_RENDER_SCRIPT = re.compile(r"(^|[_\-.])(render|bake|blender|bpy)([_\-.]|$)")


# Interpreter flags that take their value as the next argument (attached forms like `-Xutf8` need no skip).
_VALUE_FLAGS = frozenset({"-X", "-W", "-Q", "--check-hash-based-pycs"})


def _base(token: str) -> str:
    b = re.split(r"[\\/]", token.strip("\"'"))[-1].lower()
    return b.removesuffix(".exe")


def _is_own_entry(token: str) -> bool:
    """Is this executable or script file one of this toolkit's entry points (by file name only)?"""
    stem = _base(token).removesuffix(".py").removesuffix("-script")
    return stem in OWN_ENTRY_POINTS or stem in OWN_PACKAGES


def classify_python(cmdline: list[str]) -> str | None:
    """Kind of render job a Python command line is, or None. Looks at the module (-m), the script name and
    a `render` subcommand; directory names are ignored (a checkout called e.g. video-render-qa is not a render,
    and neither is a render whose output directory happens to be called render-qa)."""
    toks = [t for t in cmdline if t]
    if not toks or _is_own_entry(toks[0]):
        return None
    args = toks[1:]
    i = 0
    while i < len(args):
        t = args[i]
        if t == "-m" and i + 1 < len(args):
            mod = args[i + 1].lower()
            if mod.split(".")[0] in ("manim", "manimlib", "bpy"):
                return f"python -m {mod}"
            if mod in OWN_ENTRY_POINTS or mod.split(".")[0] in OWN_PACKAGES:
                return None
            rest = [a.lower() for a in args[i + 2:]]
            return "python (render subcommand)" if "render" in rest else None
        if t == "-c":
            return "python -c (bpy)" if i + 1 < len(args) and "import bpy" in args[i + 1] else None
        if t in _VALUE_FLAGS:
            i += 2  # the flag's value (e.g. `-X utf8`) is not the script
            continue
        if t.startswith("-"):
            i += 1
            continue
        if _is_own_entry(t):
            return None
        stem = _base(t).removesuffix(".py")
        if stem.startswith("manim") or _RENDER_SCRIPT.search(stem):
            return f"python script ({_base(t)})"
        rest = [a.lower() for a in args[i + 1:]]
        return "python (render subcommand)" if "render" in rest else None
    return None


def classify(name: str, cmdline: list[str]) -> str | None:
    """Render-job kind of a process, 'blender-gui' for an interactive Blender, or None."""
    n = name.lower()
    if n in ("blender.exe", "blender"):
        return "blender -b" if any(x in ("-b", "--background") for x in cmdline) else "blender-gui"
    if n in RENDER_NAMES:
        return n
    if n in ("chrome.exe", "chrome"):
        return "chrome --headless" if any(x.startswith("--headless") for x in cmdline) else None
    if n in ("node.exe", "node"):
        low = [_base(t) for t in cmdline]
        is_remotion = any(t.startswith(("remotion", "manim")) or t == "@remotion" for t in low)
        if is_remotion and any(t in ("render", "still", "benchmark") for t in low):
            return "node (remotion render)"
        return None
    if n in PYTHON_NAMES:
        return classify_python(cmdline)
    return None


def _shorten(text: str, n: int = 160) -> str:
    text = text.replace(HOME, "~")
    return text if len(text) <= n else text[: n - 1] + "..."


def _gpu_query() -> dict:
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
             "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
        name, util, used_mb, total_mb, temp, power = [x.strip() for x in r.stdout.strip().splitlines()[0].split(",")]
        d = {"name": name, "utilization_pct": float(util), "memory_mb": float(used_mb),
             "memory_total_mb": float(total_mb)}
        try:
            d["temperature_c"] = float(temp)
            d["power_w"] = float(power)
        except ValueError:
            pass
        return d
    except Exception as e:
        return {"error": str(e)}


def _gpu_processes() -> list[str]:
    try:
        r = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=10)
        names = []
        for line in r.stdout.strip().splitlines():
            pid, _, path = line.partition(",")
            names.append(f"{os.path.basename(path.strip())} ({pid.strip()})")
        return names
    except Exception:
        return []


def _cmdline(p: psutil.Process) -> list[str]:
    try:
        return p.cmdline()
    except Exception:
        return []


def machine_state(interval: float = 1.0, exclude_pids: set[int] | None = None) -> dict:
    """CPU/GPU load, running render processes, Blender GUI and game/application processes, GPU lock."""
    exclude = set(exclude_pids or set())
    exclude.add(os.getpid())
    try:
        for a in psutil.Process().parents():
            exclude.add(a.pid)
    except Exception:
        pass
    procs = {}
    for p in psutil.process_iter(["pid", "name", "exe"]):
        try:
            p.cpu_percent(None)
            procs[p.pid] = p
        except Exception:
            pass
    gpu1 = _gpu_query()
    system_cpu = psutil.cpu_percent(interval=interval)
    gpu2 = _gpu_query()
    ncpu = psutil.cpu_count() or 1

    render, blender_gui, games, busy = [], [], [], []
    for pid, p in procs.items():
        try:
            name = (p.info.get("name") or "").lower()
            cpu = p.cpu_percent(None) / ncpu
            exe = (p.info.get("exe") or "").lower()
        except Exception:
            continue
        if pid in exclude:
            continue
        rec = {"pid": pid, "name": p.info.get("name"), "cpu_pct": round(cpu, 1)}
        needs_cmd = name in CMDLINE_NAMES or name in PYTHON_NAMES or name in RENDER_NAMES
        cmd = _cmdline(p) if needs_cmd else []
        kind = classify(name, cmd)
        if kind == "blender-gui":
            blender_gui.append(rec | {"note": "GUI process; never touched"})
            continue
        if kind:
            render.append(rec | {"kind": kind, "command": _shorten(" ".join(cmd))})
            continue
        if any(d in exe for d in GAME_ROOT_PATTERNS) and name not in GAME_EXCLUDE and "launcher" not in name:
            games.append(rec | {"note": "application/game from a Steam/Epic library; never touched"})
            continue
        if pid == 0 or name in ("system idle process",):
            continue
        if cpu >= 3.0:
            busy.append(rec)

    busy.sort(key=lambda k: -k["cpu_pct"])
    gpu_util = max(gpu1.get("utilization_pct", 0) or 0, gpu2.get("utilization_pct", 0) or 0)
    lock_config_error = None
    try:
        lock = gpu_lock_dir()
    except LockSetupError as e:       # a malformed paths.gpu_lock: record it, never a traceback in every tool
        lock, lock_config_error = None, e.message
    owner = read_lock_owner(lock) if lock is not None else None
    lock_state = None
    blockers = []
    if lock_config_error is not None:
        blockers.append(f"GPU lock setting is invalid: {lock_config_error}")
    if owner is not None:
        stale, why = lock_is_stale(lock)
        shown = {"unreadable": True} if owner is UNREADABLE else owner
        lock_state = {"owner": shown, "stale": stale, "reason": why}
        mine = isinstance(owner, dict) and owner.get("pid") == os.getpid()
        if not stale and not mine:
            who = owner.get("owner", "?") if isinstance(owner, dict) and owner else "?"
            blockers.append(f"GPU lock is held: {who} ({why})")
    if system_cpu > 20:
        blockers.append(f"CPU {system_cpu:.0f}% (>20)")
    if gpu_util > 20:
        blockers.append(f"GPU {gpu_util:.0f}% (>20)")
    if render:
        blockers.append(f"{len(render)} render process(es) running")
    # Steam/Epic processes count only while they use CPU (idle ones such as wallpaper apps are listed)
    heavy_games = [o for o in games if o["cpu_pct"] >= 2.0]
    if heavy_games:
        blockers.append("application/game is loading the machine: "
                        + ", ".join(f'{o["name"]} {o["cpu_pct"]}%' for o in heavy_games))
    mem = psutil.virtual_memory()
    return {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "idle": not blockers,
        "blockers": blockers,
        "cpu_pct": round(system_cpu, 1),
        "cpu_cores": ncpu,
        "ram_used_pct": mem.percent,
        "ram_free_mb": round(mem.available / 2**20),
        "gpu": gpu2 if "error" not in gpu2 else gpu1,
        "gpu_utilization_peak_pct": gpu_util,
        "gpu_processes": _gpu_processes(),
        "gpu_lock": lock_state,
        "gpu_lock_folder": str(lock) if lock is not None else None,   # None: no lock opted in (the default)
        "gpu_lock_config_error": lock_config_error,
        "render_processes": render,
        "blender_gui": blender_gui,
        "game_processes": games,
        "busy_processes": busy[:10],
        "sample_interval_s": interval,
    }


def main(argv=None):
    utf8_stdout()
    ap = argparse.ArgumentParser(
        prog="machine-idle",
        description="Is the machine idle before a measurement? CPU/GPU load, render processes, Blender GUI, "
                    "games, GPU lock. Never touches any process. Exit code: 0 idle, 1 busy, 3 the GPU lock setting is invalid.")
    ap.add_argument("--interval", type=float, default=1.0, help="CPU sampling time (s)")
    ap.add_argument("--output", "-o", help="JSON output file")
    a = ap.parse_args(argv)
    d = machine_state(a.interval)
    if d.get("gpu_lock_config_error"):     # a broken lock setting is a setup problem (3), not "the machine is busy" (1)
        print(f"machine-idle: {d['gpu_lock_config_error']}", file=sys.stderr)
        return RC_LOCK_SETUP
    z = envelope("machine-idle", result=RESULT_PASS if d["idle"] else RESULT_FAIL,
                 summary="machine idle" if d["idle"] else "; ".join(d["blockers"]),
                 criterion="CPU<=20%, GPU<=20%, no render process, no busy game, GPU lock free (only when a lock folder is set: the lock is opt-in)", machine=d)
    write_json(z, a.output)
    return 0 if d["idle"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
