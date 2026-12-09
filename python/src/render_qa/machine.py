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

from .common import (RESULT_FAIL, RESULT_NOTM, RESULT_PASS, envelope, gpu_lock_dir, lock_is_stale, read_lock_owner,
                     redact_command, utf8_stdout, write_json)
from .pathscrub import safe_name, scrub_text, scrub_value
from .gpu_lock import RC_LOCK_SETUP, UNREADABLE, LockSetupError
from .config import ConfigError
from .config import guard as _config_guard


# ---------------------------------------------------------------- load thresholds (pre-registered)
# Written down BEFORE any measured run was looked at. The numbers and their reasons are in docs/CONFIG.md
# ("Machine load"). CPU and GPU keep the 20% blockers this module always had; a 1 s window is now read
# more than once and the worst reading counts, so the rule is never looser than before.
LOAD_CPU_PCT = 20.0          # threshold-source: S (provisional, agent-set 2026-12-06, pending owner label; pre-registered external CPU blocker in docs/CONFIG.md)
LOAD_GPU_PCT = 20.0          # threshold-source: S (provisional, agent-set 2026-12-06, pending owner label; pre-registered external GPU blocker in docs/CONFIG.md)
LOAD_RAM_USED_PCT = 90.0     # threshold-source: S (provisional, agent-set 2026-12-06, pending owner label; pre-registered RAM paging-risk blocker in docs/CONFIG.md)
LOAD_RAM_FREE_MB = 2048.0    # threshold-source: S (provisional, agent-set 2026-12-06, pending owner label; pre-registered minimum free RAM blocker in docs/CONFIG.md)
LOAD_SUSTAINED_S = 2.0       # threshold-source: S (provisional, agent-set 2026-12-06, pending owner label; pre-registered sustained load window in docs/CONFIG.md)
LOAD_MIN_COVERAGE = 0.9      # threshold-source: S (provisional, agent-set 2026-12-06, pending owner label; pre-registered minimum watched time fraction in docs/CONFIG.md)
MIN_WATCH_FRACTION = 0.25    # threshold-source: S (provisional, agent-set 2026-12-06, pending owner label; minimum interval fraction for a valid sample row)
PRE_SAMPLES = 2              # threshold-source: S (provisional, agent-set 2026-12-06, pending owner label; pre-check sample count in docs/CONFIG.md)
PRE_INTERVAL_S = 1.0         # threshold-source: S (provisional, agent-set 2026-12-06, pending owner label; pre-check sample interval in seconds)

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
    """nvidia-smi reading, or {"error": ...}: a failed read is never a 0% reading."""
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
             "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
        if r.returncode != 0:
            return {"error": f"nvidia-smi exit {r.returncode}"}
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
        return {"error": f"{type(e).__name__}: {e}"}


def _open_pdh():
    """A PDH GPU reader (Windows, all adapters) or None. Used when nvidia-smi cannot be read."""
    try:
        from .pdh_gpu import PdhGpu
        return PdhGpu()
    except Exception:
        return None


def external_gpu_pct(data: dict, exclude_pids: set[int], system_util: float | None = None) -> float | None:
    """GPU engine use (0..100) of every process NOT in `exclude_pids`, from one PDH collection; None when the
    table holds no engine instance at all (unreadable, never 0%).

    What is used, exactly: per adapter and engine type (3D, Copy, VideoDecode, Compute_0 ...) the outside
    processes are SUMMED (capped at 100) and the busiest type counts. When nvidia-smi's system wide
    `utilization.gpu` (`system_util`, which includes the measured tree) is readable, the result is at least
    `system_util` minus the tree's own busiest engine type, so a load split over several engine types (3D plus
    Compute) is not under-counted. Without the per-type table the per-process totals are summed per adapter
    (an overestimate)."""
    by_type = data.get("engine_by_type")
    acc: dict = {}
    tree_acc: dict = {}
    if by_type:
        for (pid, luid, etype), pct in by_type.items():
            tgt = acc if pid not in exclude_pids else tree_acc
            tgt[(luid, etype)] = tgt.get((luid, etype), 0.0) + pct
    elif data.get("engine"):
        for (pid, luid), pct in data["engine"].items():
            if pid not in exclude_pids:
                acc[luid] = acc.get(luid, 0.0) + pct
    else:
        return None
    ext = min(100.0, max(acc.values(), default=0.0))
    if system_util is not None:
        ext = max(ext, system_util - min(100.0, max(tree_acc.values(), default=0.0)))
    return round(min(100.0, max(0.0, ext)), 1)


def _pdh_util(pdh) -> float | None:
    """Busiest engine's utilization (0..100) from one PDH collection, or None on any failure."""
    try:
        return external_gpu_pct(pdh.collect(), set())
    except Exception:
        return None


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


def gpu_presence() -> dict:
    """Is there a GPU at all? {"present": True | False | None, "evidence": [...]}. False (absent) only when it is
    MEASURED: nvidia-smi is missing or lists no GPU AND the adapter list (Windows DXGI; Linux /sys/class/drm)
    is empty. Anything unclear is None (unknown), never False."""
    ev: list[str] = []
    positive = False
    nv_negative = False
    try:
        r = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=10)
        if r.returncode == 0 and re.search(r"^GPU \d+", r.stdout, re.M):
            positive = True
            ev.append("nvidia-smi lists a GPU")
        elif r.returncode == 0:
            nv_negative = True
            ev.append("nvidia-smi lists no GPU")
        else:
            ev.append(f"nvidia-smi exit {r.returncode}")
    except FileNotFoundError:
        nv_negative = True
        ev.append("nvidia-smi not found")
    except Exception as e:
        ev.append(f"nvidia-smi failed: {type(e).__name__}")
    ad_negative = False
    if sys.platform == "win32":
        from .pdh_gpu import adapter_names_checked
        names = adapter_names_checked()
        if names is None:
            ev.append("DXGI adapter list unreadable")
        else:
            real = [n for n in names.values() if "basic render" not in n.lower()]
            if real:
                positive = True
                ev.append(f"DXGI lists {len(real)} GPU adapter(s)")
            else:
                ad_negative = True
                ev.append("DXGI lists no GPU adapter")
    elif sys.platform.startswith("linux"):
        cards = [c for c in Path("/sys/class/drm").glob("card*") if re.fullmatch(r"card\d+", c.name)] \
            if Path("/sys/class/drm").is_dir() else None
        if cards is None:
            ev.append("no /sys/class/drm (cannot tell)")       # unknown, not absent
        elif cards:
            positive = True
            ev.append(f"{len(cards)} DRM card(s)")
        else:
            ad_negative = True
            ev.append("no DRM card")
    else:
        ev.append("adapter list not available on this OS")
    present = True if positive else (False if (nv_negative and ad_negative) else None)
    return {"present": present, "evidence": ev}


def ram_pressure(used_pct: float, available_mb: float) -> str | None:
    """Reason text when RAM is tight enough to distort a timing (paging), else None."""
    if used_pct > LOAD_RAM_USED_PCT:
        return f"RAM {used_pct:.0f}% used (>{LOAD_RAM_USED_PCT:.0f})"
    if available_mb < LOAD_RAM_FREE_MB:
        return f"RAM {available_mb:.0f} MB available (<{LOAD_RAM_FREE_MB:.0f})"
    return None


THRESHOLDS = {
    "ext_cpu_pct": LOAD_CPU_PCT, "ext_gpu_pct": LOAD_GPU_PCT, "ram_used_pct": LOAD_RAM_USED_PCT,
    "ram_free_mb": LOAD_RAM_FREE_MB, "sustained_s": LOAD_SUSTAINED_S, "min_coverage": LOAD_MIN_COVERAGE, "pre_samples": PRE_SAMPLES,
    "pre_interval_s": PRE_INTERVAL_S,
}


def _stat(values: list[float], weights: list[float], limit: float) -> dict:
    """Time-weighted mean / max of the readings, and how long (s) a row of readings above `limit` lasted
    (needs 2+ readings in a row)."""
    best_t = cur_t = 0.0
    best_n = cur_n = 0
    for v, w in zip(values, weights):
        if v > limit:
            cur_t += w
            cur_n += 1
        else:
            cur_t, cur_n = 0.0, 0
        if cur_t > best_t:
            best_t, best_n = cur_t, cur_n
    sustained = round(best_t, 3) if best_n >= 2 else 0.0
    tw = sum(weights) or 1.0
    mean = sum(v * w for v, w in zip(values, weights)) / tw
    return {"mean": round(mean, 2), "max": round(max(values), 2),
            "over_limit": sum(1 for v in values if v > limit), "sustained_s": sustained,
            "noisy": mean > limit or sustained >= LOAD_SUSTAINED_S}


def assess_during(rows: list[dict], interval: float, *, gpu_watched: bool, gpu_error: str | None = None,
                  command_s: float | None = None, gpu_presence_: dict | None = None) -> dict:
    """Judge the load of OTHER processes while the command ran. `rows` are samples.csv rows (cpu_external_pct,
    ext_gpu_engine_pct (None = not observed), ram_used_pct, ram_available_mb, ram_external_mb, watch_s = the
    time the row's counters cover). Rows that cover less than MIN_WATCH_FRACTION of the interval (the row taken
    at start, a sliver at the end) are not judged. Noisy: the time-weighted mean over the run is above the
    limit, or the limit was exceeded for LOAD_SUSTAINED_S in a row (a single spike never decides). With
    `command_s` (the command's wall time) the watched share must reach LOAD_MIN_COVERAGE, else the run was not
    watched: a gap. Not observed is a gap, never zero. A GPU shown to be absent (`gpu_presence_`) is no gap."""
    reasons: list[str] = []
    gaps: list[str] = []
    allrows = rows
    floor = max(0.05, MIN_WATCH_FRACTION * interval)
    rows = [r for r in allrows if float(r.get("watch_s", interval)) >= floor]
    weights = [float(r.get("watch_s", interval)) for r in rows]
    out: dict = {"sample_count": len(rows), "rows_total": len(allrows), "interval_s": interval}
    watched = sum(weights)
    if command_s:
        out["coverage"] = round(min(1.0, watched / command_s), 3)
        out["watched_s"] = round(watched, 3)
        out["command_s"] = round(command_s, 3)
    if not rows:
        gaps.append("during: no interval of the run was watched (it ended before a full sample)")
        out.update(ext_cpu=None, ext_gpu=None, ram=None, gpu="unobservable")
        return out | {"noisy_reasons": reasons, "gaps": gaps}
    if command_s and watched / command_s < LOAD_MIN_COVERAGE:
        gaps.append(f"during: only {100 * watched / command_s:.0f}% of the command's time was watched "
                    f"(need {100 * LOAD_MIN_COVERAGE:.0f}%)")
    cpu = _stat([float(r["cpu_external_pct"]) for r in rows], weights, LOAD_CPU_PCT)
    out["ext_cpu"] = cpu
    if cpu["noisy"]:
        reasons.append(f"during: external CPU mean {cpu['mean']}% max {cpu['max']}% sustained {cpu['sustained_s']} s "
                       f"(limit {LOAD_CPU_PCT:.0f}%)")
    absent = gpu_presence_ is not None and gpu_presence_.get("present") is False
    gv = [(float(r["ext_gpu_engine_pct"]), w) for r, w in zip(rows, weights) if r.get("ext_gpu_engine_pct") is not None]
    if absent:
        out["ext_gpu"] = None
        out["gpu"] = "absent"
        out["gpu_presence"] = gpu_presence_
    elif gpu_watched:
        out["gpu"] = "watched"
        if not gv:
            gaps.append("during: external GPU load could not be observed" + (f" ({gpu_error})" if gpu_error else ""))
            out["ext_gpu"] = None
            out["gpu"] = "unobservable"
        else:
            g = _stat([v for v, _ in gv], [w for _, w in gv], LOAD_GPU_PCT)
            out["ext_gpu"] = g | {"observed_samples": len(gv)}
            if g["noisy"]:
                reasons.append(f"during: external GPU mean {g['mean']}% max {g['max']}% sustained {g['sustained_s']} s "
                               f"(limit {LOAD_GPU_PCT:.0f}%)")
            if len(gv) < len(rows):
                gaps.append(f"during: external GPU load observed in {len(gv)} of {len(rows)} samples"
                            + (f" ({gpu_error})" if gpu_error else ""))
    else:
        # --no-gpu: the GPU is not watched, and no measurement shows there is none: unknown, never clean
        out["ext_gpu"] = None
        out["gpu"] = "not watched"
        gaps.append("during: the GPU was not watched (--no-gpu) and no measurement shows the machine has none")
    tight = [ram_pressure(float(r["ram_used_pct"]), float(r["ram_available_mb"])) is not None for r in rows]
    best_t = cur_t = 0.0
    best_n = cur_n = 0
    for t_, w in zip(tight, weights):
        if t_:
            cur_t += w
            cur_n += 1
        else:
            cur_t, cur_n = 0.0, 0
        if cur_t > best_t:
            best_t, best_n = cur_t, cur_n
    sustained = round(best_t, 3) if best_n >= 2 else 0.0
    ext = [float(r["ram_external_mb"]) for r in rows]
    frac = sum(w for t_, w in zip(tight, weights) if t_) / (watched or 1.0)
    out["ram"] = {"peak_used_pct": max(float(r["ram_used_pct"]) for r in rows),
                  "min_available_mb": min(float(r["ram_available_mb"]) for r in rows),
                  "pressure_samples": sum(tight), "sustained_s": sustained,
                  "ext_mb_mean": round(sum(ext) / len(ext), 1), "ext_mb_peak": round(max(ext), 1)}
    if frac > 0.5 or sustained >= LOAD_SUSTAINED_S:
        reasons.append(f"during: RAM pressure in {sum(tight)} of {len(rows)} samples (used > {LOAD_RAM_USED_PCT:.0f}% "
                       f"or < {LOAD_RAM_FREE_MB:.0f} MB available)")
    return out | {"noisy_reasons": reasons, "gaps": gaps}


def machine_load(before: dict | None, during: dict | None, *, allow_busy: bool, no_machine: bool,
                 gpu_watched: bool, before_error: str | None = None) -> dict:
    """The machine_load record: label clean / noisy / unknown, why, and the numbers behind it.
    noisy wins over unknown (a known-busy machine is busy whatever else is missing)."""
    reasons: list[str] = []
    gaps: list[str] = []
    if no_machine:
        gaps.append("--no-machine: the machine was not checked before the run")
    elif before_error:
        gaps.append(f"machine check failed before the run ({before_error})")
    elif before is not None:
        reasons += [f"before: {b}" for b in before.get("blockers", [])]
        gaps += [f"before: {u}" for u in before.get("unknown", [])]
    if during is not None:
        reasons += during.get("noisy_reasons", [])
        gaps += during.get("gaps", [])
    label = "noisy" if reasons else ("unknown" if gaps else "clean")
    return {
        "label": label,
        "allow_busy": allow_busy,
        "reasons": reasons,
        "telemetry_gaps": gaps,
        "gpu_watched": bool(during and during.get("gpu") == "watched") if during is not None else gpu_watched,
        "gpu": (during or {}).get("gpu", "watched" if gpu_watched else "not watched"),
        "thresholds": dict(THRESHOLDS),
        "before": None if before is None else {
            k: before.get(k) for k in ("time", "idle", "load_label", "cpu_pct", "cpu_mean_pct", "cpu_samples",
                                       "ram_used_pct", "ram_free_mb", "gpu_readable", "gpu_utilization_peak_pct",
                                       "gpu_util_samples", "sample_count", "blockers", "unknown")},
        "during": during,
    }


def machine_state(interval: float = 1.0, exclude_pids: set[int] | None = None, *, samples: int = 1,
                  read_gpu: bool = True) -> dict:
    """CPU/GPU/RAM load, running render processes, Blender GUI and game/application processes, GPU lock.

    `samples` readings of `interval` seconds each; the worst CPU and GPU reading counts (never looser than one
    reading). `read_gpu=False` (--no-gpu) skips every GPU read; then `gpu_readable` is None (not asked), and an
    unreadable GPU with `read_gpu=True` is `gpu_readable` False and listed in `unknown` (never 0%).
    `idle` is True only when there is no blocker AND nothing is unknown; `load_label` is clean / noisy / unknown."""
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
    gpu_reads: list[dict] = []
    pdh = None
    cpu_samples: list[float] = []
    gpu_util_samples: list[float] = []
    gpu_failed = False       # a read nvidia-smi could not answer and PDH did not rescue: never counted as 0%
    if read_gpu:
        g = _gpu_query()
        gpu_reads.append(g)
        if "error" in g:
            pdh = _open_pdh()
            gpu_failed = pdh is None
        else:
            gpu_util_samples.append(float(g.get("utilization_pct", 0) or 0))
    for _ in range(max(1, int(samples))):
        cpu_samples.append(psutil.cpu_percent(interval=interval))
        if read_gpu:
            g = _gpu_query()
            gpu_reads.append(g)
            if "error" not in g:
                gpu_util_samples.append(float(g.get("utilization_pct", 0) or 0))
            else:
                u = _pdh_util(pdh) if pdh is not None else None
                if u is None:
                    gpu_failed = True
                else:
                    gpu_util_samples.append(u)
    if pdh is not None:
        pdh.close()
    ncpu = psutil.cpu_count() or 1
    system_cpu = max(cpu_samples)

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
        rec = {"pid": pid, "name": scrub_text(p.info.get("name")), "cpu_pct": round(cpu, 1)}
        needs_cmd = name in CMDLINE_NAMES or name in PYTHON_NAMES or name in RENDER_NAMES
        cmd = _cmdline(p) if needs_cmd else []
        kind = classify(name, cmd)
        if kind == "blender-gui":
            blender_gui.append(rec | {"note": "GUI process; never touched"})
            continue
        if kind:
            render.append(rec | {"kind": kind, "command": _shorten(" ".join(redact_command(cmd)))})
            continue
        if any(d in exe for d in GAME_ROOT_PATTERNS) and name not in GAME_EXCLUDE and "launcher" not in name:
            games.append(rec | {"note": "application/game from a Steam/Epic library; never touched"})
            continue
        if pid == 0 or name in ("system idle process",):
            continue
        if cpu >= 3.0:
            busy.append(rec)

    busy.sort(key=lambda k: -k["cpu_pct"])
    gpu_ok = [g for g in gpu_reads if "error" not in g]
    gpu_last = gpu_ok[-1] if gpu_ok else (gpu_reads[-1] if gpu_reads else {})
    gpu_readable: bool | None
    unknown: list[str] = []
    presence = None
    if not read_gpu:
        gpu_readable, gpu_util = None, None
        presence = gpu_presence()
        if presence["present"] is not False:
            unknown.append("GPU not read (--no-gpu) and not shown to be absent")
    else:
        gpu_readable = bool(gpu_util_samples) and not gpu_failed
        # nvidia-smi gives util (and memory); a PDH fallback gives util only
        gpu_util = max(gpu_util_samples) if gpu_util_samples else None
        if not gpu_readable:
            presence = gpu_presence()
            if presence["present"] is False:       # measured: there is no GPU to watch
                gpu_readable, gpu_util = None, None
            else:
                why = next((g["error"] for g in gpu_reads if "error" in g), "no reading")
                unknown.append(scrub_text(f"GPU telemetry unreadable ({why})"))
    lock_config_error = lock_error_obj = None
    try:
        lock = gpu_lock_dir()
    except LockSetupError as e:       # a malformed paths.gpu_lock: record it, never a traceback in every tool
        lock, lock_config_error, lock_error_obj = None, e.message, e
    owner = read_lock_owner(lock) if lock is not None else None
    lock_state = None
    blockers = []
    if lock_config_error is not None:
        blockers.append(scrub_text(f"GPU lock setting is invalid: {lock_config_error}"
                                   if not isinstance(lock_error_obj, ConfigError)
                                   else f"config file is invalid: {lock_config_error}"))
    if owner is not None:
        stale, why = lock_is_stale(lock)
        shown = {"unreadable": True} if owner is UNREADABLE else owner
        lock_state = {"owner": scrub_value(shown), "stale": stale, "reason": scrub_text(why)}
        mine = isinstance(owner, dict) and owner.get("pid") == os.getpid()
        if not stale and not mine:
            who = scrub_text(str(owner.get("owner", "?"))) if isinstance(owner, dict) and owner else "?"
            blockers.append(f"GPU lock is held: {who} ({scrub_text(why)})")
    if system_cpu > LOAD_CPU_PCT:
        blockers.append(f"CPU {system_cpu:.0f}% (>{LOAD_CPU_PCT:.0f})")
    if gpu_util is not None and gpu_util > LOAD_GPU_PCT:
        blockers.append(f"GPU {gpu_util:.0f}% (>{LOAD_GPU_PCT:.0f})")
    if render:
        blockers.append(f"{len(render)} render process(es) running")
    # Steam/Epic processes count only while they use CPU (idle ones such as wallpaper apps are listed)
    heavy_games = [o for o in games if o["cpu_pct"] >= 2.0]
    if heavy_games:
        blockers.append("application/game is loading the machine: "
                        + ", ".join(f'{o["name"]} {o["cpu_pct"]}%' for o in heavy_games))
    mem = psutil.virtual_memory()
    ram_free_mb = round(mem.available / 2**20)
    tight = ram_pressure(float(mem.percent), float(ram_free_mb))
    if tight:
        blockers.append(tight)
    label = "noisy" if blockers else ("unknown" if unknown else "clean")
    return {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "idle": label == "clean",
        "load_label": label,
        "blockers": blockers,
        "unknown": unknown,
        "cpu_pct": round(system_cpu, 1),
        "cpu_mean_pct": round(sum(cpu_samples) / len(cpu_samples), 1),
        "cpu_samples": [round(c, 1) for c in cpu_samples],
        "cpu_cores": ncpu,
        "ram_used_pct": mem.percent,
        "ram_free_mb": ram_free_mb,
        "gpu": scrub_value(gpu_last),
        "gpu_readable": gpu_readable,
        "gpu_presence": presence,
        "gpu_utilization_peak_pct": gpu_util,
        "gpu_util_samples": [round(u, 1) for u in gpu_util_samples],
        "gpu_processes": _gpu_processes() if read_gpu else [],
        "gpu_lock": lock_state,
        "gpu_lock_folder": safe_name(lock) if lock is not None else None,   # the folder name only; None: no lock opted in
        "gpu_lock_config_error": scrub_text(lock_config_error) if lock_config_error is not None else None,
        "render_processes": render,
        "blender_gui": blender_gui,
        "game_processes": games,
        "busy_processes": busy[:10],
        "sample_interval_s": interval,
        "sample_count": len(cpu_samples),
    }


@_config_guard
def main(argv=None):
    utf8_stdout()
    ap = argparse.ArgumentParser(
        prog="machine-idle",
        description="Is the machine idle before a measurement? CPU/GPU/RAM load, render processes, Blender GUI, "
                    "games, GPU lock. Never touches any process. Exit code: 0 idle, 1 busy or not verifiable "
                    "(unreadable GPU telemetry is unknown, never idle), 3 the GPU lock setting is invalid.")
    ap.add_argument("--interval", type=float, default=1.0, help="CPU sampling time (s) of one reading")
    ap.add_argument("--samples", type=int, default=1, help="number of readings; the worst one counts")
    ap.add_argument("--no-gpu", action="store_true", help="do not read the GPU (a machine without one)")
    ap.add_argument("--output", "-o", help="JSON output file")
    a = ap.parse_args(argv)
    d = machine_state(a.interval, samples=a.samples, read_gpu=not a.no_gpu)
    if d.get("gpu_lock_config_error"):     # a broken lock setting is a setup problem (3), not "the machine is busy" (1)
        print(f"machine-idle: {d['gpu_lock_config_error']}", file=sys.stderr)
        return RC_LOCK_SETUP
    result = RESULT_PASS if d["idle"] else (RESULT_FAIL if d["blockers"] else RESULT_NOTM)
    z = envelope("machine-idle", result=result,
                 summary="machine idle" if d["idle"] else "; ".join(d["blockers"] + d["unknown"]),
                 criterion=f"CPU<={LOAD_CPU_PCT:.0f}%, GPU<={LOAD_GPU_PCT:.0f}% (readable), RAM used<={LOAD_RAM_USED_PCT:.0f}% "
                           f"and >={LOAD_RAM_FREE_MB:.0f} MB free, no render process, no busy game, GPU lock free "
                           "(only when a lock folder is set: the lock is opt-in)", machine=d)
    write_json(z, a.output)
    return 0 if d["idle"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
