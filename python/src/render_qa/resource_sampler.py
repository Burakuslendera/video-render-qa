"""resource-sampler: start a command and sample the working set (and GPU memory) of its whole process tree.

Phases:
  startup   = start -> first frame event
  render    = first frame event -> last frame event
  shutdown  = last frame event -> exit of the root process
Frame event: a --frame-regex match in the output lines (first and last match), or a file appearing in
--frame-dir. This tool does not hash or capture frames; the measured command should not either.

GPU lock (on by default, --no-gpu-lock opts out; skipped when a parent process already holds it): the measured process tree is recorded in the lock's owner file, so the lock is never
handed to another job while that tree still runs. Release paths:
  - normal exit, measured process killed, exception, Ctrl+C: released in `finally`;
  - POSIX SIGTERM/SIGHUP and Windows Ctrl+Break (SIGBREAK): turned into a normal exit, then released;
  - hard kill (SIGKILL; on Windows TerminateProcess, i.e. `taskkill /F` or os.kill(pid, SIGTERM)): no code
    runs. On Windows the measured tree lives in a kill-on-close job object, so the kernel terminates it with
    the sampler; the lock is then reclaimed by the next holder. On POSIX the lock stays held until the
    recorded tree processes have exited.
When the sampler exits, processes of the measured tree still running after --leftover-wait are terminated
with the job on Windows (reported as `leftover_terminated`); use --no-job to keep them running.
"""
from __future__ import annotations

import argparse
import csv
import fnmatch
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import psutil

from .common import RESULT_FAIL, RESULT_PASS, envelope, font, gpu_lock, utf8_stdout, write_json
from .proctree import identity
from .winjob import popen_in_job

PROFILES = {
    # Remotion 4: "Rendered 1/300" ... "Rendered 300/300"
    "remotion": {"frame_regex": r"Rendered (\d+)/(\d+)", "total_group": 2},
    # Blender -b -a: one "Saved: '...'" line per frame. Up to Blender 4.x the line starts with "Saved:";
    # Blender 5.3 prefixes a timestamp and a channel: "00:19.7 render | Saved: '...'"
    "blender": {"frame_regex": r"(?:^\s*|\|\s*)Saved: ", "total_group": None},
    # Manim CE / generic: directory watching recommended
    "generic": {"frame_regex": None, "total_group": None},
}
ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
GROUPS = [("chrome", ("chrome", "chrome-headless-shell")), ("node", ("node",)), ("ffmpeg", ("ffmpeg", "ffprobe")),
          ("blender", ("blender",)), ("python", ("python", "pythonw", "uv", "manim")),
          ("remotion", ("remotion",))]
GROUP_NAMES = [g for g, _ in GROUPS] + ["other"]


def group_of(name: str) -> str:
    name = name.lower().removesuffix(".exe")
    for g, names in GROUPS:
        if name in names:
            return g
    return "other"


class GpuReader(threading.Thread):
    """Continuous `nvidia-smi -lms` query, so no new process is spawned per sample."""

    def __init__(self, interval_ms: int):
        super().__init__(daemon=True)
        self.last = (None, None)
        self.p = None
        self.interval_ms = interval_ms

    def run(self):
        try:
            self.p = subprocess.Popen(
                ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits",
                 f"-lms={self.interval_ms}"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
            for line in self.p.stdout:
                try:
                    m, u = [float(x) for x in line.strip().split(",")[:2]]
                    self.last = (m, u)
                except ValueError:
                    pass
        except Exception:
            pass

    def stop(self):
        if self.p and self.p.poll() is None:
            self.p.terminate()
            try:
                self.p.wait(5)
            except Exception:
                self.p.kill()


class OutputReader(threading.Thread):
    """Writes child output to the log with timestamps, splits \\r progress lines, detects frame events."""

    def __init__(self, stream, log_path: Path, t0: float, regex: str | None, total_group: int | None, echo: bool):
        super().__init__(daemon=True)
        self.stream, self.log_path, self.t0 = stream, log_path, t0
        self.rx = re.compile(regex) if regex else None
        self.total_group = total_group
        self.first = None
        self.last = None
        self.matches = 0
        self.total = None
        self.echo = echo

    def _line(self, raw: bytes, f):
        t = time.perf_counter() - self.t0
        s = ANSI.sub("", raw.decode("utf-8", errors="replace")).rstrip()
        if not s:
            return
        f.write(f"{t:10.3f} {s}\n")
        if self.echo:
            print(f"[{t:8.2f}] {s}", file=sys.stderr, flush=True)
        if self.rx:
            m = self.rx.search(s)
            if m:
                self.matches += 1
                if self.first is None:
                    self.first = t
                self.last = t
                if self.total_group:
                    try:
                        self.total = int(m.group(self.total_group))
                    except (IndexError, ValueError):
                        pass

    def run(self):
        buf = b""
        with open(self.log_path, "w", encoding="utf-8") as f:
            while True:
                chunk = self.stream.read1(65536) if hasattr(self.stream, "read1") else self.stream.read(4096)
                if not chunk:
                    break
                buf += chunk
                parts = re.split(rb"[\r\n]", buf)
                buf = parts.pop()
                for p in parts:
                    self._line(p, f)
                f.flush()
            if buf:
                self._line(buf, f)


class DirWatcher(threading.Thread):
    def __init__(self, directory: Path, pattern: str, t0: float, expected: int | None):
        super().__init__(daemon=True)
        self.directory, self.pattern, self.t0, self.expected = directory, pattern, t0, expected
        self.first = None
        self.last = None
        self.count = 0
        self.stop_ = threading.Event()
        self.initial = set()
        if directory.exists():
            self.initial = {e.name for e in os.scandir(directory) if fnmatch.fnmatch(e.name, pattern)}

    def run(self):
        while not self.stop_.is_set():
            if self.directory.exists():
                try:
                    names = {e.name for e in os.scandir(self.directory) if fnmatch.fnmatch(e.name, self.pattern)}
                except OSError:
                    names = set()
                new = len(names - self.initial)
                t = time.perf_counter() - self.t0
                if new > 0 and self.first is None:
                    self.first = t
                if new > self.count:
                    self.count = new
                    self.last = t
            self.stop_.wait(0.1)


def tree(root: psutil.Process) -> list[psutil.Process]:
    try:
        return [root] + root.children(recursive=True)
    except psutil.NoSuchProcess:
        return []


def draw_chart(rows: list[dict], summary: dict, path: Path, title: str) -> None:
    """Pillow time series: top panel = process-tree working set (stacked by group), bottom = GPU memory."""
    from PIL import Image, ImageDraw
    W, H = 1700, 900
    BG, INK, ACCENT = (255, 255, 255), (32, 32, 32), (51, 102, 204)
    GRID = (220, 220, 220)
    BAND = (242, 242, 242)
    GROUP_COLOR = {"chrome": (51, 102, 204), "node": (102, 153, 102), "ffmpeg": (204, 136, 51),
                   "blender": (153, 102, 170), "python": (68, 153, 170), "remotion": (170, 170, 68),
                   "other": (160, 160, 160)}
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    f_b, f_m, f_s = font(30, True), font(20), font(17)
    d.text((60, 28), title, font=f_b, fill=INK)
    sub = (f"total {summary.get('total_s')} s | startup {summary.get('startup_s')} | render {summary.get('render_s')} | "
           f"shutdown {summary.get('shutdown_s')} | {summary.get('ms_per_frame')} ms/frame | "
           f"peak {summary.get('peak_ws_mb')} MB")
    d.text((60, 72), sub, font=f_m, fill=INK)
    if not rows:
        im.save(path)
        return
    t_max = max(max(r["t_s"] for r in rows), summary.get("_t_exit") or 0.0) or 1.0
    panels = [(130, 560, "Process tree working set (MB)"), (640, 820, "GPU memory (MB)")]
    left, right = 120, W - 330

    def x_of(t):
        return left + (right - left) * t / t_max

    a, s, k = summary.get("_t_first"), summary.get("_t_last"), summary.get("_t_exit")
    for (y0, y1, _) in panels:
        if a is not None:
            d.rectangle([x_of(0), y0, x_of(a), y1], fill=BAND)
        if s is not None and k is not None:
            d.rectangle([x_of(s), y0, x_of(k), y1], fill=BAND)
    peak = max(r["ws_mb"] for r in rows) or 1.0
    top = peak * 1.12
    y0, y1, label = panels[0]
    for i in range(6):
        v = top * i / 5
        y = y1 - (y1 - y0) * v / top
        d.line([left, y, right, y], fill=GRID, width=1)
        d.text((left - 10, y), f"{v:,.0f}", font=f_s, fill=INK, anchor="rm")
    lower = [0.0] * len(rows)
    for g in GROUP_NAMES:
        upper = [lower[i] + rows[i].get(f"ws_{g}_mb", 0.0) for i in range(len(rows))]
        if max(u - lo for u, lo in zip(upper, lower)) <= 0:
            continue
        poly = [(x_of(r["t_s"]), y1 - (y1 - y0) * u / top) for r, u in zip(rows, upper)]
        poly += [(x_of(r["t_s"]), y1 - (y1 - y0) * lo / top) for r, lo in reversed(list(zip(rows, lower)))]
        d.polygon(poly, fill=GROUP_COLOR[g])
        lower = upper
    d.text((left, y0 - 30), label, font=f_m, fill=INK)
    ly = y0
    for g in GROUP_NAMES:
        peak_g = max(r.get(f"ws_{g}_mb", 0.0) for r in rows)
        if peak_g <= 0:
            continue
        d.rectangle([right + 20, ly + 4, right + 38, ly + 22], fill=GROUP_COLOR[g])
        d.text((right + 46, ly), f"{g} <= {peak_g:,.0f}", font=f_s, fill=INK)
        ly += 30
    y0, y1, label = panels[1]
    series = [("gpu_memory_mb", "NVIDIA system (nvidia-smi)", ACCENT),
              ("tree_gpu_nvidia_mb", "tree: NVIDIA", INK),
              ("tree_gpu_igpu_mb", "tree: integrated GPU", (150, 140, 120))]
    values = [r[key] for key, _, _ in series for r in rows if r.get(key) is not None]
    if values:
        g_top = max(values) * 1.1 or 1.0
        for i in range(4):
            v = g_top * i / 3
            y = y1 - (y1 - y0) * v / g_top
            d.line([left, y, right, y], fill=GRID, width=1)
            d.text((left - 10, y), f"{v:,.0f}", font=f_s, fill=INK, anchor="rm")
        ly = y0
        for key, name, color in series:
            pts = [(x_of(r["t_s"]), y1 - (y1 - y0) * r[key] / g_top) for r in rows if r.get(key) is not None]
            if len(pts) > 1:
                d.line(pts, fill=color, width=3)
                peak_k = max(r[key] for r in rows if r.get(key) is not None)
                d.line([right + 20, ly + 13, right + 38, ly + 13], fill=color, width=4)
                d.text((right + 46, ly), name, font=f_s, fill=INK)
                d.text((right + 46, ly + 20), f"peak {peak_k:,.0f}", font=f_s, fill=INK)
                ly += 48
    d.text((left, y0 - 30), label, font=f_m, fill=INK)
    step = max(1, round(t_max / 10))
    t = 0
    while t <= t_max + 1e-6:
        x = x_of(t)
        d.line([x, 820, x, 828], fill=INK, width=1)
        d.text((x, 834), f"{t:.0f}", font=f_s, fill=INK, anchor="mt")
        t += step
    d.text((right, 862), "seconds", font=f_s, fill=INK, anchor="rt")
    if a is not None:
        d.text((x_of(a / 2), 568), "startup", font=f_s, fill=INK, anchor="mt")
    if s is not None and k is not None:
        d.text((x_of((s + k) / 2), 568), "shutdown", font=f_s, fill=INK, anchor="mt")
    if a is not None and s is not None:
        d.text((x_of((a + s) / 2), 568), "render", font=f_s, fill=INK, anchor="mt")
    im.save(path)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="resource-sampler",
        description="Starts a command and samples the working set and GPU memory of its whole process tree "
                    "(headless Chrome, ffmpeg, Blender children included) every --interval seconds. Splits "
                    "startup / render / shutdown. Usage: resource-sampler --output-dir D --profile remotion -- "
                    "npx remotion render ...")
    ap.add_argument("--output-dir", "-d", required=True, help="measurement.json, samples.csv, log.txt go here")
    ap.add_argument("--interval", type=float, default=1.0, help="sampling interval (s)")
    ap.add_argument("--profile", choices=sorted(PROFILES), default="generic")
    ap.add_argument("--frame-regex", help="frame event regex (overrides the profile)")
    ap.add_argument("--frame-dir", help="directory where frame files appear (used if no regex matched)")
    ap.add_argument("--frame-pattern", default="*.png")
    ap.add_argument("--frame-count", type=int, help="expected frame count (for ms/frame)")
    ap.add_argument("--cwd", help="working directory of the command")
    ap.add_argument("--label", default="", help="chart title / report label")
    ap.add_argument("--chart", action="store_true", help="draw memory.png time series")
    ap.add_argument("--echo", action="store_true", help="also echo child output to stderr")
    ap.add_argument("--no-machine", action="store_true")
    ap.add_argument("--no-gpu", action="store_true", help="skip nvidia-smi and PDH GPU sampling")
    ap.add_argument("--leftover-wait", type=float, default=10.0,
                    help="after the root exits, wait at most this long (s) for children to exit")
    ap.add_argument("--no-job", action="store_true",
                    help="Windows: do not run the command in a kill-on-close job object (leftover processes then "
                         "survive the sampler, also when it is killed)")
    ap.add_argument("--gpu-lock", dest="gpu_lock_flag", action="store_true",
                    help="measure under the GPU lock (the default; kept for old command lines)")
    ap.add_argument("--no-gpu-lock", action="store_true",
                    help="do NOT take the GPU lock (only if the caller already holds it); a warning is printed")
    ap.add_argument("--group", action="append")
    ap.add_argument("command", nargs=argparse.REMAINDER, help="command to measure, after --")
    return ap


def main(argv=None):
    utf8_stdout()
    ap = build_parser()
    a = ap.parse_args(argv)
    cmd = a.command[1:] if a.command and a.command[0] == "--" else a.command
    if not cmd:
        ap.error("no command to measure (put it after --)")
    first = shutil.which(cmd[0]) or shutil.which(cmd[0] + ".cmd") or cmd[0]
    cmd = [first] + cmd[1:]
    if a.no_gpu_lock and a.gpu_lock_flag:
        ap.error("--gpu-lock and --no-gpu-lock exclude each other")
    from . import config
    from .gpu_lock import held_by_ancestor
    spec = None if a.no_gpu_lock else config.gpu_lock_spec()    # LockSetupError (exit 3) stops the run here
    a.lock_info = None
    if spec is None:
        print("[resource-sampler] WARNING: measuring WITHOUT the GPU lock (--no-gpu-lock)", file=sys.stderr, flush=True)
    inherited = bool(spec) and held_by_ancestor(spec.path)    # a parent (gpu-run, pipeline-run) holds this very lock
    if spec is not None:
        a.lock_info = {"path": str(spec.path), "source": spec.source, "inherited": inherited}
    with gpu_lock(f"resource-sampler {a.label}".strip(), enabled=spec is not None and not inherited,
                  lock=spec.path if spec else None, source=spec.source if spec else None) as lock:
        return _measure(a, cmd, lock)


def _frame_total_group(regex: str | None, profile: dict, custom: bool) -> int | None:
    """Profile total group; for a custom regex, group 2 is read as the total if the regex has 2+ groups
    (e.g. "Rendered N/M")."""
    if not custom:
        return profile["total_group"]
    return 2 if regex and re.compile(regex).groups >= 2 else None


_identity = identity


def _measure(a, cmd, lock=None):
    out_dir = Path(a.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    machine_before = None
    if not a.no_machine:
        from .machine import machine_state
        machine_before = machine_state(1.0)
    prof = PROFILES[a.profile]
    regex = a.frame_regex or prof["frame_regex"]
    total_group = _frame_total_group(regex, prof, bool(a.frame_regex))

    gpu = None
    gpu_base = None
    pdh = None
    adapters: dict[str, str] = {}
    if not a.no_gpu:
        gpu = GpuReader(int(a.interval * 1000))
        gpu.start()
        time.sleep(min(1.5, a.interval + 0.3))
        gpu_base = gpu.last[0]
        # per-process GPU (PDH, all adapters): Chrome/ANGLE may run on an integrated GPU nvidia-smi cannot see
        try:
            from .pdh_gpu import PdhGpu, adapter_names
            pdh = PdhGpu()
            adapters = adapter_names()
        except Exception as e:  # no PDH: nvidia-smi only
            print(f"[sampler] PDH GPU counters unavailable: {e}", file=sys.stderr)

    def short(luid: str) -> str:
        name = adapters.get(luid, "").lower()
        if "nvidia" in name or "geforce" in name:
            return "nvidia"
        if "intel" in name or "radeon(tm) graphics" in name or "uhd" in name:
            return "igpu"
        if "basic render" in name:
            return "basic"
        return "gpu_" + luid[-4:]
    ncpu = psutil.cpu_count() or 1
    psutil.cpu_percent(None)

    t0 = time.perf_counter()
    p, job, job_mode = popen_in_job(cmd, use_job=not a.no_job, cwd=a.cwd, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    try:
        return _sample(a, cmd, lock, p, job, job_mode, t0, out_dir, regex, total_group, machine_before,
                       gpu, gpu_base, pdh, adapters, short, ncpu)
    finally:
        if job is not None:
            job.close()  # terminates whatever is left of the measured tree


def _sample(a, cmd, lock, p, job, job_mode, t0, out_dir, regex, total_group, machine_before,
            gpu, gpu_base, pdh, adapters, short, ncpu):
    reader = OutputReader(p.stdout, out_dir / "log.txt", t0, regex, total_group, a.echo)
    reader.start()
    watcher = None
    seen: dict[int, tuple[str, float]] = {}
    rows: list[dict] = []
    recorded: set[int] = set()
    try:
        try:
            root = psutil.Process(p.pid)
            if lock is not None:
                lock.set_tree([_identity(root.name(), root.create_time(), root.pid)])
                recorded = {root.pid}
        except psutil.NoSuchProcess:
            root = None  # the measured process already died (e.g. killed right away)
        if a.frame_dir:
            watcher = DirWatcher(Path(a.frame_dir), a.frame_pattern, t0, a.frame_count)
            watcher.start()

        cache: dict[int, psutil.Process] = {}
        next_t = t0
        while True:
            exit_code = p.poll()
            t = time.perf_counter() - t0
            procs = tree(root) if (exit_code is None and root is not None) else []
            ws = priv = 0.0
            cpu_tree = 0.0
            gws = {g: 0.0 for g in GROUP_NAMES}
            alive = 0
            for sp in procs:
                try:
                    if sp.pid not in cache:
                        cache[sp.pid] = sp
                        sp.cpu_percent(None)
                        seen[sp.pid] = (sp.name(), sp.create_time())
                    q = cache[sp.pid]
                    mi = q.memory_info()
                    w = mi.rss / 2**20
                    ws += w
                    priv += getattr(mi, "private", getattr(mi, "vms", 0)) / 2**20
                    gws[group_of(seen[sp.pid][0])] += w
                    cpu_tree += q.cpu_percent(None)
                    alive += 1
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
            if lock is not None and procs:
                live = {sp.pid for sp in procs if sp.pid in seen}
                if live and live != recorded:
                    # keep the lock owner file current: the lock is not reclaimable while these run
                    lock.set_tree([_identity(seen[q][0], seen[q][1], q) for q in sorted(live)])
                    recorded = live
            sys_cpu = psutil.cpu_percent(None)
            g_m, g_u = gpu.last if gpu else (None, None)
            tree_gpu: dict[str, float] = {}
            tree_engine: dict[str, float] = {}
            if pdh is not None and exit_code is None:
                pids = {sp.pid for sp in procs}
                data = pdh.collect()
                for (pid, luid), (ded, sh) in data["memory"].items():
                    if pid in pids and ded + sh < 64 * 2**30:
                        k = short(luid)
                        tree_gpu[k] = tree_gpu.get(k, 0.0) + (ded + sh) / 2**20
                for (pid, luid), pct in data["engine"].items():
                    if pid in pids:
                        k = short(luid)
                        tree_engine[k] = tree_engine.get(k, 0.0) + pct
            if exit_code is not None:
                break
            row = {"t_s": round(t, 3), "ws_mb": round(ws, 1), "private_mb": round(priv, 1), "processes": alive,
                   "cpu_tree_pct": round(cpu_tree / ncpu, 1), "cpu_system_pct": round(sys_cpu, 1),
                   "cpu_external_pct": round(max(0.0, sys_cpu - cpu_tree / ncpu), 1),
                   "gpu_memory_mb": g_m, "gpu_util_pct": g_u}
            row |= {f"ws_{g}_mb": round(v, 1) for g, v in gws.items()}
            for k in ("nvidia", "igpu"):
                row[f"tree_gpu_{k}_mb"] = round(tree_gpu.get(k, 0.0), 1)
                row[f"tree_engine_{k}_pct"] = round(tree_engine.get(k, 0.0), 1)
            rows.append(row)
            next_t += a.interval
            try:
                p.wait(timeout=max(0.0, next_t - time.perf_counter()))
            except subprocess.TimeoutExpired:
                pass
    finally:
        # runs on every path (also when the measured process was killed): stop helpers
        t_exit = time.perf_counter() - t0
        reader.join(10)
        if watcher:
            time.sleep(0.25)
            watcher.stop_.set()
            watcher.join(2)
        if gpu:
            gpu.stop()
        if pdh is not None:
            pdh.close()

    source = None
    t_first = t_last = None
    frame_count = a.frame_count
    if reader.first is not None:
        t_first, t_last, source = reader.first, reader.last, f"log regex ({reader.matches} matches)"
        frame_count = frame_count or reader.total or reader.matches
    elif watcher and watcher.first is not None:
        t_first, t_last, source = watcher.first, watcher.last, f"directory watch ({watcher.count} new files)"
        frame_count = frame_count or watcher.count
    if t_last is not None:
        t_last = min(t_last, t_exit)
        t_first = min(t_first, t_last)
    render = (t_last - t_first) if t_first is not None else None

    # leftover child processes: wait at most --leftover-wait for them to exit; on Windows the job terminates
    # the rest when the sampler returns
    def still_alive():
        out = []
        for pid, (name, ct) in seen.items():
            if pid == p.pid:
                continue
            try:
                q = psutil.Process(pid)
                if q.create_time() == ct and q.is_running() and q.status() != psutil.STATUS_ZOMBIE:
                    out.append(f"{name} ({pid})")
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        return out
    lw0 = time.perf_counter()
    leftover = still_alive()
    leftover_s = 0.0
    while leftover and time.perf_counter() - lw0 < a.leftover_wait:
        time.sleep(0.2)
        leftover = still_alive()
    if seen:
        leftover_s = time.perf_counter() - lw0

    with open(out_dir / "samples.csv", "w", newline="", encoding="utf-8") as f:
        if rows:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    def r(x, n=2):
        return None if x is None else round(x, n)

    gpu_vals = [s["gpu_memory_mb"] for s in rows if s["gpu_memory_mb"] is not None]
    ws_vals = [s["ws_mb"] for s in rows]
    group_peak = {g: max((s.get(f"ws_{g}_mb", 0.0) for s in rows), default=0.0) for g in GROUP_NAMES}
    summary = {
        "command": " ".join(cmd),
        "exit_code": p.returncode,
        "total_s": r(t_exit),
        "startup_s": r(t_first),
        "render_s": r(render),
        "shutdown_s": r(t_exit - t_last) if t_last is not None else None,
        "phase_source": source,
        "frame_count": frame_count,
        "ms_per_frame": r(render * 1000 / frame_count, 1) if render and frame_count else None,
        "ms_per_frame_interval": r(render * 1000 / (frame_count - 1), 1) if render and frame_count and frame_count > 1 else None,
        "peak_ws_mb": r(max(ws_vals, default=0), 1),
        "mean_ws_mb": r(sum(ws_vals) / len(ws_vals), 1) if ws_vals else None,
        "peak_private_mb": r(max((s["private_mb"] for s in rows), default=0), 1),
        "peak_process_count": max((s["processes"] for s in rows), default=0),
        "group_peak_ws_mb": {g: round(v, 1) for g, v in group_peak.items() if v > 0},
        "gpu_baseline_mb": gpu_base,
        "gpu_peak_mb": max(gpu_vals) if gpu_vals else None,
        "gpu_peak_delta_mb": (max(gpu_vals) - gpu_base) if gpu_vals and gpu_base is not None else None,
        "gpu_mean_util_pct": r(sum(s["gpu_util_pct"] or 0 for s in rows) / len(rows), 1) if rows else None,
        "external_cpu_mean_pct": r(sum(s["cpu_external_pct"] for s in rows) / len(rows), 1) if rows else None,
        "sample_count": len(rows),
        "sample_interval_s": a.interval,
        "leftover_processes": leftover,
        "leftover_terminated": list(leftover) if job is not None else [],
        "process_tree_job": job_mode,
        "child_shutdown_s": r(leftover_s),
        "tree_gpu_peak_mb": {k: max((s_[f"tree_gpu_{k}_mb"] for s_ in rows), default=0.0)
                             for k in ("nvidia", "igpu")} if pdh is not None else None,
        "tree_gpu_engine_mean_pct": {k: r(sum(s_[f"tree_engine_{k}_pct"] for s_ in rows) / len(rows), 1)
                                     for k in ("nvidia", "igpu")} if pdh is not None and rows else None,
        "gpu_adapters": adapters,
        "gpu_lock": getattr(a, "lock_info", None),
        "files": {"csv": str(out_dir / "samples.csv"), "log": str(out_dir / "log.txt")},
        "notes": ["ms_per_frame = render_s / frame_count; ms_per_frame_interval = render_s / (frame_count - 1)",
                  "ws = Windows working set (psutil rss) summed over the process tree; shared pages may be "
                  "counted twice",
                  "gpu_* = nvidia-smi, system wide (WDDM gives no per-process value); delta = peak - baseline",
                  "tree_gpu_* = PDH 'GPU Process Memory' (dedicated + shared) summed over the process tree, per "
                  "adapter; tree_engine_* = 'GPU Engine' utilization (sum over engines, may exceed 100)",
                  "child_shutdown_s: time for children (Chrome etc.) to exit after the root process exited"],
    }
    if a.chart:
        g = dict(summary, _t_first=t_first, _t_last=t_last, _t_exit=t_exit)
        draw_chart(rows, g, out_dir / "memory.png", a.label or "resource-sampler")
        summary["files"]["chart"] = str(out_dir / "memory.png")
    clean = machine_before is None or machine_before.get("idle")
    valid = p.returncode == 0 and render is not None and clean
    z = envelope("resource-sampler", groups=a.group, result=RESULT_PASS if valid else RESULT_FAIL,
                 summary=(f"{a.label + ': ' if a.label else ''}total {summary['total_s']} s (startup "
                          f"{summary['startup_s']}, render {summary['render_s']}, shutdown {summary['shutdown_s']}), "
                          f"{summary['ms_per_frame']} ms/frame, peak WS {summary['peak_ws_mb']} MB, "
                          f"GPU(nvidia-smi) +{summary['gpu_peak_delta_mb']} MB, tree GPU {summary['tree_gpu_peak_mb']}"
                          + ("" if clean else " [machine was NOT idle]")
                          + ("" if p.returncode == 0 else f" [exit code {p.returncode}]")),
                 criterion="measurement taken (exit 0, startup/render/shutdown split) and the machine was idle "
                           "before it (no target values for the numbers)", machine=machine_before, data=summary)
    write_json(z, out_dir / "measurement.json")
    print(z["summary"])
    return 0 if valid else 1


if __name__ == "__main__":
    sys.exit(main())
