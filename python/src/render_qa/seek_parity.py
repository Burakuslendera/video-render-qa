"""seek-parity: a Remotion still rendered by seeking to frame N (`remotion still --frame=N`) is compared
pixel by pixel with frame N of a sequential render.

GPU selection is forwarded to every Remotion call (sequence render and each still):
`--gl=<gl>` and `--chromium-flags=<JSON>` (Remotion >= 4.0.543), plus any extra `--remotion-arg`.
Default: `--gl=angle` and `{"force_high_performance_gpu":true}`.

The adapter is verified, never assumed (render_qa.gl_adapter): every call runs with `--log=verbose`, the `GL_ADAPTER`
lines the scene prints are read from the log slice of each call, and unless software was asked for explicitly
(`--gl swangle|swiftshader`, or `disable-gpu` in the Chromium flags) a software adapter (SwiftShader ...) or two different
adapters in one run is a FAIL, and an adapter that cannot be verified (no line, masked name) is NOTM, never PASS.
`--allow-unverified-gl` accepts a missing or masked adapter with a recorded warning (for scenes that print no adapter).

Default frames: 29,1,15 (config seek_parity.frames). Frame 0 alone proves nothing (a still at frame 0 needs no
seek), so the default seeks forward, then backward, then into the middle; set your own list for long scenes.

With --sequence-dir the existing render is used as is: its GPU flags and props are unknown, so the result only
holds if it was rendered with the same settings (the report marks this).

Every Remotion call runs in a kill-on-close job (Windows) with its process tree recorded in the GPU lock
(render_qa.proctree), so killing seek-parity never leaves a render running while the lock looks free.

On Windows npx is a .cmd file run through cmd.exe, which would expand `%VAR%` and treat `& | < > ^` as
operators; arguments containing them are rejected instead of being silently changed.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

from . import config
from .gpu_lock import RC_LOCK_SETUP, LockSetupError, held_by_ancestor
from .proctree import run_tracked
from . import gl_adapter
from .common import (RESULT_FAIL, RESULT_NOTM, RESULT_PASS, add_common_args, envelope, gpu_lock, image_sequence,
                     machine_record, npx_path, read_image_rgb, redact_command, utf8_stdout, write_json)
from .pathscrub import safe_name
from .config import guard as _config_guard


def _pixel_md5(path: Path) -> str:
    return hashlib.md5(read_image_rgb(path).tobytes()).hexdigest()


def _diff(a: Path, b: Path) -> dict:
    A = read_image_rgb(a).astype(np.int16)
    B = read_image_rgb(b).astype(np.int16)
    if A.shape != B.shape:
        return {"error": f"size differs {A.shape} / {B.shape}"}
    d = np.abs(A - B)
    m = d.max(axis=2) > 0
    mse = float((d.astype(np.float64) ** 2).mean())
    ys, xs = np.nonzero(m)
    return {"diff_pixel_ratio": float(m.mean()), "max_diff": int(d.max()),
            "psnr_db": float("inf") if mse == 0 else round(10 * np.log10(255 ** 2 / mse), 2),
            "bbox_xywh": [int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1),
                          int(ys.max() - ys.min() + 1)] if len(xs) else None}


def _run(cmd: list[str], cwd: Path, log: Path, lock=None) -> tuple[int, float]:
    """Run one Remotion call in a kill-on-close job (Windows) with its process tree recorded in the GPU lock,
    so a killed seek-parity never leaves a render running while the lock looks free."""
    t0 = time.perf_counter()
    with open(log, "ab") as f:
        f.write(("\n$ " + " ".join(cmd) + "\n").encode("utf-8"))
        f.flush()
        rc = run_tracked(cmd, cwd=str(cwd), stdout=f, lock=lock)
    return rc, time.perf_counter() - t0


def normalize_chromium_flags(value) -> str | None:
    """Accept a JSON string or a mapping; return compact JSON, or None for empty/disabled."""
    if value is None:
        return None
    if isinstance(value, dict):
        obj = value
    else:
        text = str(value).strip()
        if text in ("", "{}", "none", "off"):
            return None
        try:
            obj = json.loads(text)
        except json.JSONDecodeError as e:
            raise SystemExit(f"--chromium-flags must be a JSON object: {e}")
    if not isinstance(obj, dict):
        raise SystemExit("--chromium-flags must be a JSON object")
    return json.dumps(obj, separators=(",", ":")) if obj else None


def gpu_args(gl: str | None, chromium_flags: str | None, extra: list[str] | None) -> list[str]:
    """Remotion flags that select the GPU path; identical for the sequence render and every still."""
    out = []
    if gl:
        out.append(f"--gl={gl}")
    if chromium_flags:
        out.append(f"--chromium-flags={chromium_flags}")
    out += list(extra or [])
    return out


CMD_UNSAFE = "%&|<>^\r\n"


def check_cmd_shim_args(program: str, args: list[str]) -> None:
    """Reject arguments that cmd.exe would rewrite when `program` is a .cmd/.bat file (e.g. npx.cmd)."""
    if sys.platform != "win32" or not program.lower().endswith((".cmd", ".bat")):
        return
    for arg in args:
        bad = sorted({c for c in arg if c in CMD_UNSAFE})
        if bad:
            shown = " ".join(repr(c) for c in bad)
            raise SystemExit(f"argument {arg!r} contains {shown}, which cmd.exe would rewrite when running "
                             f"{Path(program).name}; remove the character (e.g. use a props file in a plain path)")


def log_args(extra: list[str] | None) -> list[str]:
    """`--log=verbose` makes Remotion print the browser console (GL_ADAPTER) unless the caller chose a log level."""
    if any(a == "--log" or a.startswith("--log=") for a in extra or []):
        return []
    return ["--log=verbose"]


def sequence_command(npx: str, composition: str, out_dir: Path, last_frame: int, shared: list[str],
                     concurrency: int | None) -> list[str]:
    cmd = [npx, "remotion", "render", composition, str(out_dir), "--sequence", "--image-format=png",
           f"--frames=0-{last_frame}", *log_args(shared), *shared]
    if concurrency:
        cmd.append(f"--concurrency={concurrency}")
    return cmd


def still_command(npx: str, composition: str, target: Path, frame: int, shared: list[str]) -> list[str]:
    return [npx, "remotion", "still", composition, str(target), f"--frame={frame}", "--image-format=png",
            *log_args(shared), *shared]


def _log_size(log: Path) -> int:
    return log.stat().st_size if log.exists() else 0


def _log_slice(log: Path, start: int) -> str:
    """The text one Remotion call appended to the shared log (bytes from `start` on)."""
    if not log.exists():
        return ""
    with open(log, "rb") as f:
        f.seek(start)
        return f.read().decode("utf-8", errors="replace")


@_config_guard
def main(argv=None, runner=_run):
    utf8_stdout()
    d = config.seek_parity_defaults()
    ap = argparse.ArgumentParser(
        prog="seek-parity",
        description="Remotion: the still produced by `remotion still --frame=N` is compared pixel by pixel with "
                    "frame N of a sequential render. Without --sequence-dir, frames 0..maxN are rendered with "
                    "--sequence. Renders run under the GPU lock only if one is set (opt-in). GPU flags are forwarded to every render.")
    ap.add_argument("--composition", "-c", required=True, help="Remotion composition id")
    ap.add_argument("--frames", default=d["frames"],
                    help=f"comma-separated frame list (config seek_parity.frames; default {config.DEFAULT_SEEK_FRAMES}: "
                         "seek forward, back, then to the middle; frame 0 alone needs no seek)")
    ap.add_argument("--project", default=d["project"], help="Remotion project directory (config: seek_parity.project)")
    ap.add_argument("--sequence-dir",
                    help="existing sequential PNG render; rendered if omitted. Must have been rendered with the "
                         "same GPU flags and props as the stills, which this tool cannot check")
    ap.add_argument("--work-dir", default=None,
                    help="stills and (if needed) the sequential render go here (ASCII path recommended; "
                         "default: <paths.work_dir>/seek-parity)")
    ap.add_argument("--gl", default=d["gl"], help="Remotion --gl value ('' to omit); default angle")
    ap.add_argument("--chromium-flags", default=d["chromium_flags"],
                    help="JSON object forwarded as --chromium-flags (Remotion >= 4.0.543); '{}' to omit. "
                         "Default {\"force_high_performance_gpu\":true}")
    ap.add_argument("--remotion-arg", action="append", default=[],
                    help="extra argument forwarded verbatim to every Remotion call (repeatable), "
                         "e.g. --remotion-arg=--browser-executable=PATH")
    ap.add_argument("--concurrency", type=int, help="--concurrency for the sequential render")
    ap.add_argument("--props", help="--props JSON file or text (forwarded to both renders)")
    ap.add_argument("--fps", type=float, default=d["fps"], help="only used to report frame times")
    ap.add_argument("--allow-unverified-gl", action="store_true",
                    help="accept an adapter that cannot be verified (the scene prints no GL_ADAPTER line, or a masked "
                         "name) with a recorded warning instead of NOTM; a software or mixed adapter is still a FAIL")
    ap.add_argument("--no-lock", action="store_true",
                    help="never take the GPU lock, even when a lock folder is set (the lock is opt-in: without "
                         "RENDER_QA_GPU_LOCK / paths.gpu_lock the renders run unlocked anyway)")
    add_common_args(ap)
    a = ap.parse_args(argv)

    try:
        frames = [int(x) for x in a.frames.split(",") if x.strip()]
    except ValueError:
        raise SystemExit(f"--frames must be a comma-separated list of integers: {a.frames!r}")
    if not frames or min(frames) < 0:
        raise SystemExit("--frames needs at least one frame number >= 0")
    warnings = []
    if set(frames) == {0}:
        warnings.append("only frame 0 was checked; a still at frame 0 needs no seek, so this proves little")
    if a.sequence_dir:
        warnings.append("--sequence-dir: the existing render's GPU flags and props are not known; the result "
                        "holds only if they match the stills")
    for w in warnings:
        print(f"[seek-parity] warning: {w}", file=sys.stderr)
    project = Path(a.project)
    work = Path(a.work_dir) if a.work_dir else config.work_dir() / "seek-parity"
    work = work / a.composition
    work.mkdir(parents=True, exist_ok=True)
    log = work / "remotion_log.txt"
    machine = machine_record(a)
    npx = npx_path()
    flags = normalize_chromium_flags(a.chromium_flags)
    extra = list(a.remotion_arg)
    if a.props:
        extra.append(f"--props={a.props}")
    shared = gpu_args(a.gl or None, flags, extra)
    check_cmd_shim_args(npx, shared + [a.composition, str(work)])
    timings = {}
    commands = []
    adapters_by_call = {}
    stack = contextlib.ExitStack()
    try:
        # opt-in lock; a parent that already holds this very lock (gpu-run, a studio wrapper) is not waited for
        inherited = not a.no_lock and held_by_ancestor()
        lock = stack.enter_context(gpu_lock(f"seek-parity {a.composition}", enabled=not a.no_lock and not inherited))
    except LockSetupError as e:
        print(f"seek-parity: {e.message}", file=sys.stderr, flush=True)
        return RC_LOCK_SETUP      # nothing was rendered: never a result
    lock_mode = "held" if lock is not None else ("inherited" if inherited else "off")
    with stack:
        waited = round(lock.waited_s, 2) if lock else None
        if a.sequence_dir:
            seq = Path(a.sequence_dir)
        else:
            seq = work / "sequence"
            cmd = sequence_command(npx, a.composition, seq, max(frames), shared, a.concurrency)
            commands.append(cmd)
            start = _log_size(log)
            rc, sec = runner(cmd, project, log, lock)
            adapters_by_call["sequence"] = gl_adapter.adapters_in(_log_slice(log, start))
            timings["sequence_render_s"] = round(sec, 2)
            if rc != 0:
                raise SystemExit(f"sequential render failed (rc={rc}); log: {log}")
        for n in frames:
            target = work / f"still_{n:05d}.png"
            cmd = still_command(npx, a.composition, target, n, shared)
            commands.append(cmd)
            start = _log_size(log)
            rc, sec = runner(cmd, project, log, lock)
            adapters_by_call[f"still_{n}"] = gl_adapter.adapters_in(_log_slice(log, start))
            timings[f"still_{n}_s"] = round(sec, 2)
            if rc != 0:
                raise SystemExit(f"still failed (frame {n}, rc={rc}); log: {log}")
    seq_frames = {k: p for k, p in image_sequence(seq)}
    results = []
    for n in frames:
        st = work / f"still_{n:05d}.png"
        if n not in seq_frames:
            results.append({"frame": n, "identical": False, "error": f"frame {n} missing from the sequence"})
            continue
        ms, mq = _pixel_md5(st), _pixel_md5(seq_frames[n])
        rec = {"frame": n, "t_s": round(n / a.fps, 4), "still": safe_name(st), "sequence": safe_name(seq_frames[n]),
               "md5_still": ms, "md5_sequence": mq, "identical": ms == mq}
        if ms != mq:
            rec["diff"] = _diff(st, seq_frames[n])
        results.append(rec)
    ok = all(s["identical"] for s in results)
    summary = ", ".join(f"frame {s['frame']}: {'identical' if s['identical'] else 'DIFFERENT'}" for s in results)
    gl_check = gl_adapter.check(adapters_by_call, software_ok=gl_adapter.software_intended(a.gl or None, flags, extra),
                                allow_unverified=a.allow_unverified_gl, sequence_unknown=bool(a.sequence_dir))
    if gl_check["reason"]:
        warnings.append(f"gl adapter: {gl_check['reason']}")
        print(f"[seek-parity] gl adapter: {gl_check['reason']}", file=sys.stderr)
    result = RESULT_PASS if ok else RESULT_FAIL
    if gl_check["result"] == "FAIL":
        result = RESULT_FAIL
    elif gl_check["result"] == "NOTM" and result == RESULT_PASS:
        result = RESULT_NOTM
    if gl_check["result"]:
        summary += f"; GL adapter {gl_check['verdict']}: {gl_check['reason']}"
    z = envelope("seek-parity", groups=a.group, result=result, summary=summary,
                 criterion="pixel md5 of `still --frame=N` equals pixel md5 of frame N in the sequential render",
                 machine=machine,
                 data={"composition": a.composition, "project": safe_name(project),
                       "sequence_dir": safe_name(seq),
                       "sequence_source": "provided (flags unknown)" if a.sequence_dir else "rendered",
                       "warnings": warnings,
                       "gl_check": gl_check, "adapters": gl_check["per_call"],
                       "gpu_args": redact_command(["_", *shared])[1:], "commands": [redact_command(c) for c in commands], "lock_wait_s": waited, "gpu_lock_mode": lock_mode, "timings": timings,
                       "frames": results, "log": safe_name(log)})
    write_json(z, a.output)
    return 0 if result == RESULT_PASS else 1


if __name__ == "__main__":
    sys.exit(main())
