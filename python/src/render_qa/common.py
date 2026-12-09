"""Shared helpers: JSON envelope, ffmpeg/ffprobe, frame sources, color science (CIEDE2000), GPU lock."""
from __future__ import annotations

import datetime as _dt
import getpass
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from . import __version__, config

RESULT_PASS, RESULT_FAIL, RESULT_INFO = "PASS", "FAIL", "INFO"
RESULT_WARN = "WARN"      # measured, but with a stated caveat (e.g. a noisy machine under --allow-busy); exit 0
RESULT_NOTM = "NOTM"      # not measured: the tool could not verify what it needs to (never a pass)


# ---------------------------------------------------------------- output

def utf8_stdout() -> None:
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def now_iso() -> str:
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


_PATH_OPTIONS = frozenset({
    "-o", "--output", "--out", "-d", "--output-dir", "-i", "--input", "--artifact", "--lock", "--blender", "--blend",
    "--ffmpeg", "--python", "--repo", "--studio-repo", "--cwd", "--config", "--mix", "--events", "--dump",
    "--trajectory", "--manifest", "--heatmap", "--diff-png", "--framemd5", "--frame-dir", "--log",
    "--video",
})
_PATH_OPTION_SUFFIXES = ("-dir", "-file", "-path", "-png", "-out")
_ABS_TOKEN = re.compile(r"^(?:[A-Za-z]:[\\/]|\\\\|/|~|file:)", re.I)
_SEP = re.compile(r"[\\/]")
_RATIO_TOKEN = re.compile(r"^[+-]?[\d.]+/[\d.]+$")  # 30000/1001: a number, not a path
_NOT_PATH_OPTIONS = frozenset({"--trajectory-path"})  # a slash-separated key inside a JSON file, not a file


def _keep_value(v: str) -> str:
    """A value that is not a file (a key path): kept, unless it looks like an absolute path."""
    return _redact_value(v, False) if _ABS_TOKEN.match(v.strip("\"'")) else v


def _takes_path(opt: str) -> bool:
    opt = opt.lower()
    return opt in _PATH_OPTIONS or (opt.startswith("--") and opt.endswith(_PATH_OPTION_SUFFIXES)
                                    and opt not in _NOT_PATH_OPTIONS)


def _path_basename(v: str) -> str:
    parts = [p for p in re.split(r"[\\/]+", v) if p]
    return parts[-1] if parts else v


def _redact_value(v: str, force: bool) -> str:
    """One argument value: its file name when it is path-like (absolute, has a path separator, or ``force``:
    it follows an option that takes a path), unchanged otherwise. ``NAME=PATH`` keeps NAME."""
    if not v:
        return v
    v = v.strip("\"'")  # a quoted path (the shell normally removes the quotes; a wrapper may not)
    if _ABS_TOKEN.match(v):
        return _path_basename(v)
    name, sep, rest = v.partition("=")
    if sep and name and not re.search(r"[\\/:]", name) and (force or _ABS_TOKEN.match(rest) or _SEP.search(rest)):
        return f"{name}={_redact_value(rest, force)}"
    if force or (_SEP.search(v) and not _RATIO_TOKEN.match(v)):
        return _path_basename(v)
    return v


def _redact_tokens(argv) -> list[str]:
    """The command line as stored in a result: ``argv[0]`` reduced to its base name and every path-like
    argument reduced to its base name, so a result never carries the user's folders. A token is path-like when
    it is absolute (drive, UNC, ``/``, ``~``), contains a path separator, or is the value of an option that takes
    a path (``-o out.json``, ``--blender=...``). Flags and other values are kept as they are."""
    args = [str(a) for a in argv]
    if not args:
        return []
    out = [_path_basename(args[0])]
    expect = None  # None, "path" (next value is a path) or "keep" (next value is an option value that must stay)
    for a in args[1:]:
        if expect:
            out.append(_redact_value(a, True) if expect == "path" else _keep_value(a))
            expect = None
        elif a.startswith("-") and len(a) > 1:
            opt, sep, val = a.partition("=")
            if opt.lower() in _NOT_PATH_OPTIONS:
                out.append(f"{opt}={_keep_value(val)}" if sep else a)
                expect = None if sep else "keep"
            elif sep:
                out.append(f"{opt}={_redact_value(val, _takes_path(opt))}")
            elif not a.startswith("--") and len(a) > 2 and (_takes_path(a[:2]) or _SEP.search(a) or _ABS_TOKEN.match(a[2:])):
                out.append(a[:2] + _redact_value(a[2:], True))  # glued short option: -oC:\dir\out.json
            else:
                out.append(a)
                expect = "path" if _takes_path(opt) else None
        else:
            out.append(_redact_value(a, False))
    return out


def _account_names() -> set[str]:
    """Lower-cased account and home-folder names of this machine (empty or very short names are ignored)."""
    names = set()
    for fn in (lambda: Path.home().name, getpass.getuser):
        try:
            n = str(fn()).strip().lower()
        except Exception:
            continue
        if len(n) >= 3:
            names.add(n)
    return names


def _short_home_patterns() -> list:
    """Windows 8.3 short spellings of the home folder (such as ``ABCDEF~1``): the real short name when the OS
    gives one, and the ``PREFIX~N`` form derived from the home-folder name (first six letters or digits)."""
    pats = []
    try:
        home = Path.home()
        prefix = re.sub(r"[^A-Za-z0-9]", "", home.name)[:6]
        if len(prefix) >= 3:
            pats.append(re.compile(re.escape(prefix) + r"~\d+", re.I))
        if os.name == "nt":
            import ctypes
            buf = ctypes.create_unicode_buffer(1024)
            if ctypes.windll.kernel32.GetShortPathNameW(str(home), buf, 1024):
                short = Path(buf.value).name
                if len(short) >= 3 and short.lower() != home.name.lower():
                    pats.append(re.compile(re.escape(short), re.I))
    except Exception:
        pass
    return pats


def redact_command(argv) -> list[str]:
    """``_redact_tokens`` plus a scrub: the home-folder or account name may survive as a base name (a path whose
    last part is the home folder, ``HOME=...``, ``~name``), so it is replaced by ``<user>`` in every token."""
    out = _redact_tokens(argv)
    for n in sorted(_account_names(), key=len, reverse=True):
        pat = re.compile(re.escape(n), re.I)
        out = [pat.sub("<user>", t) for t in out]
    for pat in _short_home_patterns():
        out = [pat.sub("<user>", t) for t in out]
    return out


def envelope(tool: str, *, groups=None, result=RESULT_INFO, summary="", criterion="", machine=None,
             data=None) -> dict:
    """Common JSON envelope of every tool. The `summary` tool reads these fields."""
    if groups is None:
        groups = []
    elif isinstance(groups, str):
        groups = [groups]
    return {
        "tool": tool,
        "version": __version__,
        "measured_at": now_iso(),
        "command": redact_command(sys.argv),
        "groups": list(groups),
        "result": result,
        "summary": summary,
        "criterion": criterion,
        "machine": machine,
        "data": data if data is not None else {},
    }


def _json_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serializable: {type(o)}")


def write_json(data: dict, path: str | os.PathLike | None) -> None:
    text = json.dumps(data, ensure_ascii=False, indent=2, default=_json_default)
    if path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        # compute content first, then write via a temp file (never leave a half-written file)
        tmp = p.with_suffix(p.suffix + ".writing")
        tmp.write_text(text + "\n", encoding="utf-8")
        os.replace(tmp, p)
    else:
        print(text)


def read_json(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def apply_key_aliases(obj, aliases: dict[str, str]):
    """Recursively rename dict keys (old -> new). Existing new keys are not overwritten."""
    if not aliases:
        return obj
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            nk = aliases.get(k, k)
            if nk in out or (nk != k and nk in obj):
                nk = k
            out[nk] = apply_key_aliases(v, aliases)
        return out
    if isinstance(obj, list):
        return [apply_key_aliases(v, aliases) for v in obj]
    return obj


def read_input_json(path):
    """read_json + the [input.key_aliases] renames from the config file."""
    return apply_key_aliases(read_json(path), config.key_aliases())


def add_common_args(ap) -> None:
    ap.add_argument("--output", "-o", help="JSON output file (stdout if omitted)")
    ap.add_argument("--group", action="append", help="group label for the summary tool (repeatable)")
    ap.add_argument("--no-machine", action="store_true", help="skip the machine-idle record (quick runs only)")


def machine_record(args, interval: float = 1.0):
    if getattr(args, "no_machine", False):
        return {"skipped": True}
    from .machine import machine_state
    return machine_state(interval=interval)


# ---------------------------------------------------------------- ffmpeg

def _configured_ffmpeg() -> str | None:
    """$RENDER_QA_FFMPEG or [paths] ffmpeg from the config file, else None. A bare program name is looked up on
    PATH; anything with a directory part is a path (relative to the config file when it comes from there, to the
    current directory when it comes from the environment), like every other path setting."""
    raw = config.get("paths", "ffmpeg", "RENDER_QA_FFMPEG")
    if raw is None or not str(raw).strip():
        return None
    raw = str(raw).strip()
    if "/" in raw or "\\" in raw:
        p = config.get_path("paths", "ffmpeg", "RENDER_QA_FFMPEG", None)
        found = str(p) if p is not None and p.is_file() else None
    else:
        found = shutil.which(raw)
    if not found:
        raise SystemExit(f"RENDER_QA_FFMPEG / paths.ffmpeg points to a missing program: {raw}")
    return found


def ffmpeg_path() -> str:
    """ffmpeg executable: $RENDER_QA_FFMPEG or [paths] ffmpeg if set, else ffmpeg on PATH."""
    y = _configured_ffmpeg() or shutil.which("ffmpeg")
    if not y:
        raise SystemExit("ffmpeg not found on PATH")
    return y


def ffprobe_path() -> str:
    """ffprobe executable: next to a configured ffmpeg when there is one there, else ffprobe on PATH."""
    cfg = _configured_ffmpeg()
    if cfg:
        for name in ("ffprobe.exe", "ffprobe"):
            sib = Path(cfg).with_name(name)
            if sib.is_file():
                return str(sib)
    y = shutil.which("ffprobe")
    if not y:
        raise SystemExit("ffprobe not found on PATH")
    return y


def ffmpeg_version() -> str:
    """First line of `ffmpeg -version` (recorded in measurement results; the decode chain affects the numbers)."""
    r = subprocess.run([ffmpeg_path(), "-version"], capture_output=True, text=True, check=False)
    return (r.stdout.splitlines() or ["unknown"])[0].strip()


def video_info(path, count: bool = False) -> dict:
    cmd = [ffprobe_path(), "-v", "error", "-select_streams", "v:0", "-show_entries",
           "stream=width,height,pix_fmt,color_range,color_space,color_transfer,color_primaries,"
           "r_frame_rate,nb_frames,codec_name,profile,bits_per_raw_sample",
           "-of", "json"]
    if count:
        cmd.insert(1, "-count_packets")
        cmd[cmd.index("-show_entries") + 1] += ",nb_read_packets"
    cmd.append(str(path))
    r = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return json.loads(r.stdout)["streams"][0]


def video_frame_count(path) -> int:
    b = video_info(path, count=True)
    for k in ("nb_read_packets", "nb_frames"):
        try:
            return int(b[k])
        except (KeyError, ValueError, TypeError):
            pass
    raise RuntimeError("could not read frame count")


VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".nut", ".m4v", ".y4m"}
IMAGE_EXTENSIONS = {".png", ".tif", ".tiff", ".bmp", ".jpg", ".jpeg", ".webp"}


def decode_filter(info: dict, matrix: str = "auto", range_: str = "auto") -> tuple[str, dict]:
    """Explicit YUV -> RGB decode filter. Untagged input is assumed BT.709 limited range (and reported)."""
    if matrix == "auto":
        cs = info.get("color_space") or ""
        matrix = "bt601" if cs in ("smpte170m", "bt470bg") else "bt709"
        matrix_source = "tag" if cs else "assumed(bt709)"
    else:
        matrix_source = "manual"
    if range_ == "auto":
        cr = info.get("color_range") or ""
        range_ = "pc" if cr == "pc" or info.get("pix_fmt", "").startswith("yuvj") else "tv"
        range_source = "tag" if cr else "assumed(tv)"
    else:
        range_source = "manual"
    ff_m = {"bt709": "bt709", "bt601": "bt601"}[matrix]
    flt = (f"scale=in_color_matrix={ff_m}:in_range={range_}:"
           "flags=accurate_rnd+full_chroma_int+full_chroma_inp,format=rgb24")
    return flt, {"matrix": matrix, "matrix_source": matrix_source,
                 "range": range_, "range_source": range_source, "filter": flt}


def read_video_frames(path, frames: list[int], flt: str | None = None,
                      pix: str = "rgb24") -> dict[int, np.ndarray]:
    """Read selected frames (0-based n) with one ffmpeg call. flt=None uses ffmpeg's default decode."""
    info = video_info(path)
    w, h = int(info["width"]), int(info["height"])
    ordered = sorted(set(int(k) for k in frames))
    sel = "+".join(f"eq(n\\,{k})" for k in ordered)
    vf = f"select='{sel}'"
    vf += ("," + flt) if flt else f",format={pix}"
    channels = {"rgb24": 3, "gray": 1}.get(pix, 3)
    cmd = [ffmpeg_path(), "-v", "error", "-nostdin", "-i", str(path), "-map", "0:v:0",
           "-vf", vf, "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", pix, "-"]
    r = subprocess.run(cmd, capture_output=True, check=True)
    size = w * h * channels
    if len(r.stdout) != size * len(ordered):
        raise RuntimeError(f"expected {len(ordered)} frames, got {len(r.stdout)} bytes (frame={size})")
    out = {}
    for i, k in enumerate(ordered):
        a = np.frombuffer(r.stdout[i * size:(i + 1) * size], dtype=np.uint8)
        out[k] = a.reshape(h, w, channels) if channels > 1 else a.reshape(h, w)
    return out


def read_video_yuv420(path, frames: list[int]) -> dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Raw, unconverted yuv420p planes (Y, Cb, Cr)."""
    info = video_info(path)
    if info.get("pix_fmt") not in ("yuv420p", "yuvj420p"):
        return {}
    w, h = int(info["width"]), int(info["height"])
    ordered = sorted(set(int(k) for k in frames))
    sel = "+".join(f"eq(n\\,{k})" for k in ordered)
    cmd = [ffmpeg_path(), "-v", "error", "-nostdin", "-i", str(path), "-map", "0:v:0",
           "-vf", f"select='{sel}'", "-fps_mode", "passthrough",
           "-f", "rawvideo", "-pix_fmt", info["pix_fmt"], "-"]
    r = subprocess.run(cmd, capture_output=True, check=True)
    ys, cs = w * h, (w // 2) * (h // 2)
    size = ys + 2 * cs
    out = {}
    for i, k in enumerate(ordered):
        b = r.stdout[i * size:(i + 1) * size]
        Y = np.frombuffer(b[:ys], np.uint8).reshape(h, w)
        U = np.frombuffer(b[ys:ys + cs], np.uint8).reshape(h // 2, w // 2)
        V = np.frombuffer(b[ys + cs:], np.uint8).reshape(h // 2, w // 2)
        out[k] = (Y, U, V)
    return out


# ---------------------------------------------------------------- image sequences

_NUMBER = re.compile(r"(\d+)(?=\.[A-Za-z0-9]+$)")


def frame_number(name: str) -> int | None:
    m = _NUMBER.search(name)
    return int(m.group(1)) if m else None


def image_sequence(directory, pattern: str = "*.png") -> list[tuple[int, Path]]:
    """Files in a directory ordered by the last number in the file name: [(frame, path)]."""
    d = Path(directory)
    files = sorted(d.glob(pattern))
    items = []
    for i, p in enumerate(files):
        n = frame_number(p.name)
        items.append((n if n is not None else i, p))
    items.sort(key=lambda t: (t[0], t[1].name))
    return items


def png_bit_depth(path) -> tuple[int, int]:
    """(bit depth, color type) from the PNG IHDR chunk."""
    with open(path, "rb") as f:
        head = f.read(33)
    if head[:8] != b"\x89PNG\r\n\x1a\n":
        return 8, -1
    return head[24], head[25]


def read_image_rgb(path) -> np.ndarray:
    """8-bit RGB; alpha is dropped (RGB channels as stored, not composited)."""
    from PIL import Image
    with Image.open(path) as im:
        im.load()
        if im.mode != "RGB":
            im = im.convert("RGB")
        return np.asarray(im, dtype=np.uint8).copy()


def read_source(spec: str, matrix="auto", range_="auto") -> tuple[np.ndarray, dict]:
    """Read one frame. Forms:
    file.png | dir@first | dir@last | dir@N | video.mp4@N | video.mp4@first | video.mp4@last
    """
    path, _, sel = spec.rpartition("@") if "@" in spec else (spec, "", "")
    if not path:
        path, sel = spec, ""
    p = Path(path)
    if p.is_dir():
        items = image_sequence(p)
        if not items:
            raise SystemExit(f"no PNG files in {p}")
        if sel in ("", "first"):
            n, f = items[0]
        elif sel == "last":
            n, f = items[-1]
        else:
            target = int(sel)
            hit = [t for t in items if t[0] == target]
            if not hit:
                raise SystemExit(f"frame {target} not found in {p}")
            n, f = hit[0]
        return read_image_rgb(f), {"kind": "png", "path": str(f), "frame": n}
    if p.suffix.lower() in IMAGE_EXTENSIONS:
        return read_image_rgb(p), {"kind": "png", "path": str(p), "frame": frame_number(p.name)}
    if p.suffix.lower() in VIDEO_EXTENSIONS:
        info = video_info(p)
        if sel in ("", "first"):
            n = 0
        elif sel == "last":
            n = video_frame_count(p) - 1
        else:
            n = int(sel)
        flt, dec = decode_filter(info, matrix, range_)
        frame = read_video_frames(p, [n], flt)[n]
        return frame, {"kind": "video", "path": str(p), "frame": n, "decode": dec}
    raise SystemExit(f"unrecognized source: {spec}")


# ---------------------------------------------------------------- color science

def hex_rgb(h: str) -> tuple[int, int, int]:
    h = h.strip().lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def rgb_hex(rgb) -> str:
    r, g, b = (int(round(float(x))) for x in rgb[:3])
    return f"#{r:02X}{g:02X}{b:02X}"


def srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """sRGB (0-255, ...x3) -> CIELAB (D65)."""
    c = np.asarray(rgb, dtype=np.float64) / 255.0
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    M = np.array([[0.4124564, 0.3575761, 0.1804375],
                  [0.2126729, 0.7151522, 0.0721750],
                  [0.0193339, 0.1191920, 0.9503041]])
    xyz = lin @ M.T
    xyz = xyz / np.array([0.95047, 1.0, 1.08883])
    e = 216 / 24389
    k = 24389 / 27
    f = np.where(xyz > e, np.cbrt(xyz), (k * xyz + 16) / 116)
    L = 116 * f[..., 1] - 16
    a = 500 * (f[..., 0] - f[..., 1])
    b = 200 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


def ciede2000(lab1: np.ndarray, lab2: np.ndarray) -> np.ndarray:
    """CIEDE2000 (Sharma 2005 formulation, kL=kC=kH=1)."""
    L1, a1, b1 = np.moveaxis(np.asarray(lab1, dtype=np.float64), -1, 0)
    L2, a2, b2 = np.moveaxis(np.asarray(lab2, dtype=np.float64), -1, 0)
    C1 = np.hypot(a1, b1)
    C2 = np.hypot(a2, b2)
    Cb = (C1 + C2) / 2
    G = 0.5 * (1 - np.sqrt(Cb ** 7 / (Cb ** 7 + 25.0 ** 7)))
    a1p = (1 + G) * a1
    a2p = (1 + G) * a2
    C1p = np.hypot(a1p, b1)
    C2p = np.hypot(a2p, b2)
    h1p = np.degrees(np.arctan2(b1, a1p)) % 360
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360
    dLp = L2 - L1
    dCp = C2p - C1p
    dhp = h2p - h1p
    dhp = np.where(dhp > 180, dhp - 360, dhp)
    dhp = np.where(dhp < -180, dhp + 360, dhp)
    dhp = np.where(C1p * C2p == 0, 0, dhp)
    dHp = 2 * np.sqrt(C1p * C2p) * np.sin(np.radians(dhp) / 2)
    Lbp = (L1 + L2) / 2
    Cbp = (C1p + C2p) / 2
    hsum = h1p + h2p
    hbp = np.where(np.abs(h1p - h2p) > 180,
                   np.where(hsum < 360, (hsum + 360) / 2, (hsum - 360) / 2), hsum / 2)
    hbp = np.where(C1p * C2p == 0, hsum, hbp)
    T = (1 - 0.17 * np.cos(np.radians(hbp - 30)) + 0.24 * np.cos(np.radians(2 * hbp))
         + 0.32 * np.cos(np.radians(3 * hbp + 6)) - 0.20 * np.cos(np.radians(4 * hbp - 63)))
    dtheta = 30 * np.exp(-(((hbp - 275) / 25) ** 2))
    Rc = 2 * np.sqrt(Cbp ** 7 / (Cbp ** 7 + 25.0 ** 7))
    Sl = 1 + (0.015 * (Lbp - 50) ** 2) / np.sqrt(20 + (Lbp - 50) ** 2)
    Sc = 1 + 0.045 * Cbp
    Sh = 1 + 0.015 * Cbp * T
    Rt = -np.sin(np.radians(2 * dtheta)) * Rc
    return np.sqrt((dLp / Sl) ** 2 + (dCp / Sc) ** 2 + (dHp / Sh) ** 2 + Rt * (dCp / Sc) * (dHp / Sh))


def de2000_rgb(rgb1, rgb2) -> np.ndarray:
    return ciede2000(srgb_to_lab(np.asarray(rgb1, dtype=np.float64)),
                     srgb_to_lab(np.asarray(rgb2, dtype=np.float64)))


def bt709_tv_yuv(rgb) -> tuple[float, float, float]:
    """Full-range sRGB (gamma encoded) -> BT.709 limited-range Y'CbCr (8 bit, unrounded)."""
    r, g, b = (float(x) / 255.0 for x in rgb)
    y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    cb = (b - y) / 1.8556
    cr = (r - y) / 1.5748
    return 16 + 219 * y, 128 + 224 * cb, 128 + 224 * cr


# ---------------------------------------------------------------- GPU lock (see gpu_lock.py)

from .gpu_lock import (OWNER_FILE, STALE_NO_OWNER_S, GpuLock, gpu_lock, gpu_lock_dir,  # noqa: E402,F401
                       lock_is_stale, read_lock_owner, release_gpu_lock)


# ---------------------------------------------------------------- misc

def npx_path() -> str:
    """npx executable: $RENDER_QA_NPX if set, else npx(.cmd) on PATH."""
    override = os.environ.get("RENDER_QA_NPX")
    if override:
        y = shutil.which(override) or (override if Path(override).is_file() else None)
        if not y:
            raise SystemExit(f"RENDER_QA_NPX points to a missing program: {override}")
        return y
    y = shutil.which("npx.cmd") or shutil.which("npx")
    if not y:
        raise SystemExit("npx not found on PATH")
    return y


def font(size: int, bold: bool = False):
    """Configured TrueType font (paths.font_dir), else Pillow's built-in font."""
    from PIL import ImageFont
    d = config.font_dir()
    if d is not None:
        regular, bold_name = config.font_files()
        f = d / (bold_name if bold else regular)
        if f.is_file():
            return ImageFont.truetype(str(f), size)
    return ImageFont.load_default(size)
