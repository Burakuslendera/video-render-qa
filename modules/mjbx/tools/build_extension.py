"""Build the Blender 5.3 extension ``mjbx`` (package D6) from the wheels of the crate ``mjbx-py``.

    python -I tools/build_extension.py --wheels <dir with the wheels> --out <dir> --blender <blender executable>

The staging folder holds ``blender/mjbx_blender`` (without ``__pycache__``) and ``wheels/``; the manifest in it lists
exactly the wheels that are in ``--wheels`` (at least one; the platforms of the manifest follow the wheels), so a
platform without a wheel is left out and never published with a wrong one. Blender then writes one zip per platform
(``--split-platforms``) into ``--out`` and ``verify_zip`` reads each zip back: the members, the one wheel it holds, the
manifest fields. The report (JSON) goes to stdout; exit 0 only when every zip passed ``verify_zip``.

Blender runs headless with ``--factory-startup`` and the lowest-but-one priority; its user resources are a temporary
folder, so the real profile of the user is never read or written. The wheels and zips are build products: they live
in ``--out``, never in the repository (``.gitignore`` lists ``*.whl`` and ``*.zip``).
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "blender" / "mjbx_blender"
PLATFORM_OF_WHEEL = {"win_amd64": "windows-x64", "manylinux": "linux-x64"}
WHEEL_RE = re.compile(r"^(?P<name>[A-Za-z0-9_]+)-(?P<ver>[0-9][^-]*)-cp311-abi3-(?P<plat>[A-Za-z0-9_.]+)\.whl$")
FORBIDDEN_PARTS = ("__pycache__", "tests", "wheels_src")


def wheel_platform(name):
    m = WHEEL_RE.match(name)
    if not m or m["name"] != "mjbx":
        raise SystemExit(f"{name}: not an mjbx cp311-abi3 wheel")
    for key, plat in PLATFORM_OF_WHEEL.items():
        if m["plat"].startswith(key):
            return plat
    raise SystemExit(f"{name}: platform {m['plat']!r} is not one of {sorted(PLATFORM_OF_WHEEL)}")


def stage(wheels, work):
    """Copy the glue and the wheels into ``work`` and write the manifest that names exactly these wheels."""
    src = work / "src"
    shutil.copytree(SRC, src, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "wheels"))
    (src / "wheels").mkdir()
    names = sorted(w.name for w in wheels)
    plats = sorted({wheel_platform(n) for n in names})
    for w in wheels:
        shutil.copy2(w, src / "wheels" / w.name)
    text = (SRC / "blender_manifest.toml").read_text(encoding="utf-8")
    text = re.sub(r"(?ms)^platforms\s*=\s*\[.*?\]\s*$", "platforms = [" + ", ".join(f'"{p}"' for p in plats) + "]", text, count=1)
    wl = "wheels = [\n" + "".join(f'  "./wheels/{n}",\n' for n in names) + "]"
    text = re.sub(r"(?ms)^wheels\s*=\s*\[.*?^\]\s*$", wl, text, count=1)
    (src / "blender_manifest.toml").write_text(text, encoding="utf-8")
    return src


def effective_manifest(man):
    """The manifest as Blender reads a split build: ``--split-platforms`` appends a ``[build.generated]`` table with the
    ``platforms`` and ``wheels`` of that one platform, and these replace the top-level lists."""
    gen = (man.get("build") or {}).get("generated") or {}
    return {**man, **{k: gen[k] for k in ("platforms", "wheels") if k in gen}}


def verify_zip(path, want_platform, want_version=None):
    """Read a built zip back; returns the facts and a list of problems (empty when it is right)."""
    problems = []
    z = zipfile.ZipFile(path)
    names = z.namelist()
    man = effective_manifest(tomllib.loads(z.read("blender_manifest.toml").decode("utf-8")))
    wheels = [n for n in names if n.endswith(".whl")]
    if man.get("id") != "mjbx":
        problems.append(f"id is {man.get('id')!r}")
    if man.get("blender_version_min") != "5.3.0" or man.get("blender_version_max") != "5.4.0":
        problems.append(f"blender version range is {man.get('blender_version_min')}..{man.get('blender_version_max')}")
    if man.get("platforms") != [want_platform]:
        problems.append(f"platforms is {man.get('platforms')!r}, want [{want_platform!r}]")
    if want_version and man.get("version") != want_version:
        problems.append(f"version is {man.get('version')!r}, want {want_version!r}")
    if len(wheels) != 1:
        problems.append(f"{len(wheels)} wheels in the zip: {wheels}")
    for w in wheels:
        if wheel_platform(Path(w).name) != want_platform:
            problems.append(f"wheel {w} is not of platform {want_platform}")
    listed = [Path(p).name for p in man.get("wheels", [])]
    if listed != [Path(w).name for w in wheels]:
        problems.append(f"the manifest lists {listed}, the zip holds {[Path(w).name for w in wheels]}")
    bad = [n for n in names if any(part in FORBIDDEN_PARTS for part in Path(n).parts)]
    if bad:
        problems.append(f"members that must not ship: {bad[:5]}")
    for need in ("__init__.py", "bridge.py", "apply_clip.py", "export_clip.py", "transfer.py", "rig.py", "fcurves.py"):
        if need not in names:
            problems.append(f"missing member {need}")
    if "decimate_bench.py" in names:
        problems.append("decimate_bench.py is a benchmark script and does not ship")
    return {"zip": Path(path).name, "bytes": Path(path).stat().st_size, "members": len(names), "wheels": wheels,
            "manifest": {k: man.get(k) for k in ("id", "version", "blender_version_min", "blender_version_max", "platforms")}}, problems


def build(wheels, out, blender):
    out.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="mjbx-ext-"))
    res = Path(tempfile.mkdtemp(prefix="mjbx-ext-res-"))
    src = stage(wheels, work)
    env = dict(os.environ, BLENDER_USER_RESOURCES=str(res))
    for k in ("MJBX_BLENDER_BIN", "MJBX_BACKEND", "PYTHONPATH"):
        env.pop(k, None)
    cmd = [str(blender), "--background", "--factory-startup", "--command", "extension", "build", "--source-dir", str(src),
           "--output-dir", str(out), "--split-platforms"]
    kw = {"creationflags": 0x00004000} if os.name == "nt" else {}      # BELOW_NORMAL_PRIORITY_CLASS
    r = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=600, **kw)
    return r, work, res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--wheels", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--blender", required=True, type=Path)
    a = ap.parse_args(argv)
    wheels = sorted(a.wheels.glob("mjbx-*-cp311-abi3-*.whl"))
    if not wheels:
        raise SystemExit(f"no mjbx wheel in {a.wheels}")
    cargo = tomllib.loads((HERE.parent / "Cargo.toml").read_text(encoding="utf-8"))
    version = cargo["workspace"]["package"]["version"]
    r, work, res = build(wheels, a.out, a.blender)
    sys.stderr.write(r.stdout[-3000:] + r.stderr[-3000:])
    if r.returncode != 0:
        raise SystemExit(f"blender extension build exited {r.returncode}")
    plats = sorted({wheel_platform(w.name) for w in wheels})
    report, problems = [], []
    for p in plats:
        zs = sorted(a.out.glob(f"mjbx-{version}-{p.replace('-', '_')}.zip"))
        if len(zs) != 1:
            problems.append(f"{p}: {len(zs)} zips named mjbx-{version}-{p.replace('-', '_')}.zip in {a.out}")
            continue
        facts, probs = verify_zip(zs[0], p, version)
        report.append(facts)
        problems += [f"{p}: {x}" for x in probs]
    others = sorted(x.name for x in a.out.glob("*.zip") if x.name not in {f["zip"] for f in report})
    if others:
        problems.append(f"unexpected zips: {others}")
    print(json.dumps({"zips": report, "problems": problems}, indent=1, sort_keys=True))
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
