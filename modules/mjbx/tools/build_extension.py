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
import io
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import tomllib
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "blender" / "mjbx_blender"
WHEEL_RE = re.compile(r"^(?P<name>[A-Za-z0-9_]+)-(?P<ver>[0-9][^-]*)-cp311-abi3-(?P<plat>[A-Za-z0-9_.]+)\.whl$")
FORBIDDEN_PARTS = ("__pycache__", "tests", "wheels_src")
MANYLINUX_MAX_GLIBC = (2, 28)
# the old manylinux names are aliases of glibc 2.5 / 2.12 / 2.17; every one of them is x86_64 here
MANYLINUX_ALIASES = {"manylinux1_x86_64": (2, 5), "manylinux2010_x86_64": (2, 12), "manylinux2014_x86_64": (2, 17)}
# the shared libraries the manylinux policy lets a wheel link (auditwheel's list for x86_64, without the X11/GL ones)
MANYLINUX_NEEDED = frozenset({"libc.so.6", "libm.so.6", "libdl.so.2", "librt.so.1", "libpthread.so.0", "libutil.so.1",
                              "libnsl.so.1", "libresolv.so.2", "libgcc_s.so.1", "libstdc++.so.6", "ld-linux-x86-64.so.2"})
PE_MACHINE_AMD64 = 0x8664
ELF_MACHINE_X86_64 = 62


def platform_of_tag(plat):
    """``windows-x64`` / ``linux-x64`` for an exact platform tag, else None. Only ``win_amd64`` and an x86_64 manylinux
    tag of glibc 2.28 or older are accepted: ``manylinux_2_39_x86_64`` and ``manylinux_2_28_aarch64`` are not."""
    if plat == "win_amd64":
        return "windows-x64"
    if plat in MANYLINUX_ALIASES:
        return "linux-x64"
    m = re.fullmatch(r"manylinux_(\d+)_(\d+)_x86_64", plat)
    if m and (int(m[1]), int(m[2])) <= MANYLINUX_MAX_GLIBC:
        return "linux-x64"
    return None


def wheel_platform(name):
    m = WHEEL_RE.match(name)
    if not m or m["name"] != "mjbx":
        raise SystemExit(f"{name}: not an mjbx cp311-abi3 wheel")
    plat = platform_of_tag(m["plat"])
    if plat is None:
        raise SystemExit(f"{name}: platform {m['plat']!r} is not win_amd64 or an x86_64 manylinux tag of glibc <= 2.28")
    return plat


def elf_needed(data):
    """The DT_NEEDED names of a 64-bit little-endian ELF, read from its program headers; ValueError when it is not one."""
    if data[:4] != b"\x7fELF" or len(data) < 64 or data[4] != 2 or data[5] != 1:
        raise ValueError("not a 64-bit little-endian ELF")
    phoff, = struct.unpack_from("<Q", data, 32)
    phentsize, phnum = struct.unpack_from("<HH", data, 54)
    loads, dyn = [], None
    for i in range(phnum):
        p_type, _fl, p_off, p_vaddr, _pa, p_filesz, _ms, _al = struct.unpack_from("<IIQQQQQQ", data, phoff + i * phentsize)
        if p_type == 1:
            loads.append((p_vaddr, p_off, p_filesz))
        elif p_type == 2:
            dyn = (p_off, p_filesz)

    def off(vaddr):
        for va, fo, sz in loads:
            if va <= vaddr < va + sz:
                return fo + vaddr - va
        raise ValueError(f"virtual address {vaddr:#x} is in no PT_LOAD segment")

    if dyn is None:
        return []
    needed, strtab = [], None
    for k in range(dyn[1] // 16):
        tag, val = struct.unpack_from("<qQ", data, dyn[0] + k * 16)
        if tag == 0:
            break
        if tag == 1:
            needed.append(val)
        elif tag == 5:
            strtab = off(val)
    if needed and strtab is None:
        raise ValueError("DT_NEEDED without DT_STRTAB")
    names = []
    for n in needed:
        end = data.index(b"\0", strtab + n)
        names.append(data[strtab + n:end].decode("ascii"))
    return names


def inspect_wheel(blob, want_platform, name):
    """The problems of one wheel, read from its content and not from its name: a zip, the ``Tag:`` lines of ``WHEEL``,
    exactly one native member, and that member is a PE (``.pyd``, machine AMD64) or an ELF (``.so``, machine x86-64,
    linking only the libraries the manylinux policy allows) as the platform needs."""
    out = []
    try:
        z = zipfile.ZipFile(io.BytesIO(blob))
        names = z.namelist()
    except zipfile.BadZipFile:
        return [f"{name} is not a zip file"]
    m = WHEEL_RE.match(name)
    name_plat = m["plat"] if m else None
    if name_plat is None or platform_of_tag(name_plat) != want_platform:
        out.append(f"{name}: the platform in the file name is {name_plat!r}, not an allowed one for {want_platform}")
    wheel_files = [n for n in names if n.endswith(".dist-info/WHEEL")]
    if len(wheel_files) != 1:
        return out + [f"{name}: {len(wheel_files)} WHEEL files"]
    tags = re.findall(r"(?m)^Tag: (\S+)\s*$", z.read(wheel_files[0]).decode("utf-8", "replace"))
    want_tags = [f"cp311-abi3-{name_plat}"] if name_plat else []
    if tags != want_tags:
        out.append(f"{name}: WHEEL says Tag {tags}, the file name says {want_tags}")
    bins = [n for n in names if n.endswith((".pyd", ".so"))]
    if len(bins) != 1:
        return out + [f"{name}: {len(bins)} native members: {bins}"]
    data = z.read(bins[0])
    if want_platform == "windows-x64":
        if not bins[0].endswith(".pyd"):
            out.append(f"{name}: native member {bins[0]} is not a .pyd")
        pe = struct.unpack_from("<I", data, 0x3C)[0] if len(data) >= 0x40 else 0
        if data[:2] != b"MZ" or data[pe:pe + 4] != b"PE\0\0":
            out.append(f"{name}: {bins[0]} is not a PE file")
        elif struct.unpack_from("<H", data, pe + 4)[0] != PE_MACHINE_AMD64:
            out.append(f"{name}: {bins[0]} is a PE file of another machine than AMD64")
    else:
        if not bins[0].endswith(".so"):
            out.append(f"{name}: native member {bins[0]} is not a .so")
        if data[:4] != b"\x7fELF":
            out.append(f"{name}: {bins[0]} is not an ELF file")
        else:
            try:
                machine = struct.unpack_from("<H", data, 18)[0]
                if data[4] != 2 or data[5] != 1 or machine != ELF_MACHINE_X86_64:
                    out.append(f"{name}: {bins[0]} is not a 64-bit little-endian x86-64 ELF (machine {machine})")
                else:
                    extra = sorted(set(elf_needed(data)) - MANYLINUX_NEEDED)
                    if extra:
                        out.append(f"{name}: {bins[0]} links libraries outside the manylinux list: {extra}")
            except (ValueError, struct.error) as e:
                out.append(f"{name}: {bins[0]} cannot be read as an ELF file ({e})")
    return out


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
        problems += inspect_wheel(z.read(w), want_platform, Path(w).name)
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
    pre = []
    for w in wheels:
        pre += inspect_wheel(w.read_bytes(), wheel_platform(w.name), w.name)
    if pre:
        print(json.dumps({"zips": [], "problems": pre}, indent=1, sort_keys=True))
        return 1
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
