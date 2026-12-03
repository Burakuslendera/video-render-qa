"""Package D6: the PyO3 abi3 wheel and the Blender 5.3 extension.

Every acceptance row of D6 is one test here and ends PASS or FAIL. A prerequisite that is missing (no wheel, no
Blender, no bpy environment) is a skip with a reason, and the acceptance run sets ``MJBX_D6_REQUIRED=1``, which turns
every such skip into a failure: a missing prerequisite is never green.

Environment:
    MJBX_D6_WHEEL_DIR   folder with the built ``mjbx-*-cp311-abi3-*.whl`` (tools/build_extension.py reads the same)
    MJBX_BLENDER_BIN    the ``mjbx-blender`` executable (the CLI side of the parity tests; ``mjbx`` is its neighbour)
    RENDER_QA_BLENDER   Blender 5.3 (the extension tests; always run headless with a temporary resource folder)
    MJBX_BPY_PYTHON     python of a venv with ``bpy`` and the wheel installed (the headless bpy test)
Numbers go to ``$D5_MEASURE_DIR/measurements.json`` like those of the other bridge tests.
"""
import hashlib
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
import types
import zipfile
from pathlib import Path

import numpy as np
import pytest

from conftest import BRIDGE, PROBES, REPO, record

mujoco = pytest.importorskip("mujoco")
import toy_model  # noqa: E402
from physanim.clip import load_clip, validate  # noqa: E402
from physanim.model import load_model  # noqa: E402
from physanim.verify import verify  # noqa: E402
from test_bridge import _make, _motion  # noqa: E402

MJBX = BRIDGE.parent
sys.path.insert(0, str(BRIDGE))
sys.path.insert(0, str(MJBX / "tools"))
from mjbx_blender import bridge  # noqa: E402
import build_extension  # noqa: E402

REQUIRED = os.environ.get("MJBX_D6_REQUIRED") == "1"


def need(ok, reason):
    """A missing prerequisite: a skip, or a failure when the acceptance run requires it."""
    if not ok:
        (pytest.fail if REQUIRED else pytest.skip)(reason)


def _wheels():
    d = os.environ.get("MJBX_D6_WHEEL_DIR")
    return sorted(Path(d).glob("mjbx-*-cp311-abi3-*.whl")) if d else []


@pytest.fixture(scope="session")
def wheels():
    w = _wheels()
    need(w, "MJBX_D6_WHEEL_DIR names no folder with an mjbx cp311-abi3 wheel")
    return w


@pytest.fixture(scope="session")
def native():
    try:
        from mjbx import _native
    except ImportError as e:
        need(False, f"mjbx._native is not installed in this Python ({e})")
    return _native


@pytest.fixture(scope="session")
def cli():
    p = os.environ.get("MJBX_BLENDER_BIN")
    need(p and Path(p).is_file(), "MJBX_BLENDER_BIN does not name the mjbx-blender executable")
    return p


@pytest.fixture(scope="session")
def mjbx_exe(cli):
    p = Path(cli).with_name("mjbx.exe" if os.name == "nt" else "mjbx")
    need(p.is_file(), f"{p} (the mjbx executable) is missing")
    return str(p)


def _cargo_version():
    return tomllib.loads((MJBX / "Cargo.toml").read_text(encoding="utf-8"))["workspace"]["package"]["version"]


# --- versions, wheel -------------------------------------------------------------------------------------------

def test_one_version_everywhere(native, wheels):
    """Workspace, manifest, glue gate, compiled module and every wheel carry the same version."""
    v = _cargo_version()
    man = tomllib.loads((BRIDGE / "mjbx_blender" / "blender_manifest.toml").read_text(encoding="utf-8"))
    assert man["version"] == v
    assert bridge.EXPECTED_NATIVE_VERSION == v
    assert native.__version__ == v
    for w in wheels:
        assert w.name.startswith(f"mjbx-{v}-"), w.name
        with zipfile.ZipFile(w) as z:
            meta = z.read(f"mjbx-{v}.dist-info/METADATA").decode()
        assert f"Version: {v}" in meta
    names = [Path(p).name for p in man["wheels"]]
    for n in names:
        assert n.startswith(f"mjbx-{v}-cp311-abi3-"), n


def _wheel_facts(w):
    z = zipfile.ZipFile(w)
    tag = re.search(r"^Tag: (.+)$", z.read(next(n for n in z.namelist() if n.endswith("/WHEEL"))).decode(), re.M)[1]
    bins = [n for n in z.namelist() if n.endswith((".pyd", ".so"))]
    assert len(bins) == 1, bins
    data = z.read(bins[0])
    return tag, bins[0], data


@pytest.mark.parametrize("which", ["win_amd64", "manylinux_2_28_x86_64"])
def test_wheel_is_abi3_with_the_right_platform_and_symbols(wheels, which):
    """The tag says abi3; a PE links ``python3.dll`` (never ``python31x.dll``); an ELF needs glibc <= 2.28."""
    cand = [w for w in wheels if w.name.endswith(f"-{which}.whl")]
    need(cand, f"no {which} wheel in MJBX_D6_WHEEL_DIR")
    tag, member, data = _wheel_facts(cand[0])
    assert tag == f"cp311-abi3-{which}", tag
    if which == "win_amd64":
        assert member == "mjbx/_native.pyd"
        imps = {m.lower() for m in re.findall(rb"(?i)python3[0-9]*\.dll", data)}
        assert imps == {b"python3.dll"}, imps
        record("d6_wheel_win", {"tag": tag, "python_dlls": sorted(i.decode() for i in imps), "bytes": len(data)})
    else:
        assert member == "mjbx/_native.abi3.so"
        vers = sorted({tuple(int(x) for x in v.split(".")) for v in re.findall(rb"GLIBC_([0-9]+(?:\.[0-9]+)+)", data)
                       for v in [v.decode()]})
        assert vers and max(vers) <= (2, 28), vers
        assert not re.search(rb"libpython3", data), "an ELF abi3 module must not link libpython"
        needed = build_extension.elf_needed(data)                                    # DT_NEEDED, read from the ELF itself
        assert needed and set(needed) <= build_extension.MANYLINUX_NEEDED, needed
        assert struct.unpack_from("<H", data, 18)[0] == build_extension.ELF_MACHINE_X86_64
        record("d6_wheel_linux", {"tag": tag, "glibc_max": ".".join(map(str, max(vers))), "bytes": len(data),
                                  "needed": sorted(needed)})


# --- the two backends are one program ------------------------------------------------------------------------------

def _tree_hash(d):
    d = Path(d)
    return {str(p.relative_to(d)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(d.rglob("*")) if p.is_file()}


def _cli_run(exe, args):
    r = subprocess.run([exe, *map(str, args)], capture_output=True, text=True, encoding="utf-8")
    return r.returncode, r.stdout, r.stderr


def _plan_inputs(tmp_path):
    xml = toy_model.xml(shoulder_joint_attrs='ref="0.5"', spine_ref=0.3)
    m, rig, src = _make(tmp_path, xml, _motion(load_model(xml)), contact_frame=9)
    return rig, src


def _same_run(exe, native, args, out_dir=None):
    """Run ``args`` through the executable and then through the module on the same folder; both results."""
    a = _cli_run(exe, args)
    ha = _tree_hash(out_dir) if out_dir else None
    b = native.blender_run([str(x) for x in args])
    hb = _tree_hash(out_dir) if out_dir else None
    return a, b, ha, hb


@pytest.mark.parametrize("extra", [[], ["--mode", "adaptive", "--eps-mm", "0.5"], ["--frame-start", "3", "--stride", "2"]])
def test_plan_is_byte_identical_cli_vs_native(cli, native, tmp_path, extra):
    rig, src = _plan_inputs(tmp_path)
    out = tmp_path / "plan"
    args = ["plan", "--rig", rig, "--clip", src, "--out-dir", out, "--overwrite", "--report", out / "plan_gates.json", *extra]
    # the executable twice first: the baseline that nothing in the output depends on time or process
    base1 = _cli_run(cli, args)
    h1 = _tree_hash(out)
    base2 = _cli_run(cli, args)
    assert base1 == base2 and _tree_hash(out) == h1, "the executable is not deterministic: the parity test would be void"
    (rc, so, se), (nrc, nso, nse), ha, hb = _same_run(cli, native, args, out)
    assert (nrc, nso, nse) == (rc, so, se)
    assert ha == hb and len(ha) >= 2
    record("d6_parity_plan_" + "_".join(extra).replace("--", "") if extra else "d6_parity_plan_dense",
           {"exit": rc, "files": len(ha), "stdout_bytes": len(so)})


def test_check_transfer_numbers_are_identical_cli_vs_native(cli, native, tmp_path):
    n, k = 41, 3
    t = np.linspace(0, 2, n)
    truth = np.stack([np.stack([0.5 * t + 0.1 * j, 0.2 * np.sin(t + j), 0.9 + 0.05 * j + 0.03 * np.cos(2 * t)], -1)
                      for j in range(k)], 1)
    names = np.asarray(["torso", "head", "face_site"])
    rng = np.random.default_rng(7)
    for tag, noise in (("exact", 0.0), ("off", 4e-4), ("fail", 3e-3)):
        b = truth + noise * rng.standard_normal(truth.shape)
        np.savez(tmp_path / f"b_{tag}.npz", names=names, pos=b)
        np.savez(tmp_path / f"t_{tag}.npz", names=names, pos=truth)
        args = ["check-transfer", "--blender", tmp_path / f"b_{tag}.npz", "--truth", tmp_path / f"t_{tag}.npz", "--stride", 4]
        (rc, so, se), (nrc, nso, nse), _, _ = _same_run(cli, native, args)
        assert (nrc, nso, nse) == (rc, so, se), tag
        doc = json.loads(so)
        record(f"d6_parity_check_transfer_{tag}", {"exit": rc, "DT01": [g["value"] for g in doc["gates"] if g["id"] == "DT01"]})
        if tag == "exact":
            assert rc == 0
        if tag == "fail":
            assert rc == 1 and any(g["status"] == "FAIL" for g in doc["gates"])


@pytest.mark.parametrize("args,code", [(["--help"], 0), ([], 2), (["no-such-command"], 2), (["plan"], 2),
                                         (["plan", "--rig", "nowhere.json", "--clip", "nowhere.npz", "--out-dir", "o"], 3),
                                         (["selftest-panic"], 4)])
def test_exit_codes_and_messages_are_identical_cli_vs_native(cli, native, tmp_path, args, code):
    (rc, so, se), (nrc, nso, nse), _, _ = _same_run(cli, native, [str(a) for a in args])
    assert rc == code, (rc, se)
    assert (nrc, nso) == (rc, so)
    # the executable's panic hook prints the panic location to the same stream; the message of the mapping is common
    assert nse.strip().splitlines()[-1:] == se.strip().splitlines()[-1:] or code == 4
    if code == 4:
        assert "internal error" in nse and "internal error" in se


def _sample_request():
    sys.path.insert(0, str(REPO / "modules" / "physanim" / "src"))
    from physanim import ref_backend as RB
    tk = np.array([0.0, 0.05, 0.10, 0.15, 0.20])
    Q = np.array([[0.1 * i, 0.0, 0.9, 1.0, 0.0, 0.0, 0.0, 0.3 * np.sin(i)] for i in range(5)])   # free root + one hinge
    n = RB.grid_samples(tk, 0.0)
    return RB.build_request(key_t=tk, key_q=Q, t0=0.0, n=n, tangent="bessel", contact_flags=np.ones((n, 1), bool),
                            contact_names=("foot",), joint_names=("a",))


def test_sample_json_equals_mjbx_sample_bytes(native, mjbx_exe, tmp_path):
    req = _sample_request()
    text = json.dumps(req)
    (tmp_path / "req.json").write_text(text, encoding="utf-8")
    r = subprocess.run([mjbx_exe, "sample", str(tmp_path / "req.json"), "--out", str(tmp_path / "out.json")],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    got = native.sample_json(text)
    want = (tmp_path / "out.json").read_text(encoding="utf-8")
    assert got.strip() == want.strip() and len(got) > 1000
    record("d6_sample_json_bytes_equal", {"bytes": len(got)})


def test_sample_json_errors_are_typed(native):
    with pytest.raises(native.SchemaError):
        native.sample_json("{not json")
    with pytest.raises(native.SchemaError):
        native.sample_json(json.dumps({**_sample_request(), "surprise": 1}))        # an unknown field is an error
    bad = _sample_request()
    bad["key_t"] = bad["key_t"][::-1]                                               # keys must increase
    with pytest.raises(native.SamplerError):
        native.sample_json(json.dumps(bad))
    assert issubclass(native.SchemaError, native.MjbxError) and issubclass(native.InternalError, native.MjbxError)


def test_a_panic_at_the_boundary_is_internal_error_not_a_dead_interpreter(native):
    with pytest.raises(native.InternalError):
        native._selftest_panic()
    assert native.blender_run(["--help"])[0] == 0                                    # the module is still usable


# --- the choice of backend has no silent fallback ------------------------------------------------------------------

def test_backend_choice_has_no_silent_fallback(native, cli, monkeypatch, tmp_path):
    monkeypatch.delenv(bridge.ENV_VAR, raising=False)
    monkeypatch.delenv(bridge.BACKEND_ENV_VAR, raising=False)
    assert bridge.backend_name(bridge.find_bin(None)) == "native"
    assert bridge.backend_name(bridge.find_bin(cli)) == "cli"                       # a named executable is the one that runs
    monkeypatch.setenv(bridge.ENV_VAR, cli)
    assert bridge.backend_name(bridge.find_bin(None)) == "cli"
    monkeypatch.setenv(bridge.BACKEND_ENV_VAR, "native")                            # strict: the module, whatever is named
    assert bridge.backend_name(bridge.find_bin(cli)) == "native"
    monkeypatch.setenv(bridge.BACKEND_ENV_VAR, "bogus")
    with pytest.raises(bridge.BridgeError):
        bridge.find_bin(None)
    monkeypatch.delenv(bridge.BACKEND_ENV_VAR)
    monkeypatch.delenv(bridge.ENV_VAR)
    # the module is missing (None in sys.modules makes the import fail): an error, never the executable
    monkeypatch.setitem(sys.modules, "mjbx", None)
    with pytest.raises(bridge.BridgeError, match="not installed|not given"):
        bridge.find_bin(None)
    monkeypatch.setenv(bridge.BACKEND_ENV_VAR, "native")
    with pytest.raises(bridge.BridgeError, match="not installed"):
        bridge.find_bin(cli)                                                         # strict native + missing module: error
    monkeypatch.delitem(sys.modules, "mjbx")
    # a module of another version is refused
    monkeypatch.setattr(bridge, "EXPECTED_NATIVE_VERSION", "0.0.99")
    with pytest.raises(bridge.BridgeError, match="0.0.99"):
        bridge.find_bin(None)


def test_backend_strictness_each_refusal(native, cli, monkeypatch, tmp_path):
    """One refusal per assert, so that a mutant that removes one of them has a test to fail."""
    monkeypatch.delenv(bridge.ENV_VAR, raising=False)
    monkeypatch.delenv(bridge.BACKEND_ENV_VAR, raising=False)
    # MJBX_BACKEND=cli with no executable is an error: it never turns into the native module
    monkeypatch.setenv(bridge.BACKEND_ENV_VAR, "cli")
    with pytest.raises(bridge.BridgeError, match="needs the executable"):
        bridge.find_bin(None)
    assert bridge.backend_name(bridge.find_bin(cli)) == "cli"
    monkeypatch.delenv(bridge.BACKEND_ENV_VAR)
    # a module that has no __version__ (or another one) is refused, never used
    fake = types.ModuleType("mjbx")
    fake._native = types.ModuleType("mjbx._native")
    fake._native.blender_run = lambda argv: (0, "{}", "")
    monkeypatch.setitem(sys.modules, "mjbx", fake)
    with pytest.raises(bridge.BridgeError, match="this glue needs"):
        bridge.find_bin(None)
    fake._native.__version__ = "9.9.9"
    with pytest.raises(bridge.BridgeError, match="9.9.9"):
        bridge.find_bin(None)
    monkeypatch.setitem(sys.modules, "mjbx", None)
    # the module is missing and a program called mjbx-blender is on PATH: PATH is not searched
    decoy = tmp_path / "decoy"
    decoy.mkdir()
    for n in ("mjbx-blender", "mjbx-blender.exe", "mjbx-blender.cmd"):
        (decoy / n).write_text("echo decoy" + chr(10))
        (decoy / n).chmod(0o755)                                                     # shutil.which needs the exec bit on Linux
    monkeypatch.setenv("PATH", str(decoy) + os.pathsep + os.environ.get("PATH", ""))
    assert shutil.which("mjbx-blender")                                              # the decoy is findable
    with pytest.raises(bridge.BridgeError, match="not installed|not given"):
        bridge.find_bin(None)
    # an executable that does not exist is an error as well
    with pytest.raises(bridge.BridgeError, match="does not exist"):
        bridge.find_bin(str(decoy / "absent.exe"))


def _failing_transfer_inputs(tmp_path):
    n = 12
    truth = np.zeros((n, 2, 3)) + np.linspace(0, 1, n)[:, None, None]
    names = np.asarray(["a", "b"])
    np.savez(tmp_path / "b.npz", names=names, pos=truth + 1.0)               # one metre off everywhere: DT01 FAIL
    np.savez(tmp_path / "t.npz", names=names, pos=truth)
    return tmp_path / "b.npz", tmp_path / "t.npz"


def test_a_failing_gate_is_an_error_through_both_backends_and_exit_codes_are_kept(cli, native, tmp_path, monkeypatch):
    monkeypatch.delenv(bridge.BACKEND_ENV_VAR, raising=False)
    b, t = _failing_transfer_inputs(tmp_path)
    args = ["check-transfer", "--blender", b, "--truth", t, "--no-frame-slices"]
    (rc, so, se), (nrc, nso, nse), _, _ = _same_run(cli, native, args)
    assert rc == nrc == 1 and (nso, nse) == (so, se)                                   # the module reports 1, not 0
    assert any(g["status"] == "FAIL" for g in json.loads(nso)["gates"])
    for exe in (cli, bridge.NativeBackend(native)):
        with pytest.raises(bridge.BridgeError, match="exited 1"):
            bridge.run(exe, args)                                                      # run(): 0 is the only default
        with pytest.raises(bridge.BridgeError, match="exited 1"):
            bridge.check_transfer(exe, b, t, stride=None)
        rc1, doc = bridge.run(exe, args, ok_codes=(0, 1))
        assert rc1 == 1 and any(g["status"] == "FAIL" for g in doc["gates"])
        rc2, doc2 = bridge.check_transfer(exe, b, t, stride=None, ok_codes=(0, 1))
        assert rc2 == 1 and doc2 == doc


def test_bridge_run_through_native_gives_the_same_documents_as_the_executable(cli, native, tmp_path, monkeypatch):
    rig, src = _plan_inputs(tmp_path)
    out = tmp_path / "p"
    args = ["plan", "--rig", rig, "--clip", src, "--out-dir", out, "--overwrite"]
    monkeypatch.delenv(bridge.BACKEND_ENV_VAR, raising=False)
    rc1, d1 = bridge.run(cli, args)
    rc2, d2 = bridge.run(bridge.NativeBackend(native), args)
    assert rc1 == rc2 == 0 and d1 == d2 and isinstance(d1, dict)
    with pytest.raises(bridge.BridgeError, match="exited 2"):
        bridge.run(bridge.NativeBackend(native), ["plan"])


# --- the extension in a real Blender --------------------------------------------------------------------------------

def _blender():
    try:
        from render_qa import blender_run
    except ImportError as e:
        need(False, f"render_qa.blender_run is not importable ({e})")
    exe = blender_run.resolve_blender()
    need(exe, "no Blender: set RENDER_QA_BLENDER")
    return exe


def _run_blender(exe, args, resources, timeout=600):
    """Headless, normal startup (user preferences of ``resources`` apply), below-normal priority, no window."""
    env = dict(os.environ, BLENDER_USER_RESOURCES=str(resources))
    for k in ("MJBX_BLENDER_BIN", "MJBX_BACKEND", "PYTHONPATH"):
        env.pop(k, None)
    kw = {"creationflags": 0x00004000} if os.name == "nt" else {}
    return subprocess.run([str(exe), "-b", "-noaudio", "--python-exit-code", "1", *map(str, args)], capture_output=True,
                          text=True, env=env, timeout=timeout, **kw)


def _profile_guard():
    """``(save, check, why_not)``: the two calls of profile-guard.ps1, or ``None, None, reason`` when the guard is not
    run. The reason is recorded as NOTM; the switch to skip the guard is refused in an acceptance run."""
    if os.environ.get("MJBX_D6_SKIP_PROFILE_GUARD") == "1":                          # the switch is for mutant runs only
        if REQUIRED:
            pytest.fail("MJBX_D6_SKIP_PROFILE_GUARD=1 is not allowed when MJBX_D6_REQUIRED=1")
        return None, None, "skipped by MJBX_D6_SKIP_PROFILE_GUARD"
    if os.name != "nt":
        return None, None, "profile-guard.ps1 exists for Windows only"
    ps = Path(MJBX / "tools" / "profile-guard.ps1")
    snap = Path(os.environ.get("TEMP", ".")) / f"mjbx-d6-profile-{os.getpid()}.txt"
    cmd = ["powershell", "-NoProfile", "-File", str(ps)]
    return (lambda: subprocess.run([*cmd, "-Save", str(snap)], capture_output=True, text=True),
            lambda: subprocess.run([*cmd, "-Check", str(snap)], capture_output=True, text=True), None)


GUARD_PATHS = {"miri-cache", "blender-prefs", "dot-cargo", "dot-rustup"}
GUARD_VERDICT_PATHS = ("blender-prefs", "miri-cache")        # the two places Blender can touch


def _parse_guard(text):
    """``{path: "unchanged" | "CHANGED"}`` from the output of ``profile-guard.ps1 -Check``; the lines look like
    ``unchanged blender-prefs`` and ``CHANGED dot-cargo: was [..] now [..]`` (a colon follows the path)."""
    found = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0] in ("unchanged", "CHANGED"):
            found[parts[1].rstrip(":")] = parts[0]
    return found


def _guard_verdict(text):
    """Assert what the guard has to say about this test (all four paths reported; Blender's two unchanged); returns the map.
    ``~/.cargo`` and ``~/.rustup`` change whenever any cargo runs on the machine, so they are reported, not judged."""
    found = _parse_guard(text)
    assert set(found) == GUARD_PATHS, text
    for p in GUARD_VERDICT_PATHS:
        assert found[p] == "unchanged", text
    return found


def test_profile_guard_parsing_and_verdict():
    quiet = "unchanged miri-cache\nunchanged blender-prefs\nunchanged dot-cargo\nunchanged dot-rustup\n"
    assert _guard_verdict(quiet) == dict.fromkeys(GUARD_PATHS, "unchanged")
    cargo = quiet.replace("unchanged dot-cargo", "CHANGED dot-cargo: was [a] now [b]")
    assert _guard_verdict(cargo)["dot-cargo"] == "CHANGED"                              # informational, not a verdict
    for bad in ("blender-prefs", "miri-cache"):
        with pytest.raises(AssertionError):
            _guard_verdict(quiet.replace(f"unchanged {bad}", f"CHANGED {bad}: was [a] now [b]"))
    with pytest.raises(AssertionError):                                                 # a path that is not reported at all
        _guard_verdict("unchanged miri-cache\nunchanged blender-prefs\n")


def test_the_profile_guard_cannot_be_skipped_in_an_acceptance_run(monkeypatch):
    monkeypatch.setenv("MJBX_D6_SKIP_PROFILE_GUARD", "1")
    monkeypatch.setitem(globals(), "REQUIRED", True)
    with pytest.raises(pytest.fail.Exception):
        _profile_guard()
    monkeypatch.setitem(globals(), "REQUIRED", False)
    assert _profile_guard()[:2] == (None, None) and "skipped" in _profile_guard()[2]


@pytest.fixture(scope="session")
def installed_extension(wheels, tmp_path_factory):
    """Build the extension for the wheels at hand, install the zip of this platform into a temporary profile."""
    blender = _blender()
    plat = "windows-x64" if os.name == "nt" else "linux-x64"
    mine = [w for w in wheels if build_extension.wheel_platform(w.name) == plat]
    need(mine, f"no {plat} wheel in MJBX_D6_WHEEL_DIR")
    out = tmp_path_factory.mktemp("ext_out")
    save, check, guard_why = _profile_guard()
    if save:
        assert save().returncode == 0
    r, work, res = build_extension.build(wheels, out, blender)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    zips = {p: sorted(out.glob(f"mjbx-{_cargo_version()}-{p.replace('-', '_')}.zip")) for p in
            {build_extension.wheel_platform(w.name) for w in wheels}}
    facts, problems = [], []
    for p, zs in zips.items():
        assert len(zs) == 1, (p, zs)
        f, pr = build_extension.verify_zip(zs[0], p, _cargo_version())
        facts.append(f)
        problems += pr
    names = sorted(x.name for x in out.glob("*.zip"))
    resources = tmp_path_factory.mktemp("blender_resources")
    r = _run_blender(blender, ["--command", "extension", "install-file", "-r", "user_default", "-e", zips[plat][0]], resources)
    assert r.returncode == 0 and 'Installed "mjbx"' in r.stdout, r.stdout[-2000:] + r.stderr[-2000:]
    return {"blender": blender, "resources": resources, "zips": facts, "problems": problems, "names": names,
            "platform": plat, "profile_check": check, "profile_why": guard_why, "zip_paths": {p: z[0] for p, z in zips.items()}}


def test_split_platforms_zips_hold_exactly_their_own_wheel(installed_extension):
    ie = installed_extension
    assert ie["problems"] == [], ie["problems"]
    plats = sorted({build_extension.wheel_platform(w.name) for w in _wheels()})
    assert len(ie["names"]) == len(plats), ie["names"]
    for f in ie["zips"]:
        assert len(f["wheels"]) == 1 and f["manifest"]["blender_version_min"] == "5.3.0"
    foreign = {}
    for p, z in ie["zip_paths"].items():
        if p == ie["platform"]:
            continue
        # Blender itself refuses the zip of another platform: the split is what the installer reads, not only what we read
        res = Path(tempfile.mkdtemp(prefix="mjbx-foreign-"))
        r = _run_blender(ie["blender"], ["--command", "extension", "install-file", "-r", "user_default", "-e", z], res)
        out = r.stdout + r.stderr
        assert "isn't one of" in out and 'Installed "mjbx"' not in out, out[-1500:]
        assert not (res / "extensions" / "user_default" / "mjbx").exists()
        foreign[p] = "refused"
    record("d6_split_platforms", {"zips": ie["zips"], "foreign_platform_install": foreign})
    if len(plats) < 2:
        need(False, "only one platform wheel at hand: the split of two platforms was not measured here")


def _roundtrip_args(tmp_path, xml, Q, resources, work_name, repo="user_default", frame_start=2, density=4):
    m, rig, src = _make(tmp_path, xml, Q, contact_frame=9)
    work = tmp_path / work_name
    res = work / "result.json"
    return m, ["-P", PROBES / "ext_roundtrip.py", "--", rig, src, work, res, resources, repo,
               "--frame-start", frame_start, "--density", density], work, res


def _check_round_trip(m, Q, work, res):
    d = json.loads(res.read_text(encoding="utf-8"))
    clip = load_clip(work / "out" / "probe.npz")
    assert validate({k: v for k, v in clip.items() if not k.startswith("_")}) == []
    assert clip["_meta"]["scene_frame_start"] == d["frame_start"]
    rep = verify(m, clip, keys={"qpos": Q.tolist()})
    assert rep["result"] == "PASS", rep
    assert rep["site_world_err_max_mm"] <= 0.01
    assert d["apply_transfer"]["DT01"][0] == "PASS" and d["apply_transfer"]["DT03"][0] == "PASS"
    assert d["apply_transfer"]["DT02"][0] in ("PASS", "SKIP")
    n4 = len(load_clip(work / "out4" / "probe.npz")["t"])
    assert n4 == d["export_samples"] and n4 > 3 * len(clip["t"]), (n4, len(clip["t"]))     # density 4: about four times the frames
    for part in ("apply_transfer", "export_transfer", "export_transfer_source", "export1_transfer"):
        for gid, (status, val) in d[part].items():
            assert status in ("PASS", "SKIP") and (val is None or val <= 0.02), (part, gid, status, val)
    assert all(d["export_transfer"][g][0] == "PASS" for g in ("DT01", "DT02", "DT03"))
    return d, rep


def test_extension_round_trip_in_a_normal_start_blender(installed_extension, tmp_path):
    """ref=0.5, frame_start=2, density 4, through ``bl_ext.user_default.mjbx`` with no executable and no repository on the path."""
    ie = installed_extension
    xml = toy_model.xml(shoulder_joint_attrs='ref="0.5"', spine_ref=0.3)
    Q = _motion(load_model(xml))
    m, args, work, res = _roundtrip_args(tmp_path, xml, Q, ie["resources"], "w1")
    r = _run_blender(ie["blender"], args, ie["resources"])
    assert r.returncode == 0 and "ext_roundtrip OK" in r.stdout, r.stdout[-3000:] + r.stderr[-3000:]
    d, rep = _check_round_trip(m, Q, work, res)
    rd = os.path.normcase(os.path.realpath(ie["resources"]))
    assert os.path.normcase(os.path.realpath(d["native_file"])).startswith(rd + os.sep)
    assert os.path.normcase(os.path.realpath(d["extension_file"])).startswith(rd + os.sep)
    assert d["backend"] == "native" and d["blender"].startswith("5.3")
    # a second session in the same profile: the in-session factory reset of apply_clip must not have broken the install
    m, args, work2, res2 = _roundtrip_args(tmp_path, xml, Q, ie["resources"], "w2")
    r = _run_blender(ie["blender"], args, ie["resources"])
    assert r.returncode == 0 and "ext_roundtrip OK" in r.stdout, r.stdout[-3000:] + r.stderr[-3000:]
    d2, rep2 = _check_round_trip(m, Q, work2, res2)
    record("d6_extension_round_trip", {"blender": d["blender"], "site_world_err_max_mm": rep["site_world_err_max_mm"],
                                       "apply": d["apply_transfer"], "export": d["export_transfer"],
                                       "export_vs_source": d["export_transfer_source"], "second_session_ok": True,
                                       "native_file_under_resources": True})
    assert d["result_backends"] == [{"backend": "native", "native_version": bridge.EXPECTED_NATIVE_VERSION,
                                     "native_file": d["native_file"]}] * 3
    chk = ie["profile_check"]
    if chk:
        # The guard watches four places. Blender can touch two of them (its own preferences and the Miri cache folder
        # next to them); ~/.cargo and ~/.rustup change whenever any cargo runs on the machine, so a change there is
        # reported in the measurement and is not a verdict on this test.
        c = chk()
        record("d6_profile_guard", _guard_verdict(c.stdout + c.stderr))
    else:
        record("d6_profile_guard", {"verdict": "NOTM", "reason": ie["profile_why"]})


@pytest.mark.parametrize("kind", ["corrupt", "delete"])
def test_a_broken_or_missing_native_module_is_an_error_unless_an_executable_is_named(installed_extension, cli, tmp_path, kind):
    """The compiled module in the wheel of a copy of the installed profile is overwritten with garbage of the same length (``corrupt``) or removed (``delete``).
    With no executable named every entry point raises ``BridgeError`` and no subprocess starts; a named executable is
    the user's explicit choice, it runs and the result records it (path and sha256); ``MJBX_BACKEND=native`` ignores
    the named executable and raises. Blender starts with ``MJBX_BLENDER_BIN`` and ``MJBX_BACKEND`` unset."""
    ie = installed_extension
    res = tmp_path / "profile"
    shutil.copytree(ie["resources"], res)
    # Blender extracts the wheels of an extension into extensions/.local at every start and heals a deleted file there, so
    # the break is made in the wheel that is part of the install, and the extracted copy is removed
    whl = list((res / "extensions" / "user_default" / "mjbx" / "wheels").glob("*.whl"))
    assert len(whl) == 1, whl
    with zipfile.ZipFile(whl[0]) as z:
        items = [(i, z.read(i.filename)) for i in z.infolist()]
    hits = 0
    with zipfile.ZipFile(whl[0], "w", zipfile.ZIP_DEFLATED) as z:
        for info, data in items:
            if "/_native" in info.filename and info.filename.endswith((".pyd", ".so")):
                hits += 1
                if kind == "delete":
                    continue
                data = (b"this is not a native module " * (len(data) // 27 + 1))[:len(data)]     # same length: a file cut short can SIGBUS the loader
            z.writestr(info, data)
    assert hits == 1
    shutil.rmtree(res / "extensions" / ".local")
    xml = toy_model.xml()
    Q = _motion(load_model(xml))
    m, rig, src = _make(tmp_path, xml, Q, contact_frame=9)
    work = tmp_path / "w"
    out = work / "result.json"
    r = _run_blender(ie["blender"], ["-P", PROBES / "ext_broken_native.py", "--", rig, src, work, out, res, "user_default", cli, kind], res)
    assert r.returncode == 0 and "ext_broken_native OK" in r.stdout, r.stdout[-3000:] + r.stderr[-3000:]
    d = json.loads(out.read_text(encoding="utf-8"))
    assert d["kind"] == kind and d["named_exe_record"]["backend"] == "cli"
    assert d["named_exe_record"]["exe_sha256"] == hashlib.sha256(Path(cli).read_bytes()).hexdigest()
    for k in ("native_module_error", "find_bin_error", "apply_clip_error", "strict_native_error"):
        assert d[k], (k, d)
    assert d["register_error"] is True
    record(f"d6_broken_native_{kind}", {"errors": {k: d[k] for k in ("native_module_error", "find_bin_error", "strict_native_error")},
                                        "named_exe_backend": d["named_exe_record"]["backend"]})


def test_the_backend_that_ran_is_recorded_in_the_result(native, cli, tmp_path):
    n = bridge.backend_record(bridge.NativeBackend(native))
    assert n == {"backend": "native", "native_version": native.__version__, "native_file": native.__file__}
    c = bridge.backend_record(cli)
    assert c == {"backend": "cli", "exe": str(cli), "exe_sha256": hashlib.sha256(Path(cli).read_bytes()).hexdigest()}
    other = tmp_path / "other.exe"
    other.write_bytes(Path(cli).read_bytes() + b"\0")
    assert bridge.backend_record(str(other))["exe_sha256"] != c["exe_sha256"]             # the hash is of the file that runs


# --- headless bpy ----------------------------------------------------------------------------------------------------

def test_headless_bpy_round_trip(wheels, tmp_path):
    """``pip install bpy <wheel>`` in a clean venv, ``python -I``, no Blender executable involved."""
    py = os.environ.get("MJBX_BPY_PYTHON")
    need(py and Path(py).is_file(), "MJBX_BPY_PYTHON does not name the python of a venv with bpy and the wheel")
    xml = toy_model.xml(shoulder_joint_attrs='ref="0.5"', spine_ref=0.3)
    Q = _motion(load_model(xml))
    m, rig, src = _make(tmp_path, xml, Q, contact_frame=9)
    work = tmp_path / "bpy"
    res = work / "result.json"
    env = {k: v for k, v in os.environ.items() if k not in ("MJBX_BLENDER_BIN", "MJBX_BACKEND", "PYTHONPATH", "RENDER_QA_BLENDER",
                                                             "PHYSANIM_BLENDER")}
    r = subprocess.run([py, "-I", str(PROBES / "bpy_roundtrip.py"), str(BRIDGE), str(rig), str(src), str(work), str(res)],
                       capture_output=True, text=True, env=env, timeout=900)
    assert r.returncode == 0 and "bpy_roundtrip OK" in r.stdout, r.stdout[-3000:] + r.stderr[-3000:]
    d = json.loads(res.read_text(encoding="utf-8"))
    d, rep = _check_round_trip(m, Q, work, res)
    assert d["backend"] == "native" and d["bpy"].startswith("5.3")
    record("d6_headless_bpy_round_trip", {"bpy": d["bpy"], "python": d["python"], "site_world_err_max_mm": rep["site_world_err_max_mm"],
                                          "apply": d["apply_transfer"], "export": d["export_transfer"],
                                          "native_file": d["native_file_kind"]})


# --- the checker of the zips and the install gate catch what they are there for -------------------------------------

def _good_zip(tmp_path, wheel_names, platforms=("windows-x64",)):
    """A manifest as ``--split-platforms`` leaves it in the zip of one platform: the source lists stay at the top and the
    ``[build.generated]`` table at the end carries the lists of that platform."""
    man = (BRIDGE / "mjbx_blender" / "blender_manifest.toml").read_text(encoding="utf-8")
    gen = ("\n\n[build.generated]\nplatforms = [" + ", ".join(f'"{p}"' for p in platforms) + "]\nwheels = ["
           + ", ".join(f'"./wheels/{n}"' for n in wheel_names) + "]\n")
    return man + gen


def _pe(machine=build_extension.PE_MACHINE_AMD64):
    b = bytearray(0x100)
    b[0:2] = b"MZ"
    struct.pack_into("<I", b, 0x3C, 0x80)
    b[0x80:0x84] = b"PE\0\0"
    struct.pack_into("<H", b, 0x84, machine)
    return bytes(b)


def _elf(machine=build_extension.ELF_MACHINE_X86_64, needed=("libc.so.6", "libm.so.6")):
    """A minimal 64-bit little-endian ELF: header, one PT_LOAD over the whole file, one PT_DYNAMIC with DT_NEEDED entries."""
    strtab = b"\0" + b"".join(n.encode() + b"\0" for n in needed)
    offs, o = [], 1
    for n in needed:
        offs.append(o)
        o += len(n) + 1
    dyn_off = 64 + 2 * 56
    n_dyn = len(needed) + 2
    str_off = dyn_off + 16 * n_dyn
    total = str_off + len(strtab)
    hdr = bytearray(64)
    hdr[:8] = b"\x7fELF\x02\x01\x01\x00"
    struct.pack_into("<HHIQQQIHHHHHH", hdr, 16, 3, machine, 1, 0, 64, 0, 0, 64, 56, 2, 64, 0, 0)
    ph = struct.pack("<IIQQQQQQ", 1, 5, 0, 0, 0, total, total, 0x1000) + \
        struct.pack("<IIQQQQQQ", 2, 6, dyn_off, dyn_off, dyn_off, 16 * n_dyn, 16 * n_dyn, 8)
    dyn = b"".join(struct.pack("<qQ", 1, v) for v in offs) + struct.pack("<qQ", 5, str_off) + struct.pack("<qQ", 0, 0)
    return bytes(hdr) + ph + dyn + strtab


def _wheel_bytes(tag, member, payload, wheel_tag=None, version="0.1.0"):
    """A wheel (zip) with one native member and a WHEEL file; ``wheel_tag`` overrides the Tag line (default: ``tag``)."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("mjbx/__init__.py", "")
        z.writestr(member, payload)
        z.writestr(f"mjbx-{version}.dist-info/WHEEL", f"Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: false\nTag: {wheel_tag or tag}\n")
        z.writestr(f"mjbx-{version}.dist-info/METADATA", f"Metadata-Version: 2.1\nName: mjbx\nVersion: {version}\n")
    return buf.getvalue()


def _default_wheel(name):
    plat = re.search(r"cp311-abi3-(.+)\.whl$", name)[1]
    if plat == "win_amd64":
        return _wheel_bytes("cp311-abi3-" + plat, "mjbx/_native.pyd", _pe())
    return _wheel_bytes("cp311-abi3-" + plat, "mjbx/_native.abi3.so", _elf())


def _write_zip(path, manifest, extra=(), wheels=("mjbx-0.1.0-cp311-abi3-win_amd64.whl",), drop=(), blobs=None):
    members = {"blender_manifest.toml": manifest}
    for n in ("__init__.py", "bridge.py", "apply_clip.py", "export_clip.py", "transfer.py", "rig.py", "fcurves.py"):
        members[n] = "x = 1\n"
    for w in wheels:
        members["wheels/" + w] = (blobs or {}).get(w) or _default_wheel(w)
    for n in extra:
        members[n] = "x"
    with zipfile.ZipFile(path, "w") as z:
        for n, c in members.items():
            if n not in drop:
                z.writestr(n, c)
    return path


def test_zip_verifier_accepts_the_good_zip_and_rejects_each_fault(tmp_path):
    win, lin = "mjbx-0.1.0-cp311-abi3-win_amd64.whl", "mjbx-0.1.0-cp311-abi3-manylinux_2_28_x86_64.whl"
    man = _good_zip(tmp_path, [win])
    facts, problems = build_extension.verify_zip(_write_zip(tmp_path / "ok.zip", man), "windows-x64", "0.1.0")
    assert problems == [], problems
    faults = {
        "the manylinux wheel is also in the windows zip":
            dict(manifest=_good_zip(tmp_path, [win, lin]), wheels=(win, lin)),
        "only the manylinux wheel is in the windows zip": dict(manifest=_good_zip(tmp_path, [lin]), wheels=(lin,)),
        "no wheel at all": dict(manifest=_good_zip(tmp_path, []), wheels=()),
        "blender_version_max missing": dict(manifest=re.sub(r"(?m)^blender_version_max.*$", "", man)),
        "the generated table lists both platforms": dict(manifest=_good_zip(tmp_path, [win], ("windows-x64", "linux-x64"))),
        "the generated table names the other platform": dict(manifest=_good_zip(tmp_path, [win], ("linux-x64",))),
        "blender_version_max is 6.0.0": dict(manifest=man.replace('"5.4.0"', '"6.0.0"')),
        "blender_version_min is 4.2.0": dict(manifest=man.replace('"5.3.0"', '"4.2.0"')),
        "the manifest lists a wheel the zip does not hold": dict(manifest=_good_zip(tmp_path, [win, lin])),
        "a zip without the generated table keeps both platforms": dict(
            manifest=(BRIDGE / "mjbx_blender" / "blender_manifest.toml").read_text(encoding="utf-8")),
        "a tests folder ships": dict(manifest=man, extra=("tests/test_x.py",)),
        "a __pycache__ ships": dict(manifest=man, extra=("__pycache__/bridge.cpython-313.pyc",)),
        "a module is missing": dict(manifest=man, drop=("transfer.py",)),
        "the benchmark script ships": dict(manifest=man, extra=("decimate_bench.py",)),
        "the version is wrong": dict(manifest=man.replace('version = "0.1.0"', 'version = "0.1.1"', 1)),
    }
    caught = {}
    for what, kw in faults.items():
        z = _write_zip(tmp_path / f"{abs(hash(what))}.zip", **kw)
        _, probs = build_extension.verify_zip(z, "windows-x64", "0.1.0")
        assert probs, f"the verifier let this fault through: {what}"
        caught[what] = len(probs)
    record("d6_zip_verifier_faults_caught", caught)


LIN = "mjbx-0.1.0-cp311-abi3-manylinux_2_28_x86_64.whl"
WIN = "mjbx-0.1.0-cp311-abi3-win_amd64.whl"


def _verify(tmp_path, name, manifest_wheels, platform, blob=None, plat_tag=None):
    plats = ("linux-x64",) if platform == "linux-x64" else ("windows-x64",)
    man = _good_zip(tmp_path, manifest_wheels, plats)
    z = _write_zip(tmp_path / f"v{abs(hash((name, platform)))}.zip", man, wheels=tuple(manifest_wheels),
                   blobs={name: blob} if blob is not None else None)
    return build_extension.verify_zip(z, platform, "0.1.0")[1]


def test_zip_verifier_reads_the_wheel_not_only_its_name(tmp_path):
    """The five fakes of the audit, and the good wheels, through ``verify_zip``."""
    assert _verify(tmp_path, LIN, [LIN], "linux-x64") == []
    assert _verify(tmp_path, WIN, [WIN], "windows-x64") == []
    # 1. aarch64 under a manylinux name
    a64 = "mjbx-0.1.0-cp311-abi3-manylinux_2_28_aarch64.whl"
    p = _verify(tmp_path, a64, [a64], "linux-x64", _wheel_bytes("cp311-abi3-manylinux_2_28_aarch64", "mjbx/_native.abi3.so", _elf(183)))
    assert any("not an allowed one" in x for x in p), p
    # 2. a newer glibc tag than the contract
    new = "mjbx-0.1.0-cp311-abi3-manylinux_2_39_x86_64.whl"
    p = _verify(tmp_path, new, [new], "linux-x64", _wheel_bytes("cp311-abi3-manylinux_2_39_x86_64", "mjbx/_native.abi3.so", _elf()))
    assert any("not an allowed one" in x for x in p), p
    # 3. a Windows binary in the wheel that is named for Linux
    p = _verify(tmp_path, LIN, [LIN], "linux-x64", _wheel_bytes("cp311-abi3-manylinux_2_28_x86_64", "mjbx/_native.pyd", _pe()))
    assert any("not a .so" in x for x in p) and any("not an ELF" in x for x in p), p
    # 4. a Linux binary in the wheel that is named for Windows
    p = _verify(tmp_path, WIN, [WIN], "windows-x64", _wheel_bytes("cp311-abi3-win_amd64", "mjbx/_native.abi3.so", _elf()))
    assert any("not a .pyd" in x for x in p) and any("not a PE" in x for x in p), p
    # 5. not a zip at all
    for plat, name in (("linux-x64", LIN), ("windows-x64", WIN)):
        p = _verify(tmp_path, name, [name], plat, b"garbage")
        assert any("not a zip" in x for x in p), p


def test_zip_verifier_checks_the_machine_the_tag_and_the_linked_libraries(tmp_path):
    cases = {
        "an ELF of another machine": (LIN, "linux-x64", _wheel_bytes("cp311-abi3-manylinux_2_28_x86_64", "mjbx/_native.abi3.so", _elf(183)), "x86-64"),
        "a PE of another machine": (WIN, "windows-x64", _wheel_bytes("cp311-abi3-win_amd64", "mjbx/_native.pyd", _pe(0xAA64)), "another machine"),
        "an ELF linking libpython": (LIN, "linux-x64", _wheel_bytes("cp311-abi3-manylinux_2_28_x86_64", "mjbx/_native.abi3.so",
                                                                    _elf(needed=("libc.so.6", "libpython3.13.so.1.0"))), "outside the manylinux list"),
        "a WHEEL file with another Tag": (LIN, "linux-x64", _wheel_bytes("cp311-abi3-manylinux_2_28_x86_64", "mjbx/_native.abi3.so", _elf(),
                                                                        wheel_tag="cp311-abi3-manylinux_2_39_x86_64"), "WHEEL says Tag"),
        "two native members": (WIN, "windows-x64", None, "native members"),
    }
    for what, (name, plat, blob, needle) in cases.items():
        if blob is None:
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w") as z:
                z.writestr("mjbx/_native.pyd", _pe())
                z.writestr("mjbx/other.pyd", _pe())
                z.writestr("mjbx-0.1.0.dist-info/WHEEL", "Tag: cp311-abi3-win_amd64\n")
            blob = buf.getvalue()
        p = _verify(tmp_path, name, [name], plat, blob)
        assert any(needle in x for x in p), (what, p)
    for old in ("manylinux_2_17_x86_64", "manylinux2014_x86_64", "manylinux_2_24_x86_64"):          # older glibc stays fine
        assert build_extension.platform_of_tag(old) == "linux-x64", old
    for bad in ("manylinux_2_29_x86_64", "manylinux_3_0_x86_64", "manylinux_2_28_aarch64", "manylinux_2_28_i686", "linux_x86_64",
                "musllinux_1_2_x86_64", "win32", "win_arm64", "win_amd64.whl", "macosx_11_0_arm64"):
        assert build_extension.platform_of_tag(bad) is None, bad


def test_elf_needed_reads_the_dynamic_section():
    assert build_extension.elf_needed(_elf(needed=("libc.so.6", "libm.so.6"))) == ["libc.so.6", "libm.so.6"]
    assert build_extension.elf_needed(_elf(needed=())) == []
    with pytest.raises(ValueError):
        build_extension.elf_needed(_pe())


def test_the_exit_code_of_the_build_tool_follows_its_verdict(tmp_path, monkeypatch, capsys):
    """``main`` returns 0 only when every zip passed; a wheel that is not what its name says stops it before Blender runs."""
    wheels = tmp_path / "wheels"
    wheels.mkdir()
    (wheels / WIN).write_bytes(_default_wheel(WIN))
    out = tmp_path / "out"
    calls = []

    def fake_build(ws, outdir, blender, drop=(), blobs=None):
        calls.append(1)
        outdir.mkdir(parents=True, exist_ok=True)
        _write_zip(outdir / "mjbx-0.1.0-windows_x64.zip", _good_zip(tmp_path, [WIN]), drop=drop, blobs=blobs)
        return types.SimpleNamespace(returncode=0, stdout="", stderr=""), tmp_path, tmp_path

    argv = ["--wheels", str(wheels), "--out", str(out), "--blender", "blender"]
    monkeypatch.setattr(build_extension, "build", fake_build)
    assert build_extension.main(argv) == 0
    capsys.readouterr()
    monkeypatch.setattr(build_extension, "build", lambda ws, o, b: fake_build(ws, o, b, drop=("transfer.py",)))
    assert build_extension.main(argv) == 1                                         # a zip with a problem: exit 1, whatever else
    assert "missing member transfer.py" in capsys.readouterr().out
    monkeypatch.setattr(build_extension, "build", lambda ws, o, b: fake_build(ws, o, b, blobs={WIN: _wheel_bytes(
        "cp311-abi3-win_amd64", "mjbx/_native.abi3.so", _elf())}))
    assert build_extension.main(argv) == 1                                         # the wheel inside the zip is the wrong binary
    calls.clear()
    (wheels / WIN).write_bytes(b"garbage")                                         # the source wheel is wrong: Blender is not run
    assert build_extension.main(argv) == 1 and not calls
    assert "not a zip" in capsys.readouterr().out


def test_register_refuses_a_missing_or_foreign_native_module(native, monkeypatch):
    import mjbx_blender
    mjbx_blender.register()
    assert mjbx_blender.native_version() == bridge.EXPECTED_NATIVE_VERSION
    mjbx_blender.unregister()
    assert mjbx_blender.native_version() is None
    monkeypatch.setattr(bridge, "EXPECTED_NATIVE_VERSION", "0.0.99")
    with pytest.raises(bridge.BridgeError, match="0.0.99"):
        mjbx_blender.register()
    assert mjbx_blender.native_version() is None
    monkeypatch.undo()
    monkeypatch.setitem(sys.modules, "mjbx", None)
    with pytest.raises(bridge.BridgeError, match="not installed"):
        mjbx_blender.register()


def test_nan_positions_are_never_a_pass_and_both_backends_agree(cli, native, tmp_path):
    n, k = 12, 2
    truth = np.zeros((n, k, 3)) + np.linspace(0, 1, n)[:, None, None]
    names = np.asarray(["a", "b"])
    for tag, bad in (("nan", np.nan), ("inf", np.inf)):
        b = truth.copy()
        b[5, 1, 2] = bad
        np.savez(tmp_path / f"b_{tag}.npz", names=names, pos=b)
        np.savez(tmp_path / f"t_{tag}.npz", names=names, pos=truth)
        args = ["check-transfer", "--blender", tmp_path / f"b_{tag}.npz", "--truth", tmp_path / f"t_{tag}.npz", "--no-frame-slices"]
        (rc, so, se), (nrc, nso, nse), _, _ = _same_run(cli, native, args)
        assert (nrc, nso, nse) == (rc, so, se)
        assert rc != 0, f"{tag} positions gave exit 0"
        if so.strip():
            assert not any(g["status"] == "PASS" for g in json.loads(so)["gates"]), so[:300]
        record(f"d6_nan_inf_{tag}", {"exit": rc})
