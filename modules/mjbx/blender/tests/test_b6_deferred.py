"""Package B6 (issue 71): the deferred items of the D5 audit that need a real Blender.

Item 7: ``blender -b file -P export_clip.py`` exits 0 when the script raises, unless ``--python-exit-code 1`` is given.
Item 8: a channel the rig expects to be animated that has no F-curve is named and fails the export.
"""
import json
import os
import subprocess

import pytest

from conftest import BRIDGE, PROBES, REPO, record
from test_bridge import _applied_toy

CHANNEL_MSG = "channels the rig expects to be animated have no usable F-curve"


def _damaged(bl, tmp_path, apply_script, mode):
    _, _, _, _, blend = _applied_toy(bl, tmp_path, apply_script)
    out = tmp_path / f"{mode}.blend"
    bl("-P", str(PROBES / "curve_probe.py"), "--", str(BRIDGE), str(out), mode, blend=blend)
    assert out.is_file()
    return out


@pytest.mark.parametrize("mode,what", [("drop-hinge", "(no F-curve)"), ("drop-root-x", "root.location[0] (no F-curve)"),
                                       ("empty-hinge", "(F-curve has no keys)")])
def test_a_channel_without_a_usable_curve_is_named_and_fails_the_export(bl, tmp_path, apply_script, export_script, mode,
                                                                      what):
    blend = _damaged(bl, tmp_path, apply_script, mode)
    out = tmp_path / "out"
    r = bl("-P", export_script, "--", str(out), "probe", "--density", "4", blend=blend, check=False)
    text = r.stdout + r.stderr
    assert r.exit_code != 0, text[-1500:]
    assert f"source pose: 1 of " in text and CHANNEL_MSG in text and what in text, text[-1500:]
    assert not (out / "probe.npz").exists() and not (out / "probe.json").exists()
    record(f"b6_missing_channel_{mode}", {"line": next(l for l in text.splitlines() if CHANNEL_MSG in l)[-200:]})


def test_a_curve_the_export_never_reads_is_not_a_missing_channel(bl, tmp_path, apply_script, export_script):
    """Euler y of a hinge has no curve on any rig the importer makes, and the export does not read it: no finding."""
    blend = _damaged(bl, tmp_path, apply_script, "drop-hinge-y")
    r = bl("-P", export_script, "--", str(tmp_path / "out"), "probe", "--density", "4", blend=blend)
    assert (tmp_path / "out" / "probe.npz").is_file()
    line = next(l for l in r.stdout.splitlines() if l.startswith("exported "))
    assert "source_pose_s" in line


def test_a_good_export_reports_every_expected_channel_present(bl, tmp_path, apply_script, export_script):
    _, _, _, _, blend = _applied_toy(bl, tmp_path, apply_script)
    probe = tmp_path / "res.json"
    bl("-P", str(PROBES / "channels_probe.py"), "--", str(BRIDGE), str(tmp_path / "out"), str(probe), blend=blend)
    d = json.loads(probe.read_text(encoding="utf-8"))
    assert d["missing"] == 0 and d["expected"] == 7 + d["hinges"] and d["hinges"] >= 2, d


# --- item 7 -----------------------------------------------------------------------------------------------------

def _raw_blender(args, tmp_path):
    """Blender as a user types it: no wrapper, so no ``--python-exit-code``; isolated profile."""
    from render_qa import blender_run
    exe = blender_run.resolve_blender()
    env = dict(os.environ, BLENDER_USER_RESOURCES=str(tmp_path / "res"), BLENDER_USER_CONFIG=str(tmp_path / "cfg"),
               BLENDER_USER_SCRIPTS=str(tmp_path / "scr"))
    for k in ("BLENDER_USER_RESOURCES", "BLENDER_USER_CONFIG", "BLENDER_USER_SCRIPTS"):
        os.makedirs(env[k], exist_ok=True)
    return subprocess.run([exe, "-b", "--factory-startup", "-noaudio", *map(str, args)], capture_output=True, text=True,
                          env=env, timeout=600, stdin=subprocess.DEVNULL)


def test_plain_blender_exits_zero_on_a_raising_script_which_is_why_the_docs_name_the_flag(bl, tmp_path):
    """The measured premise: without the flag a raising script exits 0, with it 1, ``sys.exit(3)`` gives 3."""
    assert _raw_blender(["--python-expr", "raise RuntimeError('x')"], tmp_path).returncode == 0
    assert _raw_blender(["--python-exit-code", "1", "--python-expr", "raise RuntimeError('x')"], tmp_path).returncode == 1
    assert _raw_blender(["--python-expr", "import sys; sys.exit(3)"], tmp_path).returncode == 3


def test_the_documented_usage_names_the_exit_code_flag_or_the_wrapper():
    import re
    for name in ("apply_clip", "export_clip", "archive_export", "decimate_bench", "gltf_import_check", "rig"):
        text = (BRIDGE / "mjbx_blender" / f"{name}.py").read_text(encoding="utf-8")
        usage = [l for l in text.splitlines() if re.search(r"\bblender -b\b.*-P \w+\.py", l)]
        assert usage, name
        assert all("--python-exit-code 1" in l for l in usage), (name, usage)
    readme = (REPO / "modules" / "mjbx" / "README.md").read_text(encoding="utf-8")
    assert "--python-exit-code 1" in readme and "exits 0" in readme


@pytest.mark.parametrize("flag", [[], ["--python-exit-code", "1"]])
def test_a_failing_export_through_the_documented_command_exits_nonzero(bl, tmp_path, apply_script, export_script, flag):
    """The auditor's repro: a failed export through plain ``blender -b file -P export_clip.py`` must not exit 0."""
    blend = _damaged(bl, tmp_path, apply_script, "drop-hinge")
    out = tmp_path / "out"
    r = _raw_blender([*flag, blend, "-P", export_script, "--", out, "probe", "--density", "4"], tmp_path)
    assert r.returncode != 0, (r.stdout + r.stderr)[-1500:]
    assert CHANNEL_MSG in r.stdout + r.stderr
    assert not (out / "probe.npz").exists()
    record("b6_plain_command_exit_code", {"flags": flag, "returncode": r.returncode})


def test_a_good_export_through_the_plain_command_exits_zero(bl, tmp_path, apply_script, export_script):
    _, _, _, _, blend = _applied_toy(bl, tmp_path, apply_script)
    r = _raw_blender([blend, "-P", export_script, "--", tmp_path / "out", "probe", "--density", "4"], tmp_path)
    assert r.returncode == 0, (r.stdout + r.stderr)[-1500:]
    assert (tmp_path / "out" / "probe.npz").is_file()


def test_a_usage_error_still_exits_nonzero_and_apply_clip_too(bl, tmp_path, apply_script):
    r = _raw_blender(["-P", apply_script, "--", "only-one-argument"], tmp_path)
    assert r.returncode != 0, (r.stdout + r.stderr)[-800:]
    r = _raw_blender(["-P", apply_script, "--", tmp_path / "nope.json", tmp_path / "nope.npz", tmp_path / "o.blend"],
                     tmp_path)
    assert r.returncode != 0, (r.stdout + r.stderr)[-800:]


# --- the wrapper itself (audit round 1: MW1, a wrapper that caught only Exception survived) --------------------------

def _bridge_module():
    import sys
    sys.path.insert(0, str(BRIDGE))
    from mjbx_blender import bridge
    return bridge


@pytest.mark.parametrize("raised,code", [(RuntimeError("x"), 1), (KeyboardInterrupt(), 1), (GeneratorExit(), 1),
                                         (SystemExit(0), 0), (SystemExit(2), 2), (SystemExit("usage"), "usage")])
def test_the_exit_wrapper_ends_every_failure_with_code_1_and_lets_an_explicit_exit_through(raised, code, capsys):
    bridge = _bridge_module()

    @bridge.exit_nonzero_on_error
    def main():
        raise raised

    try:
        main()
    except SystemExit as e:
        got = e.code
    except BaseException as e:      # an interrupt that escapes the wrapper fails this test, it must not abort the session
        pytest.fail(f"{raised!r} escaped the wrapper as {e!r}")
    else:
        pytest.fail("the wrapper returned instead of ending the process")
    assert got == code
    if code == 1 and not isinstance(raised, SystemExit):
        assert type(raised).__name__ in capsys.readouterr().err        # the traceback is printed, not swallowed


def test_the_exit_wrapper_returns_what_main_returns_and_keeps_the_name():
    bridge = _bridge_module()

    @bridge.exit_nonzero_on_error
    def main(a, b=2):
        return a + b

    assert main(1, b=5) == 6 and main.__name__ == "main"


def test_every_entry_point_of_the_bridge_is_wrapped():
    """Every script with a ``__main__`` guard decorates the function the guard calls."""
    import ast
    for name in ("apply_clip", "export_clip", "archive_export", "rig", "decimate_bench", "gltf_import_check"):
        tree = ast.parse((BRIDGE / "mjbx_blender" / f"{name}.py").read_text(encoding="utf-8"))
        mains = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main"]
        assert len(mains) == 1, name
        assert any(ast.unparse(d) == "bridge.exit_nonzero_on_error" for d in mains[0].decorator_list), name


@pytest.mark.parametrize("name,args", [("rig", ["--", "no-such-description.json"]), ("decimate_bench", ["--"]),
                                       ("gltf_import_check", ["--", "no.glb", "no.npz"])])
def test_the_other_entry_points_exit_nonzero_on_a_failure_through_the_plain_command(bl, tmp_path, name, args):
    """rig.py, decimate_bench.py and gltf_import_check.py: a raising script ends the process non-zero without the flag."""
    r = _raw_blender(["-P", BRIDGE / "mjbx_blender" / f"{name}.py", *args], tmp_path)
    assert r.returncode != 0, (r.stdout + r.stderr)[-800:]
    record(f"b6_plain_exit_{name}", {"returncode": r.returncode})


# --- data path quoting (audit round 1) ----------------------------------------------------------------------------------

def test_canonical_path_respells_only_pose_bone_paths():
    _bridge_module()                                             # puts the package on the path
    from mjbx_blender import transfer
    assert transfer.canonical_path("pose.bones['root'].location") == 'pose.bones["root"].location'
    assert transfer.canonical_path('pose.bones["root"].location') == 'pose.bones["root"].location'
    assert transfer.canonical_path("pose.bones['a\"b'].rotation_euler") == 'pose.bones["a\\"b"].rotation_euler'
    assert transfer.pose_path('a"b', "rotation_euler") == 'pose.bones["a\\"b"].rotation_euler'
    for other in ("location", "pose.bones[0].location", "pose.bones['x'].a.b", 'modifiers["m"].x', "pose.bones['x"):
        assert transfer.canonical_path(other) == other


def test_a_single_quoted_data_path_is_not_an_animated_channel_and_is_named_as_such(bl, tmp_path, apply_script,
                                                                                    export_script):
    """The auditor's ``dup-quote`` probe, measured: a curve with the path ``pose.bones['root'].location`` (single
    quotes) is NOT evaluated by Blender 5.3 (the pose stays at its frame-1 value while ``fcurve.evaluate`` moves), so the
    channel is missing, not merely spelt differently. The export is refused, and the message says why."""
    blend = _damaged(bl, tmp_path, apply_script, "single-quote-root-x")
    out = tmp_path / "out"
    r = bl("-P", export_script, "--", str(out), "probe", "--density", "4", blend=blend, check=False)
    text = r.stdout + r.stderr
    assert r.exit_code != 0 and CHANNEL_MSG in text, text[-1500:]
    assert "root.location[0] (no F-curve; one exists with a single-quoted data path" in text, text[-1500:]
    assert not (out / "probe.npz").exists()


def test_blender_does_not_evaluate_a_single_quoted_data_path(bl, tmp_path, apply_script):
    """The premise of the test above, measured: the single-quoted curve moves under ``evaluate`` and the pose does not."""
    blend = _damaged(bl, tmp_path, apply_script, "single-quote-root-x")
    res = tmp_path / "q.json"
    bl("-P", str(PROBES / "quote_probe.py"), "--", str(res), blend=blend)
    d = json.loads(res.read_text(encoding="utf-8"))
    assert abs(d["curve_at_10"] - d["pose_x"]["10"]) > 0.05, d              # the curve says it moved
    assert d["pose_x"]["1"] == d["pose_x"]["10"] == d["pose_x"]["20"], d    # the pose did not
    assert d["pose_z"]["1"] != d["pose_z"]["10"], d                          # the normal curves are evaluated
    record("b6_single_quote_path_not_evaluated", d)
