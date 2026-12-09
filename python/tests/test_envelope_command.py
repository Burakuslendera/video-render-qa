"""The result envelope's `command` never carries the user's folders (#141).

The sample paths are assembled from parts so that no absolute path is written literally in this file.
"""
import json
import subprocess
import sys

from PIL import Image

from conftest import scene
from render_qa.common import envelope, redact_command

BS = chr(92)
NAME = "someone"  # a made-up account name; it must never survive redaction


def win(*parts, drive="C"):
    return drive + ":" + BS + BS.join(parts)


def posix(*parts):
    return "/" + "/".join(parts)


def unc(*parts):
    return BS * 2 + BS.join(parts)


def _has_path(tokens):
    return any(":" + BS in t or ":/" in t or t.startswith(("/", "~")) or BS in t or "/" in t for t in tokens)


def test_redact_basename_of_argv0_and_path_arguments():
    argv = [win("Users", NAME, "proj", ".venv", "Scripts", "frame-diff.exe"), win("Users", NAME, "clips", "a.png"),
            posix("home", NAME, "clips", "b.png"), "-o", win("out", "result.json", drive="D"), "--no-machine"]
    assert redact_command(argv) == ["frame-diff.exe", "a.png", "b.png", "-o", "result.json", "--no-machine"]


def test_redact_option_values_in_both_spellings_and_name_equals_path():
    argv = ["t", "--blender=" + win("Program Files", "Blender", "blender.exe").replace(BS, "/"),
            "--heatmap", posix("tmp", "x", "heat.png"), "-i", "clip=" + posix("home", NAME, "c.npz"),
            "--artifact=" + posix("home", NAME, "run.json"), "--output-dir", "out"]
    assert redact_command(argv) == ["t", "--blender=blender.exe", "--heatmap", "heat.png", "-i", "clip=c.npz",
                                    "--artifact=run.json", "--output-dir", "out"]


def test_redact_keeps_flags_and_non_path_values():
    argv = ["t", "--fps", "30000/1001", "--max-diff", "3", "--cuts", "120,240", "--tone-mapping", "AgX:0.5",
            "--region", "r:0,0,10,10=#FF0000", "--trajectory-path", "shots/a/samples", "--trajectory-path=a/b",
            "--no-machine", "-"]
    assert redact_command(argv) == argv


def test_redact_relative_path_and_trailing_separator_and_empty():
    assert redact_command(["t", "sub/dir/x.mp4", "frames" + BS + "seq" + BS, "./y.png"]) == ["t", "x.mp4", "seq", "y.png"]
    assert redact_command([]) == []
    assert redact_command([""]) == [""]


def test_redact_every_spelling_of_a_path():
    argv = ["t", BS * 2 + "?" + BS + win("Users", NAME, "a.png"), unc("server", "share", NAME, "b.png"),
            "~/c.png", "-o" + win("Users", NAME, "o.json"), "--other=" + posix("home", NAME, "d.png"),
            '--out="' + win("Users", NAME, "e.json") + '"', "'" + posix("home", NAME, "f.png") + "'",
            "file:///" + "C" + ":/" + "Users/" + NAME + "/g.png", "--lock", "~"]
    got = redact_command(argv)
    assert got == ["t", "a.png", "b.png", "c.png", "-oo.json", "--other=d.png", "--out=e.json", "f.png", "g.png",
                   "--lock", "~"]
    assert NAME not in json.dumps(got)


def test_envelope_uses_the_redacted_command(monkeypatch):
    monkeypatch.setattr(sys, "argv", [win("Users", NAME, "bin", "flicker-scan.exe"), win("Users", NAME, "v.mp4")])
    assert envelope("t")["command"] == ["flicker-scan.exe", "v.mp4"]


def test_cli_run_with_absolute_paths_leaves_no_path_in_the_envelope(tmp_path):
    base = scene(seed=3)
    a, b = tmp_path / "frames" / "a.png", tmp_path / "frames" / "b.png"
    a.parent.mkdir()
    Image.fromarray(base).save(a)
    other = base.copy()
    other[10:20, 10:20] = 255 - other[10:20, 10:20]
    Image.fromarray(other).save(b)
    out, heat = tmp_path / "results" / "o.json", tmp_path / "results" / "heat.png"
    assert a.is_absolute() and out.is_absolute()
    p = subprocess.run([sys.executable, "-m", "render_qa.frame_diff", str(a), str(b), "--no-machine",
                        "-o", str(out), "--heatmap", str(heat)], capture_output=True, text=True)
    assert p.returncode in (0, 1), p.stderr
    cmd = json.loads(out.read_text(encoding="utf-8"))["command"]
    assert "a.png" in cmd and "b.png" in cmd and "o.json" in cmd and "heat.png" in cmd
    assert "--no-machine" in cmd and "--heatmap" in cmd
    assert not _has_path(cmd), cmd
    blob = json.dumps(cmd)
    for seg in (str(tmp_path), tmp_path.parent.name, tmp_path.name, "Users", "pytest-of"):
        assert seg not in blob, "a path segment survived in the stored command"
