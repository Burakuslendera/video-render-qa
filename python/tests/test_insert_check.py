"""insert-check: manifest contract, frame files, information-only coverage, and the Blender-dependent regeneration."""
import copy
import importlib.util
import json
import sys
import types
import struct
import zlib
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from PIL.PngImagePlugin import PngInfo

from render_qa import blender_run, insert_check
from render_qa.insert_check import FRAME_NAME, PINNED, SCHEMA, _same, check_files, check_manifest, png_text_chunks, run

REPO = Path(__file__).resolve().parents[2]
KIT = REPO / "modules" / "remotion-kit"
CONTRACT = KIT / "schema" / "insert-contract.json"
FIXTURE = KIT / "test" / "fixtures" / "insert-unit"


def manifest(n=3, w=16, h=8, **over):
    m = {"schema": SCHEMA, "fps": 30, "frames": n, "width": w, "height": h, **FRAME_NAME, **PINNED,
         "blender": {"version": "5.3.0"}}
    m.update(over)
    return m


def write_frames(d: Path, n=3, w=16, h=8, mode="RGBA", share_rows=2, pnginfo=None):
    """n frames; the top `share_rows` rows are opaque, the rest transparent."""
    d.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        a = np.zeros((h, w, 4), np.uint8)
        a[:share_rows] = (200, 100, 50, 255)
        im = Image.fromarray(a, "RGBA").convert(mode)
        im.save(d / f"f{i:03d}.png", pnginfo=pnginfo)


def png16_rgba(path: Path, w, h):
    """A 16-bit RGBA PNG written by hand (Pillow cannot)."""
    raw = b"".join(b"\x00" + b"\x00\x10" * (4 * w) for _ in range(h))

    def chunk(t, body):
        return struct.pack(">I", len(body)) + t + body + struct.pack(">I", zlib.crc32(t + body))
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 16, 6, 0, 0, 0))
                     + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def test_python_contract_equals_the_json_contract():
    c = json.loads(CONTRACT.read_text(encoding="utf-8"))
    assert c["schema"] == SCHEMA
    assert c["pinned"] == PINNED
    assert {k: c[k] for k in FRAME_NAME} == FRAME_NAME


def test_valid_manifest_passes_and_every_pinned_value_is_enforced():
    assert check_manifest(manifest(), fps=30, frames=3) == ([], [])
    other = {"alpha": "none", "fileFormat": "OPEN_EXR", "colorMode": "RGB", "colorDepth": 16, "filmTransparent": False,
             "engine": "BLENDER_EEVEE", "device": "GPU", "samples": 64, "seed": 8, "adaptiveSampling": True,
             "animatedSeed": True, "denoise": True, "dither": 1, "temporalBlurOff": False,
             "outputColorManagement": "OVERRIDE", "viewTransform": "AgX", "look": "AgX - Punchy", "exposure": 0.5,
             "gamma": 1.1, "curveMapping": True, "displayDevice": "Display P3"}
    assert set(other) == set(PINNED), "one refusal test per pinned setting"
    for k, v in other.items():
        bad, _ = check_manifest(manifest(**{k: v}), fps=30, frames=3)
        assert bad and k in bad[0], k


@pytest.mark.parametrize("over,needle", [
    ({"schema": "insert3d/2"}, "schema"), ({"fps": 24}, "fps"), ({"frames": 4}, "frame count"),
    ({"width": 0}, "width"), ({"height": 2.5}, "height"), ({"framePrefix": "g"}, "framePrefix"),
    ({"blender": {}}, "blender.version")])
def test_other_refusals(over, needle):
    bad, _ = check_manifest(manifest(**over), fps=30, frames=3)
    assert bad and any(needle in b for b in bad)


def test_blender_that_is_not_an_object_is_a_problem_not_a_traceback(tmp_path):
    for v in ("5.3.0", 5, ["5.3.0"], None):
        bad, _ = check_manifest(manifest(blender=v), fps=30, frames=3)
        assert any("blender.version" in b for b in bad), repr(v)
    write_frames(tmp_path, n=3)
    (tmp_path / "insert.json").write_text(json.dumps(manifest(blender="5.3.0")), encoding="utf-8")
    bad, _, data = run(tmp_path, fps=30, frames=3)
    assert any("blender.version" in b for b in bad) and data["blender"] is None
    (tmp_path / "insert.json").write_text("[]", encoding="utf-8")
    bad, _, data = run(tmp_path)
    assert bad and data["frames"] is None


def test_bool_pins_are_compared_by_identity_numbers_by_value():
    assert _same(True, True) and _same(False, False)
    assert not _same(1, True) and not _same(0, False) and not _same(True, 1) and not _same(1.0, True)
    assert _same(32, 32.0) and not _same(32, 33)          # JSON 32.0 is the number 32 (the TypeScript check agrees)
    assert not _same("32", 32) and _same("Standard", "Standard")
    bad, _ = check_manifest(manifest(filmTransparent=1), fps=30, frames=3)
    assert bad and "filmTransparent" in bad[0]
    bad, _ = check_manifest(manifest(denoise=0), fps=30, frames=3)
    assert bad and "denoise" in bad[0]
    assert check_manifest(manifest(samples=32.0), fps=30, frames=3) == ([], [])
    bad, _ = check_manifest(manifest(samples="32"), fps=30, frames=3)
    assert bad and "samples" in bad[0]


def test_missing_field_and_non_object():
    m = manifest()
    del m["look"]
    assert "missing field 'look'" in check_manifest(m)[0]
    assert check_manifest([])[0]


def test_blender_version_difference_is_only_a_warning():
    bad, warn = check_manifest(manifest(), expect_blender="5.2.4")
    assert bad == [] and "5.2.4" in warn[0]


def test_files_pass_and_coverage_is_measured(tmp_path):
    write_frames(tmp_path, n=3, share_rows=2)
    m = manifest()
    bad, warn, cov = check_files(tmp_path, m)
    assert bad == [] and warn == []
    assert [c["alphaShare"] for c in cov] == [0.25] * 3
    assert cov[0]["bboxPx"] == [0, 0, 15, 1]


def test_each_file_defect_fails(tmp_path):
    m = manifest()
    write_frames(tmp_path / "missing", n=2)
    assert any("f002.png is missing" in b for b in check_files(tmp_path / "missing", m)[0])
    write_frames(tmp_path / "size", n=3, w=15)
    assert any("file is 15x8" in b for b in check_files(tmp_path / "size", m)[0])
    write_frames(tmp_path / "rgb", n=3, mode="RGB")
    assert any("no straight alpha" in b for b in check_files(tmp_path / "rgb", m)[0])
    write_frames(tmp_path / "extra", n=4)
    assert any("beyond the manifest" in b for b in check_files(tmp_path / "extra", m)[0])
    write_frames(tmp_path / "deep", n=3)
    png16_rgba(tmp_path / "deep" / "f001.png", 16, 8)
    assert any("bit depth 16" in b for b in check_files(tmp_path / "deep", m)[0])
    write_frames(tmp_path / "notpng", n=3)
    (tmp_path / "notpng" / "f000.png").write_bytes(b"GIF89a")
    assert any("not a PNG" in b for b in check_files(tmp_path / "notpng", m)[0])


def test_text_chunks_fail_because_blender_writes_the_scene_path_there(tmp_path):
    info = PngInfo()
    info.add_text("File", "scene.blend")
    write_frames(tmp_path, n=3, pnginfo=info)
    bad, _, _ = check_files(tmp_path, manifest())
    assert any("tEXt" in b for b in bad)


def png_with_chunk(path: Path, kind: bytes, body: bytes):
    """A valid 1-frame PNG with one more chunk of `kind` inserted before IEND."""
    write_frames(path.parent, n=1)
    raw = (path.parent / "f000.png").read_bytes()
    end = raw.rindex(bytes(4) + b"IEND")
    chunk = struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))
    path.write_bytes(raw[:end] + chunk + raw[end:])


NUL = bytes(1)


@pytest.mark.parametrize("kind,body", [(b"tEXt", b"File" + NUL + b"scene.blend"),
                                       (b"zTXt", b"File" + NUL + NUL + b"x"),
                                       (b"iTXt", b"File" + NUL * 5 + b"scene.blend"),
                                       (b"tIME", bytes([7, 234, 12, 5, 1, 2, 3])),
                                       (b"eXIf", b"MM" + NUL + b"*")])
def test_every_text_bearing_chunk_kind_is_found_and_fails(tmp_path, kind, body):
    f = tmp_path / "chunk" / "x.png"
    f.parent.mkdir()
    png_with_chunk(f, kind, body)
    assert png_text_chunks(f) == [kind.decode()]
    plain = tmp_path / "plain"
    write_frames(plain, n=1)
    assert png_text_chunks(plain / "f000.png") == []
    d = tmp_path / "frames"
    write_frames(d, n=3)
    (d / "f001.png").write_bytes(f.read_bytes())
    bad, _, _ = check_files(d, manifest())
    assert any(kind.decode() in b for b in bad)


def test_manifest_coverage_that_differs_from_the_files_is_a_warning(tmp_path):
    write_frames(tmp_path, n=3)
    m = manifest(coverage={"perFrame": [{"alphaShare": 0.25, "bboxPx": None}] * 2 + [{"alphaShare": 0.5, "bboxPx": None}]})
    _, warn, _ = check_files(tmp_path, m)
    assert any("differs from the files at 1 frames" in w for w in warn)


def test_run_and_cli(tmp_path, capsys):
    write_frames(tmp_path, n=3)
    (tmp_path / "insert.json").write_text(json.dumps(manifest()), encoding="utf-8")
    bad, warn, data = run(tmp_path, fps=30, frames=3)
    assert bad == [] and data["coverage"]["max_share"] == 0.25 and data["coverage"]["bbox_union_px"] == [0, 0, 15, 1]
    out = tmp_path / "r.json"
    assert insert_check.main([str(tmp_path), "--fps", "30", "--frames", "3", "--no-machine", "-o", str(out)]) == 0
    env = json.loads(out.read_text(encoding="utf-8"))
    assert env["tool"] == "insert-check" and env["result"] == "PASS"
    assert insert_check.main([str(tmp_path), "--fps", "24", "--no-machine", "-o", str(out)]) == 1
    assert json.loads(out.read_text(encoding="utf-8"))["result"] == "FAIL"
    m2 = copy.deepcopy(manifest())
    m2["viewTransform"] = "AgX"
    (tmp_path / "insert.json").write_text(json.dumps(m2), encoding="utf-8")
    assert insert_check.main([str(tmp_path), "--no-machine", "-o", str(out)]) == 1


def test_committed_unit_fixture_meets_the_contract():
    if not (FIXTURE / "insert.json").is_file():
        pytest.skip("unit fixture is not in this checkout")
    bad, warn, data = run(FIXTURE, fps=30, frames=48)
    assert bad == []
    assert data["coverage"]["frames_measured"] == 48


needs_blender = pytest.mark.skipif(blender_run.resolve_blender() is None,
                                   reason="blender-run finds no Blender (set RENDER_QA_BLENDER)")


@needs_blender
def test_fixture_regeneration_reads_the_contract_back_from_blender(tmp_path):
    out = tmp_path / "fx"
    r = blender_run.run_blender(["--python", str(KIT / "blender" / "make_fixture.py"), "--", "--out", str(out),
                                 "--frames", "2"], timeout=600)
    assert r.exit_code == 0, r.stderr[-1500:]
    bad, _, data = run(out, fps=30, frames=2)
    assert bad == []           # includes: no text chunks, 8-bit RGBA, manifest equals the pinned contract
    m = json.loads((out / "insert.json").read_text(encoding="utf-8"))
    assert m["viewTransform"] == "Standard" and m["samples"] == 32 and m["dither"] == 0
    a = np.asarray(Image.open(out / "f001.png").convert("RGBA"))
    assert tuple(a[210, 48]) == (200, 100, 50, 255) and a[2, 2, 3] == 0


@needs_blender
def test_agx_control_fixture_is_honest_and_refused(tmp_path):
    out = tmp_path / "agx"
    r = blender_run.run_blender(["--python", str(KIT / "blender" / "make_fixture.py"), "--", "--out", str(out),
                                 "--frames", "2", "--agx"], timeout=600)
    assert r.exit_code == 0, r.stderr[-1500:]
    bad, _, _ = run(out, fps=30, frames=2)
    assert any("viewTransform" in b for b in bad)
    a = np.asarray(Image.open(out / "f000.png").convert("RGBA"))
    assert max(abs(int(a[210, 48, c]) - v) for c, v in enumerate((200, 100, 50))) > 1


# ------------------------------------------------------------------ exit codes and insert_export option checks

def test_cli_unreadable_or_malformed_manifest_is_usage_error_2(tmp_path, capsys):
    out = tmp_path / "r.json"
    # no insert.json in the folder
    assert insert_check.main([str(tmp_path), "--no-machine", "-o", str(out)]) == 2
    assert "insert-check:" in capsys.readouterr().err
    # not JSON
    (tmp_path / "insert.json").write_text("{not json", encoding="utf-8")
    assert insert_check.main([str(tmp_path), "--no-machine", "-o", str(out)]) == 2
    # not UTF-8
    (tmp_path / "insert.json").write_bytes(bytes([0xFF, 0xFE, 0x00]))
    assert insert_check.main([str(tmp_path), "--no-machine", "-o", str(out)]) == 2
    # explicit manifest path that does not exist
    assert insert_check.main([str(tmp_path), "--manifest", str(tmp_path / "nope.json"), "--no-machine"]) == 2
    assert not out.exists()  # nothing is written when the input is unusable


def _load_insert_export(monkeypatch):
    """insert_export imports bpy at module level; a stub module lets the pure option checks run outside Blender."""
    monkeypatch.setitem(sys.modules, "bpy", types.ModuleType("bpy"))
    path = KIT / "blender" / "insert_export.py"
    spec = importlib.util.spec_from_file_location("insert_export_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.syspath_prepend(str(path.parent))
    spec.loader.exec_module(mod)
    return mod


def test_insert_export_options_defaults_and_valid_values(monkeypatch):
    ie = _load_insert_export(monkeypatch)
    assert ie.validate_options({"out": "x"}, 1, 48) == (1, 48, 0.1)
    assert ie.validate_options({"first": "5", "last": "5", "fit": "front", "margin": "0.25",
                                "width": "640", "height": "360"}, 1, 48) == (5, 5, 0.25)
    assert ie.validate_options({"fit": "side", "margin": "0"}, 3, 9) == (3, 9, 0.0)


@pytest.mark.parametrize("opt,needle", [
    ({"fit": "top"}, "--fit must be one of front|side"),
    ({"fit": ""}, "--fit must be one of"),
    ({"first": "10", "last": "9"}, "--last 9 is below --first 10"),
    ({"first": "60"}, "--last 48 is below --first 60"),
    ({"last": "0"}, "--last 0 is below --first 1"),
    ({"first": "abc"}, "--first needs a whole number"),
    ({"width": "0"}, "--width must be a positive whole number"),
    ({"height": "-4"}, "--height must be a positive whole number"),
    ({"margin": "-0.1"}, "--margin must be a finite number >= 0"),
    ({"margin": "inf"}, "--margin must be a finite number >= 0"),
    ({"margin": "nan"}, "--margin must be a finite number >= 0"),
    ({"margin": "wide"}, "--margin needs a number"),
])
def test_insert_export_usage_errors_are_explicit(monkeypatch, opt, needle):
    ie = _load_insert_export(monkeypatch)
    with pytest.raises(SystemExit) as e:
        ie.validate_options(opt, 1, 48)
    assert needle in str(e.value) and str(e.value).startswith("insert_export:")
