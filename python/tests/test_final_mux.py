"""Final mux verification gates FM01-FM04: pure unit tests and synthetic ffmpeg integration tests."""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from conftest import needs_ffmpeg
from render_qa import final_mux as fm
from render_qa import gates
from render_qa.common import ffmpeg_path


def _gate(doc: dict, gid: str) -> dict:
    return next(g for g in doc["gates"] if g["id"] == gid)


def _status(doc: dict, gid: str) -> str:
    return _gate(doc, gid)["status"]


def _call_main(argv: list[str]) -> int:
    """Run final_mux.main and normalize SystemExit(code) into an int exit code."""
    try:
        return int(fm.main(argv))
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 1


def _make_clip(
    path: Path,
    *,
    fps: int = 24,
    video_duration_s: float = 2.0,
    audio_duration_s: float | None = None,
    audio_gain_db: float = 7.8,
    frozen: bool = False,
    silent: bool = False,
    include_audio: bool = True,
) -> Path:
    """Generate a synthetic MP4 clip with moving testsrc2 (or static color) video and optional audio."""
    a_dur = video_duration_s if audio_duration_s is None else audio_duration_s
    if frozen:
        v_src = f"color=c=gray:size=160x120:rate={fps}:duration={video_duration_s}"
    else:
        v_src = f"testsrc2=size=160x120:rate={fps}:duration={video_duration_s}"
    cmd = [
        ffmpeg_path(),
        "-v", "error",
        "-y",
        "-f", "lavfi", "-i", v_src,
    ]
    if include_audio:
        if silent:
            a_src = f"anullsrc=r=48000:cl=mono:d={a_dur}"
            cmd += ["-f", "lavfi", "-i", a_src]
        else:
            a_src = f"sine=frequency=440:sample_rate=48000:duration={a_dur}"
            cmd += ["-f", "lavfi", "-i", a_src, "-af", f"volume={audio_gain_db}dB"]
    cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "ultrafast", "-crf", "23"]
    if include_audio:
        cmd += ["-c:a", "aac", "-b:a", "128k"]
    cmd.append(str(path))
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"ffmpeg synthetic clip failed: {res.stderr.strip()}")
    return path


# ------------------------------------------------------------------ pure unit tests

def test_parse_segments_valid():
    assert fm.parse_segments("120,240,90") == 450
    assert fm.parse_segments("60") == 60


@pytest.mark.parametrize("raw", ["", "   ", "0", "-5", "10,-2", "10,0", "abc", "10,abc", "10,,20"])
def test_parse_segments_invalid(raw: str):
    with pytest.raises(ValueError):
        fm.parse_segments(raw)


def test_parse_ebur128_summary_block():
    stderr = "\n".join([
        "[Parsed_ebur128_0 @ 000001] t: 0.999977 TARGET:-23 LUFS M:-21.8 S:-120.7 I: -21.8 LUFS LRA: 0.0 LU FTPK: -18.1 dBFS TPK: -18.1 dBFS",
        "[Parsed_ebur128_0 @ 000001] Summary:",
        "",
        "  Integrated loudness:",
        "    I:         -14.2 LUFS",
        "    Threshold: -24.5 LUFS",
        "",
        "  Loudness range:",
        "    LRA:         3.1 LU",
        "    Threshold: -34.2 LUFS",
        "    LRA low:   -15.8 LUFS",
        "    LRA high:  -12.7 LUFS",
        "",
        "  True peak:",
        "    Peak:       -1.5 dBFS",
    ])
    info = fm.parse_ebur128(stderr)
    assert info.integrated_lufs == pytest.approx(-14.2)
    assert info.true_peak_dbtp == pytest.approx(-1.5)


@pytest.mark.parametrize("i_val,peak_val,want", [
    ("-inf", "-inf", fm.LoudnessInfo(None, None)),
    ("nan", "nan", fm.LoudnessInfo(None, None)),
    ("-inf", "-2.0", fm.LoudnessInfo(None, -2.0)),
    ("-14.0", "nan", fm.LoudnessInfo(-14.0, None)),
])
def test_parse_ebur128_nonfinite(i_val: str, peak_val: str, want: fm.LoudnessInfo):
    stderr = "\n".join([
        "[Parsed_ebur128_0 @ 000001] Summary:",
        "  Integrated loudness:",
        f"    I:         {i_val} LUFS",
        "  True peak:",
        f"    Peak:       {peak_val} dBFS",
    ])
    assert fm.parse_ebur128(stderr) == want


@pytest.mark.parametrize("stderr", ["", "unrelated ffmpeg log line\nno summary here\n"])
def test_parse_ebur128_missing_summary(stderr: str):
    assert fm.parse_ebur128(stderr) == fm.LoudnessInfo(None, None)


def test_parse_freezedetect_multiple_and_empty():
    stderr = "\n".join([
        "[Parsed_freezedetect_0 @ 000001] lavfi.freezedetect.freeze_start: 0.5",
        "[Parsed_freezedetect_0 @ 000001] lavfi.freezedetect.freeze_duration: 1.25",
        "[Parsed_freezedetect_0 @ 000001] lavfi.freezedetect.freeze_end: 1.75",
        "[Parsed_freezedetect_0 @ 000001] lavfi.freezedetect.freeze_start: 3.0",
        "[Parsed_freezedetect_0 @ 000001] lavfi.freezedetect.freeze_duration: 0.75",
        "[Parsed_freezedetect_0 @ 000001] lavfi.freezedetect.freeze_end: 3.75",
    ])
    events, total_s = fm.parse_freezedetect(stderr)
    assert events == 2
    assert total_s == pytest.approx(2.0)
    assert fm.parse_freezedetect("") == (0, 0.0)


def test_gate_fm01_unit():
    media = fm.MediaInfo(48, 24.0, 2.0, 2.0, True, True)
    g_pass = fm.gate_fm01(media, 48)
    assert g_pass["id"] == "FM01" and g_pass["status"] == "PASS"

    g_fail = fm.gate_fm01(media, 50)
    assert g_fail["id"] == "FM01" and g_fail["status"] == "FAIL"

    g_no_exp = fm.gate_fm01(media, None)
    assert g_no_exp["id"] == "FM01" and g_no_exp["status"] == "NOTM"

    no_frames = fm.MediaInfo(None, 24.0, 2.0, 2.0, True, True)
    g_no_frames = fm.gate_fm01(no_frames, 48)
    assert g_no_frames["id"] == "FM01" and g_no_frames["status"] == "NOTM"


def test_gate_fm02_unit():
    exact = fm.MediaInfo(48, 24.0, 2.0, 2.0, True, True)
    assert fm.gate_fm02(exact)["status"] == "PASS"

    within_one_frame = fm.MediaInfo(48, 24.0, 2.0, 2.02, True, True)
    g_ok = fm.gate_fm02(within_one_frame)
    assert g_ok["id"] == "FM02" and g_ok["status"] == "PASS"

    over_one_frame = fm.MediaInfo(48, 24.0, 2.0, 2.25, True, True)
    g_fail = fm.gate_fm02(over_one_frame)
    assert g_fail["id"] == "FM02" and g_fail["status"] == "FAIL"

    no_audio = fm.MediaInfo(48, 24.0, 2.0, None, True, False)
    g_notm = fm.gate_fm02(no_audio)
    assert g_notm["id"] == "FM02" and g_notm["status"] == "NOTM"


def test_gate_fm03_unit():
    g_pass = fm.gate_fm03(fm.LoudnessInfo(-14.0, -2.0))
    assert g_pass["id"] == "FM03" and g_pass["status"] == "PASS"

    assert fm.gate_fm03(fm.LoudnessInfo(-24.0, -2.0))["status"] == "FAIL"
    assert fm.gate_fm03(fm.LoudnessInfo(-6.0, -2.0))["status"] == "FAIL"
    assert fm.gate_fm03(fm.LoudnessInfo(-14.0, 0.5))["status"] == "FAIL"

    for bad in (
        fm.LoudnessInfo(None, -2.0),
        fm.LoudnessInfo(-14.0, None),
        fm.LoudnessInfo(None, None),
        fm.LoudnessInfo(float("nan"), -2.0),
        fm.LoudnessInfo(-14.0, float("-inf")),
    ):
        assert fm.gate_fm03(bad)["status"] == "NOTM"


def test_gate_fm03_notm_carries_measure_error():
    g = fm.gate_fm03(fm.LoudnessInfo(None, None), measure_error="ffmpeg ebur128 failed (rc=1): boom")
    assert g["status"] == "NOTM"
    assert g["detail"]["error"] == "ffmpeg ebur128 failed (rc=1): boom"
    # No error text when none is given, and a measured gate never carries one.
    assert "error" not in fm.gate_fm03(fm.LoudnessInfo(None, None))["detail"]
    assert "error" not in fm.gate_fm03(fm.LoudnessInfo(-14.0, -2.0), measure_error="ignored")["detail"]


def _fake_media(has_audio: bool) -> "fm.MediaInfo":
    return fm.MediaInfo(video_frames=48, video_fps=24.0, video_duration_s=2.0,
                        audio_duration_s=2.0 if has_audio else None, has_video=True, has_audio=has_audio)


def test_run_fm03_notm_detail_names_ffmpeg_failure(tmp_path: Path, monkeypatch):
    clip = tmp_path / "clip.bin"
    clip.write_bytes(b"not a real video")
    monkeypatch.setattr(fm, "probe_media", lambda _p: _fake_media(True))

    def boom(_p):
        raise RuntimeError("ffmpeg ebur128 failed (rc=1): Invalid data found")

    monkeypatch.setattr(fm, "measure_loudness", boom)
    doc = fm.run(clip, expected_frames=48, only={"FM03"})
    g = _gate(doc, "FM03")
    assert g["status"] == "NOTM"
    assert "Invalid data found" in g["detail"]["error"]


def test_run_fm03_notm_detail_names_missing_audio(tmp_path: Path, monkeypatch):
    clip = tmp_path / "clip.bin"
    clip.write_bytes(b"not a real video")
    monkeypatch.setattr(fm, "probe_media", lambda _p: _fake_media(False))
    doc = fm.run(clip, expected_frames=48, only={"FM03"})
    g = _gate(doc, "FM03")
    assert g["status"] == "NOTM"
    assert g["detail"]["error"] == "no audio stream"


def test_default_target_is_platform_convention_not_r128():
    assert fm.DEFAULT_TARGET_LUFS == -14.0
    src = Path(fm.__file__).read_text(encoding="utf-8")
    line = next(ln for ln in src.splitlines() if ln.startswith("DEFAULT_TARGET_LUFS"))
    assert "threshold-source: S" in line and "not EBU R128" in line


def test_gate_fm04_always_info():
    g_clean = fm.gate_fm04(fm.FreezeInfo(0, 0.0, 0))
    assert g_clean["id"] == "FM04" and g_clean["status"] == "INFO"

    g_frozen = fm.gate_fm04(fm.FreezeInfo(3, 1.8, 25))
    assert g_frozen["id"] == "FM04" and g_frozen["status"] == "INFO"


def test_cli_usage_and_io_errors(tmp_path: Path):
    dummy = tmp_path / "clip.mp4"
    dummy.write_bytes(b"")

    assert _call_main([str(dummy), "--expected-frames", "48", "--segments", "20,28"]) == gates.EXIT_USAGE
    assert _call_main([str(dummy), "--segments", "10,bad"]) == gates.EXIT_USAGE
    assert _call_main([str(dummy), "--segments", "0"]) == gates.EXIT_USAGE
    assert _call_main([str(tmp_path / "missing.mp4"), "--expected-frames", "48"]) == gates.EXIT_IO


@pytest.mark.parametrize("extra", [
    ["--expected-frames", "0"],
    ["--max-av-diff-frames", "-1"],
    ["--lufs-tol", "-1"],
    ["--only", "FM99"],
])
def test_cli_invalid_numeric_and_only_flags(tmp_path: Path, extra: list[str]):
    dummy = tmp_path / "clip.mp4"
    dummy.write_bytes(b"")
    assert _call_main([str(dummy), *extra]) == gates.EXIT_USAGE


# ------------------------------------------------------------------ ffmpeg integration tests

@needs_ffmpeg
def test_integration_clean_clip_expected_frames_and_segments(tmp_path: Path):
    clip = _make_clip(tmp_path / "clean.mp4")

    out_exp = tmp_path / "clean_exp.json"
    rc_exp = _call_main([str(clip), "--expected-frames", "48", "-o", str(out_exp)])
    assert rc_exp == gates.EXIT_OK
    doc_exp = gates.read(out_exp)
    assert gates.validation_errors(doc_exp, strict=True) == []
    assert [_status(doc_exp, gid) for gid in ("FM01", "FM02", "FM03")] == ["PASS", "PASS", "PASS"]

    out_seg = tmp_path / "clean_seg.json"
    rc_seg = _call_main([str(clip), "--segments", "20,28", "-o", str(out_seg)])
    assert rc_seg == gates.EXIT_OK
    doc_seg = gates.read(out_seg)
    assert gates.validation_errors(doc_seg, strict=True) == []
    assert [_status(doc_seg, gid) for gid in ("FM01", "FM02", "FM03")] == ["PASS", "PASS", "PASS"]


@needs_ffmpeg
def test_integration_frame_count_mismatch_fails_fm01(tmp_path: Path):
    clip = _make_clip(tmp_path / "frames.mp4")
    out = tmp_path / "frames.json"
    rc = _call_main([str(clip), "--expected-frames", "50", "-o", str(out)])
    assert rc == gates.EXIT_FAIL
    doc = gates.read(out)
    assert gates.validation_errors(doc, strict=True) == []
    assert _status(doc, "FM01") == "FAIL"


@needs_ffmpeg
def test_integration_av_duration_drift_fails_fm02(tmp_path: Path):
    clip = _make_clip(tmp_path / "drift.mp4", video_duration_s=2.0, audio_duration_s=2.25)
    out = tmp_path / "drift.json"
    rc = _call_main([str(clip), "--expected-frames", "48", "-o", str(out)])
    assert rc == gates.EXIT_FAIL
    doc = gates.read(out)
    assert gates.validation_errors(doc, strict=True) == []
    assert _status(doc, "FM02") == "FAIL"


@needs_ffmpeg
def test_integration_loudness_exceeded_fails_fm03(tmp_path: Path):
    clip = _make_clip(tmp_path / "loud.mp4", audio_gain_db=19.0)
    out = tmp_path / "loud.json"
    rc = _call_main([str(clip), "--expected-frames", "48", "-o", str(out)])
    assert rc == gates.EXIT_FAIL
    doc = gates.read(out)
    assert gates.validation_errors(doc, strict=True) == []
    assert _status(doc, "FM03") == "FAIL"


@needs_ffmpeg
def test_integration_freeze_info_stays_info_and_keeps_overall_pass(tmp_path: Path):
    clip = _make_clip(tmp_path / "frozen.mp4", frozen=True)
    out = tmp_path / "frozen.json"
    rc = _call_main([str(clip), "--expected-frames", "48", "--freeze-info", "-o", str(out)])
    assert rc == gates.EXIT_OK
    doc = gates.read(out)
    assert gates.validation_errors(doc, strict=True) == []
    assert [_status(doc, gid) for gid in ("FM01", "FM02", "FM03", "FM04")] == ["PASS", "PASS", "PASS", "INFO"]
    assert gates.overall(doc) == "PASS"
    assert _gate(doc, "FM04")["detail"]["freeze_events"] >= 1
    assert _gate(doc, "FM04")["detail"]["freeze_total_s"] > 0.0


@needs_ffmpeg
def test_integration_corrupt_media_and_missing_output_parent_return_io_error(tmp_path: Path):
    corrupt = tmp_path / "corrupt.mp4"
    corrupt.write_bytes(b"not a valid mp4 container")
    assert _call_main([str(corrupt), "--expected-frames", "48"]) == gates.EXIT_IO

    clip = _make_clip(tmp_path / "clean_io.mp4")
    bad_out = tmp_path / "missing_parent_dir" / "out.json"
    assert _call_main([str(clip), "--expected-frames", "48", "-o", str(bad_out)]) == gates.EXIT_IO


@needs_ffmpeg
def test_integration_silent_audio_is_fm03_notm(tmp_path: Path):
    clip = _make_clip(tmp_path / "silent.mp4", silent=True)
    out = tmp_path / "silent.json"
    rc = _call_main([str(clip), "--expected-frames", "48", "-o", str(out)])
    assert rc == gates.EXIT_FAIL
    doc = gates.read(out)
    assert gates.validation_errors(doc, strict=True) == []
    assert _status(doc, "FM03") == "NOTM"


@needs_ffmpeg
def test_integration_video_only_clip_is_fm02_and_fm03_notm(tmp_path: Path):
    clip = _make_clip(tmp_path / "video_only.mp4", include_audio=False)
    out = tmp_path / "video_only.json"
    rc = _call_main([str(clip), "--expected-frames", "48", "-o", str(out)])
    assert rc == gates.EXIT_FAIL
    doc = gates.read(out)
    assert gates.validation_errors(doc, strict=True) == []
    assert _status(doc, "FM02") == "NOTM"
    assert _status(doc, "FM03") == "NOTM"
