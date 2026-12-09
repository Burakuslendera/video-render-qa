from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from conftest import needs_ffmpeg, write_sequence
from render_qa import common, config, frame_stream
from synth_media import moving_frames, write_video


def test_image_pattern_accepts_consecutive_names(tmp_path):
    write_sequence(tmp_path / "s", 5, prefix="element-", start=7)
    pattern, first, count = frame_stream.image_pattern(tmp_path / "s")
    assert pattern.endswith("element-%03d.png")
    assert (first, count) == (7, 5)


def test_image_pattern_refuses_a_gap(tmp_path):
    files = write_sequence(tmp_path / "s", 5)
    files[2].unlink()
    with pytest.raises(SystemExit, match="gap"):
        frame_stream.image_pattern(tmp_path / "s")


def test_image_pattern_refuses_mixed_digit_width(tmp_path):
    d = tmp_path / "s"
    write_sequence(d, 2)
    Image.fromarray(np.zeros((8, 8, 3), np.uint8)).save(d / "frame-2.png")
    with pytest.raises(SystemExit, match="digit width|prefix"):
        frame_stream.image_pattern(d)


def test_source_kind_rejects_other_files(tmp_path):
    f = tmp_path / "notes.txt"
    f.write_text("x")
    with pytest.raises(SystemExit):
        frame_stream.source_kind(f)


def test_ffmpeg_override_from_environment_and_config(tmp_path, monkeypatch):
    real = common.ffmpeg_path()
    monkeypatch.setenv("RENDER_QA_FFMPEG", real)
    assert common.ffmpeg_path() == real
    monkeypatch.setenv("RENDER_QA_FFMPEG", str(tmp_path / "missing-ffmpeg"))
    with pytest.raises(SystemExit, match="missing program"):
        common.ffmpeg_path()
    monkeypatch.delenv("RENDER_QA_FFMPEG")
    cfg = tmp_path / "render-qa.toml"
    cfg.write_text('[paths]\nffmpeg = "' + real.replace("\\", "/") + '"\n', encoding="utf-8")
    config.load_file.cache_clear()
    assert Path(common.ffmpeg_path()) == Path(real)


@needs_ffmpeg
def test_gray_frames_shape_and_count(tmp_path):
    v = write_video(tmp_path / "v.mp4", moving_frames(12))
    frames = list(frame_stream.gray_frames(v, 160, 90))
    assert len(frames) == 12 and frames[0][1].shape == (90, 160) and frames[0][1].dtype == np.uint8
    assert [i for i, _ in frames] == list(range(12))


@needs_ffmpeg
def test_gray_frames_reads_an_image_directory(tmp_path):
    write_sequence(tmp_path / "s", 6, prefix="element-")
    frames = list(frame_stream.gray_frames(tmp_path / "s", 160, 90))
    assert len(frames) == 6


@needs_ffmpeg
def test_a_failed_decode_is_an_error_not_a_short_clip(tmp_path):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a video")
    with pytest.raises(RuntimeError, match="ffmpeg failed"):
        list(frame_stream.gray_frames(bad, 160, 90))


def test_window_rounds_the_start_up_to_a_frame_boundary(tmp_path):
    write_sequence(tmp_path / "s", 5, prefix="element-", start=190)
    for start, offset in ((0.0, 0), (1.0 / 30, 1), (1.01, 31), (1.049, 32), (1.0, 30), (0.3, 9)):
        n, ss, _ = frame_stream.window(tmp_path / "s", 30.0, start)
        assert n == 190 + offset
        assert ss == 0.0 or abs(ss - offset / 30) < 1e-12


def test_relative_ffmpeg_path_in_config_is_relative_to_the_config_file(tmp_path, monkeypatch):
    import shutil
    real = common.ffmpeg_path()
    sub = tmp_path / "cfg"
    (sub / "bin").mkdir(parents=True)
    exe = sub / "bin" / Path(real).name
    shutil.copy(real, exe)
    (sub / "render-qa.toml").write_text('[paths]\nffmpeg = "bin/' + exe.name + '"\n', encoding="utf-8")
    monkeypatch.setenv("RENDER_QA_CONFIG", str(sub / "render-qa.toml"))
    monkeypatch.chdir(tmp_path)                      # not the config directory
    config.load_file.cache_clear()
    assert Path(common.ffmpeg_path()) == exe


def test_unpadded_names_percent_signs_and_mixed_widths(tmp_path):
    d = tmp_path / "100%_dir"
    d.mkdir()
    for i in range(8, 13):
        Image.fromarray(np.zeros((8, 8, 3), np.uint8)).save(d / f"f_{i}.png")
    pattern, first, count = frame_stream.image_pattern(d)
    assert pattern.endswith("f_%d.png") and "100%%_dir" in pattern and (first, count) == (8, 5)
    padded = tmp_path / "p"
    padded.mkdir()
    for name in ("f_08", "f_09", "f_100"):
        Image.fromarray(np.zeros((8, 8, 3), np.uint8)).save(padded / f"{name}.png")
    with pytest.raises(SystemExit, match="leading zeros"):
        frame_stream.image_pattern(padded)


@needs_ffmpeg
def test_unpadded_and_percent_directory_decode(tmp_path):
    d = tmp_path / "100%_dir"
    d.mkdir()
    for i in range(8, 13):
        Image.fromarray(np.full((16, 16, 3), i * 10, np.uint8)).save(d / f"f_{i}.png")
    frames = list(frame_stream.gray_frames(d, 16, 16))
    assert [int(f.mean()) for _, f in frames] == [80, 90, 100, 110, 120]


def test_resolve_fps_images_default_and_video_rule(tmp_path):
    write_sequence(tmp_path / "s", 3, prefix="element-")
    assert frame_stream.resolve_fps(tmp_path / "s", None) == 30.0
    assert frame_stream.resolve_fps(tmp_path / "s", 24.0) == 24.0


def test_window_pre_roll_is_limited_by_the_start(tmp_path):
    write_sequence(tmp_path / "s", 3, prefix="element-", start=190)
    assert frame_stream.window(tmp_path / "s", 30.0, 0.0, 5) == (190, 0.0, 0)
    n, ss, pre = frame_stream.window(tmp_path / "s", 30.0, 10 / 30, 4)
    assert (n, pre) == (200, 4) and abs(ss - 6 / 30) < 1e-12


def test_stream_refuses_a_zero_frame_size():
    with pytest.raises(ValueError):
        next(frame_stream._stream(["ffmpeg"], 0))
