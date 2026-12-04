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
