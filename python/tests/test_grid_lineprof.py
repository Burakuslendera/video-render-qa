import numpy as np
import pytest
from PIL import Image

import render_qa
from conftest import read_envelope
from render_qa import grid_lineprof

POS = list(range(10, 190, 20))


def frame(amps, paper=230, w=200, h=60, dark=True):
    g = np.full((h, w), float(paper))
    for x, a in zip(POS, amps):
        g[:, x:x + 2] += -a if dark else a
    return np.clip(g, 0, 255).astype(np.uint8)


def write(tmp_path, frames):
    d = tmp_path / "seq"
    d.mkdir()
    for i, f in enumerate(frames):
        Image.fromarray(f).save(d / f"element-{i:03d}.png")
    return d


def test_invariant_lines_have_zero_variation_and_the_width_is_found():
    r = grid_lineprof.profile([frame([20] * 9)] * 4)
    assert r["lines"] == 36 and r["integral_cv_pct"] == 0 and r["peak_cv_pct"] == 0 and r["energy_cv_pct"] == 0
    assert r["integral_mean"] == 40.0 and r["width_hist"] == {2: 36}
    assert r["frame_mean_peak_step_p95"] == 0


def test_breathing_lines_show_variation():
    frames = [frame([20 if (i + k) % 2 else 10 for k in range(9)]) for i in range(4)]
    r = grid_lineprof.profile(frames)
    assert r["integral_cv_pct"] > 20 and r["peak_cv_pct"] > 20
    assert r["frame_mean_peak_step_p95"] > 0


def test_light_ink_on_dark_paper_is_handled():
    r = grid_lineprof.profile([frame([20] * 9, paper=30, dark=False)] * 2)
    assert r["lines"] == 18 and r["integral_cv_pct"] == 0


def test_a_major_line_and_edge_lines_are_skipped():
    f = frame([20] * 9)
    f[:, 100:102] = 230 - 60                          # a major line: integral far above the median
    r = grid_lineprof.profile([f])
    assert r["lines"] == 9 and r["integral_cv_pct"] == 0   # the 9 minor lines only; the major line is skipped


def test_no_line_is_none():
    assert grid_lineprof.profile([np.full((60, 200), 230, np.uint8)] * 2) is None


def test_cli_reads_a_directory_with_pillow_and_reports_info_or_notm(tmp_path):
    d = write(tmp_path, [frame([20] * 9)] * 5)
    out = tmp_path / "o.json"
    assert grid_lineprof.main([str(d), "--no-machine", "-o", str(out), "--frames", "1-3"]) == 0
    z = read_envelope(out)
    assert z["result"] == "INFO" and z["version"] == render_qa.__version__ and z["data"]["frames"] == 3
    assert z["data"]["directory"] == "seq"
    blank = tmp_path / "blank"
    blank.mkdir()
    Image.fromarray(np.full((60, 200), 230, np.uint8)).save(blank / "element-000.png")
    assert grid_lineprof.main([str(blank), "--no-machine", "-o", str(out)]) == 1
    assert read_envelope(out)["result"] == "NOTM"


def test_empty_selection_is_an_error(tmp_path):
    d = write(tmp_path, [frame([20] * 9)] * 2)
    with pytest.raises(SystemExit):
        grid_lineprof.main([str(d), "--frames", "5-9", "--no-machine"])


def test_gapped_and_mixed_folders_are_refused(tmp_path):
    d = write(tmp_path, [frame([20] * 9)] * 4)
    (d / "element-001.png").unlink()
    with pytest.raises(SystemExit, match="gap"):
        grid_lineprof.main([str(d), "--no-machine"])
    m = tmp_path / "mixed"
    m.mkdir()
    Image.fromarray(frame([20] * 9)).save(m / "element-000.png")
    Image.fromarray(frame([20] * 9)).save(m / "element-001.jpg")
    with pytest.raises(SystemExit, match="extension"):
        grid_lineprof.main([str(m), "--no-machine"])
