"""Dense transfer gate (DT01-DT03) tests via ``mjbx-blender check-transfer`` and ``bridge.py``.

Runs without Blender or MuJoCo using synthetic ``.npz`` inputs (``names`` as ``<U*``, ``pos`` as ``<f8`` of shape
``(n, k, 3)``). Requires ``MJBX_BLENDER_BIN`` for the CLI tests; summary formatting tests always run.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
BRIDGE = HERE.parent
REPO = HERE.parents[3]
for _p in (BRIDGE, REPO / "python" / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from mjbx_blender import bridge  # noqa: E402
from render_qa import gates  # noqa: E402

NAMES = ("torso", "head", "face_site")
DT_IDS = ("DT01", "DT02", "DT03")


@pytest.fixture(scope="session")
def transfer_exe(mjbx_bin):
    """Resolve MJBX_BLENDER_BIN using the conftest fixture and bridge.find_bin."""
    if not mjbx_bin:
        pytest.skip(f"{bridge.ENV_VAR} not set (build with: cargo build -p mjbx-blender)")
    return bridge.find_bin(mjbx_bin)


def _write_world_npz(path, names, pos):
    width = max(1, max(len(n) for n in names))
    name_arr = np.asarray(names, dtype=f"<U{width}")
    pos_arr = np.asarray(pos, dtype="<f8")
    assert pos_arr.ndim == 3 and pos_arr.shape[1] == len(name_arr) and pos_arr.shape[2] == 3
    np.savez(path, names=name_arr, pos=pos_arr)
    return path


def _base_truth(n=41, k=len(NAMES)):
    t = np.linspace(0.0, 2.0, n, dtype="<f8")
    pos = np.zeros((n, k, 3), dtype="<f8")
    for j in range(k):
        pos[:, j, 0] = 0.5 * t + 0.1 * j
        pos[:, j, 1] = 0.2 * np.sin(t + j)
        pos[:, j, 2] = 0.9 + 0.05 * j + 0.03 * np.cos(2.0 * t)
    return pos


def _is_finite_number(val):
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def _validate_doc(doc):
    gates.validate(doc)
    assert doc["schema"] == "gate-result/1"
    for g in doc["gates"]:
        if g["status"] in ("PASS", "WARN", "FAIL"):
            assert _is_finite_number(g.get("value")), f"{g['id']} missing finite numeric value: {g!r}"
    by_id = {g["id"]: g for g in doc["gates"]}
    for gid in DT_IDS:
        assert gid in by_id, f"missing gate {gid}: {sorted(by_id)}"
    return by_id


def test_check_transfer_pass(transfer_exe, tmp_path):
    truth = _base_truth(n=41)
    blender = truth.copy()
    # stride=20: on-frame ticks are 0, 20, 40; half-frame ticks are 10, 30; tick 5 is interior.
    blender[0, 0, 0] += 0.0089e-3   # 0.0089 mm on-frame
    blender[10, 1, 1] += 0.0097e-3  # 0.0097 mm half-frame
    blender[5, 2, 2] += 0.0106e-3   # 0.0106 mm all-ticks max

    b_npz = _write_world_npz(tmp_path / "blender_pass.npz", NAMES, blender)
    t_npz = _write_world_npz(tmp_path / "truth_pass.npz", NAMES, truth)
    out_json = tmp_path / "transfer_pass.json"

    rc, doc = bridge.check_transfer(transfer_exe, b_npz, t_npz, stride=20, out=out_json)
    assert rc == 0
    by_id = _validate_doc(doc)
    assert gates.overall(doc) == "PASS"
    assert all(by_id[gid]["status"] == "PASS" for gid in DT_IDS)
    measured = sorted(float(by_id[gid]["value"]) for gid in DT_IDS)
    assert measured == pytest.approx([0.0089, 0.0097, 0.0106], abs=1e-6)

    assert out_json.is_file()
    written = json.loads(out_json.read_text(encoding="utf-8"))
    gates.validate(written)
    assert written == doc

    rc2, doc2 = bridge.check_transfer(transfer_exe, b_npz, t_npz, stride=20, out=out_json, overwrite=True)
    assert rc2 == 0 and doc2 == doc

    summary = bridge.format_transfer_summary(doc)
    assert summary.isascii() and "\n" not in summary
    for gid in DT_IDS:
        assert f"{gid}=PASS(" in summary
    for token in ("0.0089mm", "0.0097mm", "0.0106mm"):
        assert token in summary, summary


def test_check_transfer_warn(transfer_exe, tmp_path):
    truth = _base_truth(n=41)
    blender = truth.copy()
    blender[:, :, 0] += 0.05e-3  # 0.05 mm (> 0.02 mm warn, <= 1.0 mm fail)

    b_npz = _write_world_npz(tmp_path / "blender_warn.npz", NAMES, blender)
    t_npz = _write_world_npz(tmp_path / "truth_warn.npz", NAMES, truth)

    rc, doc = bridge.check_transfer(transfer_exe, b_npz, t_npz, stride=20)
    assert rc == 0
    by_id = _validate_doc(doc)
    assert gates.overall(doc) == "WARN"
    for gid in DT_IDS:
        assert by_id[gid]["status"] == "WARN"
        assert by_id[gid]["value"] == pytest.approx(0.05, abs=1e-6)

    summary = bridge.format_transfer_summary(doc)
    assert summary.isascii() and "\n" not in summary
    for gid in DT_IDS:
        assert f"{gid}=WARN(0.0500mm)" in summary, summary


def test_check_transfer_fail(transfer_exe, tmp_path):
    truth = _base_truth(n=41)
    blender = truth.copy()
    blender[:, :, 0] += 1.2e-3  # 1.2 mm (> 1.0 mm fail)

    b_npz = _write_world_npz(tmp_path / "blender_fail.npz", NAMES, blender)
    t_npz = _write_world_npz(tmp_path / "truth_fail.npz", NAMES, truth)

    with pytest.raises(RuntimeError):
        bridge.check_transfer(transfer_exe, b_npz, t_npz, stride=20)

    rc, doc = bridge.check_transfer(transfer_exe, b_npz, t_npz, stride=20, ok_codes=(1,))
    assert rc == 1
    by_id = _validate_doc(doc)
    assert gates.overall(doc) == "FAIL"
    for gid in DT_IDS:
        assert by_id[gid]["status"] == "FAIL"
        assert by_id[gid]["value"] == pytest.approx(1.2, abs=1e-6)

    summary = bridge.format_transfer_summary(doc)
    assert summary.isascii() and "\n" not in summary
    for gid in DT_IDS:
        assert f"{gid}=FAIL(1.2000mm)" in summary, summary


def test_check_transfer_notm_when_a_slice_applies_but_has_no_tick(transfer_exe, tmp_path):
    # stride 20 over 11 ticks: the half-frame tick is 10 (present) but only from tick 11 on for the next one;
    # over 5 ticks there is none, DT02 applies and is not measured
    truth = _base_truth(n=5)
    b_npz = _write_world_npz(tmp_path / "blender_notm.npz", NAMES, truth.copy())
    t_npz = _write_world_npz(tmp_path / "truth_notm.npz", NAMES, truth)
    with pytest.raises(RuntimeError):
        bridge.check_transfer(transfer_exe, b_npz, t_npz, stride=20)
    rc, doc = bridge.check_transfer(transfer_exe, b_npz, t_npz, stride=20, ok_codes=(1,))
    assert rc == 1
    by_id = _validate_doc(doc)
    assert gates.overall(doc) == "NOTM"
    assert by_id["DT02"]["status"] == "NOTM" and by_id["DT02"].get("value") is None
    summary = bridge.format_transfer_summary(doc)
    assert summary.isascii() and "\n" not in summary
    assert "DT02=NOTM(n/a)" in summary, summary


def test_stride_one_and_no_grid_skip_the_slices_that_cannot_exist(transfer_exe, tmp_path):
    truth = _base_truth(n=11)
    blender = truth.copy()
    blender[:, 0, 0] += 0.005 / 1000.0        # 5 um on one object
    b_npz = _write_world_npz(tmp_path / "b.npz", NAMES, blender)
    t_npz = _write_world_npz(tmp_path / "t.npz", NAMES, truth)
    for stride, skipped in ((1, ("DT02",)), (None, ("DT02", "DT03"))):
        rc, doc = bridge.check_transfer(transfer_exe, b_npz, t_npz, stride=stride)
        assert rc == 0
        by_id = _validate_doc(doc)
        for gid in DT_IDS:
            if gid in skipped:
                assert by_id[gid]["status"] == "SKIP" and by_id[gid].get("value") is None
            else:
                assert by_id[gid]["status"] == "PASS"
                assert abs(by_id[gid]["value"] - 0.005) < 1e-9, by_id[gid]
        s = bridge.format_transfer_summary(doc)
        assert all(f"{g}=SKIP(n/a)" in s for g in skipped), s


def _synthetic_doc(gate_rows):
    for g in gate_rows:
        if g["id"] == "DT01":
            g.setdefault("detail", {"warn_mm": 0.02, "fail_mm": 1.0})
    return {
        "schema": "gate-result/1",
        "tool": "mjbx-blender check-transfer",
        "tool_version": "0.1.0",
        "inputs": {"blender.npz": "a" * 64, "truth.npz": "b" * 64},
        "gates": gate_rows,
    }


def test_format_transfer_summary_formats_values_and_notm():
    pass_doc = _synthetic_doc([
        {"id": "DT01", "name": "all ticks max", "status": "PASS", "value": 0.0106},
        {"id": "DT02", "name": "half frames max", "status": "PASS", "value": 0.0097},
        {"id": "DT03", "name": "on frame max", "status": "PASS", "value": 0.0089},
    ])
    summary = bridge.format_transfer_summary(pass_doc)
    assert summary == "DT01=PASS(0.0106mm) DT02=PASS(0.0097mm) DT03=PASS(0.0089mm) [warn>0.02mm fail>1.0mm]"
    assert summary.isascii() and "\n" not in summary

    notm_doc = _synthetic_doc([
        {"id": "DT01", "name": "all ticks max", "status": "PASS", "value": 0.0},
        {"id": "DT02", "name": "half frames max", "status": "NOTM", "value": None},
        {"id": "DT03", "name": "on frame max", "status": "PASS", "value": 0.0},
    ])
    notm_summary = bridge.format_transfer_summary(notm_doc)
    assert "DT02=NOTM(n/a)" in notm_summary
    assert "DT01=PASS(0.0000mm)" in notm_summary
    assert "DT03=PASS(0.0000mm)" in notm_summary


@pytest.mark.parametrize(
    "bad_rows",
    [
        # Bare PASS omitting the "value" key must be rejected.
        [
            {"id": "DT01", "name": "all ticks max", "status": "PASS"},
            {"id": "DT02", "name": "half frames max", "status": "PASS", "value": 0.0097},
            {"id": "DT03", "name": "on frame max", "status": "PASS", "value": 0.0089},
        ],
        [
            {"id": "DT01", "name": "all ticks max", "status": "PASS", "value": None},
            {"id": "DT02", "name": "half frames max", "status": "PASS", "value": 0.0097},
            {"id": "DT03", "name": "on frame max", "status": "PASS", "value": 0.0089},
        ],
        [
            {"id": "DT01", "name": "all ticks max", "status": "WARN", "value": None},
            {"id": "DT02", "name": "half frames max", "status": "PASS", "value": 0.0097},
            {"id": "DT03", "name": "on frame max", "status": "PASS", "value": 0.0089},
        ],
        [
            {"id": "DT01", "name": "all ticks max", "status": "FAIL", "value": None},
            {"id": "DT02", "name": "half frames max", "status": "PASS", "value": 0.0097},
            {"id": "DT03", "name": "on frame max", "status": "PASS", "value": 0.0089},
        ],
        [
            {"id": "DT01", "name": "all ticks max", "status": "PASS", "value": float("nan")},
            {"id": "DT02", "name": "half frames max", "status": "PASS", "value": 0.0097},
            {"id": "DT03", "name": "on frame max", "status": "PASS", "value": 0.0089},
        ],
        [
            {"id": "DT01", "name": "all ticks max", "status": "PASS", "value": float("inf")},
            {"id": "DT02", "name": "half frames max", "status": "PASS", "value": 0.0097},
            {"id": "DT03", "name": "on frame max", "status": "PASS", "value": 0.0089},
        ],
        [
            {"id": "DT01", "name": "all ticks max", "status": "PASS", "value": True},
            {"id": "DT02", "name": "half frames max", "status": "PASS", "value": 0.0097},
            {"id": "DT03", "name": "on frame max", "status": "PASS", "value": 0.0089},
        ],
        [
            {"id": "DT01", "name": "all ticks max", "status": "PASS", "value": "0.0106"},
            {"id": "DT02", "name": "half frames max", "status": "PASS", "value": 0.0097},
            {"id": "DT03", "name": "on frame max", "status": "PASS", "value": 0.0089},
        ],
        [
            {"id": "DT01", "name": "all ticks max", "status": "PASS", "value": 0.0106},
            {"id": "DT02", "name": "half frames max", "status": "PASS", "value": 0.0097},
        ],
    ],
)
def test_format_transfer_summary_rejects_bare_pass_and_invalid_values(bad_rows):
    with pytest.raises(ValueError):
        bridge.format_transfer_summary(_synthetic_doc(bad_rows))


def _doc3(s1, v1, s2, v2, s3, v3):
    return _synthetic_doc([
        {"id": "DT01", "name": "all ticks max", "status": s1, "value": v1},
        {"id": "DT02", "name": "half frames max", "status": s2, "value": v2},
        {"id": "DT03", "name": "on frame max", "status": s3, "value": v3},
    ])


def test_require_measured_never_lets_an_unmeasured_or_failed_transfer_pass():
    from mjbx_blender import transfer
    transfer.require_measured(_doc3("PASS", 0.01, "PASS", 0.01, "PASS", 0.01))
    transfer.require_measured(_doc3("WARN", 0.05, "SKIP", None, "PASS", 0.01))          # a slice may be SKIP
    transfer.require_measured(_doc3("PASS", 0.01, "SKIP", None, "SKIP", None))
    for bad in (_doc3("FAIL", 2.0, "PASS", 0.01, "PASS", 0.01),                         # over 1 mm
                _doc3("PASS", 0.01, "FAIL", 2.0, "PASS", 0.01),
                _doc3("NOTM", None, "PASS", 0.01, "PASS", 0.01),                        # DT01 not measured
                _doc3("SKIP", None, "PASS", 0.01, "PASS", 0.01),                        # DT01 may never be skipped
                _doc3("PASS", 0.01, "NOTM", None, "PASS", 0.01),                        # an applicable slice, unmeasured
                _doc3("PASS", 0.01, "PASS", 0.01, "NOTM", None),
                _doc3("PASS", None, "PASS", 0.01, "PASS", 0.01)):                       # a PASS without a number
        with pytest.raises((bridge.BridgeError, ValueError)):
            transfer.require_measured(bad)


def test_ticks_per_frame_is_none_unless_the_ratio_is_a_whole_number():
    from mjbx_blender import transfer
    assert transfer.ticks_per_frame(600, 30) == 20
    assert transfer.ticks_per_frame(30, 30) == 1
    assert transfer.ticks_per_frame(30000 / 1001, 30000 / 1001) == 1
    assert transfer.ticks_per_frame(24, 30) is None        # clip slower than the scene
    assert transfer.ticks_per_frame(45, 30) is None        # 1.5 ticks per frame: no regular whole-tick grid
    assert transfer.ticks_per_frame(601, 30) is None
