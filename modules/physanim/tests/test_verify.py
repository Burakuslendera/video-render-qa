import numpy as np
import pytest

pytest.importorskip("mujoco")

from helpers import pose_table  # noqa: E402
from physanim.model import clip_from_qpos  # noqa: E402
from physanim.verify import verify  # noqa: E402


def make(model, n=20):
    Q = pose_table(model, n, shoulder=np.linspace(-1, 1, n), spine=0.2 * np.sin(np.arange(n) / 3))
    Q[:, 0] = np.linspace(0, 0.5, n)
    yaw = np.linspace(0, 1.0, n)
    Q[:, 3], Q[:, 6] = np.cos(yaw / 2), np.sin(yaw / 2)
    return Q, clip_from_qpos(model, Q, 30.0, site="tip", contact_frame=7)


def test_exact_clip_passes(model):
    Q, c = make(model)
    rep = verify(model, c, site="tip", keys={"qpos": Q.tolist()})
    assert rep["result"] == "PASS", rep
    assert rep["site_world_err_max_mm"] < 1e-6 and rep["site_pos_err_mm"] < 1e-6
    assert rep["keys_vs_clip_qpos_max"] < 1e-12


def test_float32_storage_passes(model):
    _, c = make(model)
    for k in list(c):
        if k.startswith("q_") or k in ("root_pos", "root_quat", "site_world"):
            c[k] = c[k].astype(np.float32).astype(float)
    c.pop("qpos")
    assert verify(model, c, site="tip")["result"] == "PASS"


def test_errors_are_caught(model):
    _, c = make(model)
    c["site_world"][5] += [0, 0, 0.01]
    rep = verify(model, c, site="tip")
    assert rep["result"] == "FAIL" and rep["site_world_err_max_mm"] == pytest.approx(10, abs=1e-6)
    _, c = make(model)
    c["q_spine"][3] = 0.9      # outside [-0.5, 0.5]
    rep = verify(model, c, site="tip")
    assert rep["joints_out_of_range"] == {"spine": 1}
    assert rep["checks"]["joints_in_range"] is False
    assert rep["checks"]["qpos_vs_named_max"] is False   # the stored qpos no longer matches


def test_site_from_metadata(model):
    _, c = make(model)
    c["_meta"] = {"site": "tip", "name": "probe"}
    rep = verify(model, c)
    assert rep["site"] == "tip" and rep["clip"] == "probe"


def test_nan_site_pos_is_skipped_not_failed(model):
    Q, _ = make(model)
    c = clip_from_qpos(model, Q, 30.0, contact_frame=7)           # exported without a site: site_pos is NaN
    assert np.isnan(c["site_pos"]).all()
    rep = verify(model, c, site="tip")
    assert rep["result"] == "PASS", rep
    assert "site_pos_err_mm" not in rep and "not checked" in rep["site_pos_skipped"]
