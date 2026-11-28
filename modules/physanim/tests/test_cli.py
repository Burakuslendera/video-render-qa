import json

import numpy as np
import pytest

from physanim.cli import main
from physanim.clip import make_clip, save_clip


def test_validate_cli(tmp_path, capsys):
    n = 5
    c = make_clip(30, np.zeros((n, 3)), np.tile([1.0, 0, 0, 0], (n, 1)), {"a": np.zeros(n)})
    npz, _ = save_clip(tmp_path / "c.npz", c)
    assert main(["validate", str(npz)]) == 0
    assert json.loads(capsys.readouterr().out)["result"] == "PASS"
    np.savez(tmp_path / "bad.npz", t=np.arange(3))
    assert main(["validate", str(tmp_path / "bad.npz")]) == 1
    assert main(["validate", str(tmp_path / "missing.npz")]) == 2


def test_model_cli(tmp_path, capsys):
    pytest.importorskip("mujoco")
    import toy_model
    from helpers import clip, grounded, pose_table

    from physanim.model import load_model
    xml = tmp_path / "toy.xml"
    xml.write_text(toy_model.xml(), encoding="utf-8")
    m = load_model(xml)
    Q = grounded(m, pose_table(m, 10))
    save_clip(tmp_path / "stand.npz", clip(m, Q, site="tip"), {"site": "tip"})
    (tmp_path / "check.json").write_text(json.dumps({"feet": toy_model.FEET, "torque_skip": ["hip", "knee", "ankle"]}))
    assert main(["dump-rig", str(xml), str(tmp_path / "rig.json")]) == 0
    assert json.loads((tmp_path / "rig.json").read_text())["root_body"] == "pelvis"
    capsys.readouterr()
    assert main(["verify", str(xml), str(tmp_path / "stand.npz"), "-o", str(tmp_path / "v.json")]) == 0
    assert json.loads((tmp_path / "v.json").read_text())["result"] == "PASS"
    assert main(["check", str(xml), str(tmp_path / "stand.npz"), "--config", str(tmp_path / "check.json")]) == 0
    assert main(["check", str(xml), str(tmp_path / "stand.npz"), "--config", str(tmp_path / "missing.json")]) == 2
