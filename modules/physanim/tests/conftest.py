import sys
from pathlib import Path

import pytest

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
try:
    import physanim  # noqa: F401  (installed)
except ImportError:
    sys.path.insert(0, str(HERE.parent / "src"))
try:
    import render_qa  # noqa: F401  (installed)
except ImportError:
    # monorepo layout: the render-qa package lives in ../../python/src (the Blender tests need its launcher)
    sys.path.insert(0, str(HERE.parents[2] / "python" / "src"))


@pytest.fixture
def model():
    pytest.importorskip("mujoco", reason="MuJoCo is not installed")
    import toy_model

    from physanim.model import load_model
    return load_model(toy_model.xml())
