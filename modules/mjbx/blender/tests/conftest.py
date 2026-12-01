"""Fixtures of the Blender bridge tests.

Blender is always started through ``render_qa.blender_run`` (factory startup, no user preferences). The tests
need a Blender (``RENDER_QA_BLENDER``) and the ``mjbx-blender`` executable (``MJBX_BLENDER_BIN``): without a
Blender the Blender tests are skipped with that reason; with a Blender but without the executable they fail.
A skipped test is not a pass, and the report says which ones were skipped.
"""
import json
import os
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
BRIDGE = HERE.parent                      # modules/mjbx/blender
REPO = HERE.parents[3]
for p in (REPO / "modules" / "physanim" / "src", REPO / "modules" / "physanim" / "tests", REPO / "python" / "src"):
    sys.path.insert(0, str(p))
PROBES = HERE / "probes"
MEASURE = {}

_CONFIGURED = os.environ.get("RENDER_QA_BLENDER") or os.environ.get("PHYSANIM_BLENDER")


def pytest_sessionfinish(session, exitstatus):
    d = os.environ.get("D5_MEASURE_DIR")
    if d and MEASURE:
        out = Path(d) / "measurements.json"
        old = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
        old.update(MEASURE)
        out.write_text(json.dumps(old, indent=1, sort_keys=True), encoding="utf-8")


def record(name, data):
    MEASURE[name] = data


@pytest.fixture(scope="session")
def bl():
    """Run Blender: ``bl("-P", script, "--", args..., blend=path)`` returns stdout; a failed run fails the test."""
    try:
        from render_qa import blender_run
    except ImportError as e:
        if _CONFIGURED:
            pytest.fail(f"a Blender is configured but render_qa.blender_run cannot be imported ({e})", pytrace=False)
        pytest.skip("render-qa package not importable (python/ of this repository)")
    exe = blender_run.resolve_blender()
    if not exe:
        pytest.skip("no Blender: set RENDER_QA_BLENDER")
    binp = os.environ.get("MJBX_BLENDER_BIN")
    if not (binp and Path(binp).is_file()):
        pytest.fail("a Blender is configured but MJBX_BLENDER_BIN does not name the mjbx-blender executable "
                    "(cargo build -p mjbx-blender)", pytrace=False)

    def run(*args, blend=None, check=True, timeout=900):
        r = blender_run.run_blender(args, blend=blend, blender=exe, timeout=timeout)
        if check:
            assert r.exit_code == 0, f"exit {r.returncode} timed_out={r.timed_out}\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}"
        return r
    run.version = blender_run.blender_version(exe)["version"]
    return run


@pytest.fixture(scope="session")
def mjbx_bin():
    return os.environ["MJBX_BLENDER_BIN"] if os.environ.get("MJBX_BLENDER_BIN") else None


@pytest.fixture
def apply_script():
    return str(BRIDGE / "mjbx_blender" / "apply_clip.py")


@pytest.fixture
def export_script():
    return str(BRIDGE / "mjbx_blender" / "export_clip.py")
