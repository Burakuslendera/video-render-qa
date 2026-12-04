"""B1 / #81: a broken render-qa.toml is one clean line and exit 3 ("not measured"), never a traceback and never a
silent fall back to defaults."""
from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

from render_qa import config

PY = sys.executable
BROKEN = "[paths\nwork_dir = 1\n"                 # a table header that is not closed


def _env():
    env = dict(os.environ, PYTHONUTF8="1")
    env.pop("RENDER_QA_GPU_LOCK", None)            # the test fixture sets it; the variable wins over the file, so the
    return env                                     # lock setting from the broken file would never be read


def _run(args):
    return subprocess.run([PY, "-m", *args], capture_output=True, encoding="utf-8", errors="replace",
                          env=_env(), timeout=120, stdin=subprocess.DEVNULL)


@pytest.fixture
def broken(tmp_path):
    (tmp_path / "render-qa.toml").write_text(BROKEN, encoding="utf-8")
    config.load_file.cache_clear()
    yield tmp_path
    config.load_file.cache_clear()


def test_loading_a_broken_file_raises_config_error_not_a_decode_error(broken):
    with pytest.raises(config.ConfigError) as e:
        config.load_file()
    assert "not valid TOML" in e.value.message and "line 1" in e.value.message
    assert "\n" not in e.value.message and e.value.code == 3


def test_a_file_that_is_not_utf8_is_a_config_error_too(tmp_path):
    (tmp_path / "render-qa.toml").write_bytes(b"[paths]\nwork_dir = \"\xff\xfe\"\n")
    config.load_file.cache_clear()
    with pytest.raises(config.ConfigError):
        config.load_file()


def test_an_unreadable_config_path_is_a_config_error(tmp_path, monkeypatch):
    (tmp_path / "render-qa.toml").mkdir()          # a folder named like the file is not found as a file: no error
    config.load_file.cache_clear()
    assert config.load_file() == {}
    d = tmp_path / "sub"
    d.mkdir()
    (d / "render-qa.toml").write_text("[paths]\n", encoding="utf-8")
    real_open = open

    def deny(p, *a, **k):
        if str(p).endswith("render-qa.toml") and "sub" in str(p):
            raise PermissionError(13, "Permission denied")
        return real_open(p, *a, **k)
    monkeypatch.setattr("builtins.open", deny)
    config.load_file.cache_clear()
    monkeypatch.setenv(config.CONFIG_ENV, str(d / "render-qa.toml"))
    with pytest.raises(config.ConfigError, match="cannot be read"):
        config.load_file()


def test_the_guard_turns_a_config_error_into_one_line_and_exit_3(capsys):
    @config.guard
    def main(argv=None):
        raise config.ConfigError("the config file x is not valid TOML")
    assert main() == 3
    err = capsys.readouterr().err
    assert err.strip() == "render-qa: the config file x is not valid TOML"


def test_the_guard_leaves_other_errors_and_results_alone():
    @config.guard
    def ok():
        return 5

    @config.guard
    def bad():
        raise ValueError("x")
    assert ok() == 5
    with pytest.raises(ValueError):
        bad()


def _args(tmp_path):
    (tmp_path / "x.png").write_bytes(b"")
    (tmp_path / "d.json").write_text("{}", encoding="utf-8")
    return {
        "gpu-run": ["render_qa.gpu_run", "--", PY, "-c", "pass"],
        "blender-run": ["render_qa.blender_run", "--blender", "no-such-blender", "--", "-P", "a.py"],
        "machine-idle": ["render_qa.machine"],
        "seek-parity": ["render_qa.seek_parity"],
        "color-check": ["render_qa.color_check", str(tmp_path / "x.png")],
        "head-angle-error": ["render_qa.head_angle", "--dump", str(tmp_path / "d.json")],
    }


@pytest.mark.parametrize("tool", ["gpu-run", "blender-run", "machine-idle", "seek-parity", "color-check",
                                  "head-angle-error"])
def test_tools_report_a_broken_config_as_one_line_and_exit_3(broken, tool):
    r = _run(_args(broken)[tool])
    assert r.returncode == 3, (r.returncode, r.stdout[-300:], r.stderr[-500:])
    assert "Traceback" not in r.stderr and "TOMLDecodeError" not in r.stderr
    lines = [ln for ln in r.stderr.splitlines() if ln.strip()]
    assert len(lines) == 1 and "not valid TOML" in lines[0], r.stderr


def test_resource_sampler_with_a_broken_config_measures_nothing_and_is_never_pass(broken):
    r = _run(["render_qa.resource_sampler", "-d", str(broken / "out"), "--", PY, "-c", "pass"])
    out = r.stdout + r.stderr
    assert r.returncode == 3, out[-500:]                       # not measured (exit 3), never 0
    assert "Traceback" not in out and "not valid TOML" in out
    assert not (broken / "out" / "measurement.json").exists()  # no result file that could read as a pass


def _scripts():
    import tomllib
    from pathlib import Path
    data = tomllib.loads((Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8"))
    return sorted((name, target.split(":")[0]) for name, target in data["project"]["scripts"].items())


@pytest.mark.parametrize("name,module", _scripts())
def test_every_console_script_main_is_guarded(name, module):
    import importlib
    main = importlib.import_module(module).main
    assert hasattr(main, "__wrapped__"), f"{name}: main is not wrapped in config.guard"


@pytest.mark.parametrize("name,module", _scripts())
def test_every_console_script_exits_3_on_a_broken_config_even_with_the_lock_variable_set(broken, name, module):
    """The file is read for every tool, also when a setting that would come from it is overridden elsewhere."""
    env = dict(_env(), RENDER_QA_GPU_LOCK=str(broken / "lock"))
    r = subprocess.run([PY, "-m", module], capture_output=True, encoding="utf-8", errors="replace", env=env,
                       timeout=120, stdin=subprocess.DEVNULL)
    assert r.returncode == 3, (name, r.returncode, r.stderr[-300:])
    lines = [ln for ln in r.stderr.splitlines() if ln.strip()]
    assert len(lines) == 1 and "not valid TOML" in lines[0], r.stderr
