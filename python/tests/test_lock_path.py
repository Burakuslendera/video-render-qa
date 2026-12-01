"""The one resolver of the GPU lock folder (render_qa.lock_path): order, errors, golden vectors."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from render_qa import config, lock_path

VECTORS = json.loads((Path(__file__).parent / "data" / "lock_path_vectors.json").read_text(encoding="utf-8"))["vectors"]
WIN = sys.platform == "win32"


def user_dirs(root: Path) -> dict:
    """Point the per-user state and config folders at `root` (what the conftest does per test)."""
    return {"LOCALAPPDATA": str(root / "user" / "localappdata"),
            "XDG_STATE_HOME": str(root / "user" / "xdg_state_home"),
            "XDG_CONFIG_HOME": str(root / "user" / "xdg_config_home")}


def state_base(root: Path) -> str:
    return str(root / "user" / ("localappdata" if WIN else "xdg_state_home"))


def config_base(root: Path) -> str:
    return str(root / "user" / ("localappdata" if WIN else "xdg_config_home"))


def fill(text: str, root: Path) -> str:
    return (text.replace("{ROOT_JSON}", root.as_posix()).replace("{ROOT}", root.as_posix())
            .replace("{STATE}", Path(state_base(root)).as_posix()).replace("{CONFIG}", Path(config_base(root)).as_posix()))


def apply_vector(v: dict, root: Path, monkeypatch):
    """Set up the environment and machine config file of a vector; return the explicit argument (or None)."""
    for k, val in user_dirs(root).items():
        monkeypatch.setenv(k, val)
    monkeypatch.delenv("RENDER_QA_GPU_LOCK", raising=False)
    for k, val in v["env"].items():
        monkeypatch.setenv(k, fill(val, root))
    if v.get("machine_config") is not None:
        f = Path(config_base(root)) / "render-qa" / "machine.json"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(fill(v["machine_config"], root), encoding="utf-8")
    return fill(v["arg"], root) if v.get("arg") else None


@pytest.mark.parametrize("v", VECTORS, ids=[v["name"] for v in VECTORS])
def test_golden_vectors(v, tmp_path, monkeypatch, capsys):
    if v.get("platform") == "win32" and not WIN:
        pytest.skip("Windows-only vector")
    arg = apply_vector(v, tmp_path, monkeypatch)
    exp = v["expect"]
    if "error" in exp:
        with pytest.raises(lock_path.LockSetupError) as e:
            lock_path.resolve_gpu_lock(arg)
        assert exp["error"] in e.value.message and e.value.code == lock_path.RC_LOCK_SETUP
        assert "gpu-lock:" in capsys.readouterr().err        # printed, never silent
        return
    spec = lock_path.resolve_gpu_lock(arg)
    assert spec.source == exp["source"]
    assert str(spec.path) == str(Path(os.path.abspath(fill(exp["path"], tmp_path))))


def test_module_cli_prints_the_same_resolution(tmp_path, monkeypatch):
    monkeypatch.setenv("RENDER_QA_GPU_LOCK", str(tmp_path / "x"))
    r = subprocess.run([sys.executable, "-m", "render_qa.lock_path"], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0
    d = json.loads(r.stdout)
    assert d["source"] == "env" and Path(d["path"]) == tmp_path / "x"
    monkeypatch.setenv("RENDER_QA_GPU_LOCK", "relative")
    r = subprocess.run([sys.executable, "-m", "render_qa.lock_path"], capture_output=True, text=True, timeout=60)
    assert r.returncode == 3 and "absolute" in json.loads(r.stdout)["error"]


def test_default_folders_per_platform(tmp_path, monkeypatch):
    for k, val in user_dirs(tmp_path).items():
        monkeypatch.setenv(k, val)
    monkeypatch.setattr(lock_path, "_is_win", lambda: True)
    assert lock_path.default_lock_path() == tmp_path / "user" / "localappdata" / "render-qa" / "gpu.lock"
    assert lock_path.machine_config_path() == tmp_path / "user" / "localappdata" / "render-qa" / "machine.json"
    monkeypatch.setattr(lock_path, "_is_win", lambda: False)
    assert lock_path.default_lock_path() == tmp_path / "user" / "xdg_state_home" / "render-qa" / "gpu.lock"
    assert lock_path.machine_config_path() == tmp_path / "user" / "xdg_config_home" / "render-qa" / "machine.json"


def test_posix_defaults_without_xdg_use_the_home_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(lock_path, "_is_win", lambda: False)
    monkeypatch.delenv("XDG_STATE_HOME")
    monkeypatch.delenv("XDG_CONFIG_HOME")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    assert lock_path.default_lock_path() == tmp_path / ".local" / "state" / "render-qa" / "gpu.lock"
    assert lock_path.machine_config_path() == tmp_path / ".config" / "render-qa" / "machine.json"


def test_same_path_ignores_case_only_on_windows(tmp_path):
    a, b = tmp_path / "Lock", tmp_path / "lock"
    assert lock_path.same_path(a, b) is WIN
    assert lock_path.same_path(a, tmp_path / "x" / ".." / "Lock")


def test_nothing_is_created_by_resolving(tmp_path, monkeypatch):
    for k, val in user_dirs(tmp_path).items():
        monkeypatch.setenv(k, val)
    monkeypatch.delenv("RENDER_QA_GPU_LOCK")
    spec = lock_path.resolve_gpu_lock()
    assert spec.source == "default" and not (tmp_path / "user").exists()


def test_config_gpu_lock_dir_uses_the_resolver_not_the_toml(tmp_path, monkeypatch):
    """render-qa.toml paths.gpu_lock is not a source any more: it must agree with the resolved folder."""
    (tmp_path / "render-qa.toml").write_text('[paths]\ngpu_lock = "file-lock"\n', encoding="utf-8")
    config.load_file.cache_clear()
    with pytest.raises(lock_path.LockSetupError) as e:
        config.gpu_lock_dir()                      # env points elsewhere (conftest)
    assert e.value.code == 3 and "paths.gpu_lock" in e.value.message and "render-qa.toml" in e.value.message
    monkeypatch.setenv("RENDER_QA_GPU_LOCK", str(tmp_path / "file-lock"))   # the same folder: fine
    assert config.gpu_lock_dir() == tmp_path / "file-lock"


def test_cwd_does_not_change_the_lock_folder(tmp_path, monkeypatch):
    """The old toml lookup walked up from the current directory; the resolver must not depend on it."""
    a = tmp_path / "a"
    b = tmp_path / "b"
    a.mkdir()
    b.mkdir()
    monkeypatch.chdir(a)
    p1 = config.gpu_lock_spec()
    monkeypatch.chdir(b)
    assert config.gpu_lock_spec() == p1
