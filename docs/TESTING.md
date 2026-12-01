# Testing

Three Python projects live in this repository and each has its own pytest suite:

| Suite | Directory | Python | Runtime dependencies | Dev group |
|---|---|---|---|---|
| render-qa | `python/` | >= 3.13 | numpy >= 2.5.5, pillow >= 13.0.0, psutil >= 7.2.2, scipy >= 1.18.1 | pytest >= 9.2.0, hypothesis >= 6.152.0 |
| physanim | `modules/physanim/` | >= 3.11 | numpy >= 2.0, mujoco >= 4.0 | pytest >= 9.2.0, hypothesis >= 6.152.0 |
| motion-archive | `modules/motion_archive/` | >= 3.13 | numpy >= 2.5.5, `render_qa` (path dependency; needs psutil) | pytest >= 9.2.0, psutil >= 7.2.2 |

Both suites can run in one interpreter: Python 3.13 satisfies both ranges, and
the union of the dependencies above is small. A single shared environment is
the documented default.

## Which environment runs what

| Environment | render-qa suite | physanim suite | Notes |
|---|---|---|---|
| Shared dev venv (Python 3.13, all dependencies above) | yes | yes | Default; see "Shared dev venv" below. |
| Any Python 3.13 venv with `uv sync` in `python/` | yes | no | No mujoco installed. |
| Any Python >= 3.11 venv with `uv sync` in `modules/physanim/` | no | yes | render-qa needs >= 3.13 and scipy. |
| A venv that only has numpy and mujoco (no scipy, no pytest) | no | no | Cannot run any test: `pytest` and `scipy` are missing. Do not use it to report test results. |
| A venv on Python < 3.13 | no | yes | render-qa refuses to install (`requires-python >= 3.13`). |

A test result is only comparable to another one when the interpreter and the
resolved package versions are the same. State both when reporting a result
(`python -VV` and `pip list`).

## One command for both suites

From the repository root, with the shared dev venv's interpreter in `$PY`:

```sh
( cd python && "$PY" -I -m pytest -q ) && ( cd modules/physanim && "$PY" -I -m pytest -q )
```

Each project sets `pythonpath = ["src"]` in its pytest configuration, so the
tests import the sources of the checkout they run from. This avoids an
editable install that would silently point at some other worktree. The
render-qa `tests/conftest.py` also exports `PYTHONPATH` so that child
processes started by the tests (`python -m render_qa...`) import the same
sources; without it five process-kill tests fail with `No module named
'render_qa'` in an environment that has no project install.

Expect the render-qa suite to take several minutes on a loaded machine (the
process-kill and lock tests wait on real child processes); the physanim suite
takes well under a minute.

## Shared dev venv

Create it once per machine (the interpreter and the venv location are
examples; use a path without spaces or non-ASCII characters):

```sh
uv venv "$VENV" --python 3.13
```

Then install the runtime and dev packages (no project install):

```sh
uv pip install -p "$VENV/Scripts/python" \
  "numpy>=2.5.5" "pillow>=13.0.0" "psutil>=7.2.2" "scipy>=1.18.1" \
  "mujoco>=4.0" "pytest>=9.2.0" "hypothesis>=6.152.0"
```

Do not install `render-qa` or `physanim` into the shared venv; the `src`
path handles imports.

## Lock files

- `python/uv.lock` pins render-qa and its dev group.
- `modules/physanim/uv.lock` pins physanim and its dev group.
- After changing dependencies or a dev group in either `pyproject.toml`, run
  `uv lock` in that directory and commit the lock file with the change.
- To reproduce a locked environment for one project: `uv sync` in its
  directory (this creates `.venv` there, which is git-ignored).

## Optional tools and skipped tests

- ffmpeg and ffprobe on `PATH`: tests marked `needs_ffmpeg` are skipped
  without them.
- Blender: `modules/physanim/tests/test_blender_roundtrip.py` is skipped unless
  `RENDER_QA_BLENDER` (or the older `PHYSANIM_BLENDER`) points at a Blender
  executable, or `blender` is on `PATH`. A variable that is set but wrong, or a
  missing `render_qa` launcher while one is set, makes the tests fail, not skip.
  Blender is started through `blender-run` and needs no GPU.
- No test touches a real GPU lock: the render-qa fixtures redirect lock and
  config paths into a temporary directory.
