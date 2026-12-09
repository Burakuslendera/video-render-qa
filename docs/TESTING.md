# Testing

Three Python projects live in this repository and each has its own pytest suite:

| Suite | Directory | Python | Runtime dependencies | Dev group |
|---|---|---|---|---|
| render-qa | `python/` | >= 3.13 | numpy >= 2.5.5, pillow >= 13.0.0, psutil >= 7.2.2, scipy >= 1.18.1 | pytest >= 9.2.0, hypothesis >= 6.152.0 |
| physanim | `modules/physanim/` | >= 3.11 | numpy >= 2.0, mujoco >= 4.0 | pytest >= 9.2.0, hypothesis >= 6.152.0 |
| motion-archive | `modules/motion_archive/` | >= 3.13 | numpy >= 2.5.5, `render_qa` (path dependency; needs psutil) | pytest >= 9.2.0, psutil >= 7.2.2 |

Both suites can run in one interpreter: Python 3.13 satisfies both ranges, and
the union of the dependencies above is small. One environment is the default
for every reported result: the shared dev venv below, built from the lock
files. The per-project `uv sync --locked` venvs in the READMEs are a convenience for
working on one project; do not mix their results with the shared venv's.

## Which environment runs what

| Environment | render-qa suite | physanim suite | Notes |
|---|---|---|---|
| Shared dev venv (Python 3.13, all dependencies above) | yes | yes | Default; see "Shared dev venv" below. |
| Any Python 3.13 venv with `uv sync --locked` in `python/` | yes | no | No mujoco installed. |
| Any Python >= 3.11 venv with `uv sync --locked` in `modules/physanim/` | no | yes | render-qa needs >= 3.13 and scipy. |
| A venv that only has numpy and mujoco (no scipy, no pytest) | no | no | Cannot run any test: `pytest` and `scipy` are missing. Do not use it to report test results. |
| A venv on Python < 3.13 | no | yes | render-qa refuses to install (`requires-python >= 3.13`). |

A test result is only comparable to another one when the interpreter and the
resolved package versions are the same. State both when reporting a result
(`python -VV` and `pip list`).

## One command for the three suites

From the repository root, with the shared dev venv's interpreter in `$PY`:

```sh
( cd python && "$PY" -I -m pytest -q ) && ( cd modules/physanim && "$PY" -I -m pytest -q ) && \
  ( cd modules/motion_archive && "$PY" -I -m pytest -q )
```

The Rust workspace `modules/mjbx` has its own tests (`cargo test`, and the pytest suites under
`modules/mjbx/blender/tests` that need Blender; the plain pytest suite `modules/mjbx/tools/tests` needs no Blender); see [../modules/mjbx/README.md](../modules/mjbx/README.md).

Each project sets `pythonpath` in its pytest configuration (`["src"]`; motion-archive also adds
`../../python/src`), so the
tests import the sources of the checkout they run from. This avoids an
editable install that would silently point at some other worktree. The
render-qa `tests/conftest.py` also exports `PYTHONPATH` so that child
processes started by the tests (`python -m render_qa...`) import the same
sources; without it five process-kill tests fail with `No module named
'render_qa'` in an environment that has no project install.

Expect the render-qa suite to take several minutes on a loaded machine (the
process-kill and lock tests wait on real child processes); the physanim suite
takes well under a minute.

**Report the skip count.** Add `-rs` and quote the final line of every run
(`N passed, M skipped, K deselected`) together with the reason of each skip. A
physanim run in a venv without mujoco skips most of its tests and still ends
green; a green run with unexpected skips is not a result. In the shared dev venv
the only expected skips are the Blender round trip when no Blender is
configured. If a run was meant to include mujoco, state the skip count and
treat any "MuJoCo is not installed" skip as a failed setup.

**The `slow` marker.** Tests that read the real machine (the whole Windows
process table, 8-30 s) carry `@pytest.mark.slow` and are deselected by default
(`addopts = "-m 'not slow'"` in `python/pyproject.toml`; the summary line shows
them as deselected). Run them with `pytest -m slow`. Unit tests of `machine-idle`
use the `fake_process_table` fixture (`python/tests/conftest.py`) instead.

## Shared dev venv

Build it from the lock files, so it cannot drift from what the projects were
tested with. The interpreter and the venv location are examples; use a path
without spaces or non-ASCII characters. `$VENV` is the venv folder, `$TMP` any scratch folder.

Windows (Git Bash; the loop is a POSIX shell loop and does not run in PowerShell. The interpreter lives in
`Scripts/`):

```sh
uv venv "$VENV" --python 3.13
for d in python modules/physanim; do
  ( cd "$d" && uv export --frozen --no-emit-project --no-hashes --group dev \
      --format requirements-txt -o "$TMP/req-$(basename "$d").txt" )
done
uv pip sync -p "$VENV/Scripts/python" "$TMP/req-python.txt" "$TMP/req-physanim.txt"
```

Linux and macOS (cloud runs, test VMs): the same commands with the interpreter in
`bin/`:

```sh
uv venv "$VENV" --python 3.13
for d in python modules/physanim; do
  ( cd "$d" && uv export --frozen --no-emit-project --no-hashes --group dev \
      --format requirements-txt -o "$TMP/req-$(basename "$d").txt" )
done
uv pip sync -p "$VENV/bin/python" "$TMP/req-python.txt" "$TMP/req-physanim.txt"
( cd python && "$VENV/bin/python" -I -m pytest -q -rs ) && ( cd modules/physanim && "$VENV/bin/python" -I -m pytest -q -rs )
```

`uv pip sync` installs exactly the pinned versions and **removes anything else**: always run
it into a new `$VENV`, never over an existing shared venv that holds extra wheels (for example a
locally built `mjbx`); install such wheels afterwards, on purpose. The result is the lock files' union (render-qa, physanim and their dev groups;
motion-archive needs nothing beyond that). Check it: `uv pip freeze -p
"$VENV/Scripts/python"` must list exactly the `==` pins of the two exports
(numpy, scipy, pillow, psutil, mujoco, pytest, hypothesis and their
dependencies). The Windows recipe was checked against the dev venv in use here: the lists are
identical. The Linux recipe has not been run in a test VM yet.

Do not install `render-qa` or `physanim` into the shared venv; the `src`
path handles imports. Do not add packages by hand with `uv pip install
"pkg>=x"`: change the project's `pyproject.toml`, run `uv lock`, and rebuild.

## Lock files

- `python/uv.lock` pins render-qa and its dev group.
- `modules/physanim/uv.lock` pins physanim and its dev group.
- `modules/motion_archive/uv.lock` pins the motion archive; it depends on `python/` (`render-qa`), so a
  version bump there changes this lock too.
- After changing dependencies, a dev group or the version in a `pyproject.toml` (or the version of a
  path dependency such as `render-qa`), run
  `uv lock` in each affected directory and commit the lock files with the change.
  Use `uv sync --locked` (never a bare `uv sync`) to reproduce an environment, so a lock that has drifted
  fails loudly instead of being rewritten and leaving the tree dirty.
- To reproduce a locked environment for one project: `uv sync --locked` in its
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
