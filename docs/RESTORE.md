# Restore: set up the engine on a fresh machine

Goal: rebuild the engine side of the working setup from the repository alone, after a wiped machine or on a second one.
The studio side (scenes, theme, assets, browser provisioning) has its own guide in the studio repository; this page
covers the engine and the tools it shares with the studio. Paths below are placeholders: `<repos-root>` is the folder
that holds the clones and `<tools-root>` the folder that holds shared tools. Both must be **ASCII-only** (see "Machine").

Rules that govern rendering are in [REMOTION_RENDER_RULES.md](REMOTION_RENDER_RULES.md); how to run the tests is in
[TESTING.md](TESTING.md); settings are in [CONFIG.md](CONFIG.md).

## Machine

- Windows 11 (the tools also run on Linux and macOS, except the Windows job object and the Windows-only tests, which skip with a reason).
- Repositories and tools under ASCII-only paths. PowerShell 5.1 could not write under a path with a non-ASCII letter; use PowerShell 7 and UTF-8 output.
- Required programs: git, `gh`, **git-lfs** (the motion archive's sync tests need it; the private studio repository stores its large media through git LFS, so install it before the first clone there), Node, npm, Python and uv, ffmpeg, Rust (only for `modules/mjbx`).
- Blender is needed only for the Blender tests and renders; see "3D and Blender" below.

## Tool versions

Record the exact build; a different build can change pixels or behaviour. The last column prints the version.
Values recorded on 5 December 2026:

| Tool | Version in use | Needed for | Command that prints it |
| --- | --- | --- | --- |
| Node | 26.12.1 (the engine accepts >= 20) | leak-guard, `npm test` | `node --version` |
| npm | 11.20.0 | studio and kit installs | `npm --version` |
| Python | 3.13 (uv-managed, 3.13.18) | `python/`, `modules/motion_archive` | `uv --directory python run python --version` |
| uv | 0.13.10 (pinned in the workflows) | environments from the lock files | `uv --version` |
| ffmpeg | N-125365-g9a01c1cb6a-20260630 (a nightly build) | every tool that decodes or encodes video | `ffmpeg -version` |
| Rust | 1.97.1 (the workspace needs >= 1.88) | `modules/mjbx` | `rustc --version` |
| git / git-lfs / gh | 2.55.0 / 3.7.1 / 2.92.0 | clone, hooks, archive sync tests, pull requests | `git --version`, `git lfs version`, `gh --version` |
| PowerShell | 7.7.0 | scripts on Windows | `pwsh --version` |

The ffmpeg program is found through `RENDER_QA_FFMPEG`, then `paths.ffmpeg` in the config file, then `PATH`
(see [CONFIG.md](CONFIG.md)). Record the build line next to every set of frame hashes: an ffmpeg encode depends on the build.

## Clone and hooks

```sh
cd <repos-root>
git clone <engine repository URL> video-render-qa
cd video-render-qa
git config core.hooksPath .githooks      # leak-guard and the external-code guard; never bypass them
npm run doctor                           # fails if the hooks path or the noreply identity of this clone is wrong
```

Clone the studio repository next to it (`<repos-root>/channel-studio`) when you work on both: the studio resolves the
engine as its sibling folder. The leak-guard needs two private inputs that are not in any repository
(`$LEAK_GUARD_PATTERNS` or `~/.config/leak-guard/patterns.txt`, and the purged-SHA list); without the pattern file
every mode refuses to run (only `ci --no-private-patterns` runs without it, and says so). See the leak-guard section of the [README](../README.md).

## Install

Run these from the repository root. They work unchanged in PowerShell 7 and in Git Bash and leave the shell in the root folder
(`uv --directory` and `cargo --manifest-path` do not change the session's folder):

```sh
uv --directory python sync --locked                                    # measurement tools and gpu-run
uv --directory modules/physanim sync --locked                          # needs MuJoCo; Blender only for blender/
uv --directory modules/motion_archive sync --locked                    # needs git and git-lfs for the sync tests
cargo build --manifest-path modules/mjbx/Cargo.toml -p mjbx-cli -p mjbx-blender   # see modules/mjbx/README.md
npm test                                                               # leak-guard tests
```

The Remotion kit (`modules/remotion-kit`) has its own lock file and test command; its steps are in the kit's README
once that module is present.

## Environment variables

| Variable | Meaning | Set by |
| --- | --- | --- |
| `RENDER_QA_FFMPEG` | ffmpeg program | you (optional) |
| `RENDER_QA_GPU_LOCK` | GPU lock folder; opt-in, no lock without it | you (optional) |
| `RENDER_QA_JOB` | job marker of one `gpu-run` | **`gpu-run` only, never by hand** |
| `RENDER_QA_BLENDER` | Blender executable | you (optional) |
| `RENDER_QA_REMOTION_PROJECT`, `RENDER_QA_WORK_DIR`, `RENDER_QA_NPX`, `RENDER_QA_CHROMIUM_FLAGS` | see [CONFIG.md](CONFIG.md) | you (optional) |
| `MJBX_BLENDER_BIN` | Blender for the mjbx tests, see `modules/mjbx/README.md` | you (optional) |
| `EXTERNAL_CODE_GUARD_PYTHON` | interpreter for the external-code guard in the pre-commit hook | you (optional) |

A browser for Remotion lives outside every `node_modules` folder (an install deletes `node_modules`), at a path under
`<tools-root>`, and is passed to a render with the explicit browser-executable flag. Which build, its hash and how it is
provisioned is recorded in the studio guide; the rendering rules that depend on it are in
[REMOTION_RENDER_RULES.md](REMOTION_RENDER_RULES.md).

## Verify

1. `npm test` passes (leak-guard).
2. The three Python suites pass in one interpreter and one lock-file environment (the command is in [TESTING.md](TESTING.md)); quote the final line with the skip count (`-rs`). The render-qa suite waits on real child processes: several minutes on an idle machine, over two hours measured on a heavily loaded one.
3. `uv --directory python run --locked gpu-run --help` prints the usage line (the tools are installed in the `python/` project, so a bare `uv run gpu-run` from the repository root cannot find them).
4. `uv --directory python run --locked gpu-run -- uv run python -c "import os; print(os.environ['RENDER_QA_JOB'])"` prints a 12-digit hexadecimal id (the job marker) and a run without a lock says so on one calm line.
5. The external-code guard passes: `python -I modules/mjbx/tools/external_code_guard.py`.

## 3D and Blender

Needed only for the Blender tests, the insert renders and the real-physics segment chain; without Blender those tests skip
with a reason and the committed fixtures keep the rest of the 3D tests runnable.

- **Blender build.** Use one pinned build and record it with its hash; do not use a self-updating install. The inserts
  committed so far were rendered with Blender 5.3.0 (build date 2026-11-10, hash `02f0899d78e3`), written into each
  `insert.json`; `insert-check --expect-blender 5.3.0` warns on a different build. That 5.3.0 is the local Steam
  install, which updates itself: no build was pinned or downloaded (not approved), so the inserts are not tied to a
  recorded build. The sha256 of the binary used was `6670c69fbb562c0fd1fae1e35f5413a90781cdf7d44af151ee4c9c3b82a38174`. Which build becomes the pinned one
  (the 5.2.4 LTS was the tested candidate) is not decided in the repository yet. Point `RENDER_QA_BLENDER` (or
  `blender-run --blender`) at it. Do not download a build as part of the tests.
- **Chain tools.** `cargo build -p mjbx-cli -p mjbx-blender` (see `modules/mjbx/README.md`), `MJBX_BLENDER_BIN`, and the
  physanim environment (`uv sync --locked` in `modules/physanim`).
- **Regenerate a segment.** `modules/remotion-kit/tools/regenerate_segment.py` runs the whole chain (cut, `import-rec`,
  `dump-rig`, `apply_clip.py`, scene probe, `mjbx check`, `export-gltf`, forward-kinematics JSON, optionally the insert
  render); each segment's `PROVENANCE.md` has the exact commands. The recordings come from a studio run that is not in
  the repositories and was made from a dirty source tree, so a segment is regenerated from its committed cut.
- **Browser and python tools for the QA.** `KIT_BROWSER_EXECUTABLE` (a chrome-headless-shell for Remotion) enables the
  kit's browser tests; the 3D QA tests also need a python with `render_qa` (`RENDER_QA_PYTHON`, or `python/.venv`) and
  ffmpeg on PATH.
- **Demo.** `node modules/remotion-kit/tools/render-bridge-demo.mjs --out DIR` (outside the repository).

## Not in the repositories

Planning notes, personal records and the private pattern files of the leak-guard live outside both repositories. A
restore of those is a separate copy from a backup.
