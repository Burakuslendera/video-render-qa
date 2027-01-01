# video-render-qa

Render engine helpers and quality-assurance tooling for code-generated video, plus a self-contained
physics-animation module.

It is the shared base layer: project repositories depend on it for rendering and checks,
and keep their own scenes and style definitions.

## Engines

| Engine | Role | Covered here |
| --- | --- | --- |
| [Remotion](https://www.remotion.dev/) + [Three.js](https://threejs.org/) | 2D/3D compositions rendered in headless Chromium | seek/still parity, frame hashes, resource sampling, GPU flags |
| [Manim CE](https://www.manim.community/) | mathematical animation | frame hashes, resource sampling, machine-idle render detection |
| [Blender](https://www.blender.org/) (EEVEE / Cycles) | 3D rendering and character animation | resource sampling (Blender 5.3 log format), rig and clip scripts in `modules/physanim` |
| [MuJoCo](https://github.com/google-deepmind/mujoco) (Google DeepMind, Apache-2.0) | rigid-body physics for character motion; not a renderer | `modules/physanim`: clip format, kinematics round trip, feasibility metrics |

## Scope

Available now:

- **Measurement tools** (`python/`, package `render-qa`): `frame-hash` (per-frame pixel md5, two-run
  compare), `seek-parity`, `resource-sampler`, `audio-sync`, `color-check`, `cut-jump`, `flicker-scan`, `grid-shimmer`, `grid-lineprof`, `frame-diff`,
  `head-angle-error`, `summary`, `machine-idle`, plus `mask-diff` and `insert-check` (3D inserts), `final-mux`
  (final-deliverable mux gates) and `blender-run` (headless Blender with a timeout). See [python/README.md](python/README.md).
- **GPU lock (opt-in, off by default)**: when a lock folder is set, one GPU job at a time across agents and
  checkouts, with process-tree tracking; `gpu-run` runs any command (for example a Blender or Remotion render)
  while holding it. With no setting `gpu-run` runs the command unlocked.
- **Pipeline runner**: `pipeline-run` runs a TOML list of stages with an opt-in provenance-keyed cache (`--cache`), `--resume`, the opt-in GPU
  lock for GPU stages, atomic outputs and one result table. See [docs/PIPELINE.md](docs/PIPELINE.md).
- **Physics-based animation** ([modules/physanim](modules/physanim/README.md)): a clip format for MuJoCo
  joint coordinates, Blender scripts that build a rig from a MuJoCo model and move clips in and out of
  Blender, a round-trip verifier, and feasibility metrics (torque ratio, stance force, air residuals, centre
  of pressure, floating feet, self-penetration). Standalone: its own `pyproject.toml`, no dependency on the
  rest of this repository.
- **mjbx** ([modules/mjbx](modules/mjbx/README.md)): a Rust workspace (`mjbx-core`, `mjbx-io`, `mjbx-sample`,
  `mjbx-blender`, `mjbx-py`) plus the Blender glue in `modules/mjbx/blender/mjbx_blender`. It reads
  `physanim-clip` rev 1 and rev 2 files and writes rev 2 only (`mjbx upgrade` converts rev 1), samples sparse keys to the 600 Hz `Reference600` grid, transfers clips
  between MuJoCo and Blender (dense by default, opt-in adaptive key reduction, glTF preview), and checks the result
  with gates (`mjbx check`, the `DT`, `AT`, `QA` gate families). Commands: `mjbx` and `mjbx-blender`. The
  physanim Blender scripts delegate to it.
- **Motion archive** ([modules/motion_archive](modules/motion_archive/README.md)): an append-only, content-addressed
  archive of motion clips with an event catalog that merges safely across clones, lint for every line and text
  object, `verify` gates, git-LFS handling, and human confirmation (terminal or user-chosen log file) for every
  recorded decision. Nothing in the archive is ever selected automatically.
- **Remotion component kit** ([modules/remotion-kit](modules/remotion-kit/README.md)): neutral 2D/2.5D Remotion
  plumbing (no ready-made scene objects; the macOS cursor is the one object), motion instances, camera paths, strict theme schema, per-frame layout/style guards, creative-direction
  helpers, and a bundler-integrated determinism/style lint. It also holds:
  - **`ShaderBackdrop`**: a full-frame procedural background drawn by a WebGL 1 fragment shader, with six modes
    (`plaster`, `grid`, `topo`, `linen`, `glass`, `risograph`), a recipe schema v1 (`schemaVersion: 1`), split clocks
    (`motion.textureSpeed` / `motion.lightSpeed`), an optional CRT block, risograph fluid motion, plaster that defaults to
    the marmorino look, and `film.grain.source` (`'engine'` by default: the kit `ScreenGrain` is the only grain). Each frame
    is a pure function of (recipe, frame, fps, size); reference and measurements:
    [modules/remotion-kit/README.md](modules/remotion-kit/README.md#shader-backdrop) and
    [modules/remotion-kit/docs/SHADER_BACKDROP.md](modules/remotion-kit/docs/SHADER_BACKDROP.md).
  - **3D inserts**: `Insert3D` places Blender clips with alpha frame by frame, checked by `insert-check` and
    `mask-diff`; `MjbxBody` poses a glTF body by frame number inside a `Stage`: [modules/remotion-kit/docs/3D_INSERTS.md](modules/remotion-kit/docs/3D_INSERTS.md).
- **Creative direction & anti-slop workflow** ([docs/CREATIVE_DIRECTOR.md](docs/CREATIVE_DIRECTOR.md), agent skill
  [skills/creative-director/SKILL.md](skills/creative-director/SKILL.md), entry point for any agent:
  [AGENTS.md](AGENTS.md)): an agent that takes the kit sets up the QA plumbing itself (lint preset left alone,
  `intended-events.json` written with `toIntendedEvents`, `flicker-scan` and `screen-gates` run with `--intended`)
  and is told never to use style escapes (guard `allow`, `data-*-exempt`, `lint-allow`, `disableLintRules`, preset
  `off`), plus a 5-step creative loop and an anti-slop rubric.
- **Screen content gates and provenance**: `screen-gates` (S01, S02, S03, S05, S07 on rendered frames and a camera dump) and
  `provenance` (`record` / `check` of `run.json`), see [python/README.md](python/README.md).
- **leak-guard**: keeps private material out of the repository and its history (see below).
- **External-code guard**: permanent rules for any code taken from other projects (no socket or server, no code
  execution, `blender -b` only), enforced by `modules/mjbx/tools/external_code_guard.py` in the pre-commit hook and CI;
  see [docs/EXTERNAL_CODE.md](docs/EXTERNAL_CODE.md).

Planned (see [docs/PLAN.md](docs/PLAN.md)):

- **Render wrapper**: one command that applies the correct GPU flags and records the adapter that actually
  rendered.
- **Pre-render checks**: GPU selection, browser executable, tone mapping, shadow-caster whitelist, pixel
  snapping of UI overlays.
- **Determinism suite**: render the same composition twice / the same frame three times and compare
  (`framemd5` for Remotion and Manim; thresholded PSNR for Blender, since EEVEE/Cycles are not always
  bit-exact).
- **Golden-frame regression**: compare a new render against approved frames with per-scene thresholds kept
  in a metadata file.
- **GPU parity**: hardware vs. software rendering comparison.
- **Style library mechanism**: a schema, loader and validator for style definitions. The styles themselves
  live in project repositories.
- **physanim**: feasibility optimizer and tracker gate.

The shipped parts and their status are in [docs/PLAN.md](docs/PLAN.md), section Status; the planned parts
above have no status there yet.

## Status

Milestone 1 (import of the measurement tools) is done; the physanim module (milestone 1b) holds the stable
parts of the physics-animation work, and mjbx, the motion archive, the pipeline runner, the shared gate-result
format, and the Remotion component kit (with `ShaderBackdrop` and the 3D inserts) have been added since. Milestones 2-6 of the plan are not started. See [docs/PLAN.md](docs/PLAN.md),
[docs/IMPORT_NOTES.md](docs/IMPORT_NOTES.md) and [docs/PRIVACY.md](docs/PRIVACY.md).

## Setup

```sh
git config core.hooksPath .githooks   # enables leak-guard
npm run doctor                        # checks hooks path and noreply identity of this clone
(cd python && uv sync --locked)                # measurement tools and gpu-run (Python 3.13)
(cd modules/physanim && uv sync --locked)      # physics-animation module (needs MuJoCo; Blender for blender/)
(cd modules/motion_archive && uv sync --locked) # motion archive (Python 3.13; git and git-lfs for sync tests)
(cd modules/mjbx && cargo build -p mjbx-cli -p mjbx-blender)  # mjbx and mjbx-blender (Rust >= 1.88; see modules/mjbx/README.md)
npm test                              # leak-guard tests (Node >= 20)
npm run test:kit                      # remotion-kit: npm ci, then kit lint, typecheck and tests
npm --prefix modules/remotion-kit run build   # kit dist/ (ESM + d.ts)
```

The kit tests that drive a real browser (`*.browser.test.ts`, the end-to-end render test) are skipped, with a stated reason,
unless `KIT_BROWSER_EXECUTABLE` points to a Chrome headless shell (`npx remotion browser ensure` downloads one). The tests that
call the `render_qa` tools need `python/.venv` (`uv sync --locked`) and ffmpeg.

The pre-commit hook also runs the external-code guard with any Python >= 3.9 (set `EXTERNAL_CODE_GUARD_PYTHON` to
pick one); a commit is blocked when no interpreter is found.

Rendering rules for Remotion scenes (serial native-1080p profile, process and determinism rules, how to measure):
[docs/REMOTION_RENDER_RULES.md](docs/REMOTION_RENDER_RULES.md). Long canvas films drawn without
Remotion: [docs/CANVAS_RENDER_RULES.md](docs/CANVAS_RENDER_RULES.md). Setting up a fresh machine: [docs/RESTORE.md](docs/RESTORE.md).

Measurement tools: [python/README.md](python/README.md). Remotion component kit:
[modules/remotion-kit/README.md](modules/remotion-kit/README.md). Creative direction:
[docs/CREATIVE_DIRECTOR.md](docs/CREATIVE_DIRECTOR.md) and [skills/creative-director/SKILL.md](skills/creative-director/SKILL.md).
Physics animation: [modules/physanim/README.md](modules/physanim/README.md). MuJoCo-Blender transfer:
[modules/mjbx/README.md](modules/mjbx/README.md). Configuration: [docs/CONFIG.md](docs/CONFIG.md). Running the tests: [docs/TESTING.md](docs/TESTING.md).

## Rendering notes

- **GL backend.** The pinned profile for Remotion renders is `--gl=angle` (on Windows Direct3D 11) with
  `{"force_high_performance_gpu":true}`; the browser's own adapter report decides what drew, and frames differ between
  backends, so compare only runs that use the same `--gl` value and flags ([docs/REMOTION_RENDER_RULES.md](docs/REMOTION_RENDER_RULES.md),
  section 3.2; [docs/CONFIG.md](docs/CONFIG.md)). Keep one backend per video.
- **Determinism.** Rules for byte-identical frames (no dependence on the start frame, no time or random sources, no
  per-frame composited layers) are in [docs/REMOTION_RENDER_RULES.md](docs/REMOTION_RENDER_RULES.md), section 4, and enforced
  by the kit lint and its browser tests. `ShaderBackdrop` frames are checked as byte-identical across reruns and start
  frames, per mode, in `modules/remotion-kit/test/backdrop.browser.test.ts`.
- **Shader compile time.** The first frame of a tab compiles the mode's shader inside the browser. Under `angle` on Direct3D 11
  plaster takes about 3-11 s depending on its look (the default marmorino is the faster one) and risograph up to about 35 s
  (sand flow with fluid motion, on the measuring laptop), so raise the Remotion timeout for scenes that use them (the kit advice is 120 s, for example
  `--timeout=120000`), or render them with `--gl=vulkan`. The component warns in the console in that case; numbers per
  mode and backend are in [modules/remotion-kit/docs/SHADER_BACKDROP.md](modules/remotion-kit/docs/SHADER_BACKDROP.md).

## Continuous integration

Workflows in `.github/workflows/`; all are path-filtered except `external-code-guard` and `leak-guard`, which run on every
pull request and every push to main:

| Workflow | What it runs |
| --- | --- |
| `render-qa` | the full `python/` pytest suite on Python 3.13 (locked environment, ffmpeg installed), on Linux and Windows |
| `physanim` | the `modules/physanim` tests on Python 3.11 (locked environment) |
| `remotion-kit` | job `kit` (build, lint, typecheck, tests; no browser) and job `browser` (all kit tests with a downloaded Chrome headless shell; optional, a failure does not turn the workflow red) |
| `external-code-guard` | the external-code guard and its tests ([docs/EXTERNAL_CODE.md](docs/EXTERNAL_CODE.md)) |
| `leak-guard` | `leak-guard.mjs ci` over the commits of the PR or push, and the leak-guard tests (see [leak-guard](#leak-guard)) |

The `modules/motion_archive` tests, the mjbx Rust tests and the Blender-dependent suites
have no workflow; run them locally
([docs/TESTING.md](docs/TESTING.md)).

## leak-guard

`tools/leak-guard/leak-guard.mjs` keeps private material out of the repository and its history. Enable the
hooks once per clone (`git config core.hooksPath .githooks`):

- `pre-commit` / `commit-msg`: staged files and the commit message.
- `pre-push`: every commit about to be pushed (for a new branch: every commit not yet on a remote ref).
  Blocks when the author or committer e-mail is not a noreply address, when the message or the added diff
  lines break the text rules, or when the commit SHA is on the purged list.

```sh
node tools/leak-guard/leak-guard.mjs audit            # all local branches and tags
node tools/leak-guard/leak-guard.mjs audit --remote   # plus: purged SHAs must return 404 on GitHub (needs gh)
```

`audit` applies the same per-commit checks to every commit reachable from any local branch or tag, and
reports purged SHAs that are still reachable locally. Refs under `backup/` are not scanned and are listed
separately as local-only. With `--remote`, each purged SHA of this repo is requested through the GitHub API
and must not be served (404; an unknown abbreviated SHA gets a 422 "No commit found", also accepted). Output names the commit, file, line and rule, never the matched text.

When every failing commit is already reachable from `refs/remotes/*`, `audit` says so and names them: a local
fix cannot remove them, only a history rewrite and a force-push can (recovery steps: #208).

### Clone check (`doctor`)

The hooks only run in a clone whose `core.hooksPath` points at `.githooks`; a clone without it runs no hook at all.
`doctor` checks that outside the hooks, so it also works in a clone that is set up wrongly:

```sh
npm run doctor     # or: node tools/leak-guard/leak-guard.mjs doctor
```

It fails (exit 1, one line per problem) when `core.hooksPath` is unset or does not resolve to this repository's
`.githooks` folder, when one of the hook files (`pre-commit`, `commit-msg`, `pre-push`) is missing (or, outside
Windows, not executable), or when the effective author or committer identity (`git var GIT_AUTHOR_IDENT` /
`GIT_COMMITTER_IDENT`, so config and `GIT_*` variables both count) is not a GitHub noreply address. Run it from
setup and preflight scripts; it is not part of `npm test`, because CI runners have no hooks path. It does not need the
private pattern file.

### CI (`ci`)

`ci` runs the `pre-push` per-commit checks over one range, after the push. It detects; it does not prevent, so the
hooks stay the first line:

```sh
node tools/leak-guard/leak-guard.mjs ci --base <sha|zero> --head <sha> [--no-private-patterns]
```

- `--base` present in the clone: `base..head`, also when `base` is not an ancestor of `head` (a force-push: the
  commits of `head` that are not reachable from the old tip).
- `--base` zero, empty or `zero` (a new branch), or a `base` that is not in the clone (a force-push whose old tip was
  not fetched): the full history of `head`. No remote-tracking ref is excluded: another branch may hold commits that
  no CI run checked (a branch pushed without a pull request), and in a CI clone the pushed branch is itself a
  remote-tracking ref, so the plain `--not --remotes` rule of `pre-push` would check nothing.
- A shallow clone fails, because a missing base would silently shrink the range: check out with `fetch-depth: 0`.
- An unknown `--head` fails. Every run prints the range rule it used and the number of commits checked.
- The private pattern file is required as in every other mode. `--no-private-patterns` (or
  `LEAK_GUARD_NO_PRIVATE_PATTERNS=1`) lets `ci`, and only `ci`, run without it; it then prints that private patterns
  were not checked. A pattern file that exists is always applied. The purged list is optional, as elsewhere.

Job snippet (this repository's `.github/workflows/leak-guard.yml` uses it; it needs `fetch-depth: 0`):

```yaml
on:
  pull_request:
  push:
    branches: [main]
jobs:
  leak-guard:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@<pinned sha>
        with: { fetch-depth: 0, persist-credentials: false }
      - uses: actions/setup-node@<pinned sha>
        with: { node-version: 20 }
      - env:
          BASE: ${{ github.event_name == 'pull_request' && github.event.pull_request.base.sha || github.event.before }}
          HEAD_SHA: ${{ github.event_name == 'pull_request' && github.event.pull_request.head.sha || github.sha }}
        run: node tools/leak-guard/leak-guard.mjs ci --base "$BASE" --head "$HEAD_SHA" --no-private-patterns
```

To check the private patterns too, write them from a secret to a file and point `LEAK_GUARD_PATTERNS` at it. As a
server-side backstop for identities, also turn on GitHub's e-mail setting that blocks command-line pushes which
expose a private e-mail address.

Private inputs live outside the repository:

- `$LEAK_GUARD_PATTERNS` or `~/.config/leak-guard/patterns.txt`: one case-insensitive regex per line.
- `$LEAK_GUARD_PURGED` or `~/.config/leak-guard/purged-shas.txt`: purged (rewritten-away) commits, one per
  line, as `owner/name<TAB>sha`, or a bare `sha` for any repo; abbreviated SHAs work, `#` starts a comment.

Tests: `npm test` (or `node --test tools/leak-guard/`).

## Prior art

Ideas (not code) are taken from:

- [heygen-com/hyperframes](https://github.com/heygen-com/hyperframes) (Apache-2.0) —
  golden MP4 + PSNR regression, audio correlation, GPU parity diff.
- [remotion-dev/remotion](https://github.com/remotion-dev/remotion) — color-space and
  frame-accuracy tests.

Rendering stays in Remotion; HyperFrames is not used as an engine. The physics-animation module builds on
published methods (bibliography in [modules/physanim/docs/REFERENCES.md](modules/physanim/docs/REFERENCES.md));
no third-party code is vendored.

## Papers and methods this work builds on

Only methods that the code or its documentation cites are listed. Each entry names the place where it is used;
a longer bibliography (with the background reading for the planned optimizer) is in
[modules/physanim/docs/REFERENCES.md](modules/physanim/docs/REFERENCES.md). No third-party code is vendored.

- E. Todorov, T. Erez, Y. Tassa, "MuJoCo: A physics engine for model-based control," IEEE/RSJ IROS 2012, pp.
  5026-5033. [doi:10.1109/IROS.2012.6386109](https://doi.org/10.1109/IROS.2012.6386109). Forward kinematics and
  inverse dynamics in `modules/physanim` (`model.py`, `verify.py`, `feasibility.py`).
- C. K. Liu, Z. Popovic, "Synthesis of Complex Dynamic Character Motion from Simple Animations," ACM Transactions
  on Graphics 21(3), SIGGRAPH 2002, pp. 408-416. [doi:10.1145/566654.566596](https://doi.org/10.1145/566654.566596).
  Ballistic centre of mass and constant angular momentum in flight: the air residual metrics of
  `physanim.feasibility` and the flight metrics and solver (`physanim.flight_metrics`, `physanim.flight`).
- V. Kurtz, A. Castro, A. O. Onol, H. Lin, "Inverse dynamics trajectory optimization for contact-implicit model
  predictive control," The International Journal of Robotics Research, 2025 (arXiv 2023).
  [arXiv:2309.01813](https://arxiv.org/abs/2309.01813),
  [doi:10.1177/02783649251344635](https://doi.org/10.1177/02783649251344635). Background for the free-floating
  inverse-dynamics check (`mj_inverse`, forces recovered from positions) in `physanim.feasibility`.
- S. Kajita, F. Kanehiro, K. Kaneko, K. Fujiwara, K. Harada, K. Yokoi, H. Hirukawa, "Biped walking pattern
  generation by using preview control of zero-moment point," IEEE ICRA 2003, pp. 1620-1626.
  [doi:10.1109/ROBOT.2003.1241826](https://doi.org/10.1109/ROBOT.2003.1241826). Cart-table CoM planning stage in
  `physanim/flight/centroidal.py`.
- K. Nishiwaki, S. Kagami, Y. Kuniyoshi, M. Inaba, H. Inoue, "Online generation of humanoid walking motion based on
  a fast generation method of motion pattern that follows desired ZMP," IEEE/RSJ IROS 2002, pp. 2684-2689.
  [doi:10.1109/IRDS.2002.1041675](https://doi.org/10.1109/IRDS.2002.1041675). Iterative CoP compensation rows
  (measured, then replaced by the two-stage solve) in `physanim/flight/rows.py`.
- J.-B. Mouret, J. Clune, "Illuminating search spaces by mapping elites," 2015,
  [arXiv:1504.04909](https://arxiv.org/abs/1504.04909). Elite-per-cell selection in `physanim/flight/sweep.py`.
- T. F. Gonzalez, "Clustering to minimize the maximum intercluster distance," Theoretical Computer Science 38,
  1985, pp. 293-306. [doi:10.1016/0304-3975(85)90224-5](https://doi.org/10.1016/0304-3975(85)90224-5).
  Farthest-point order of the selected candidates in `physanim/flight/sweep.py`.
- F. N. Fritsch, R. E. Carlson, "Monotone piecewise cubic interpolation," SIAM Journal on Numerical Analysis
  17(2), 1980, pp. 238-246. [doi:10.1137/0717021](https://doi.org/10.1137/0717021). PCHIP tangents and the
  region condition for recorded velocities in `mjbx-sample` (`tangent.rs`).
- H. Akima, "A new method of interpolation and smooth curve fitting based on local procedures," Journal of the
  ACM 17(4), 1970, pp. 589-602. [doi:10.1145/321607.321609](https://doi.org/10.1145/321607.321609). Akima tangents
  in `mjbx-sample` (`tangent.rs`).
- M.-J. Kim, M.-S. Kim, S. Y. Shin, "A general construction scheme for unit quaternion curves with simple high order
  derivatives," SIGGRAPH 1995, pp. 369-376. [doi:10.1145/218380.218486](https://doi.org/10.1145/218380.218486).
  Cumulative cubic Bezier root orientation in `mjbx-sample` (`kks.rs`).
- P. J. Schneider, "An algorithm for automatically fitting digitized curves," in A. S. Glassner (ed.), Graphics
  Gems, Academic Press, 1990, pp. 612-626 (ISBN 0-12-286166-3; the chapter has no DOI; C code at
  <https://github.com/erich666/GraphicsGems>). Recursive Bezier splitting in the adaptive key reduction
  (`mjbx-blender`, `reduce.rs`).
- P. K. Sen, "Estimates of the regression coefficient based on Kendall's tau," Journal of the American Statistical
  Association 63(324), 1968, pp. 1379-1389.
  [doi:10.1080/01621459.1968.10480934](https://doi.org/10.1080/01621459.1968.10480934). The Theil-Sen slope of the
  PyO3 memory gate (`modules/mjbx/tools/pyo3_rss_gate.py`, `d8_gate_report.py`).

## License

The repository is licensed under the [MIT License](LICENSE), with one exception:

- The Blender side of the bridge, `modules/mjbx/blender/` (the `mjbx` Blender extension in `mjbx_blender/`, its
  tests, probes and regression experiments), is licensed under the
  [GNU General Public License v3.0 or later](modules/mjbx/blender/LICENSE) (`GPL-3.0-or-later`). This code uses
  Blender's Python API, and the Blender Extensions Platform requires add-ons to be GPL-3.0-or-later. The shipped add-on
  files carry an `SPDX-License-Identifier` line, and `blender_manifest.toml` declares the same licence.
- The compiled `mjbx` wheel that the extension bundles (crate `mjbx-py`) stays MIT, as do all other crates, packages
  and tools. MIT is GPL-compatible, so the bundled extension can be distributed under GPL-3.0-or-later as a whole.

Dependencies keep their own licences. Code from other projects is only admitted under the rules in
[docs/EXTERNAL_CODE.md](docs/EXTERNAL_CODE.md); none has been imported so far.
