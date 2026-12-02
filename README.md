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
  compare), `seek-parity`, `resource-sampler`, `audio-sync`, `color-check`, `cut-jump`, `head-angle-error`,
  `summary`, `machine-idle`. See [python/README.md](python/README.md).
- **GPU lock (opt-in, off by default)**: when a lock folder is set, one GPU job at a time across agents and
  checkouts, with process-tree tracking; `gpu-run` runs any command (for example a Blender or Remotion render)
  while holding it. With no setting `gpu-run` runs the command unlocked.
- **Pipeline runner**: `pipeline-run` runs a TOML list of stages with a provenance-keyed cache, `--resume`, the opt-in GPU
  lock for GPU stages, atomic outputs and one result table. See [docs/PIPELINE.md](docs/PIPELINE.md).
- **Physics-based animation** ([modules/physanim](modules/physanim/README.md)): a clip format for MuJoCo
  joint coordinates, Blender scripts that build a rig from a MuJoCo model and move clips in and out of
  Blender, a round-trip verifier, and feasibility metrics (torque ratio, stance force, air residuals, centre
  of pressure, floating feet, self-penetration). Standalone: its own `pyproject.toml`, no dependency on the
  rest of this repository.
- **Motion archive** ([modules/motion_archive](modules/motion_archive/README.md)): an append-only, content-addressed
  archive of motion clips with an event catalog that merges safely across clones, lint for every line and text
  object, `verify` gates, git-LFS handling, and human confirmation (terminal or user-chosen log file) for every
  recorded decision. Nothing in the archive is ever selected automatically.
- **leak-guard**: keeps private material out of the repository and its history (see below).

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

## Status

Milestone 1 (import of the measurement tools) is done; the physanim module (milestone 1b) holds the stable
parts of the physics-animation work. Milestones 2-6 are not started. See [docs/PLAN.md](docs/PLAN.md),
[docs/IMPORT_NOTES.md](docs/IMPORT_NOTES.md) and [docs/PRIVACY.md](docs/PRIVACY.md).

## Setup

```sh
git config core.hooksPath .githooks   # enables leak-guard
(cd python && uv sync)                # measurement tools and gpu-run (Python 3.13)
(cd modules/physanim && uv sync)      # physics-animation module (needs MuJoCo; Blender for blender/)
(cd modules/motion_archive && uv sync) # motion archive (Python 3.13; git and git-lfs for sync tests)
npm test                              # leak-guard tests (Node >= 20)
```

Measurement tools: [python/README.md](python/README.md). Physics animation:
[modules/physanim/README.md](modules/physanim/README.md). Configuration: [docs/CONFIG.md](docs/CONFIG.md). Running the tests: [docs/TESTING.md](docs/TESTING.md).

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

## License

Private, all rights reserved (for now). May be opened later.
