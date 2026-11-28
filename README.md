# video-render-qa

Render engine helpers and quality-assurance tooling for code-generated video
(Remotion + Three.js, Manim CE, Blender).

It is the shared base layer: project repositories depend on it for rendering and checks,
and keep their own scenes and style definitions.

## Scope

- **Render wrapper** — one command that applies the correct GPU flags and records the
  adapter that actually rendered.
- **Pre-render checks** — GPU selection, browser executable, tone mapping, shadow-caster
  whitelist, pixel snapping of UI overlays.
- **Determinism** — render the same composition twice / the same frame three times and
  compare (`framemd5` for Remotion and Manim; thresholded PSNR for Blender, since
  EEVEE/Cycles are not always bit-exact).
- **Golden-frame regression** — compare a new render against approved frames with
  per-scene thresholds kept in a metadata file.
- **Seek / still parity**, **audio sync**, **GPU parity**, **cut checks**.
- **GPU lock** — one GPU job at a time across agents.
- **Style library mechanism** — a schema, loader and validator for style definitions.
  The styles themselves live in project repositories.

## Status

Early. Milestone 1 (import of the measurement tools) is done; see [docs/PLAN.md](docs/PLAN.md),
[docs/IMPORT_NOTES.md](docs/IMPORT_NOTES.md) and [docs/PRIVACY.md](docs/PRIVACY.md).

## Setup

```sh
git config core.hooksPath .githooks   # enables leak-guard
cd python && uv sync                  # measurement tools (Python 3.13)
```

Measurement tools: [python/README.md](python/README.md). Configuration: [docs/CONFIG.md](docs/CONFIG.md).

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

Rendering stays in Remotion; HyperFrames is not used as an engine.

## License

Private, all rights reserved (for now). May be opened later.
