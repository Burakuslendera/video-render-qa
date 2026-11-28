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

## Prior art

Ideas (not code) are taken from:

- [heygen-com/hyperframes](https://github.com/heygen-com/hyperframes) (Apache-2.0) —
  golden MP4 + PSNR regression, audio correlation, GPU parity diff.
- [remotion-dev/remotion](https://github.com/remotion-dev/remotion) — color-space and
  frame-accuracy tests.

Rendering stays in Remotion; HyperFrames is not used as an engine.

## License

Private, all rights reserved (for now). May be opened later.
