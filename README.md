# video-render-qa

Quality-assurance tooling for code-generated video (Remotion + Three.js, Manim CE, Blender).

The goal is to catch rendering regressions automatically before a human reviews a draft:

- **Determinism** — render the same composition twice and compare frames
  (`framemd5` for Remotion and Manim; thresholded PSNR for Blender, since Cycles/EEVEE
  are not always bit-exact across runs or devices).
- **Golden-frame regression** — compare a new render against an approved ("golden")
  render with per-scene thresholds kept in a metadata file.
- **Seek / still parity** — a frame rendered as a still must match the same frame in a
  sequential render.
- **Audio sync** — measure event offsets between expected cue times and the mixed audio.
- **GPU parity** — detect which adapter actually rendered (hybrid laptops can silently fall
  back to the integrated GPU) and quantify hardware vs. software rendering differences.
- **Cut checks** — color/position jumps at scene cuts between tools.

## Status

Planning. No code yet. See [docs/PLAN.md](docs/PLAN.md).

## Prior art

Ideas (not code) are taken from:

- [heygen-com/hyperframes](https://github.com/heygen-com/hyperframes) (Apache-2.0) —
  golden MP4 + PSNR regression, audio correlation, GPU parity diff.
- [remotion-dev/remotion](https://github.com/remotion-dev/remotion) — color-space and
  frame-accuracy tests.

This project does not use HyperFrames as a rendering engine; rendering stays in Remotion.

## License

Private, all rights reserved (for now).
