# Plan

## Context

An existing set of in-house measurement scripts (frame hash, seek test, memory/GPU sampler,
audio sync, color check, cut jump, crowd head-angle error) was written during render tests.
This repository will turn them into a reusable, documented toolkit.

## Milestones

1. **Import** the existing scripts, remove machine-specific absolute paths, add a config file.
2. **Determinism suite** — two-run comparison with per-tool criteria
   (exact `framemd5` vs. PSNR threshold), plus "render the same frame 3x" check.
3. **Golden regression** — store approved renders by hash, per-scene PSNR thresholds in
   `meta.json`, readable diff report (contact sheet + heatmap).
4. **GPU parity** — adapter detection (WebGL renderer string, per-adapter GPU memory),
   hardware vs. software (`swangle`) comparison.
5. **Audio sync** — cue list vs. mix onset detection, tolerance report.
6. **CI-friendly CLI** — one command, JSON + Markdown output.

## Known bugs to fix while importing

- Head-angle tool misreads extra-bounce samples as the trajectory.
- Seek test does not forward Chromium flags (GPU selection).
- Memory sampler does not release the GPU lock when the measured process is killed.
