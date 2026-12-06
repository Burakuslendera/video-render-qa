# Plan

## Context

An existing set of in-house measurement scripts (frame hash, seek test, memory/GPU sampler,
audio sync, color check, cut jump, crowd head-angle error) was written during render tests.
This repository will turn them into a reusable, documented toolkit.

## Milestones

1. **Import** the existing scripts, remove machine-specific absolute paths, add a config file.
2. **Determinism suite** — two-run comparison with per-tool criteria
   (exact `framemd5` vs. PSNR threshold), plus "render the same frame 3x" check.
   Milestone 2 is the broader two-run determinism suite, separate from the `#137` parallel-render root-cause fix.
3. **Golden regression** — store approved renders by hash, per-scene PSNR thresholds in
   `meta.json`, readable diff report (contact sheet + heatmap).
4. **GPU parity** — adapter detection (WebGL renderer string, per-adapter GPU memory),
   hardware vs. software (`swangle`) comparison.
5. **Audio sync** — cue list vs. mix onset detection, tolerance report.
6. **CI-friendly CLI** — one command, JSON + Markdown output.

Separate track:

- **1b. physanim module** (`modules/physanim`) — standalone package for physics-based character
  animation with MuJoCo and Blender: clip format rev 1, rig dump and Blender rig/apply/export scripts,
  round-trip verifier, feasibility metrics, synthetic tests. Later: feasibility optimizer, tracker gate.

## Known bugs to fix while importing

All fixed in milestone 1; details and verification in [IMPORT_NOTES.md](IMPORT_NOTES.md).

- [x] Head-angle tool misreads event samples as the trajectory.
- [x] Seek test does not forward Chromium flags (GPU selection).
- [x] Memory sampler does not release the GPU lock when the measured process is killed.
- [x] Memory sampler's Blender profile misses Blender 5.3 log lines (`00:19.7 render | Saved:`).

## Status

- Milestone 1 (import): done. Python tools in `python/`, configuration in [CONFIG.md](CONFIG.md).
  `gpu-run` (run any command under the GPU lock) added afterwards.
- Milestone 1b (physanim module): merged (format, Blender scripts, verifier, feasibility and flight metrics, flight
  reference solver, walk gates). Feasibility optimizer and tracker gate are planned.
- Added since, outside the numbered milestones (separate tracks, see the module READMEs): the shared gate-result/1 format
  ([GATE_RESULT.md](GATE_RESULT.md)), screen gates and provenance, the pipeline runner ([PIPELINE.md](PIPELINE.md)),
  `blender-run`, the motion archive (`modules/motion_archive`) and the Rust MuJoCo-Blender transfer plugin
  (`modules/mjbx`).
- Render rules and restore (additive): [REMOTION_RENDER_RULES.md](REMOTION_RENDER_RULES.md) holds the rules for rendering Remotion
  scenes (profile, processes, determinism, measuring) and [RESTORE.md](RESTORE.md) the setup of a fresh machine. `gpu-run` marks the
  process tree of its commands with `RENDER_QA_JOB`. The Blender/mjbx path is unchanged.
- Milestones 2-6: not started.
