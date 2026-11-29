# Run provenance (`run.json`)

`provenance record -o run.json -i clip.npz [--blender PATH]` writes a `run-provenance/1` record: sha256 of every
input, command line, versions (Python, numpy, MuJoCo, ffmpeg, optional Blender), git commit and dirty flag,
platform, and a `digest` over the deterministic part (no timestamp, no command line).

`provenance check run.json [-i clip.npz]` prints a `gate-result/1` document (see `GATE_RESULT.md`) and exits
with the usual gate exit code.

| Gate | Meaning | Differs |
|---|---|---|
| P01 | MuJoCo version equals the recorded one | FAIL (exit 1). No version in the record while MuJoCo is installed: NOTM. Neither side: SKIP |
| P02 | Python, numpy, ffmpeg, Blender equal the recorded ones | WARN. A tool measured on one side only is listed as not compared |
| P03 | git tree clean and at the recorded commit | WARN (dirty or other commit). No repository: NOTM |
| P04 | re-hashed inputs equal the recorded hashes | FAIL (only for inputs given with `-i`) |

Dirty means modified or staged tracked files; untracked files are ignored so `run.json` itself never makes the
tree dirty. Blender is compared only when `--blender` is given to `check`.
