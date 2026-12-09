# physanim

Physics-checked character animation between **MuJoCo** and **Blender**:

- a **clip format** for one character's motion as MuJoCo joint coordinates ([docs/CLIP_FORMAT.md](docs/CLIP_FORMAT.md));
- **Blender scripts** that build a rig from a MuJoCo model joint for joint, key a clip onto it, and export
  the animation back to a clip;
- a **round-trip verifier** that recomputes the clip with MuJoCo forward kinematics;
- **feasibility metrics** from free-floating inverse dynamics: torque ratio, stance vertical force, air
  force/moment residual, centre of pressure outside the support polygon, flagged-but-floating feet,
  self-penetration ([docs/FEASIBILITY.md](docs/FEASIBILITY.md));
- **flight metrics** for jumps: airborne phases, angular momentum about the CoM, air moment residual, CoM
  ballistic fit, take-off / landing timing ([docs/FLIGHT_METRICS.md](docs/FLIGHT_METRICS.md));
- the **Reference600 contract**: 600 Hz reference samples, stance flags and sub-frame events shared by the
  tracker adapter, the flight solver and the transfer sampler ([docs/REFERENCE600.md](docs/REFERENCE600.md));
- the **CoM acceleration kink metric** (`physanim.kinks`): ballistic-residual peak of the CoM in flight, the one
  definition behind studio gate C35 ([docs/KINKS.md](docs/KINKS.md));
- the **flight reference solver** (`physanim.flight`): ballistic CoM and constant angular momentum in flight with a
  supportable neighbouring stance, solved for a batch of candidates, plus the acceptance gates and the batch
  generator / sweep selection ([docs/FLIGHT_SOLVER.md](docs/FLIGHT_SOLVER.md));
- **walk gates** (`physanim.walk_gates`): WK01-WK03 judge stance foot slide (WK01), the absence of a flight phase (WK02) and the loop seam (WK03) of a walk clip
  ([docs/WALK_GATES.md](docs/WALK_GATES.md));
- the **reference backend switch** (`physanim.ref_backend`, `PHYSANIM_REF_BACKEND`): a shadow run of the Rust sampler
  `mjbx-sample` next to the Python reference code; the Python code stays the only active output
  ([docs/REF_BACKEND.md](docs/REF_BACKEND.md)).

The `physanim` Python package is self-contained: it does not import anything from the rest of this repository
and can be copied out on its own (the thin Blender wrappers in `blender/` delegate to
`modules/mjbx/blender/mjbx_blender`). It is scene-agnostic: it works with MJCF models whose joints are one
free root joint plus hinges (hinge `ref` values included, tested by the Blender round trip); ball and slide
joints are not supported yet.

## Requirements

| | version | used for |
| --- | --- | --- |
| Python | >= 3.11 (tested with 3.13) | the `physanim` package |
| [MuJoCo](https://github.com/google-deepmind/mujoco) (Apache-2.0) | >= 4.0 (tested with 4.0.1) | kinematics, inverse dynamics, geom distances |
| NumPy | >= 2.0 | everything; no SciPy needed |
| [Blender](https://www.blender.org/) | 5.x (tested with 5.3) | only for the scripts in `blender/`; uses Blender's bundled Python and NumPy |

`physanim.clip` and `physanim.spline` import without MuJoCo; the rest needs it.

## Install

```sh
cd modules/physanim
uv sync --locked        # or: pip install -e .   (pytest: uv sync --locked --group dev)
```

## Quick start

```sh
# 1. rig description of your model (MuJoCo environment)
physanim dump-rig character.xml rig.json

# 2. key a physanim-clip (.npz) onto a fresh rig and save a .blend (Blender)
blender -b -P blender/apply_clip.py -- rig.json walk.npz walk.blend
#    ... edit the animation in Blender ...

# 3. export the Blender animation back to a clip
blender -b walk.blend -P blender/export_clip.py -- out/ walk --site hand_tip

# 4. round trip and feasibility (MuJoCo environment)
physanim validate out/walk.npz
physanim verify character.xml out/walk.npz
physanim check character.xml out/walk.npz --config check.json -o out/walk.check.json
```

`blender -b -P blender/build_rig.py -- rig.json rig.blend` builds the rig alone. The scripts under
`modules/physanim/blender/` are thin wrappers delegating to `modules/mjbx/blender/mjbx_blender` and require
`MJBX_BLENDER_BIN` pointing to the built `mjbx-blender` executable (`cargo build -p mjbx-blender`);
`apply_clip.py` takes only `physanim-clip` `.npz` input. Every command prints a JSON report; `validate`,
`verify` and `check` exit 0 on PASS (or INFO), 1 on FAIL, 2 on bad input.

From Python:

```python
from physanim.model import load_model, clip_from_qpos
from physanim.feasibility import CheckConfig, check

m = load_model("character.xml")
clip = clip_from_qpos(m, qpos_table, fps=30, site="hand_tip", contact_frame=12,
                      foot_contact_left=left_flags, foot_contact_right=right_flags)
report = check(m, clip, CheckConfig.from_dict({"feet": {"left": {"body": "foot_l"},
                                                         "right": {"body": "foot_r"}}}))
```

## Rig rules

`build_rig.py` makes a Blender pose map 1:1 to MuJoCo joint angles: bone `root` carries the free joint
(location = `root_pos`, quaternion = `root_quat`), one bone per hinge sits at the joint anchor with its
local X axis on the hinge axis. The rig is built at the model's `qpos0`, so a hinge bone's angle is
`q - qpos0` (only X rotation is free) and its Limit Rotation constraint holds `range - qpos0`;
`apply_clip.py` subtracts and `export_clip.py` adds the rest value back. Several hinges in one body become
a bone chain in MuJoCo order, geoms become a mannequin parented
to their body's last bone, and every site becomes an empty `<site>_site`. Details in the script docstring.

## Layout

```
modules/physanim/
  README.md  pyproject.toml
  src/physanim/   clip.py (format), model.py (MuJoCo layout, clip <-> qpos, rig dump), spline.py,
                  geometry.py, verify.py, feasibility.py, flight_metrics.py, kinks.py, reference.py (Reference600),
                  ref_backend.py, walk_gates.py, cli.py,
                  flight/ (solver, rows, centroidal plan, band solver, measure, generate, sweep, warp, contact, plaus, kin, phases)
  blender/        build_rig.py, apply_clip.py, export_clip.py (thin wrappers -> modules/mjbx/blender/mjbx_blender)
  tests/          synthetic toy biped (toy_model.py) and synthetic clips only
  docs/           CLIP_FORMAT.md, FEASIBILITY.md, FLIGHT_METRICS.md, FLIGHT_SOLVER.md, KINKS.md, REFERENCE600.md,
                  REF_BACKEND.md, WALK_GATES.md, REFERENCES.md
```

## Tests

```sh
uv sync --locked --group dev                                                                   # includes psutil, which the Blender launcher needs
uv run --locked pytest                                                                         # or: python -m pytest
RENDER_QA_BLENDER=/path/to/blender MJBX_BLENDER_BIN=/path/to/mjbx-blender uv run --locked pytest  # also runs the Blender round trip
```

Tests that need MuJoCo are skipped when it is not installed. The Blender round trip starts Blender through
`render_qa.blender_run` (the `python/` package of this repository, found automatically in a checkout) and runs
the thin wrappers in `modules/physanim/blender/` (which delegate to `modules/mjbx/blender/mjbx_blender`). It
runs when `RENDER_QA_BLENDER` (or the older `PHYSANIM_BLENDER`) names a Blender, or `blender` is on `PATH`; it
is skipped only when there is none. Running the Blender tests requires `MJBX_BLENDER_BIN` pointing to the
built `mjbx-blender` executable (`cargo build -p mjbx-blender`). If a variable is set but wrong,
`MJBX_BLENDER_BIN` is missing or invalid when Blender is configured, or the launcher cannot be imported, the
tests fail instead of skipping.

## Status

| part | status |
| --- | --- |
| clip format rev 1 | stable |
| rig dump, Blender rig / apply / export | stable (tested by a Blender 5.3 round trip) |
| round-trip verifier | stable |
| feasibility metrics | stable definitions; limits beyond the physical defaults are left to the user |
| flight reference solver | batch API, gates F01-F05 + C33 / C35, generator and sweep; candidate results independent of the batch |
| walk gates WK01-WK03 | synthetic trajectories only; no walking clip exists yet ([docs/WALK_GATES.md](docs/WALK_GATES.md)) |
| reference backend (Rust sampler) | shadow run only; the Python code stays the active output |
| feasibility optimizer (stance torques, general clips) | planned |
| tracker gate | planned |

### Planned

- **Feasibility optimizer**: correct a clip so it satisfies the metrics as constraints (momentum in
  flight, CoP inside support, torque limits) with a smooth low-dimensional correction.
- **Tracker gate**: accept a clip only if a physics tracker can follow it without falling.

CI (`.github/workflows/physanim.yml`) runs the suite on Python 3.11 with the locked dependency set.

For GPU-heavy Blender renders on a shared machine, the parent repository's `gpu-run` command (render-qa)
serializes GPU jobs; physanim itself does not depend on it.

## Origin

Generalized from in-house scripts written for one character model. Changes while generalizing:

- any MJCF model with a free root and hinges, including hinges with a `ref` (no built-in model, body or
  site names); the contact site and the feet are parameters;
- mannequin materials come from the MuJoCo geom colours; cylinders are supported; world bodies are left out;
- `apply_clip.py` takes a `physanim-clip` `.npz`, so a clip can go MuJoCo -> Blender -> MuJoCo;
- the checker runs `mj_inverse` with contacts **and joint limits** disabled, takes body weight from the
  root subtree only, measures floating feet by the lowest point of the foot geoms, and uses not-a-knot
  spline ends by default (natural ends made ballistic clip ends look infeasible);
- scene-specific metrics were left out.

## References and licensing notes

Bibliography: [docs/REFERENCES.md](docs/REFERENCES.md). No third-party code is vendored. MuJoCo is
Apache-2.0. Blender is GPL; the Blender Foundation considers scripts that use its Python API to be
covered by the GPL when distributed, so keep that in mind when choosing a license for `blender/`. The
module follows the license of the repository it is in.
