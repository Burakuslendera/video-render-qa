# motion-archive

Append-only, content-addressed archive of motion clips. The archive lives in a folder of any git
repository: `catalog/` (JSON Lines, plain git) and `objects/` (sha256-addressed, git-LFS). This package
(A1) is the core: configuration, object store, event catalog, lint, `verify`, `sync`, `doctor`.
Clip import, resampling, export, the selection workflow and generators are separate packages that build
on the event schemas frozen here.

## Set up your own archive

```sh
git lfs install --local --skip-repo
motion-archive init --name my-archive           # motion-archive.toml, archive/, .gitattributes lines
motion-archive doctor                           # git, LFS filter, routing, hooks, confirmation mode
motion-archive add --l1 clip.npz --model model.xml --l0 l0.json --provenance prov.json
motion-archive verify                           # AR gates; exit 0 only when nothing failed or is unmeasured
motion-archive sync --push                      # stage, check that every object is an LFS pointer, commit, push
```

`add` takes either `--run-json` (a `run-provenance/1` record; its digest is recomputed and the clip must be
one of its outputs) or `--provenance` (an explicit provenance file). Every add is an observation; adding
the same clip again is not an error.

## Rules

- **Nothing is deleted or edited.** Corrections are new lines: `annotate`, `status`, `retract`.
  `retract` is itself retractable; the fold resolves the chain recursively. `gc` does not exist.
- **Order independent.** The fold depends on the set of lines, never on their order, so `merge=union`
  merges of two clones are safe. A malformed line makes every folding command exit 2.
- **Lint everywhere.** Every catalog line and every text object (JSON, XML, TOML) is linted before it is
  written, because LFS content is invisible to leak-guard: absolute paths, e-mail addresses, non-ASCII
  text, the repository's own patterns and a forbidden-word list. Matched text is never printed.
- **No floats in hashed JSON.** Decimal values are written as `repr` strings.
- **A human decides.** An archived motion is never selected by code. Decision events (`plan-approve`,
  `choice`, `select`, and a `retract` aimed at one of them) carry a `confirmation` and are inert without a
  valid one. There is no signing and no key handling.

### Confirmation modes

| Mode | What is recorded | How it is checked |
|---|---|---|
| `terminal` (default) | `{"mode": "terminal", "typed": "<text>"}` | typed on a real console (stdin and stdout; on Windows the NUL device does not count); the writer accepts it only if it was produced by the interactive helper in the same process, so a library call without a console is refused too. The text must equal what the decision expects: the 1-based candidate number for `select`, the count (or `0` for stop) for `choice`, the first 8 characters of the plan or target event id for `plan-approve` and `retract` |
| `log` | `{"mode": "log", "quote": "<verbatim>", "quote_at": "<timestamp as written>"}` | the quote must be found verbatim in a file the user chose, with the timestamp on the quote's line or within 40 lines before it. It must also name the decision (the expected answer, plus video and slot for `choice`/`select`), be at least 8 characters, and a (quote, timestamp) pair confirms one decision only |

Human confirmation quotes are English, printable ASCII. Non-ASCII quotes are rejected (exit 2, in the library
writer as well as the CLI). This supersedes the earlier "verbatim quote of any language" wording.

Language rule. Everything stored in the repository is English, printable ASCII, whatever language the person
speaks. In terminal mode the person types only the answer (digits typed in another script are normalised to
ASCII digits and the original characters are not stored) and the tool records a sentence it generates itself
(`confirmation.quote`, for example "Confirmed at an interactive terminal: candidate m_... selected for video v,
slot s; confirming input: 2."). In log mode the caller (usually an orchestrating agent relaying the person's
words) must pass an English rendering as `--quote`; that rendering is what is stored, so the decisions file
must contain the same English line next to the original wording, and the original wording stays in the
caller's private notes outside the repository. The writer rejects any non-ASCII quote (exit 2) as the last
guard; it protects the repository, never blocks the person.

Log mode needs a file the user names: `motion-archive decisions init <path>` or
`motion-archive config set human-choice.log-file <path>`. There is no default file name; an unset file is
an explicit error. The path is stored only in the git-ignored `archive/.local.toml`; a file inside the
repository work tree (and not ignored) is refused. The mode is recorded in every decision event.
`verify` (AR33) re-checks every decision: terminal events for consistency, log events against the file
(NOTM when the file is not configured, never a pass).

Honest limits: terminal mode cannot prove a person typed (a script with a pseudo terminal could), and log
mode is a self-check against a file the user controls. Neither is anti-tamper.

### The `human-choice/1` mark

Optional, removable, local only. `human.build_mark(select_event, preview_event)` returns
`{schema, chosen, mode, decision_id, at, candidate {number, shown, total}, motion}`; `decision_id` is the
`select` event id, which never changes. No name, quote or path is included. Pass `enabled=cfg.mark_enabled` so
`[human-choice] mark` is honoured. `[human-choice] mark = false`
(or `motion-archive config set human-choice.mark false`) turns it off, and `human.strip_mark` removes it
from metadata. The publish/export step is responsible for stripping it from outputs that leave the
machine.

## Motion L1, time base and reuse metadata (A2)

- `motion-l1/1` (`l1.py`): writer, reader and validator; the file is written to a temporary name in the
  same folder and renamed, so a crash never leaves a half-written clip. `motion-digest/2` (`ids.py`) is a
  frozen encoding: a change of label, header, shape text, length prefix or byte order changes every motion
  id, so it is pinned by a known-answer test (`tests/test_a2_round1.py`) and needs a `digest_rev` bump.
- Time (`timebase.py`): exact rational frame rates, positions on the 600 Hz grid by integer arithmetic,
  linear resampling for positions and hinges, slerp for the root quaternion, plain slicing for rates that
  divide 600. `num` and `den` must fit in u32 and tick positions in i64, like `mjbx-core`. The golden files
  under `modules/mjbx/crates/mjbx-core/tests/golden/` are checked by both Rust and Python; the 252 Blender
  pairs come from a Blender 5.3.0 readback capture (`blender_fps_252_source.json`).
- **Contact flags when resampling** (owner decision: keep, documented here). Resampled `contact_flags`
  take the flag of the nearest 600 Hz tick; a frame exactly half way between two ticks (it happens at
  30000/1001, for example frames 25, 75, 125) takes the later tick. A short contact between two frames can
  therefore disappear. The `contacts` intervals in `reuse/1` are always computed from the full 600 Hz flags,
  never from resampled ones.
- **Loop flag** (owner decision: keep, documented here). `loop.loopable` is true only when all three hold:
  root position error <= 0.05 m, root rotation error <= 0.1 rad, and the largest hinge angle difference
  between the first and last sample <= 0.1 rad. The hinge error is not reported in the document, so
  `loopable` can be false while `pos_err_m` and `rot_err_rad` both look small. The tolerances can be changed
  by the caller of `compute_reuse`; the document does not record them.
- `reuse/1` decimals are `repr` strings (no floats in hashed JSON); `-0.0` and a `default_fps` that is not
  in lowest terms are refused by `validate_reuse`.

## Commands and exit codes

`init`, `add`, `annotate`, `status`, `retract`, `ls`, `search`, `show`, `verify [--quick]`, `sync [--push]`,
`doctor`, `config get|set`, `decisions init`, `export`, `gc` (always exits 2).

| Code | Meaning |
|---|---|
| 0 | done; gates PASS or WARN |
| 1 | a gate FAILed or was not measured; nothing found; refused by lint |
| 2 | usage error; unparsable or schema-violating input; malformed catalog line; refused confirmation |
| 3 | I/O error, missing file or tool |
| 4 | internal error |
| 75 | the writer lock was not acquired in time |
| 130 | Ctrl+C |

Archive location: `--archive DIR` (the folder that holds `motion-archive.toml`) > `$MOTION_ARCHIVE` >
the nearest `motion-archive.toml` from the current folder up to the repository root.

## Export to Blender (A4)

```sh
motion-archive export <entry-or-take-id> --blender --out FILE.blend [--fps 30000/1001] [--obs EVENT]
    [--for-video VIDEO --slot SLOT] [--site NAME] [--lock DIR] [--lock-max-wait SECONDS]
    [--blender-exe PATH] [--mjbx-bin PATH] [--timeout SECONDS] [--json PATH]
```

One Blender process builds the rig (`materials="none"`), applies the clip, runs `export_clip` and reads the
result back; the file is placed only when no gate failed and none stayed not measured. For a take the merged file that is
delivered is measured again in the same process. The receipt is written next to
the output as `FILE.blend.receipt.json` (AR20-AR31). A take id exports all its characters into one scene.
`--fps` takes a rational (`30000/1001`) or an integer; decimals are refused (exit 2). The intermediate
`physanim-clip` file is rev 1.

Exit codes: 0 done; 1 a gate FAILed or was not measured (also a missing or pointer object); 2 usage (for
example observations that disagree without `--obs`, `--for-video` without `--slot`); 3 Blender, `mjbx` binary
or script folder missing, or the configured lock folder cannot be used; 75 the configured lock timed out.

`--for-video/--slot` bind the export to a recorded `select`. The binding is a valid, effective, confirmed select event
(terminal or decisions-file confirmation); no cryptographic or ssh signature is used or checked, by owner decision of
2026-11-30 (AR39 detail says so). On any exit other than 0 an earlier output of the same name is renamed to `.stale`.

GPU lock: off by default. It is honoured when configured (`--lock`, `RENDER_QA_GPU_LOCK` or `paths.gpu_lock`):
one process, one lock; an inherited lock is not taken again. The lock mode (`off`, `held`, `inherited`) is
recorded in the receipt. Tools can be pointed to with `RENDER_QA_BLENDER`, `MJBX_BLENDER_BIN` and
`MOTION_ARCHIVE_BLENDER_SCRIPTS`.

## Gates

`verify` writes `gate-result/1` with `--json PATH`. A1 implements AR01-AR15, AR17, AR33 and the INFO line
AR41; `doctor` uses `AD01-AD08`. See `docs/GATE_RESULT.md` for the whole `AR` namespace.

## Development

```sh
cd modules/motion_archive && uv sync && uv run python -I -m pytest -q
```

Tests use synthetic data only. Some tests start git and git-lfs and are skipped without them.
`MOTION_ARCHIVE_TEST_CRASH_AT=after_object|before_replace|after_replace` and `MOTION_ARCHIVE_TEST_NOW` are
test hooks.
