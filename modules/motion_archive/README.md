# motion-archive

Append-only, content-addressed archive of motion clips. The archive lives in a folder of any git
repository: `catalog/` (JSON Lines, plain git) and `objects/` (sha256-addressed, git-LFS). This package
(A1) is the core: configuration, object store, event catalog, lint, `verify`, `sync`, `doctor`.
Clip import, resampling, export, the selection workflow and generators are separate packages that build
on the event schemas frozen here.

## Set up your own archive

```sh
git init                                        # or use any existing repository
git lfs install --local --skip-repo             # writes the LFS filter only; existing hooks are left alone
motion-archive init --name my-archive           # motion-archive.toml, archive/, .gitattributes, .gitignore exception
motion-archive doctor                           # git, LFS filter, routing, ignore rules, merge driver, hooks
motion-archive add --l1 clip.npz --model model.xml --l0 l0.json --provenance prov.json
motion-archive verify                           # AR gates; exit 0 only when nothing failed or is unmeasured
motion-archive export m_<24 hex> --blender --out clip.blend    # one headless Blender run; needs Blender
motion-archive sync --push                      # stage, check every object is an LFS pointer, commit, push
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
| `log` | `{"mode": "log", "quote": "<verbatim>", "quote_at": "<timestamp as written>"}` | the quote must be ONE whole line of a file the user chose and start with the timestamp; that line is a decision row of its own grammar (`select`, `choose`, `retract`, `approve`; see `docs/MOTION_WORKFLOW.md`) whose fields are compared with the event: a part of a line or a sentence confirms nothing. A (quote, timestamp) pair confirms one decision only |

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

## The human-choice workflow (A6)

Full text, including the honest limits: [docs/MOTION_WORKFLOW.md](../../docs/MOTION_WORKFLOW.md).

Never auto-select. A human picks from a numbered same-camera grid. Generation runs only on request, as one batched sweep. Choices, rejections and suitability notes are append-only. Only used and stable motions are archived.

```sh
motion-archive slot VIDEO SLOT [--context sport=...]      # candidates, then the grid video, then stop: "owner decides"
motion-archive candidates VIDEO SLOT [--limit N] [--include-rejected] [--duration S]
motion-archive preview VIDEO SLOT [--ids ID...] [--from-generate] [--camera NAME] [--show-failed] [--recheck EVENT]
motion-archive select VIDEO SLOT --why "reason" [--reject-reason R] [--note TEXT]   # the person picks (terminal or log mode)
motion-archive choose VIDEO SLOT generate N | stop [--basis EVENT]                  # ask for new candidates, or stop
motion-archive suitability ID VIDEO SLOT --verdict suitable|unsuitable --reason R   # a note; deletes nothing
```

* `select` and `choose` write only with a human confirmation (see "Confirmation modes"). There is no `--auto`, `--yes` or
  setting; a call without a real terminal (terminal mode) or without a quote found in the decisions file (log mode)
  exits 2 and writes nothing. The cloud and every agent can run `slot`, `candidates`, `preview` and `generate`; none of
  them can write a choice. In log mode a `select` needs ONE whole row of the decisions file,
  `<YYYY-MM-DD HH:MM> select N preview <12 hex> grid <12 hex> video V slot S`, passed as `--quote` (with the leading
  timestamp as `--quote-at`); the number is read from the row, the row must name the motion drawn in the cell (12 hex, top right corner of the grid cell), the preview and grid watched, and a
  fragment, another number, an older row or a row for another preview is refused (exit 1). The `preview` output prints
  the row to copy. In terminal mode the prompt names the preview and the grid file, and `--preview` is required when
  several previews of the slot are effective. One effective `select` per video and slot. `choose`, `retract` and
  `import-legacy approve` take a whole row in the same way (`choose generate N basis <12 hex> video V slot S`, `retract <12 hex>
  [video V slot S]`, `approve plan <12 hex> [code <12 hex>]`); the refusal message prints the row.
* `preview` renders 1 to 5 candidates in one Blender process (`modules/mjbx/blender/mjbx_blender/render_preview.py`)
  and builds one ffmpeg grid (`ffmpeg` on `PATH`). 0 or 6 candidates exit 2. Failed candidates are reported and not
  shown (`--show-failed` marks them red); nothing is padded. AR34 and AR36 are measured on every run. AR34 measures the
  cell order (against the candidates' own frames) and the drawn numbers; candidates too alike to order give WARN, never
  PASS. `--recheck` re-measures an old event and `verify` lists AR34 per preview (WARN when the grid file, which is
  local only, is not on this machine). `verify` reports terminal-mode decisions as AR33 WARN (issuance cannot be checked
  on disk).
* `slot` stops at the choice point. Fewer candidates than `[workflow] min_candidates` only adds a line that more may be
  requested; generation never starts by itself.
* `select` records `rejected` for every other candidate of the preview and one `suitability` note each (`--reject-reason`,
  `--note`) plus a `suitable` note carrying `--why`. Rejected candidates are not listed again for the same video and
  slot unless `--include-rejected`. A person retracts a select with `retract` (a confirmation is needed).
* Camera: `[preview.cameras.NAME]` with `location`, `rotation_euler` and `lens`; without any profile the built-in `front`
  camera is used. The profile's canonical hash is `camera_sha256`. Cell size and rate: `[preview] cell = [480, 270]`
  (even numbers) and `fps = "30/1"`.
* There is no signing, so there is no FIDO key test: AR33 and AR39 rest on a valid confirmation.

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

## Importing legacy records (A3)

`import-legacy plan | approve | apply` brings records that were made before the archive existed into it. The
originals stay where they are; the archive receives English-keyed copies and, once, a deterministic zip of the
originals outside the repository (`[import] originals_zip_root = { env = "NAME" }`; a folder inside the repository
is a usage error). Nothing in the source tree is written, moved or deleted (AR38 measures it).

```sh
motion-archive import-legacy plan --adapter physanim-clip --root legacy --delivery video.delivery.json
motion-archive import-legacy approve --plan <sha256>        # a person types the first 8 characters
motion-archive import-legacy apply --plan <sha256> --json apply.json
```

* **plan** scans the root, runs the configured gates on the CPU in parallel, and writes one `import-plan/1`
  object (counts per group, per-candidate gate verdicts, evidence chain, originals as hashes) plus a `plan` event.
  It prints a table (group, kind, bytes, weak links, gates, candidate, reason) and "owner decides". Real file names
  appear on the console only. `--scan GLOB` narrows the candidates; `--expect REL:GATE=VERDICT` is a known-answer
  check (the plan fails when a named candidate does not get that verdict).
* **approve** records a `plan-approve` decision with a human confirmation (terminal or log mode, like `retract`).
  `--weak-ok REF` approves a weak delivery link, `--drop REF` leaves a candidate out. The confirmation is bound to
  these lists: in terminal mode the typed text is the plan prefix plus a short code of the two lists (the prompt shows
  it), in log mode the row carries the same code (`approve plan <12 hex> code <12 hex>`). A link whose evidence is invalid or not
  measured can never be approved, and its candidate is never imported. Without a valid confirmation the event is
  inert and `apply` refuses the plan.
* **apply** re-hashes every source, checks AR16 and lint for the whole batch, writes the zip, and only then the
  objects and catalog lines. A source that changed since the plan, an AR16 failure or a blocked zip write stops it
  before the first object (exit 1, 1 and 3). Re-applying the same plan creates no new entry.

Groups: `used` (reached from a delivery, enters even with a failing gate), `stable` and `excluded`. `stable` is decided
by `quality.classify` only: at least one measured PASS or WARN among the gates that apply to the candidate's kind,
no FAIL and no unmeasured gate; an empty list is "no gates configured", all-SKIP is "no gates measured", and a take
needs every extracted motion to be stable. Every imported record is `preliminary` (its trees were not recorded clean).

```toml
[import]
originals_zip_root = { env = "ORIGINALS_ZIP_DIR" }
adapters = ["adapters/my_adapter.py:MyAdapter"]            # relative to this file; an absolute path is refused

[import.gates.C35]                                          # the table name is the gate id (or set provides = [...])
cmd = ["{python}", "tools/check.py", "{l1}", "{out}"]       # placeholders: {python} {l1} {out} {model}
timeout_s = 600

[import.applies]                                            # which gate ids decide, per candidate kind
motion = ["C35"]
reference = ["C35"]
take = ["C35"]
```

A gate command writes a `gate-result/1` document to `{out}` (or stdout). A missing tool, a timeout, unreadable output
or a missing row is `NOTM` and keeps the candidate out of the stable group. The engine knows no gate name.

`delivery add MANIFEST` and `delivery derive VIDEO` record `delivery/1` documents. A delivery lists the records an
approved output used and the links between them; every use and link has an evidence class: `sha256` (the engine
re-hashes the real files: a use is the delivered output itself; a link needs equal files or the hash of the `to`
file inside the `from` file), `content` (whole rows, all rows; the document must compare exactly the link's two
ends and the engine re-runs the comparison), `frames` (at least 8
pre-encode frames equal to the decoded delivery frames) are strong; `similar` and `path` are weak and never
promoted. A claim the engine cannot measure on the real files falls to `path`. A manual delivery counts only under a confirmed `plan-approve` that lists it; a derived one only while the
`select` decisions it comes from are effective. AR32 grades the result.

Adapters implement `scan(root) -> [Candidate]` and `load(candidate) -> LegacyRecord` (`adapters/__init__.py`).
Built in: `physanim-clip` (rev 1 `npz` + sidecar, keys on the 600 Hz grid, `qvel` by central difference of the keys)
and `reference600`. Legacy events are kept in the normalised metadata copy and the originals zip; they become an L2
layer only when the adapter can supply a rig (`add` refuses events without one). Source file names never enter the
catalog or an object: provenance keeps `path_sha256` only.

Shared helpers added for this package live inside `motion_archive` (`normalise.py`, `delivery.py`, `gates_runner.py`);
`addcmd.AddRequest` gained `kind`, `take` and `redact_sources`.

## Target repository, sync and restore drill (A5)

* **Setup.** `init` inside a git work tree appends `!/<root>/objects/**` to the work tree's `.gitignore` when a rule
  such as `*.npz` or `*.png` would hide the objects, and then measures it with `git check-ignore` for every object
  extension the archive writes. If something else still wins, `init` exits 1: objects that git ignores are left out of
  a commit without a word. `doctor` repeats the measurement (`AD09`) and checks that catalog parts use `merge=union`
  (`AD10`). `examples/pre-push.sample` is a pre-push hook that reads the ref list once and ends with
  `git lfs pre-push`.
* **sync.** Refuses (exit 1, nothing committed) when the LFS filter or routing is missing, when git ignores objects,
  when any blob of the objects folder in the index is not an LFS pointer (the whole index, not only new files), and
  when AR13 is at FAIL. After `--push` it measures the remote: an empty throwaway clone fetches the pushed commit and
  `git lfs fetch` must bring every pointed-to object with its declared size (`remote_lfs_measured`,
  `lfs_missing_remote`). Only the objects this push adds are fetched (the pointers the old remote tip did not hold; the
  first push, or an old tip not known here, measures all of them), so the cost is the size of the new objects once:
  GitHub LFS bandwidth is counted per account, not per repository. A missing object, or a check that could not run, is exit 1; the line `ar41` is an INFO
  note that bandwidth is not measurable. The drill is the full restore measurement.
* **AR13** is the share of `[budget] lfs_quota_gib` used by the objects: WARN from 0.5, FAIL from 0.9. AR41 is an
  INFO line (bandwidth cannot be measured locally) and is never a pass. At WARN a new run enters with
  `objects: "deferred"`: `verify` says AR04 WARN, `ls` marks the line `deferred`, `export` is not measured. Uploading
  deferred objects is a decision for a person.
* **drill** `motion-archive drill --remote URL --id ENTRY [--work EMPTY_DIR]` clones the remote into an empty folder
  outside the repository, runs `git lfs pull`, checks that every local catalog event is in the clone, that every LFS
  pointer has its object with the declared size, runs a full `verify` (there is no `--quick` drill) and exports
  `ENTRY` at 30000/1001. Without a usable Blender the export step is not measured, so AR30 is NOTM (exit 1), never a
  pass. The result is a `drill/1` object and a `drill` event. Run it right after the first import, after big imports
  and about every three months.
* **merge=union** is measured with a real `git merge` of two clones in the tests. Whether the hosting service honours
  it for its own merge button is **not measured**; archive commits go straight to the branch with `sync`.

## Pipeline stages: archive, bind, render (A5)

```sh
motion-archive stage archive --l1 ... --model ... --l0 ... --run-json run.json --gates gates.json --json archive.json
motion-archive stage bind    --video V --out build/bind [--no-blend] --json bind.json
motion-archive stage render  --video V --output out.mp4 --run-json render/run.json [--bind-inputs build/bind/bind-inputs.json]
```

* `stage archive`: `--gates` is required in practice: without a gate document AS00 is NOTM (exit 1) and nothing
  enters, because a run that brought no gate result is not a passed run. A run that did not pass its own gates does not enter; AR13 FAIL adds nothing, WARN defers the
  objects (stage WARN); `add` is idempotent. The receipt is `gate-result/1` and `AS01` carries `detail.entry_id`.
* `stage bind` (before the render): for every slot that has a valid, effective, confirmed `select` it writes the L1
  or take file, a `.blend` (unless `--no-blend`, which the receipt records as SKIP) and `bind-inputs.json` with
  their hashes. No recorded choice, or a requested slot without one: exit 1 and the render must not run. It never
  chooses; the GPU lock is taken only when one is configured.
* `stage render` (after the render): compares the `inputs` list the render wrote into its `run.json` with the bound
  choices (AR40) and writes a `render` event on PASS or WARN (never on FAIL, NOTM or a run.json with an `error`).
  No `inputs`: NOTM. AR40 compares what a render DECLARES. It is **WARN ("declared only")** unless the render's
  `run.json` says `"inputs_basis": "opened"`, meaning it hashed the bytes it opened; only then is it PASS. The studio
  render does not say that yet, so its AR40 is WARN. Only the chosen L1/take hashes enter the catalog; hashes of
  bound `.blend` files are vouched for by the bind list at record time and are not stored, so a later `verify` and
  `delivery derive` stay clean. A render without `inputs_basis: "opened"` (a claim of the renderer itself, which the
  engine cannot verify) gives `path` evidence in a derived delivery: AR32 is then WARN or FAIL, never PASS. `verify` runs AR40 over every `render` event against the choices of its time.
* **`bind` is opt-in and stays opt-in.** No stage makes it mandatory. Make `bind` and `render` mandatory in a
  pipeline manifest only after the renderer reads its motion from the bound files and records
  `"inputs_basis": "opened"`; until then every render ends at most WARN at AR40. `examples/pipeline.toml` shows the order.
* **Lint case folding.** `lint` folds case like the JavaScript leak-guard for the four characters that Python would
  fold into ASCII (dotless i, dotted I, long s, Kelvin letter). It is not an exact copy: a range such as U+0100 to
  U+017F matches ASCII i and I in Python but not in JavaScript, and a pattern `s` matches the long s in JavaScript
  but not here (that letter is non-ASCII and caught by the ASCII rule anyway).

## Generators and the combination sweep (A7)

`generate --choice EVENT_ID` runs one sweep for one recorded human request. The request is a `choice` event with
`answer = generate` and a valid confirmation (written by the workflow package, never by this one). Without an
effective request, or when the request has already been used, nothing is called and nothing is written.

```sh
motion-archive generate --choice <event id> [--sweep-size K] [--generator NAME] [--seed S] [--diversity farthest|kmedoids] [--slot-file F] [--json ar.json]
motion-archive generate --replay <sweep sha256> --index I --slot-file F
```

```toml
[generate]
plugins = ["motion_archive.generate.toy:ToyGenerator"]   # or "relative/path.py:ClassName" (relative to this file)
default = "toy"
sweep_size = 64
diversity = "farthest"                                    # or "kmedoids"
gate_workers = 0                                          # 0 = CPU count - 1
```

* A generator (`generate/api.py`) declares `axes(slot)`, `max_batch`, `budget_s`, `niche` (two descriptor names and bin
  counts) and answers `run_batch(params, out_dir)`. There is no per-item call. The engine knows no sport, scene or
  model name; `SlotSpec.hints` is opaque to it. A result carries the clip, its model file and its `l0` source.
  A GPU generator must also declare `backend` (`warp` or `mjx`).
* The engine builds the grid from the axes (a deterministic SHA-256 shuffle picks `K` combinations when the grid is
  larger; the seed is recorded), takes the GPU lock once for the whole sweep, calls `run_batch` in `ceil(K / max_batch)`
  batches, runs the configured gates (`[import.gates]`, kind `motion`) on the CPU, and keeps a candidate only when
  `classify` says stable. A candidate with nothing measured is `SKIP` and does not stay; a missing tool or clip is `NOTM`.
  A configuration where no gate applies to motions is an error before anything runs.
* Shortlist: descriptors are normalised by median and IQR over the candidates that passed (a zero-IQR dimension, or one
  that is not measured for every candidate, is dropped and listed). Each filled niche cell keeps its best candidate
  (one pass, no mutation loop: the "elite per cell" part of MAP-Elites, Mouret and Clune 2015). The shortlist is the
  farthest-point selection among the elites (Gonzalez 1985), or PAM medoids (Kaufman and Rousseeuw 1990) with
  `diversity = "kmedoids"`. Ties go to the smaller combination index. **This only orders and shortens a list. Archive
  motions are never selected by code: the person chooses, locally, with a confirmation.**
* Too few passing candidates: all of them are listed, the missing count is reported ("ask the person first"), and the
  list is never filled with failed, unmeasured or repeated candidates. Nothing passing: exit 1.
* One request, one sweep. The run holds a per-request claim (an OS file lock under `archive/.pending/`), so a second
  process for the same request is refused ("already being generated"). The acceptance is ordered so that a stop in the
  middle is finished, never repeated: under one writer lock the request is checked again, the `sweep/1` recipe goes into
  the object store and one `generate` event is written (`shown` and `kept` name the entries, whose ids are the clip
  digests and are known before the `add` events exist); only then the shortlisted passing candidates are added as
  `variant` (parent relation `sweep` to each `SlotSpec.base` id; without a base the title carries
  `<generator> sweep <sweep12> params <params12>`). If the process stops after the `generate` event, running the same
  request again finishes the missing `add` events from `archive/.pending/<sweep>/accept.json` and starts no sweep
  ("no new sweep was run"); if the staged candidates are gone it refuses and the person must ask again. `verify` reports
  a `generate.kept` id that is not in the archive as a WARN on `AR06`. All candidates of the sweep stay in the
  git-ignored `archive/.pending/<sweep>/` until `clear_pending` is called after the decision. The recipe holds axes,
  seed, `k`, batch size, generator name, version and file hash, engine commit and one summary row per combination (no
  arrays). `verify` follows the recipe reference, so it is not an orphan.
* Gates written for each sweep (`--json`): `AR35` (the recipe covers its batch: PASS when every combination was
  returned; NOTM when none was returned or the budget skipped batches; FAIL for a missing, repeated or unknown index,
  which is an internal error, exit 4, and the FAIL document is still written), `AR36` (no per-item calls: SKIP for a
  CPU generator, NOTM when a GPU generator made no call), `AR37` (every shortlisted candidate passed: NOTM when nothing
  was shortlisted). Unmeasured work is never PASS, so `overall` of a sweep that shows nothing is not PASS.
* `--replay` runs one recorded combination again and compares the motion digest with the recipe: "reproduced", or a
  warning "not bit-reproducible" (a GPU may sum in another order), or, when the generator version or file hash differs
  from the recipe, a warning that names the changed generator. It writes nothing.
* The engine ships a toy generator only (`generate/toy.py`, a synthetic hinge chain, CPU, axes `amp x freq x seed`).
* Honest limit: a terminal confirmation cannot prove that a person typed it; a hand-written `choice` line with the
  right number looks the same to the fold. The guard here is the one `A1` gives: a decision counts only when the fold
  finds a valid confirmation.

## Commands and exit codes

`init`, `add`, `annotate`, `status`, `retract`, `ls`, `search`, `show`, `verify [--quick]`, `sync [--push]`,
`doctor`, `config get|set`, `decisions init`, `import-legacy plan|approve|apply`, `delivery add|derive`, `export`,
`generate`, `drill`, `stage archive|bind|render`, `gc` (always exits 2).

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
`MOTION_ARCHIVE_BLENDER_SCRIPTS`. The preview grid draws its labels with one font file: `MOTION_ARCHIVE_FONT` names it
(a `.ttf` path); without it a fixed per-OS font is used and a missing font is an error (see `docs/MOTION_WORKFLOW.md`).

## Gates

`verify` writes `gate-result/1` with `--json PATH`. A1 implements AR01-AR15, AR17, AR33 and the INFO line
AR41; A5 adds AR30 (`drill`), AR40 and the stage gates `AS00-AS05`; A3 adds AR16, AR32 and AR38; `doctor` uses `AD01-AD08`. See `docs/GATE_RESULT.md` for the whole `AR` namespace.

## Development

```sh
cd modules/motion_archive && uv sync --locked && uv run --locked python -I -m pytest -q
```

Tests use synthetic data only. Some tests start git and git-lfs and are skipped without them.
`MOTION_ARCHIVE_TEST_CRASH_AT=after_object|before_replace|after_replace` and `MOTION_ARCHIVE_TEST_NOW` are
test hooks.
