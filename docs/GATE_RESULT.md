# gate-result/1

One JSON format for the result of every gate-style check (studio audit, `mjbx check`, `render_qa` screen
gates, physanim feasibility). Code: `python/src/render_qa/gates.py` (standard library only).

## Document

```json
{"schema": "gate-result/1", "tool": "mjbx check", "tool_version": "0.1.0",
 "inputs": {"clip.npz": "<sha256>"},
 "gates": [{"id": "X03", "name": "model digest matches", "status": "FAIL",
            "value": 1.0e-6, "threshold": "<= 1e-9", "lesson": "R7,B12", "detail": {}}]}
```

| Field | Type | Rule |
| --- | --- | --- |
| `schema` | string | exactly `gate-result/1` |
| `tool`, `tool_version` | string | non-empty |
| `inputs` | object | file name to hash string: non-empty, no control characters. A sha256 hex digest (`gates.sha256_file`) is the convention and is enforced by `strict` (below); some producers record other tokens |
| `gates[].id` | string | `^[A-Z]{1,3}[0-9]{2,3}$`, unique inside the document |
| `gates[].name` | string | non-empty, no control characters; English by convention, printable ASCII is enforced by `strict` (below) |
| `gates[].status` | string | `PASS`, `FAIL`, `WARN`, `SKIP`, `NOTM`, `INFO` |
| `gates[].value` | any JSON | measured value; no NaN or Infinity (strict JSON), nested at most `gates.MAX_DEPTH` (64) levels. A non-finite measurement is `null` plus `detail.nonfinite` (below) |
| `gates[].threshold` | string or null | the rule as text, for example `<= 1e-9` |
| `gates[].lesson` | string or null | free tag, for example `R7,B12` |
| `gates[].detail` | object | extra data; optional |

`id`, `name` and `status` are required; the other gate keys may be absent. Unknown keys are rejected so a
typo cannot hide a field.

`NOTM` means the gate applies but could not be measured. It is never a pass.

### Field rules and `strict`

The default validator (`gates.validation_errors(doc)`, `gates.validate`, the writer) and
[`gate-result-1.schema.json`](gate-result-1.schema.json) check the same rules (one test runs the same fixtures through
both). Two rules are opt-in because existing producers record other tokens: `strict=True` (CLI `--strict`) requires every
`inputs` value to match `^[0-9a-f]{64}$` and every gate name to be printable ASCII. Not expressible in JSON Schema and
checked only by `gates`: duplicate gate ids and the nesting depth cap. Patterns follow ECMA-262; a Python `re` based
schema engine treats `$` as matching before a final newline, so use `fullmatch` or an ECMA engine.

### Non-finite measured values

Strict JSON has no NaN or Infinity, and a value that could not be measured never passes. The rule has two parts.

- **Status.** A non-finite measurement on a counted row is `NOTM`: `gates.from_audit_row` turns a `PASS` or `WARN` row with
  a non-finite value into `NOTM` and keeps the producer's status in `detail.audit_status`. `FAIL`, `INFO`, `SKIP` and
  `NOTM` rows keep their status. `overall` adds a defence: a `PASS` or `WARN` gate whose `detail` has a non-empty
  `nonfinite` or `non_finite_value` counts as `NOTM`, whoever wrote it. The Rust writer (`mjbx-io`) follows the same
  status rule.
- **Representation (the two writers differ; both are valid).** The Python mapping writes `value: null` and
  `detail.nonfinite`, an object that names each place and token (`{"value": "NaN"}`, `{"value[1]": "-Infinity"}`,
  `{"value.p95": "Infinity"}`). It used to write the strings `"NaN"` / `"Infinity"` into `value` (a type change). The Rust
  writer omits `value` and writes `detail.non_finite_value`. Unifying the key name is a follow-up; consumers read either.

The pipeline summary (`summarize_gates`) prints `value=NaN` for such a row.

## Identifier namespaces

| Prefix | Owner |
| --- | --- |
| `C01`-`C32` | studio `audit.py` (existing, unchanged) |
| `C33`-`C36` | studio, registered checks (flight, profile, CoM kink, racket) |
| `X01`-`X10` | `mjbx check` |
| `V01`-`V10` | `mjbx verify` (clip file checks, package D2) |
| `T01`-`T12` | `mjbx selftest` (the checker's own negative cases, package D2) |
| `S01`-`S07` | `render_qa.screen_gates` |
| `RS01`-`RS02` | `resource-sampler` (`gate-result.json` next to `measurement.json`; table below) |
| `IP01`-`IP06` | `mjbx-blender plan` (import plan, package D5; not `P01`-`P06`, which are `render_qa.provenance`) |
| `P01`-`P06` | `render_qa.provenance` |
| `F01`-`F07` | physanim feasibility (`modules/physanim`); `F07` is the WARN-only flagged-sole penetration gate (below) |
| `WK01`-`WK03` | `physanim.walk_gates` (package F4h): stance foot slide, no flight phase, loop over a full stride pair; rules and pre-registered thresholds in `modules/physanim/docs/WALK_GATES.md` |
| `W01`-`W13` | `mjbx-blender verify-apply` (what Blender holds after the write; `W01`-`W10` package D5, `W11`-`W13` adaptive plan, package D7) |
| `SP01` | `mjbx-blender export-plan` (sample frames; not `S01`, which is `render_qa.screen_gates`) |
| `E01`-`E08` | `mjbx-blender finish` (export gates, package D5) |
| `DT01`-`DT03` | `mjbx-blender check-transfer` and every `apply_clip` / `export_clip` run (dense transfer tolerance, package D5) |
| `RD01`-`RD03` | `mjbx-blender plan --mode adaptive` (reduction converged, keys vs dense, pinned ticks; package D7) |
| `AT01`-`AT03` | `mjbx-blender check-adaptive` (render-frame error, verified against the plan's tick count, stride and frame set, else NOTM; pinned-tick error incl. every clip event, FAIL if an event tick is not a key, NOTM or (with `--allow-unknown-contacts`) WARN when the events are unknown; all-tick error; package D7) |
| `MB01` | `mjbx-blender check-adaptive` (explicit motion blur state and shutter-sample error; fewer samples than one per half tick is NOTM; package D7) |
| `SP02` | `mjbx-blender shutter-plan` (shutter sample times; package D7) |
| `GT01`-`GT04` | `mjbx-blender export-gltf` / `check-gltf` / `check-gltf-import` (glTF LINEAR preview round trip; package D7) |
| `AR01`-`AR41` | `motion-archive` (`modules/motion_archive`); table below |
| `AD01`-`AD08` | `motion-archive doctor` |
| `SH01`-`SH11` | reference backend shadow run (`physanim.ref_backend`, package D9; document `shadow-ref/1` holds one gate-result per tangent rule) |
| `QA01`-`QA08` | `modules/mjbx/tools/d8_gate_report.py` (package D8): `QA01` Windows ASan selfcheck (heap, stack, use-after-free), `QA02` Windows ASan workspace run, `QA03` Linux ASan and LSan (selfcheck incl. a leak, workspace), `QA04` Linux Valgrind, `QA05` Miri on a pure-Rust crate, `QA06` PyO3 boundary growth (100 000 calls per call shape, at most 1 MiB, refcount drift 0), `QA07` fuzzing (10 minutes per target), `QA08` all of them. A runtime that is missing, a selfcheck that did not run, or a test count below its floor is `NOTM`, never `PASS`; a tool that does not report its own deliberate bug is `FAIL` |
| `FM01`-`FM04` | `render_qa final-mux` (encoded deliverable frame count, A/V duration alignment, integrated loudness against a configurable target (default -14 LUFS, a platform convention, not the EBU R128 broadcast target of -23 LUFS) and true peak (default -1 dBTP, EBU R128 ceiling), and optional `INFO`-only freeze/duplicate summary; FM01 without an expected frame count and FM03 without a measurable loudness are `NOTM`, FM03 carrying the reason in `detail.error`) |
| `ST01`-`ST06` | `render_qa stitch-audit` (sectioned renders: ST01 exact per-section frame count, FAIL on mismatch and NOTM without `--expected-frames`; ST02 freezedetect over the concat filter, a freeze touching a join; ST03 full-frame and per-cell duplicates at native size with runs of 2-4 duplicates inside real motion (a join transition, where the keyframe step hides a repeat from the frame-level test, is judged relative to the neighbouring motion on 8x8 blocks, or by block SSIM when nothing moves), `PASS` without a stop; ST04 outlier runs of 1-5 frames, `--intended` excludes declared flash/pop/glitch/cut events; ST05 source clip frame rates and regular duplicate pattern, `NOTM` when any source is unreadable; ST06 mean L* across each seam, a measurement that is `PASS` when measured. ST02-ST05 are `WARN` by default and `FAIL` only with `--strict`; sections of different size are `NOTM`, never scaled) |
| `GL01`-`GL02` | `render_qa glyph-check` (font cmap covers the Turkish default set; font cmap covers the given text; a missing glyph is `FAIL` because the cmap lookup is exact, an unreadable font is a usage error, not a gate row; coverage is the union of the `--font` list and does not prove a non-empty outline) |

The validator checks the id shape only; it does not enforce the namespace table.

## F07: flagged sole penetration (WARN only)

`F07` (`physanim.flight.measure.f07`) is computed inside `measure()` from the same sole-height arrays as F01-F03:
the deepest flagged (stance) sole below the floor over the judged span. The generator records the same number as
`stance_penetration.output` in `run.json`; a test pins the two as equal. `measure()` never reads `run.json`.

| Input | Status |
| --- | --- |
| `max_m` <= 5 mm (F03's own tolerance; exactly 5 mm passes) | `PASS` |
| `max_m` > 5 mm | `WARN` (never `FAIL`) |
| record null or missing (no flagged sample in the span, or the arrays could not be measured), `max_m` missing, not a finite number or negative | `NOTM` (never `PASS`) |

Precedence is the one of `overall`: a `WARN` makes the overall verdict `WARN` (not a clean `PASS`, exit code 0
unless another gate is `FAIL` or `NOTM`), a `NOTM` makes it `NOTM`. The F01-F06 thresholds are unchanged.

Legacy gate documents are not re-judged. A `gates.json` written before F07 existed has no `F07` row. `measure()`
and its own accounting require the row, but the readers of a finished document (`render_qa.gates`, the Rust
reader, `motion_archive`) do not require any particular id, so such a document still reads as `PASS` when its other
rows pass. Re-run `measure()` on the stored reference to get an `F07` row; do not treat a missing row as measured.

## Exit codes (all tools)

| Code | Meaning |
| --- | --- |
| 0 | overall verdict PASS or WARN |
| 1 | any gate FAIL or NOTM, or nothing measured (empty list, or only SKIP / INFO) |
| 2 | usage error |
| 3 | I/O error |
| 4 | internal error |

`gates.exit_code(doc)` returns 0 or 1, and is 0 exactly when `overall(doc)` is PASS or WARN. Not measured is never a
pass: this matches the studio audit, which exits 1 for a FAIL or a NOT MEASURED result. The other codes belong to each
tool's own error handling.

`exit_code` is **stricter than the studio audit** in one case: a result with no gate that counts (an empty list, or only
SKIP and INFO) is NOTM here, exit 1, while the audit calls such a run PASS, exit 0.

An unknown status never passes. `overall` and `exit_code` accept unvalidated documents; a gate whose status is not one of
the six words (or a legacy word), is missing, is not a string, or a gate that is not an object, counts as NOTM, never as
"ignore". A FAIL elsewhere still wins. A malformed file read through `loads`/`read` raises `GateError` (a tool exits 3,
never 4): invalid JSON, NaN or Infinity, a duplicate key (a second `status` must not overrule the first), nesting that
exhausts the parser (`RecursionError`), bytes that are not UTF-8.
`gates.overall(doc)` gives one verdict: FAIL, else NOTM (any NOTM, or nothing measured), else WARN, else PASS.

### WARN from style thresholds, and `--strict-style`

A `WARN` row is how a provisional or style (`S`) threshold reports a violation without failing the run (see
[THRESHOLDS.md](THRESHOLDS.md)). Today only `render_qa.screen_gates` S01, S02, S03 and S07 (and, outside this format,
the remotion-kit `TextFloorGuard`) do that: they write `WARN` by default and write `FAIL` for the same violation under
`--strict-style`; the tool then exits 1. The other `render_qa` tools that carry `S` tags (`cut-jump`, `audio-sync`,
`color-check`, `head-angle-error`, `grid-shimmer`, `final-mux`) still write `FAIL` and have no `--strict-style` flag.
Nothing turns a `NOTM` into a `WARN`.

## resource-sampler gates (`RS01`, `RS02`)

`resource-sampler` writes `gate-result.json` (gate-result/1) next to its backward compatible `measurement.json`
(same verdict in `result`, the same record in `data.machine_load`). The document has closed keys, so the load
record lives in **`RS01.detail.machine_load`**, never on the top level.

| Gate | Meaning | Status |
| --- | --- | --- |
| `RS01` | the machine was clean before **and during** the run (`value` is the label `clean`, `noisy` or `unknown`) | `PASS` for `clean`; `NOTM` for `noisy` or `unknown`; `WARN` for the same two with `--allow-busy` |
| `RS02` | the command exited 0 and a render phase was measured (2+ frame events) | `PASS`; `FAIL` (non-zero exit or no frame event); `NOTM` (ran, but phase split not measured, e.g. one frame event); `SKIP` (command not started) |

| Situation | RS01 | RS02 | Verdict | Exit |
| --- | --- | --- | --- | --- |
| clean machine, command ok | PASS | PASS | PASS | 0 |
| noisy or unknown before the run, no `--allow-busy` (command not started) | NOTM | SKIP | NOTM | 1 |
| clean before, noisy or unwatched during the run, no `--allow-busy` | NOTM | PASS | NOTM | 1 |
| noisy or unknown, `--allow-busy`, command ok | WARN | PASS | WARN | 0 (the exit code of WARN above) |
| `--no-machine` | NOTM (WARN with `--allow-busy`) | | NOTM / WARN | 1 / 0 |
| a single frame event (no render phase measured) | PASS | NOTM | NOTM | 1 |
| the command crashed or no frame events, any machine state | any | FAIL | FAIL | 1 |

A dirty machine is never a FAIL and a crash is never a NOTM. `machine_load` holds `label`, `allow_busy`, `reasons`
(what was noisy), `telemetry_gaps` (what could not be observed), `gpu_watched`, the `thresholds` used, the
`before` window and the `during` statistics (external CPU, external GPU, RAM). Details and the reasons for the limits:
[CONFIG.md](CONFIG.md), section "Machine load".

## Reading and writing

- Writer (`gates.dumps`, `gates.write`): validates first, emits ASCII-only JSON, English statuses only.
  Writing is atomic (temp file, then rename) and always uses LF line endings.
- Reader (`gates.loads`, `gates.read`; a UTF-8 BOM is accepted): first maps legacy verdict strings to English, then validates.
  Duplicate keys, NaN/Infinity and over-deep nesting raise `GateError`.
- `gates.write` names its temp file per call (pid, thread id, random suffix) and retries a Windows `PermissionError` on the
  rename a few times, so concurrent writers of one path all succeed (the last rename wins).
- Legacy strings are read and never written. They are the Turkish words for passed / failed / not measured
  (`GE\u00c7T\u0130`, `KALDI`, `\u00d6L\u00c7\u00dcLMED\u0130` in unicode escapes), their ASCII-folded forms, and the audit
  report verdict wordings `NOT MEASURED` and `PASS (warnings)`. The table is `gates.LEGACY_STATUS`; the
  source and tests use unicode escapes so the files stay ASCII.
- The status text is NFC-normalised before the lookup, so a decomposed (NFD) legacy word maps like the precomposed one.
  Only ASCII space, tab, CR and LF are stripped around the word; other padding (NBSP, U+3000, U+2028, U+0085, the C0 separators) raises. Nothing else is folded: lower case, a cedilla letter with an ASCII-I ending (`GE\u00c7TI`), an ASCII C with a dotted I,
  full-width letters and trailing junk all raise `GateError`. Guessing could turn a failure into a pass.

## Command line and schema

```
python -m render_qa.gates validate FILE [--strict] [--legacy]
```

Exit 0 valid, 1 readable but invalid (errors on stderr), 2 usage error, 3 unreadable (missing, not UTF-8, not strict JSON,
duplicate key, nested too deeply). `--strict` adds the opt-in rules above; `--legacy` also accepts the legacy status words
(the reader form). The JSON Schema [`gate-result-1.schema.json`](gate-result-1.schema.json) lets a non-Python producer
(`mjbx check`, a JS board builder) check its output in CI; it accepts and rejects the same fixtures as
`validation_errors` (`python/tests/test_gates_hardening.py`).

## Studio audit mapping

`gates.from_audit_report(report)` accepts an `audit.Report` (anything with `.rows`), a list of row dicts, or a whole `audit.json` dict (rows under `checks`)
(`id, check, status, value, threshold, lesson, note`):

| audit row | gate-result/1 |
| --- | --- |
| `id` | `id` |
| `check` | `name` |
| `status` | `status` (legacy strings mapped) |
| `value` | `value` (numpy values become plain numbers; NaN or Infinity become `null` plus `detail.nonfinite` and a `PASS`/`WARN` row becomes `NOTM`, see above) |
| `threshold` (the `threshold` argument of `Report.add`) | `threshold` as text |
| `lesson` (the `lesson` argument, after the lesson-table lookup) | `lesson` as text |
| `note` | `detail.note` when non-empty |
| `addon` (add-on module tag) | `detail.addon` |

### Add-on rows and the audit exit code

The studio audit tags rows that come from add-on modules (`C33`-`C36`) with `"addon": "<module>"`. In `report-only` mode
(the default) such rows are shown but excluded from the audit verdict and exit code; `enforce` counts them. A gate result
that listed them as ordinary gates would disagree with the audit exit code. `gates.from_audit_report` therefore reads the
mode recorded in the audit: `audit.json["addons"]["mode"]` or `report.enforce_addons`. The `addons_mode` argument supplies it only when the input records none; an argument that disagrees with a recorded mode, and an `addons` block that is not an object, raise `GateError`.

| Mode | Tagged add-on rows become |
| --- | --- |
| `enforce` | ordinary gates (counted) |
| `report-only`, `off` | `INFO` gates with `detail.report_only_status` (the audit's own status), visible but never counted |
| any other value | `GateError` |
| unknown (a bare row list without `addons_mode`, or no `addons` block) | ordinary gates (counted): the stricter reading |

With a mode, `overall` of the result equals the audit exit code, except in the documented stricter case above (nothing
that counts was measured). An unknown row status is a `GateError` in every mode. The audit itself is not changed by this
module.

## Motion archive gates (`AR`)

Written by `motion-archive verify` (and `add` for AR14 and AR15). Package A1 implements the gates marked A1; the
others are reserved for the packages named in the last column. A gate that applies but cannot be measured is `NOTM`.

| Id | Meaning | Package |
|---|---|---|
| `AR01` | catalog lines parse, match the schema and are canonical bytes (unknown keys, floats and unknown event types fail) | A1 |
| `AR02` | event ids are unique and equal the hash of their line | A1 |
| `AR03` | object hash equals its name (`NOTM` with `--quick`) | A1 |
| `AR04` | referenced objects exist (`WARN` for deferred objects) | A1 |
| `AR05` | objects are materialised (an LFS pointer is `NOTM`: run `git lfs pull`) | A1 |
| `AR06` | lineage is acyclic and every parent exists | A1 |
| `AR07` | every catalog line and text object passes lint | A1 |
| `AR08` | looks reference existing bases (`SKIP` without looks) | A1 |
| `AR09` | no orphan objects (`WARN`, nothing is deleted) | A1 |
| `AR10` | stored digests and identifiers recompute (`NOTM` with `--quick`) | A1 |
| `AR11` | `quality_at_add` and `group` labels agree with the recomputed quality and `classify()` | A1 |
| `AR12` | objects are routed to git-LFS (`SKIP` outside a git work tree) | A1 |
| `AR13` | LFS storage share of the quota: `WARN` at 50 %, `FAIL` at 90 %. `sync` refuses at `FAIL`; the `archive` stage defers objects at `WARN` and adds nothing at `FAIL` | A1, A5 |
| `AR14` | the stored clip is a valid `motion-l1/1` (`NOTM` with `--quick`) | A1 |
| `AR15` | `run.json` digest and outputs match the entry | A1 |
| `AR16` | normalisation covers every leaf of an imported record: each leaf of an original JSON is mapped, dropped for a reason from a closed list (`absolute_path`, `machine_local`, `duplicate_of_field`, `derived_recomputable` with a re-run `recompute`), or kept only as a hash; floats compare by `repr` (`import-legacy apply`, before the first write) | A3 |
| `AR17` | observations of one entry agree on L0 and L2 (`WARN`) | A1 |
| `AR20`-`AR31` | Blender export gates | A4 |
| `AR30` | restore drill: clone, `git lfs pull`, local events present, LFS objects with their declared size, full `verify`, export at 30000/1001. Any step not measured (for example no Blender) is `NOTM`, never a pass (`drill`) | A5 |
| `AR32` | delivery evidence grade: every link of an effective `delivery/1` is `sha256`, `content` or `frames` (strong) or a weak class listed in a confirmed `plan-approve.weak_ok`; `PASS`, `WARN` (approved weak links), `FAIL` (unapproved weak link, or a document that contradicts its class; such a link cannot be approved and its candidate is never imported), `NOTM` (evidence document missing), `SKIP` (no effective delivery). Written by `import-legacy apply` and `verify` | A3 |
| `AR33` | human decisions are confirmed: every `plan-approve`, `choice`, `select` and the retract of one carries a valid `human-confirmation/1` (terminal: consistent typed text, reported as `WARN` because issuance cannot be verified on disk; log: a select needs a whole decision row naming number, motion (the id drawn in the cell), preview, grid, video and slot and found in the user's file, every other decision (choose, retract, approve) a whole row of its own grammar, checked field by field, `NOTM` when the file is not configured; two effective selects for one video and slot are a `FAIL`). There is no signature | A1, A6 |
| `AR34` | preview grid matches its event: pixel size and frame count of the finished file, empty cells black and filled cells not flat, camera hash equals the profile hash, cell order measured against the candidates' own frames (fingerprints in the receipt) the drawn numbers and the drawn motion ids matched to their position, a missing cell receipt is `WARN` (`preview`; `preview --recheck` re-measures an old event and gives `NOTM` when the grid file is not on this machine; `verify` lists that case as `WARN` (not measured here); `WARN` also when candidates are too alike to order or when the receipt names no font (older build); a grid drawn with another font than this machine uses measures `FAIL`, and with no font file here the drawn labels are not measured (`--recheck` WARN); never `PASS` for an unmeasured grid; a choice (`select`, AR39) needs the drawn motion ids measured: without them it is `NOTM`) | A6 (order not verifiable by picture or by drawn numbers is NOTM: the preview is marked unverified and cannot be selected; verified by drawn labels only is WARN) |
| `AR35` | sweep covers its batch: `run_batch` returned every index exactly once and the recipe has `k` rows (`FAIL` is an internal error, exit 4; `NOTM` when nothing was returned or the budget skipped batches) | A7 |
| `AR36` | no per-item GPU calls: the generator was called at most `ceil(k / max_batch)` times (`SKIP` for a CPU generator, `NOTM` when a GPU generator made no call); for `preview`: one Blender process, at most one lock acquisition and one ffmpeg build (`NOTM` when nothing was rendered) | A7, A6 |
| `AR37` | representatives passed the gates: every shortlisted candidate is `PASS` or `WARN` under `classify` (`NOTM` when nothing was shortlisted) | A7 |
| `AR38` | originals untouched and zipped: the source-tree fingerprint (relative path, size, mtime) is equal before and after, and the deterministic originals zip, read back, matches every member hash (`import-legacy plan` and `apply`) | A3 |
| `AR39` | binding has a recorded choice (a valid, effective, confirmed `select`; no signature is used, by owner decision of 2026-11-30; the local grid of its preview is measured again: `FAIL` when AR34 FAILs, `NOTM` when the grid cannot be measured here, never `PASS` for either; `WARN` when the grid was measured only partly but its drawn motion ids verified, carried into the gate and its `grid_warnings` detail; `NOTM` when the drawn motion ids were not measured, for example with no font file on this machine) | A4, A5 |
| `AR40` | render inputs equal bound entries: `FAIL` for an extra, missing or wrong input, or no recorded choice; `NOTM` when the render recorded no `inputs`; `SKIP` in `verify` without a `render` event. It compares DECLARED inputs only: `WARN` ("declared only") unless the render's `run.json` says `inputs_basis` is `opened`, which alone earns `PASS`; `opened` is the renderer's own claim that it hashed the bytes it read, and the engine cannot verify it. A delivery derived from a render without it has `path` evidence (weak), so AR32 is WARN at best (`stage render`, `verify`) | A5 |
| `AS00`-`AS05` | pipeline stage receipts (`stage archive`, `stage bind`, `stage render`): run gates passed (`NOTM` when no gate document was given), entry added (`detail.entry_id`), bound files, blend, bind inputs, render event | A5 |
| `AD09`, `AD10` | `doctor`: archive objects are not ignored by git (`git check-ignore`); catalog parts use `merge=union` | A5 |
| `AR41` | `INFO`: LFS bandwidth is not measurable locally (never a pass) | A1 |

`AD01`-`AD08` (`motion-archive doctor`): git work tree, git-lfs installed, LFS filter configured, objects routed to
LFS, pre-push hook, folder writable, named roots defined, human confirmation mode usable.
