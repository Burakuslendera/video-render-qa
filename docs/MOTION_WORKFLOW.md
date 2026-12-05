# Motion archive workflow: how a motion gets into a video

This is the workflow of `modules/motion_archive` for choosing an archived motion for a slot of a video. It is the
default behaviour of the command line; no flag or setting turns it off.

Never auto-select. A human picks from a numbered same-camera grid. Generation runs only on request, as one batched sweep. Choices, rejections and suitability notes are append-only. Only used and stable motions are archived.

## The flow

```text
motion-archive slot VIDEO SLOT [--context k=v]...
    1. candidates   narrow by context, rank, list. Selects nothing. (a `candidates` event records what was listed)
    2. preview      the first 1 to 5 candidates on ONE grid video: numbered, same camera, captions
    3. stop         the choice point. The last line is always: owner decides: run 'motion-archive select ...' or ...
```

At the choice point the person answers with exactly one command:

| Answer | Command | Writes |
|---|---|---|
| use candidate N | `motion-archive select VIDEO SLOT --why "reason"` | `select`, one `suitability` note per rejected candidate and one for the reason, all in ONE file replace (a crash leaves all of them or none) |
| make N new candidates | `motion-archive choose VIDEO SLOT generate N` | `choice` (answer generate) |
| stop | `motion-archive choose VIDEO SLOT stop` | `choice` (answer stop) |

`generate --choice EVENT` then runs the generator (see the README, "Generators and the combination sweep") and
`preview VIDEO SLOT --from-generate` shows what it kept. Generation never starts by itself, even when there are fewer
than `[workflow] min_candidates` candidates: the output then only adds a line saying that you may ask for more. One
candidate is a valid choice. With no candidate at all the command prints "none found" (exit 1) and the person may still
`choose ... generate N --basis <the empty candidates event>`; `select` always needs a `preview`.

## Where the choice is made

Always on the person's own machine, in one of two modes (`[human-choice] mode`, or the per-user file):

1. **Terminal mode (the default).** `select` and `choose` ask on a real terminal and the person types the answer: the
   candidate number for `select`, the count (or 0 for stop) for `choose`. The prompt names the preview (event id
   prefix) and the grid file (`preview_<hash>.mp4`) the number belongs to; when several previews of the slot are
   effective the person must name one with `--preview`. A call whose stdin or stdout is not a real terminal is
   refused (exit 2) before anything is written. A script that drives a pseudo terminal or a hidden console can still
   type; see the honest limits.
2. **Decisions-file mode.** The person points the archive at a file of their own (`motion-archive decisions init PATH`
   or `config set human-choice.log-file PATH`; there is no default name, a missing or unset file is an explicit error,
   `doctor` checks it). A `select` is confirmed by ONE whole line of that file, written after watching the grid; the
   decision is a field of the line, never free text:

   ```text
   <YYYY-MM-DD HH:MM> select <N> motion <12 hex> preview <12 hex> grid <12 hex> video <V> slot <S> [; free text]
   ```

   The `preview` command prints the row to copy. `<12 hex>` after `motion` is the id of the candidate in the cell: the
   same 12 hex characters are drawn in the top right corner of every cell of the grid, so the person copies what is on
   the screen. The measurement is not left to the person: before anything is asked or written, `select` (terminal and decisions-file
   mode alike) measures the local grid again (file hash, cell order, drawn numbers and the motion id drawn in every
   cell, all against the preview event) and refuses with exit 1, nothing written, when that is AR34 FAIL or cannot be
   measured here (NOTM; the grid is local only, so select on the machine that holds it). `stage bind` and
   `export --for-video` do the same for the preview behind the recorded select: AR39 is FAIL for AR34 FAIL and NOTM
   (never PASS) for AR34 NOTM. The row is refused (exit 1, nothing written) when `motion` is missing, is not hex, is shorter than 12
   characters, or is not the candidate recorded at that cell number in the order of the preview event. `<12 hex>` after `preview` is the prefix of the preview event id and
   after `grid` the prefix of the grid file hash the person watched (12 hex characters are 48 bits; a longer prefix up
   to the full hash is read too; an 8 character prefix is refused). The ids are content hashes of events and files that
   are already in the archive, so a collision would need a forged preview whose id or grid hash starts with the same 48
   bits as the real one, and the same preview, grid, video and slot would still have to be named. The number is read from the row, never from
   words around it (`--number` may only repeat it); the row must name the preview the select rests on, the grid hash of
   that preview, the video and the slot; it must not be older than the preview; a fragment of a line, a line that
   names another number, an older line and a line written for another (for example reordered) preview all confirm
   nothing and are refused with exit 1, nothing written; and one row confirms one decision. `verify` repeats every
   check (AR33).

   Every other decision is confirmed the same way, by one whole row (round-2 audit, B1): there is no older,
   fragment-based rule left. The row grammar is checked field by field against the event and a part of a line, a
   sentence that merely mentions the words, a row for another answer, count, event, plan, video or slot, and a row that
   is older than the event it rests on (the basis of a `choose`, the target of a `retract`) confirm nothing (exit 1,
   nothing written; in the catalog such an event is inert and AR33 FAILs):

   ```text
   <YYYY-MM-DD HH:MM> choose generate <N> basis <12 hex> video <V> slot <S> [; free text]
   <YYYY-MM-DD HH:MM> choose stop basis <12 hex> video <V> slot <S> [; free text]
   <YYYY-MM-DD HH:MM> retract <12 hex of the event id> [video <V> slot <S>] [; free text]
   <YYYY-MM-DD HH:MM> approve plan <12 hex of the plan id> [code <12 hex>] [; free text]
   ```

   `video` and `slot` follow `retract` exactly when the retracted decision (at the end of a chain of retracts) has them;
   `code` follows `approve` exactly when the approval names `--weak-ok` or `--drop` ids (the code is printed by
   `import-legacy approve`, the refusal message also lists the `weak_ok` and `drop` ids it stands for; the terminal mode
   types the first 8 characters of the same digest). `basis` is the event the choice relies on. A refused call prints
   the row to write. A row that already confirmed another decision is refused with exit 1 like every other failed
   check (exit 2 is for a wrong call, such as a pipe instead of a terminal).

   Migration note: rows written before round 3 (free text, a `select` without `motion`, a `choose` without `basis`,
   an `approve` with an 8 hex code) are inert now and AR33 shows them as FAIL. An inert old `retract` does not
   retract anything either, so a decision it targeted is effective again until it is retracted with a new row.

The mode is written into every record (`confirmation.mode`). There is no signing and no key handling. The cloud only
produces candidates and the grid video; it has no way to record a choice: the choice record is made locally and synced
afterwards.

## The preview grid

One Blender process renders every cell (Workbench engine, no materials, one flat colour per object) under one lock
acquisition when a GPU lock is configured (the lock is opt-in: nothing configured, nothing taken); one ffmpeg pass
builds the grid. Every cell goes through the same export path as `export --blender`, so the export gates AR20 to AR31
apply to each candidate; a candidate that fails them is not shown (it is reported, never replaced; `--show-failed`
shows it with a red frame). All cells use the same camera (`[preview.cameras.NAME]` or the built-in `front`), the
root of each clip's first frame is moved to the origin for display only, and a short candidate holds its last frame.
Captions per cell: number, duration, gate summary, previous use, suitability notes. Up to 3 cells sit in one row, 4 and 5
in a 3 x 2 layout with the empty cell black.

AR34 checks the finished file against the event: pixel size, frame count, empty cells black, filled cells not flat,
camera hash equals the profile's hash (this is a configuration comparison, not a measurement of the camera Blender
used), and the cell order. The order is measured twice. First, each cell is compared with a fingerprint of the
candidate's own rendered frame (written into the receipt, which the event hashes): a reversed or shuffled grid fails.
Candidates that look too alike to be told apart by picture are reported as not measured, never PASS: if the drawn
cell numbers verify, AR34 is WARN (order verified by drawn labels only, image fingerprint inconclusive) and the
preview can be selected; if the drawn numbers are not verified either, AR34 is NOTM, the preview event is written
with order_verified false, and `select` on it is refused (exit 1) until a preview with a verified order exists.
Second, the number drawn in each cell is matched against a template of each number: the digit must be the cell's
position. Third, the motion id drawn in the top right corner of each cell is matched against a template of the 12 hex
characters of the candidate recorded at that position in the event; a cell that shows another id fails AR34 (and
twin templates that cannot be told apart are WARN, never PASS). The id is what a `select` row copies, so the row is
bound to the event and not to a receipt file. `preview --recheck EVENT` repeats the measurement on the stored grid, and `verify` lists AR34 for every
effective preview (WARN when the grid file, which is local only, is not on this machine). AR36 checks that there was one Blender process, at most one lock acquisition and
one ffmpeg build. The grid video does not enter the archive; it stays in `archive/.pending/previews` (git-ignored). With `--out DIR` the
grid, its receipt and its cell receipts are written to `DIR` and also kept in `archive/.pending/previews` under the same
names (no path is recorded anywhere), because `select`, `stage bind`, `export --for-video`, `preview --recheck` and `verify`
look for the grid there. The copy in `archive/.pending/previews` is the one that is measured, so it is the one to watch before
choosing: the terminal `select` prints its path. A grid that was moved away or deleted is `NOTM` (not measured), never a pass.

Every label of the grid (cell number, caption, motion id) is drawn with ONE font file, named in the ffmpeg filter
(`drawtext` without a font file makes ffmpeg scan all system fonts through fontconfig in each process, which takes
seconds per call and may pick another face on another machine). The file is `MOTION_ARCHIVE_FONT` when that variable is
set, otherwise a fixed per-OS file (`arial.ttf` or `consola.ttf` in the Windows font folder, DejaVu Sans on Linux,
Arial on macOS). When none exists the command stops with an error that names the variable. The receipt records the
font's file name and sha256 (never its path). The drawn labels are measured against templates drawn with THIS machine's
font, so the font matters for `preview --recheck`: a receipt of an older build that names no font gives `WARN` when the
labels still verify; a grid that was drawn with another font than this machine uses is measured as `FAIL` (the labels do
not match the templates; make a new preview or point `MOTION_ARCHIVE_FONT` at the font the grid was drawn with); with no
font file on this machine the drawn labels and ids cannot be measured at all (`--recheck` shows `WARN`, "drawn numbers
could not be measured"). The picture-based order measurement does not need the font, but without the drawn motion ids it
only proves that the grid agrees with its receipt, and a receipt can be rewritten. Therefore `select`, `stage bind` and
`export --for-video` accept a grid only when the drawn motion ids were measured and verified (PASS or WARN with the ids
PASS); with no font file they give `NOTM` (nothing is written, AR39 is NOTM), never `WARN`.
The `preview` event records the candidates in cell order, the grid hash, the camera hash, the per-cell display offsets,
the per-cell export receipts and the render receipt.

## Honest limits

- A confirmation says that someone typed the answer (or that the row is in the file). It does not prove that the
  video was watched; the record binds the preview id and the hash of the grid only.
- Terminal mode cannot be verified after the fact: a catalog line written by hand and keystrokes injected into a hidden
  console look the same on disk as a person typing. `verify` therefore reports a terminal decision as AR33 WARN
  ("issuance not verifiable"), never PASS. A decisions-file decision is a self-check against a file the person
  controls; anyone who can write that file can write a row. Neither mode is tamper-proof.
- The test hook (`MOTION_ARCHIVE_TEST_HOOKS`) is honoured only in a process that has imported pytest; an environment
  variable set in a shell changes nothing. Code running inside the same process could still import pytest and set it,
  but such code can equally replace the console check itself.
- One effective `select` per video and slot. A second `select` is refused; to change a choice the first one is
  retracted (a retract of a decision needs a confirmation too). Two effective selects that arrive by other means (a
  merge) make AR33 FAIL and the AR39 binding is refused. The refusal of a second `select` is checked before the
  archive lock is taken, so two `select` commands started at the same moment can both write; this is fail-safe, not
  silent: AR33 then FAILs, `export --for-video` refuses the binding, and one of the two must be retracted.
- A `preview` event written without `order_verified: true` (an unverified order, or an event written by other
  means without the key) counts as unverified: `select` refuses it, the fold ignores a `select` on it and `verify`
  lists it as AR34 NOTM, whatever the stored grid measures today. `preview --recheck` and `verify` also compare the
  candidates listed in the receipt, and the entry id of each stored cell receipt, with the preview event in order; a
  receipt that disagrees with the event is a FAIL. A cell receipt that is missing next to the grid is WARN (not
  measured), never PASS. A forger who rewrites the receipt and the preview event still cannot change what the person
  saw: the id drawn in the grid is measured against the event, at `select`, at bind and in `verify`. The limit: a
  forger who renders a NEW grid video with wrong ids drawn into it (their own ffmpeg pass) passes that measurement;
  only a re-render from the L1 motion closes it, which is out of scope here and left for the follow-up.
- The engine cannot stop someone who never uses the archive and hands a file straight to a render. The rule is applied
  on the archive path (`export --for-video`, AR39) and in the pipeline `bind` stage.
- Anyone who can edit the configuration or the catalog files can change the rule. A change is only made visible
  (git history, `verify`).
- AR36 counts only the engine's own GPU calls. A generator that starts per-item GPU jobs inside `run_batch` is not seen.

## The optional `human-choice/1` mark

`human.build_mark` describes a confirmed `select` for local outputs (a `.blend`, a sidecar). It holds no name, quote or
path, `[human-choice] mark = false` turns it off, and `human.strip_mark` removes it. It must never reach a delivered
video: strip it before anything leaves the machine. The `export` command does not write it.
