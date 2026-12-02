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
| use candidate N | `motion-archive select VIDEO SLOT --why "reason"` | `select`, one `suitability` note per rejected candidate and one for the reason |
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
   candidate number for `select`, the count (or 0 for stop) for `choose`. A call whose stdin or stdout is not a real
   terminal is refused (exit 2) before anything is written. An agent, a pipe or a script cannot produce the record.
2. **Decisions-file mode.** The person points the archive at a file of their own (`motion-archive decisions init PATH`
   or `config set human-choice.log-file PATH`; there is no default name, a missing or unset file is an explicit error,
   `doctor` checks it). The decision carries `--quote` (English) and `--quote-at` (the timestamp); both must be found
   verbatim in that file, the quote must name the answer, the video and the slot, and one quote confirms one decision.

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

AR34 checks the finished file against the event (pixel size, frame count, empty cells black, filled cells not flat,
camera hash equals the profile's hash); AR36 checks that there was one Blender process, at most one lock acquisition and
one ffmpeg build. The grid video does not enter the archive; it stays in `archive/.pending/previews` (git-ignored).
The `preview` event records the candidates in cell order, the grid hash, the camera hash, the per-cell display offsets,
the per-cell export receipts and the render receipt.

## Honest limits

- A confirmation says that someone typed the answer (or that the quote is in the file). It does not prove that the
  video was watched; the record binds the hash of the grid only.
- A script that drives a pseudo terminal in terminal mode, or anyone who can write the decisions file in log mode, can
  imitate the confirmation. Neither mode is tamper-proof.
- The engine cannot stop someone who never uses the archive and hands a file straight to a render. The rule is applied
  on the archive path (`export --for-video`, AR39) and in the pipeline `bind` stage.
- Anyone who can edit the configuration or the catalog files can change the rule. A change is only made visible
  (git history, `verify`).
- AR36 counts only the engine's own GPU calls. A generator that starts per-item GPU jobs inside `run_batch` is not seen.

## The optional `human-choice/1` mark

`human.build_mark` describes a confirmed `select` for local outputs (a `.blend`, a sidecar). It holds no name, quote or
path, `[human-choice] mark = false` turns it off, and `human.strip_mark` removes it. It must never reach a delivered
video: strip it before anything leaves the machine. The `export` command does not write it.
