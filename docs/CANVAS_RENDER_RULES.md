# Canvas render rules

Engineering rules for long 2D videos that are drawn frame by frame on a canvas in a headless browser (a page that draws
frame N on request, worker pages in parallel, ffmpeg for encoding), without Remotion. Measured on a 1080p60 film of more
than ten minutes rendered on one Windows machine with a hybrid CPU. Every rule names its symptom, the cause
(**M** = measured, **I** = inferred, **O** = open) and a detection step. Rules for Remotion scenes are in
[REMOTION_RENDER_RULES.md](REMOTION_RENDER_RULES.md).

Contents: [1 Speed and memory](#1-speed-and-memory) | [2 Hangs and failures](#2-hangs-and-failures) |
[3 Motion defects](#3-motion-defects) | [4 Checks before delivery](#4-checks-before-delivery) |
[5 Orchestration](#5-orchestration) | [6 Open items](#6-open-items)

## 1. Speed and memory

### 1.1 Low priority can pin the render to the efficiency cores
- Symptom: 3.6 frames per second while the machine looked mostly idle.
- Cause: **M**. Windows scheduled the low-priority render on the four efficiency cores only (those at 96 to 100 %, the
  others near 0).
- Rule: when nobody else uses the machine, set the affinity to the performance cores explicitly. Result: 16 to 33 frames
  per second for the same scenes.
- Detect: read the per-core load, not the total load, before tuning anything else.

### 1.2 Check free memory before blaming the other program
- Symptom: the render was about 40 times slower while another heavy program was open, and that program was blamed.
- Cause: **M** for a factor of about 6: too many parallel jobs had left 1.3 to 1.9 GB free, and with 6 to 7 GB free and the
  same program still open, half-scale speed went from 2.4 to 14.5 frames per second. **I** for the rest: only one render
  slot was allowed while that program was open. The share of the program itself was not measured.
- Rule: gate every new job on free memory (4 GB was enough here) and cap the number of jobs. Do not start a job that only
  waits for a render slot: it holds memory and does nothing.
- Detect: log free memory next to the frame rate.

### 1.3 A memory cap that is too tight hangs the browser
- Symptom: a worker page stops, CPU use falls to zero, the job never ends.
- Cause: **M**. Heavy scenes with 3 to 4 worker pages hit a cap of 2.5 to 4 GB; the browser crashed and the job waited.
- Rule: 3 worker pages with a 5.5 GB cap and 4.5 GB free at start, or 1 page when memory is short.

### 1.4 Encode both deliverables in one pass
- The version with captions and the version without come from the same frames. Read the parts once and write two outputs,
  instead of an intermediate film followed by two encodes.

## 2. Hangs and failures

### 2.1 A child process that inherits an open stdin waits forever
- Symptom: a job uses no CPU from its first second and blocks the queue behind it (seven jobs waited).
- Cause: **M**, two cases. The child inherited the open input pipe of the program that started it.
- Rule: start every child with an empty stdin (`stdin=DEVNULL`, or `< /dev/null` in a shell).
- Detect: a watchdog that ends a job with less than 1 s of CPU time in 180 s, with its own exit code so that the caller
  can retry once.

### 2.2 A long render fails at the same frame every time
- Symptom: `Failed to fetch` at frame 390 of a heavy part. The same frame renders in a short range.
- Cause: **O**. Refuted: the local server closing idle connections (keep-alive timeout removed, the error stayed);
  images piling up in the page (forced garbage collection, the error stayed). It also happens with one worker page.
- Rule: render in slices of 6 s and join them. All slices passed. A later fix then needs only its own slice.
- Detect: if a failure repeats at one frame index, render that frame alone before looking for a fault in the scene.

### 2.3 A killed render leaves unreadable partial videos
- Symptom: a later step that scans every file stops on a video without an index (`moov`).
- Cause: **M**. The render was ended by force.
- Rule: remove or move the partial output as part of ending a render. Do not loosen the scanner.

### 2.4 One queue file, one reader
- Symptom: the same job started twice and overwrote the start of its own log.
- Cause: **M**. A new queue script still read the previous queue file.
- Rule: a job takes a lock by name before it starts; a second start of the same name is refused.

### 2.5 A stream-copy join can shift the picture against the sound
- Symptom: in the joined film the picture starts 21 ms (1.3 frames at 60 fps) after the sound, while every part is exact.
- Cause: **M**. AAC priming gives the first part a container start of -1024 samples. The concat demuxer adds that amount to
  the video time stamps (1280 ticks at 1/60000); the sound was decoded and encoded again and does not carry it.
- Rule: reset the video time stamps when joining (`setts=pts=PTS-STARTPTS`).
- Detect: the first video time stamp of the joined file is 0, and all steps between time stamps are one frame.

## 3. Motion defects

### 3.1 Half-rate previews hide real defects
- Symptom: a film passed every review at 30 frames per second; the 60 frames per second version flickered.
- Cause: **M**. A drawn tool alternated between two angles on odd and even frames, and several objects appeared within one
  frame. Every second frame was missing from the preview.
- Rule: preview at the delivery frame rate. Resolution may be lower, the frame rate may not.
- Detect: in a fixed block grid, flag a block when frame `j` is clearly closer to `j-2` than to `j-1` for four frames or
  more. A camera passing in front of evenly spaced shelves or stripes triggers this test as well, so look at the frames.

### 3.2 An object that changes state must be one drawing
- Symptom: a closed envelope became an open one and its colour and seal changed in a single frame.
- Cause: **M**. The two states were two separate drawings.
- Rule: draw both states from one function. On both sides of the change the body, colour and edges are the same.

### 3.3 An entering object starts fully outside the frame
- Symptom: a roll of paper appeared in one frame although it had a slide-in motion.
- Cause: **M**. Its start position was already inside the frame.
- Rule: in the first frame of an entrance every part (shadow, handle, tail) is outside the frame.

### 3.4 Layer order changes need a motion that explains them
- Symptom: a sheet jumped in front of another object within one frame.
- Cause: **M**. The drawing order changed while both were visible and overlapping.
- Rule: change the order only while the objects do not overlap.

### 3.5 Count the still time
- Two measures per part: the share of still time and the longest single hold. `freezedetect` at -60 dB on a 480 px copy
  works on clean drawings; average to 160 px and use -50 dB when the picture has grain.
- Starting point: a share of 10 to 15 % and no hold above 1.2 s. Use wider limits (30 %, 2 s) to decide whether a fix is
  worth a new pass.
- Do not fill a hold with shaking or aimless zoom. Split the action into two or three steps that mean something.

### 3.6 Parts built in parallel drift apart at their joint
- Symptom: a sheet changed its place and size in one frame at the joint between two parts. Each part alone was clean.
- Cause: **M**. Both authors started from the same accepted still, then the first one corrected its last pose and the second
  one kept the old pose.
- Rule: the last frame of a part is the contract for the next one. When it changes, the next part starts from the new frame.
- Detect: compare the last frame of every part with the first frame of the next part before encoding. Of 6 joints in one
  batch, 5 matched and 1 did not.

## 4. Checks before delivery

1. The frame count equals the plan, for every part and for the joined film.
2. The flicker test (3.1) and the still-time test (3.5) ran on the delivery file, not on the preview.
3. The frames before and after every joint were looked at.
4. No label covers a number or a word, and main text stays above the caption band.
5. The caption text equals the script, compared by program.
6. No file path, user name or other private data is in any frame or in the container tags.

## 5. Orchestration

- **One build and at most one fix per part.** In one batch of 13 parts, 8 passed without a fix, 4 needed one and 1 took two small ones. Earlier
  work with open-ended rounds took 3 to 8 rounds per part.
- **Define the heavy defects in advance** (wrong number or word, freeze, flicker, one-frame pop, broken drawing, unreadable
  main text). Only these reopen a part; everything else goes to a list with its time stamp.
- **The scene author does not render.** It checks itself with up to three small frame sets. Preview, measurement and
  delivery belong to the render queue, so authors do not wait for each other.
- **Accepting frames one by one hides drift.** Put every batch next to the reference film and compare background share,
  number of colours and amount of text.

## 6. Open items

- The cause of the repeated failure in 2.2.
- The tools behind sections 3.1, 3.5, 1.2 and 2.1 (flicker test, still-time test, memory gate, watchdog) are not in this
  repository yet.
