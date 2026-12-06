import { test } from 'node:test';
import assert from 'node:assert/strict';
import crypto from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { browserSkip, renderSequence } from './harness/browser.js';
import { START_FRAME_PROBE, type StartFrameComposited, type StartFrameParts } from './compositions/StartFrameProbe.js';

/**
 * #137: a frame must not depend on the frame the render started at. Range-parallel renders start every range in a
 * fresh tab, so they equal the sequential render byte for byte only if this holds. Each check renders the probe
 * sequentially (0..39) and from starts 10, 20 and 30 (concurrency 1) and compares the PNG bytes frame by frame.
 */
const sha = (file: string) => crypto.createHash('sha256').update(fs.readFileSync(file)).digest('hex');
const LAST = START_FRAME_PROBE.frames - 1;
const STARTS = [10, 20, 30];

/** Frames that differ from the sequential render, per start. */
async function differingFrames(composited: StartFrameComposited, parts: StartFrameParts): Promise<{ start: number; frames: number[] }[]> {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'kit-startframe-'));
  try {
    const props = { composited, parts };
    const seq = (await renderSequence('StartFrameProbe', path.join(dir, 'seq'), 0, LAST, props)).map(sha);
    assert.equal(seq.length, START_FRAME_PROBE.frames);
    const out: { start: number; frames: number[] }[] = [];
    for (const start of STARTS) {
      const part = (await renderSequence('StartFrameProbe', path.join(dir, String(start)), start, LAST, props)).map(sha);
      assert.equal(part.length, LAST - start + 1);
      out.push({ start, frames: part.flatMap((h, i) => (h === seq[start + i] ? [] : [start + i])) });
    }
    return out;
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
}

for (const parts of ['text', 'ink'] as const) {
  test(`#137 (${parts}): the kit Layer renders every frame byte-identical to the sequential render from starts 10, 20 and 30`, { skip: browserSkip }, async () => {
    for (const d of await differingFrames('none', parts)) {
      assert.deepEqual(d.frames, [], `start ${d.start}: frames differing from the sequential render: ${d.frames.join(', ')}`);
    }
  });
}

// Negative controls: the old composited layer must fail the same check, or the probe has stopped detecting #137.
const controls: [StartFrameComposited, StartFrameParts][] = [
  ['will-change', 'text'],
  ['translate3d', 'ink'],
];
for (const [composited, parts] of controls) {
  test(`#137 negative control: a layer with ${composited} (${parts}) differs from the sequential render for every start`, { skip: browserSkip }, async () => {
    const diff = await differingFrames(composited, parts);
    for (const d of diff) assert.ok(d.frames.length > 0, `start ${d.start}: no differing frame (all: ${JSON.stringify(diff)})`);
  });
}
