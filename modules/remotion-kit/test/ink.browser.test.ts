import { after, test } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { browserSkip, closeSharedBrowser, renderSequence } from './harness/browser.js';
import { decodePng, type Decoded } from './harness/png.js';
import { SLIDE, aimX } from './compositions/slide.js';
import { defaultNotebookTheme } from '../src/index.js';

after(async () => {
  await closeSharedBrowser();
});

const A = defaultNotebookTheme.arrow;
const STROKE = defaultNotebookTheme.inkStroke;
const INK = 0x20 + 0x40; // a pixel is ink when its red channel is below this (ink #202020 on white)
const isInk = (img: Decoded, x: number, y: number) => img.at(x, y)[0] < INK && img.at(x, y)[1] < INK && img.at(x, y)[2] < INK;

/** What the ink on the arrow row looks like in one frame. */
function measure(img: Decoded) {
  const y = SLIDE.y;
  let right = -1;
  let left = -1;
  let breaks = 0;
  let run = false;
  let gapStart = -1;
  // the arrow lies left of the target (target pixels are red, never ink); scan the row of the arrow
  for (let x = 0; x < SLIDE.w; x++) {
    const ink = isInk(img, x, y);
    if (ink) {
      if (left < 0) left = x;
      if (gapStart >= 0 && x - gapStart > 1) breaks++;
      gapStart = -1;
      right = x + 1;
      run = true;
    } else if (run && gapStart < 0) gapStart = x;
  }
  // tallest ink column = the head (a stem is STROKE tall)
  let tall = 0;
  for (let x = 0; x < SLIDE.w; x++) {
    let top = -1;
    let bottom = -1;
    for (let yy = 0; yy < SLIDE.h; yy++) {
      if (!isInk(img, x, yy)) continue;
      if (top < 0) top = yy;
      bottom = yy + 1;
    }
    if (top >= 0) tall = Math.max(tall, bottom - top);
  }
  return { left, right, breaks, tall };
}

test('K-E3 slide: with InkArrow head and stem stay one line while the target slides in, and no head shows before the target; the old two-part pattern does not', { skip: browserSkip }, async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'kit-slide-'));
  try {
    const run = async (variant: 'old' | 'new') => {
      const files = await renderSequence('ArrowSlide', path.join(dir, variant), 0, SLIDE.frames - 1, { variant });
      assert.equal(files.length, SLIDE.frames);
      return files.map((f) => measure(decodePng(fs.readFileSync(f))));
    };
    const now = await run('new');
    const old = await run('old');
    const stemOnly = STROKE + 2;
    const fullHead = 2 * A.halfW - 2;
    const tipAt = (f: number) => Math.min(aimX(f), SLIDE.x0 + SLIDE.drawPerFrame * (f + 1));

    // InkArrow: one contiguous line from the start to the tip on every frame
    now.forEach((m, f) => {
      assert.equal(m.breaks, 0, `new, frame ${f}: the line is broken`);
      assert.ok(Math.abs(m.left - (SLIDE.x0 - STROKE / 2)) <= 3, `new, frame ${f}: starts at ${m.left}`);
      // the line ends at the tip: not before it (a gap) and not beyond it (a poking cap or a detached head)
      assert.ok(m.right >= tipAt(f) - 1.5 && m.right <= tipAt(f) + STROKE / 2 + 1.5, `new, frame ${f}: ends at ${m.right}, tip ${tipAt(f).toFixed(1)}`);
      // a fully open head ends in its point: the stem's round cap must not poke out beyond it (the cap would add STROKE / 2)
      if (f >= SLIDE.visibleFrom + 10) assert.ok(m.right <= tipAt(f) + 1, `new, frame ${f}: stem cap pokes out of the head tip (ends at ${m.right}, tip ${tipAt(f).toFixed(1)})`);
      // no head before the target exists, including the frame it appears
      if (f <= SLIDE.visibleFrom) assert.ok(m.tall <= stemOnly + 1, `new, frame ${f}: a head ${m.tall} px tall shows before the target`);
    });
    // after the target appears the head opens monotonically, not in under 6 frames, and is full afterwards
    const heads = now.map((m) => m.tall);
    for (let f = SLIDE.visibleFrom + 1; f < SLIDE.frames; f++) assert.ok(heads[f] >= heads[f - 1] - 1, `head shrinks at frame ${f}: ${heads.slice(SLIDE.visibleFrom, f + 1)}`);
    assert.ok(heads[SLIDE.visibleFrom + 2] < fullHead * 0.85, `opens in under 6 frames: ${heads[SLIDE.visibleFrom + 2]} of ${fullHead}`);
    assert.ok(heads[SLIDE.visibleFrom + 10] >= fullHead - 2, `never opens fully: ${heads[SLIDE.visibleFrom + 10]} of ${fullHead}`);
    // the resting arrow ends exactly at its target (tip, plus the round join of the head outline)
    assert.ok(Math.abs(now[SLIDE.frames - 1].right - (aimX(SLIDE.frames - 1) + 0.75)) <= 1.5);

    // old pattern: the fixture really shows the defect (head before its target, and the head detached from the stem)
    const early = old.filter((m, f) => f < SLIDE.visibleFrom && m.tall > stemOnly + 1).length;
    const detached = old.filter((m) => m.breaks > 0).length;
    assert.ok(early >= 1, 'old pattern: expected a head before the target appears');
    assert.ok(detached >= 1, 'old pattern: expected a head detached from its stem on some frame');
    console.log(`slide: old pattern shows an early head on ${early} frame(s) and a detached head on ${detached} frame(s); InkArrow on 0 of ${SLIDE.frames}`);
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});
