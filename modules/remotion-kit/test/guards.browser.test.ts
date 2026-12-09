import { after, test } from 'node:test';
import assert from 'node:assert/strict';
import { browserSkip, closeSharedBrowser, renderRange } from './harness/browser.js';
import { GUARD_FIXTURE_CASES, GUARD_FIXTURE_DURATION, START } from './compositions/GuardFixture.js';

after(async () => {
  await closeSharedBrowser();
});

const LAST = GUARD_FIXTURE_DURATION - 1;
// A style finding throws only under the strict lint preset (#172: StyleGuard follows the preset); these tests state the preset like a strict channel build does.
const STRICT = { lintPreset: 'strict' };

/** Throw mode over frames 0..79: the render must fail at `frame` and the message must name the guard and `needle`. */
async function failsAt(cases: string[], frame: number, guard: string, needle: RegExp, extra: Record<string, unknown> = {}) {
  const r = await renderRange('GuardFixture', 0, LAST, { cases, ...extra });
  assert.ok(r.error, `${cases.join('+')}: the render did not fail (expected ${guard} at frame ${frame})`);
  assert.match(r.error!, new RegExp(`${guard.toUpperCase()} @frame ${frame}:`), r.error!);
  assert.match(r.error!, needle, r.error!);
}

test('K-E1 overflow: text exceeding a card from frame 50 fails the render at 50 and names the card', { skip: browserSkip }, async () => {
  await failsAt(['overflow'], START.overflow, 'overflow', /exceeds its card "card"/);
});
test('T27 maxLines: a label wrapping to 3 lines with maxLines 2 fails at that frame', { skip: browserSkip }, async () => {
  await failsAt(['maxlines'], START.maxlines, 'overflow', /wraps to 3 lines \(max 2\)/);
});
test('K-E1 collision: two labels overlapping from frame 50 fail at 50 and name both', { skip: browserSkip }, async () => {
  await failsAt(['collision'], START.collision, 'collision', /label "first".*overlaps label "second"/);
});
test('T10 minGap: labels 4 px apart fail with minGap 8 at frame 50, 12 px apart (past the gap) pass before it', { skip: browserSkip }, async () => {
  await failsAt(['gap'], START.gap, 'collision', /label "g1".*"g2" \(minGap 8\)|is 4\.0px from label "g2"/);
});
test('T27 data-protect: a card overlapping a protected capture region from frame 50 fails there', { skip: browserSkip }, async () => {
  await failsAt(['protect'], START.protect, 'collision', /overlaps protected capture region "capture"/);
});
test('K-E1 text floor: defaults to report (warn) mode without failing the render', { skip: browserSkip }, async () => {
  const r = await renderRange('GuardFixture', 0, LAST, { cases: ['floor'] });
  assert.equal(r.error, null, String(r.error));
  const lines = r.guardLines.filter((l) => l.guard === 'text-floor' && l.kind === 'text');
  assert.ok(lines.length > 0, 'expected text-floor report lines in default warn mode');
  assert.equal(Math.min(...lines.map((l) => l.frame)), START.floor);
  assert.match(String(lines[0].msg), /"floor text" 14\.0px/);
});
test('K-E1 text floor: explicit mode="throw" fails at frame 50 when text drops to 14 px', { skip: browserSkip }, async () => {
  await failsAt(['floor'], START.floor, 'text-floor', /"floor text" 14\.0px/, { mode: 'throw' });
});
test('T34 capture text floor: explicit mode="throw" fails at display scale 1 (frame 50) and passes at scale 2', { skip: browserSkip }, async () => {
  await failsAt(['capture'], START.capture, 'text-floor', /capture text 14px at display scale 1\.00 is 14\.0px/, { mode: 'throw' });
});
test('T29 data: a printed value that no longer matches the drawn fraction fails at the first mismatching frame', { skip: browserSkip }, async () => {
  await failsAt(['data'], START.data, 'data', /label "0,40" but segment drawn at 0\.450/);
});
test('K-E2 edge: a title crossing the right edge from frame 30 fails at 30', { skip: browserSkip }, async () => {
  await failsAt(['edge'], START.edge, 'edge', /text "title".*cut at the safe-area edge \(r/);
});
test('K-E2 occluder: a label moved under a declared occluder fails at frame 40', { skip: browserSkip }, async () => {
  await failsAt(['occluder'], START.occluder, 'edge', /text "note".*under occluder "rail"/);
});
test('K-E2 holdOnly: pan frames 20..40 are skipped and listed; the cut label fails at 41, and at 25 with holdOnly false', { skip: browserSkip }, async () => {
  await failsAt(['edgeLate'], 41, 'edge', /text "title"/);
  await failsAt(['edgeLate'], START.edgeLate, 'edge', /text "title"/, { holdOnly: false });
  const r = await renderRange('GuardFixture', 0, 45, { cases: ['edgeLate'], mode: 'report' });
  assert.equal(r.error, null, String(r.error));
  const skipped = r.guardLines.filter((l) => l.skipped === 'camera-moving').map((l) => l.frame);
  assert.deepEqual(skipped, Array.from({ length: 21 }, (_, i) => 20 + i), 'skipped pan frames');
});
test('K-E2 allowlist: {id, frameRange, reason} suppresses exactly that range; a violation outside it still fails', { skip: browserSkip }, async () => {
  const allow = [{ id: 'title', frameRange: [30, 45], reason: 'entry slide' }];
  await failsAt(['edge'], 46, 'edge', /text "title"/, { allow });
});
test('F5 route: a route drawn across another label fails at the first frame it reaches it; the endsAt target is exempt', { skip: browserSkip }, async () => {
  await failsAt(['route'], START.route, 'route', /route "r1" crosses label "other"/);
});
test('K-E4 runtime style (taste check): a text-shadow from frame 24 only WARNS, even in throw mode and under the strict preset', { skip: browserSkip }, async () => {
  const r = await renderRange('GuardFixture', 0, LAST, { cases: ['tshadow'], ...STRICT });
  assert.equal(r.error, null, `a taste check must not fail the render (${String(r.error)})`);
  const lines = r.guardLines.filter((l) => l.guard === 'style' && l.kind === 'text-shadow');
  assert.ok(lines.length > 0, 'expected a warning line');
  assert.ok(lines.every((l) => l.severity === 'warn'), 'severity');
  assert.equal(Math.min(...lines.map((l) => l.frame)), START.tshadow, 'first warned frame');
  assert.match(String(lines[0].msg), /has a text-shadow/);
});

test('K-E4 runtime style: blur filters, soft multi-layer box shadows and SVG blur primitives are allowed (no failure, no log line)', { skip: browserSkip }, async () => {
  const r = await renderRange('GuardFixture', 0, LAST, { cases: ['blur', 'glow', 'svgblur'], ...STRICT });
  assert.equal(r.error, null, String(r.error));
  assert.deepEqual(r.guardLines.filter((l) => l.guard === 'style'), []);
});
test('K-E2 safe insets: a label inside the composition but cut by the top inset fails at frame 32', { skip: browserSkip }, async () => {
  await failsAt(['safe'], START.safe, 'edge', /text "inset".*cut at the safe-area edge \(t/);
});
test('T29 balance and sum: a beam that disagrees with its readings fails at 34; a sum shown while a reading is not final fails at 38', { skip: browserSkip }, async () => {
  await failsAt(['balance'], START.balance, 'data', /beam 7\.00 deg but visible readings give 2\.00 deg/);
  await failsAt(['sum'], START.sum, 'data', /sum shown while r1 reads 2 \(final 3\)/);
});
test('K-E1 data-fit: an element whose content outgrows its box fails at frame 44', { skip: browserSkip }, async () => {
  await failsAt(['fit'], START.fit, 'overflow', /data-fit element "a very long unbreakable text" scrollWidth/);
});

test('report mode lists every violation without failing: each guard reports from its own start frame and not before', { skip: browserSkip }, async () => {
  const cases = GUARD_FIXTURE_CASES.filter((c) => c !== 'edgeLate' && c !== 'blur' && c !== 'glow' && c !== 'svgblur');
  const r = await renderRange('GuardFixture', 0, LAST, { cases, mode: 'report' });
  assert.equal(r.error, null, String(r.error));
  const first = new Map<string, number>();
  for (const l of r.guardLines) {
    if (l.skipped) continue;
    const k = `${l.guard}:${l.kind}`;
    first.set(k, Math.min(first.get(k) ?? Infinity, l.frame));
  }
  const want: Record<string, number> = {
    'overflow:card': START.overflow,
    'overflow:maxLines': START.maxlines,
    'collision:overlap': START.collision,
    'collision:gap': START.gap,
    'collision:zone': START.protect,
    'text-floor:text': START.floor,
    'text-floor:capture': START.capture,
    'data:label': START.data,
    'edge:edge': START.edge,
    'edge:occluded': START.occluder,
    'route:route': START.route,
    'style:text-shadow': START.tshadow,
    'data:balance': START.balance,
    'data:sum': START.sum,
    'overflow:fit': START.fit,
  };
  assert.deepEqual(Object.fromEntries([...first.entries()].sort()), Object.fromEntries(Object.entries(want).sort()));
});

test('no false positives: every fixture element present but quiet, plus an unopened label, a label clipped by its parent and a hard-shadow stack, passes frames 0..79 in throw mode', { skip: browserSkip }, async () => {
  const r = await renderRange('GuardFixture', 0, LAST, { cases: [...GUARD_FIXTURE_CASES.filter((c) => c !== 'edgeLate'), 'clean-extras'], quiet: true });
  assert.equal(r.error, null, String(r.error));
  assert.equal(r.guardLines.length, 0);
});
test('K-E2 allowlist: an entry with an empty reason fails the render with a message naming the entry (throw mode)', { skip: browserSkip }, async () => {
  const allow = [{ id: 'title', frameRange: [30, 45], reason: '' }];
  await failsAt(['edge'], 0, 'edge', /allow entry for "title" \(frames 30-45\) rejected: its reason is empty.*Fix: .*non-empty reason/, { allow });
});
