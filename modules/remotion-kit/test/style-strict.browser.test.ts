import { after, test } from 'node:test';
import assert from 'node:assert/strict';
import { browserSkip, closeSharedBrowser, renderRange } from './harness/browser.js';
import { STYLE_FIXTURE_DURATION, STYLE_START } from './compositions/StyleStrictFixture.js';

after(async () => {
  await closeSharedBrowser();
});

const LAST = STYLE_FIXTURE_DURATION - 1;
// channel-strict builds run the strict lint preset (the style kit config defines it), under which StyleGuard throws (#172).
const render = (cases: string[], extra: Record<string, unknown> = {}) => renderRange('StyleStrictFixture', 0, LAST, { cases, lintPreset: 'strict', ...extra });

async function failsAt(cases: string[], frame: number, needle: RegExp, extra: Record<string, unknown> = {}) {
  const r = await render(cases, extra);
  assert.ok(r.error, `${cases.join('+')}: the render did not fail (expected STYLE at frame ${frame})`);
  assert.match(r.error!, new RegExp(`STYLE @frame ${frame}:`), r.error!);
  assert.match(r.error!, needle, r.error!);
}

// Each channel-strict rule in throw mode: the render fails at the first violating frame and names the rule.
test('channel-strict throw: a single blurred box-shadow layer fails at its first frame', { skip: browserSkip }, async () => {
  await failsAt(['blur1'], STYLE_START.blur1, /blurred box-shadow layer \(blur 12px/);
});
test('channel-strict throw: an off-palette color fails at its first frame', { skip: browserSkip }, async () => {
  await failsAt(['palette'], STYLE_START.palette, /background-color rgb\(18, 200, 160\) is not in the channel palette/);
});
test('channel-strict throw: a shadow offset outside shadowOffsets fails at its first frame', { skip: browserSkip }, async () => {
  await failsAt(['offset'], STYLE_START.offset, /box-shadow offset 5px 5px is not in shadowOffsets/);
});
test('channel-strict throw: a rounded corner fails at its first frame and names the chamfer', { skip: browserSkip }, async () => {
  await failsAt(['radius'], STYLE_START.radius, /border-radius 8px.*chamfer of 6px/);
});
test('channel-strict throw: data-style-exempt fails at the frame it appears, for empty, "true", "*" and a reason text', { skip: browserSkip }, async () => {
  for (const exemptValue of ['', 'true', '*', 'a documented reason']) {
    await failsAt(['exempt'], STYLE_START.exempt, /data-style-exempt, which is not permitted in channel-strict/, { exemptValue });
  }
});
test('channel-strict throw: allow fails at frame 0 even though it names a real element', { skip: browserSkip }, async () => {
  await failsAt(['blur1'], 0, /allow not permitted in channel-strict/, { allow: [{ id: 'blur1', frameRange: [0, 39], reason: 'looks nicer' }] });
});

// report mode: nothing is thrown early, every violation is a log line, and the render still fails at its end.
test('channel-strict report: violations are logged per frame and the render fails on the last frame', { skip: browserSkip }, async () => {
  for (const [c, kind] of [['blur1', 'box-shadow-blur'], ['palette', 'palette'], ['offset', 'shadow-offset'], ['radius', 'border-radius'], ['exempt', 'style-escape']] as const) {
    const r = await render([c], { mode: 'report' });
    const lines = r.guardLines.filter((l) => l.guard === 'style' && l.kind === kind && l.severity === 'error');
    assert.ok(lines.length > 0, `${c}: expected ${kind} report lines`);
    assert.equal(Math.min(...lines.map((l) => l.frame)), STYLE_START[c], `${c}: first reported frame`);
    assert.ok(r.error, `${c}: the render must fail in report mode too`);
    assert.match(r.error!, new RegExp(`STYLE @frame ${LAST}: channel-strict style recorded [0-9]+ violation`), r.error!);
  }
});

test('channel-strict report: the spacing grid only warns (logged once, the render completes)', { skip: browserSkip }, async () => {
  const r = await render(['spacing'], { mode: 'report' });
  assert.equal(r.error, null, String(r.error));
  const lines = r.guardLines.filter((l) => l.kind === 'spacing-grid');
  assert.equal(lines.length, 1, 'deduplicated to one line');
  assert.equal(lines[0].severity, 'warn');
  assert.equal(lines[0].frame, STYLE_START.spacing);
  assert.match(String(lines[0].msg), /padding-top 10px/);
  // and throw mode does not fail on a warning either
  const t = await render(['spacing'], { mode: 'throw' });
  assert.equal(t.error, null, String(t.error));
});

test('channel-strict: a typed exception covers exactly its frames; a violation past the range still fails there', { skip: browserSkip }, async () => {
  const ok = await render(['blur1'], { exceptions: [{ kind: 'box-shadow-blur', frameRange: [20, LAST], reason: 'rack-focus beat', id: 'blur1' }] });
  assert.equal(ok.error, null, String(ok.error));
  await failsAt(['blur1'], 31, /blurred box-shadow layer/, { exceptions: [{ kind: 'box-shadow-blur', frameRange: [20, 30], reason: 'rack-focus beat', note: 'shot 2' }] });
  // an invalid exception (no reason, wildcard kind) is not an escape hatch and is itself reported
  await failsAt(['blur1'], 0, /invalid style exception #0/, { exceptions: [{ kind: 'box-shadow-blur', frameRange: [0, LAST], reason: '' }] });
  await failsAt(['blur1'], 0, /invalid style exception #0/, { exceptions: [{ kind: '*', frameRange: [0, LAST], reason: 'all' }] });
});

test('channel-strict: no false positives, every element present but quiet passes throw and report mode with no log lines', { skip: browserSkip }, async () => {
  const all = ['blur1', 'palette', 'offset', 'radius', 'exempt', 'spacing'];
  for (const mode of ['throw', 'report']) {
    const r = await render(all, { quiet: true, mode });
    assert.equal(r.error, null, String(r.error));
    assert.equal(r.guardLines.length, 0, JSON.stringify(r.guardLines));
  }
});

// default profile: the strict escapes are tightened, but nothing the channel rules add leaks in.
test('default profile: channel rules are off (single blur, off-palette, off-offset, radius all pass)', { skip: browserSkip }, async () => {
  const r = await render(['blur1', 'palette', 'offset', 'radius', 'spacing'], { profile: 'default' });
  assert.equal(r.error, null, String(r.error));
  assert.equal(r.guardLines.length, 0);
});
test('default profile: a data-style-exempt reason text and an allow entry with an id still work (the AI is not cut off)', { skip: browserSkip }, async () => {
  const r = await render(['exempt', 'blur1'], { profile: 'default', exemptValue: 'approved soft edge', allow: [{ id: 'blur1', reason: 'rack focus' }] });
  assert.equal(r.error, null, String(r.error));
  assert.equal(r.guardLines.length, 0);
});
test('default profile: empty data-style-exempt warns (once) and a blanket id "*" allow is rejected', { skip: browserSkip }, async () => {
  const r = await render(['exempt'], { profile: 'default', mode: 'report', exemptValue: '', allow: [{ id: '*', reason: 'everything' }] });
  assert.equal(r.error, null, String(r.error));
  const warns = r.guardLines.filter((l) => l.kind === 'style-escape' && l.severity === 'warn');
  assert.equal(warns.length, 2, JSON.stringify(warns));
  assert.ok(warns.some((l) => /data-style-exempt is empty/.test(String(l.msg))));
  assert.ok(warns.some((l) => /needs a frameRange/.test(String(l.msg))));
});
