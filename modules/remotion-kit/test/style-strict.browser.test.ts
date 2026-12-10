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

// Two classes in channel-strict (owner decision 2026-12-09): technical safeguards (a bad config, an invalid typed
// exception) fail the render; the one taste check (off-palette colour; text shadow is free) and the ignored escapes that would hide them
// are warnings that never do.
test('channel-strict throw: data-style-exempt is ignored and warned at the frame it appears, for empty, "true", "*" and a reason text; the render completes', { skip: browserSkip }, async () => {
  for (const exemptValue of ['', 'true', '*', 'a documented reason']) {
    const r = await render(['exempt'], { exemptValue });
    assert.equal(r.error, null, `value "${exemptValue}": ${String(r.error)}`);
    const lines = r.guardLines.filter((l) => l.guard === 'style' && l.kind === 'style-escape');
    assert.ok(lines.length > 0 && lines.every((l) => l.severity === 'warn'), `value "${exemptValue}": warn lines`);
    assert.match(String(lines[0].msg), /data-style-exempt, which is not permitted in channel-strict/);
    assert.equal(Math.min(...lines.map((l) => l.frame)), STYLE_START.exempt, 'first warned frame');
  }
});
test('channel-strict throw: allow is ignored and warned at frame 0 even though it names a real element; the render completes', { skip: browserSkip }, async () => {
  const r = await render(['palette'], { allow: [{ id: 'palette', frameRange: [0, 39], reason: 'looks nicer' }] });
  assert.equal(r.error, null, String(r.error));
  const lines = r.guardLines.filter((l) => l.guard === 'style' && l.kind === 'style-escape');
  assert.ok(lines.length > 0 && lines.every((l) => l.severity === 'warn'));
  assert.match(String(lines[0].msg), /allow not permitted in channel-strict/);
  assert.equal(lines[0].frame, 0);
  assert.ok(r.guardLines.some((l) => l.kind === 'palette'), 'allow does not silence the palette warning');
});

test('channel-strict throw: the palette check only warns, and a text-shadow is not checked; the render completes', { skip: browserSkip }, async () => {
  for (const [c, kind] of [['palette', 'palette']] as const) {
    for (const mode of ['throw', 'report']) {
      const r = await render([c], { mode });
      assert.equal(r.error, null, `${c}/${mode}: ${String(r.error)}`);
      const lines = r.guardLines.filter((l) => l.guard === 'style' && l.kind === kind);
      assert.ok(lines.length > 0, `${c}/${mode}: expected a ${kind} warning`);
      assert.ok(lines.every((l) => l.severity === 'warn'), `${c}/${mode}: severity`);
      assert.equal(Math.min(...lines.map((l) => l.frame)), STYLE_START[c], `${c}/${mode}: first warned frame`);
    }
  }
});

test('channel-strict: a text shadow, soft odd-offset shadows, rounded corners and off-grid spacing are not checked at all (no failure, no log line)', { skip: browserSkip }, async () => {
  for (const mode of ['throw', 'report']) {
    const r = await render(['blur1', 'offset', 'radius', 'spacing'], { mode });
    assert.equal(r.error, null, String(r.error));
    assert.deepEqual(r.guardLines.filter((l) => l.guard === 'style'), []);
  }
});

// report mode: nothing is thrown early, every technical violation is a log line, and the render still fails at its end.
test('channel-strict report: an invalid exception is logged and the render fails on the last frame; escapes alone only warn', { skip: browserSkip }, async () => {
  const quiet = await render(['exempt'], { mode: 'report' });
  assert.equal(quiet.error, null, String(quiet.error));
  const r = await render(['blur1'], { mode: 'report', exceptions: [{ kind: 'nope', frameRange: [0, LAST], reason: 'r' }] });
  const lines = r.guardLines.filter((l) => l.guard === 'style' && l.kind === 'style-escape' && l.severity === 'error');
  assert.ok(lines.length > 0, 'expected style-escape report lines');
  assert.equal(Math.min(...lines.map((l) => l.frame)), 0, 'first reported frame');
  assert.ok(r.error, 'the render must fail in report mode too');
  assert.match(r.error!, new RegExp(`STYLE @frame ${LAST}: channel-strict style recorded [0-9]+ violation`), r.error!);
});

test('channel-strict: a typed exception silences a taste warning for exactly its frames; an invalid exception is a violation', { skip: browserSkip }, async () => {
  const exceptions = [{ kind: 'palette', frameRange: [22, 30], reason: 'rack-focus beat', id: 'palette' }];
  const r = await render(['palette'], { mode: 'report', exceptions });
  assert.equal(r.error, null, String(r.error));
  const frames = r.guardLines.filter((l) => l.kind === 'palette').map((l) => l.frame);
  assert.equal(Math.min(...frames), 31, 'warned only past the excepted range');
  await failsAt(['blur1'], 0, /invalid style exception #0/, { exceptions: [{ kind: 'palette', frameRange: [0, LAST], reason: '' }] });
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
test('default profile: channel rules are off (off-palette, soft offset, radius all pass silently)', { skip: browserSkip }, async () => {
  const r = await render(['palette', 'offset', 'radius', 'spacing'], { profile: 'default' });
  assert.equal(r.error, null, String(r.error));
  assert.equal(r.guardLines.length, 0);
});
test('default profile: a data-style-exempt reason text and an allow entry with an id are accepted without findings or errors', { skip: browserSkip }, async () => {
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
