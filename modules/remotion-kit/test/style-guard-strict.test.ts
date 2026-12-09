import { beforeEach, test } from 'node:test';
import assert from 'node:assert/strict';
import {
  checkStylesDetailed,
  resetStyleGuardState,
  styleFrameOutcome,
  type StyleCheckOptions,
  type StyleCheckResult,
  type StyleException,
  type StyleRuleKind,
} from '../src/guards/StyleGuard.js';
import {
  addToTally,
  classifyPaint,
  inPalette,
  newStrictTally,
  normalizePalette,
  parseCssColor,
  parseShadowLayer,
  styleExceptionProblem,
  tallyFailure,
} from '../src/guards/style-rules.js';
import { MockElement, makeRoot, withMockComputedStyle, type MockStyle } from './harness/style-mock.js';

// Since 2026-12-09 the strict profile has two classes. Technical safeguards (a bad configuration, an invalid typed
// exception, a failed tally) are hard violations. Taste checks (text-shadow, palette) are WARNINGS: reported, never a
// violation, never a failed render, and so are the ignored escapes (allow, data-style-exempt) that would hide them.
// Blur, glow, box shadows, spacing grid, radius and shadow offsets are not checked at all.

// Channel tokens as the channel theme would pass them.
const BAD_EXCEPTION = { kind: 'nope' as never, frameRange: [0, 1] as [number, number], reason: 'r' };
const PALETTE = ['#111111', '#f5f0e6', '#ff3b30'];
const STRICT: StyleCheckOptions = { profile: 'channel-strict', palette: PALETTE, frame: 10 };
const INK = 'rgb(17, 17, 17)';
const PAPER = 'rgb(245, 240, 230)';
const RED = 'rgb(255, 59, 48)';

const strictRun = (els: MockElement[], extra: Partial<StyleCheckOptions> = {}): StyleCheckResult =>
  withMockComputedStyle(() => checkStylesDetailed(makeRoot(els), { ...STRICT, ...extra }));
const defaultRun = (els: MockElement[], extra: Partial<StyleCheckOptions> = {}): StyleCheckResult =>
  withMockComputedStyle(() => checkStylesDetailed(makeRoot(els), { frame: 10, ...extra }));
const kinds = (r: { msg: string; kind: StyleRuleKind }[]): StyleRuleKind[] => r.map((v) => v.kind);
const div = (style: MockStyle, opts: { id?: string; attrs?: Record<string, string>; text?: string } = {}) => new MockElement('div', { style, ...opts });

beforeEach(() => resetStyleGuardState());

// --------------------------------------------------------------------------------------------------------------
// clean baseline
// --------------------------------------------------------------------------------------------------------------

test('channel-strict: an element inside every token is clean (no violations, no warnings)', () => {
  const r = strictRun([
    div({ color: INK, backgroundColor: PAPER, borderTopStyle: 'solid', borderTopWidth: '2px', borderTopColor: INK, paddingLeft: '16px', marginTop: '8px' }, { text: 'title' }),
  ]);
  assert.deepEqual(r.violations, []);
  assert.deepEqual(r.warnings, []);
});

// --------------------------------------------------------------------------------------------------------------
// escape: allow
// --------------------------------------------------------------------------------------------------------------

test('channel-strict: allow is ignored for style kinds AND reported, even when no element violates', () => {
  const allow = [{ id: 'hero', reason: 'soft reveal' }, { id: '*', frameRange: [0, 99] as [number, number], reason: 'scene' }];
  const withShadow = strictRun([div({ textShadow: '1px 1px 0 #000' }, { id: 'hero' })], { allow });
  assert.deepEqual(withShadow.violations, [], 'the escapes only hide warnings, so they are reported as warnings, never as failures');
  assert.deepEqual(kinds(withShadow.warnings), ['style-escape', 'style-escape', 'text-shadow'], 'allow does not silence the text-shadow warning in strict');
  assert.match(withShadow.warnings[0].msg, /allow not permitted in channel-strict/);

  const clean = strictRun([div({ color: INK }, { id: 'hero', text: 'x' })], { allow });
  assert.deepEqual(clean.violations, []);
  assert.deepEqual(kinds(clean.warnings), ['style-escape', 'style-escape'], 'merely carrying allow is reported (as a warning)');
});

test('default profile: the same allow entries suppress (the strict reading does not leak into default)', () => {
  const r = defaultRun([div({ textShadow: '1px 1px 0 #000' }, { id: 'hero' })], { allow: [{ id: 'hero', reason: 'soft reveal' }] });
  assert.deepEqual(r.violations, []);
  assert.deepEqual(r.warnings, []);
});

// --------------------------------------------------------------------------------------------------------------
// escape: data-style-exempt
// --------------------------------------------------------------------------------------------------------------

test('channel-strict: data-style-exempt is ignored and reported for empty, "true", "*", reason text and kind lists', () => {
  for (const val of ['', 'true', '*', 'a documented reason', 'text-shadow', 'filter, text-shadow']) {
    const r = strictRun([div({ textShadow: '1px 1px 0 #000' }, { id: 'x', attrs: { 'data-style-exempt': val } })]);
    assert.deepEqual(r.violations, [], `value "${val}"`);
    assert.deepEqual(kinds(r.warnings), ['style-escape', 'text-shadow'], `value "${val}"`);
    assert.match(r.warnings[0].msg, /data-style-exempt, which is not permitted in channel-strict/);
  }
});

test('channel-strict: a descendant of an exempt carrier is checked normally and the carrier is reported once', () => {
  const child = div({ textShadow: '1px 1px 0 #000' }, { id: 'child' });
  const carrier = new MockElement('section', { attrs: { 'data-style-exempt': 'whole scene' }, children: [child] });
  const r = strictRun([carrier]);
  assert.deepEqual(r.violations, []);
  assert.deepEqual(kinds(r.warnings), ['style-escape', 'text-shadow']);
});

// --------------------------------------------------------------------------------------------------------------
// the one legitimate exception: typed exceptions
// --------------------------------------------------------------------------------------------------------------

const exc = (over: Partial<StyleException> = {}): StyleException => ({ kind: 'text-shadow', frameRange: [5, 15], reason: 'camera focus pull', note: 'scene 3', ...over });

test('exceptions: a valid typed exception silences exactly its kind, frame range and element (warnings)', () => {
  const el = () => div({ backgroundColor: 'rgb(1, 2, 3)', textShadow: '1px 1px 0 #000' }, { id: 'hero' });
  const w = (extra: Partial<StyleCheckOptions>) => kinds(strictRun([el()], extra).warnings);
  const ex = (over: Partial<StyleException> = {}) => exc({ kind: 'text-shadow', ...over });
  assert.deepEqual(kinds(strictRun([el()], { exceptions: [ex()] }).violations), [], 'taste checks never become violations');
  assert.deepEqual(w({ exceptions: [ex()] }), ['palette'], 'text-shadow excepted, the palette still warns');
  assert.deepEqual(w({ exceptions: [ex()], frame: 4 }), ['text-shadow', 'palette'], 'before the range');
  assert.deepEqual(w({ exceptions: [ex()], frame: 16 }), ['text-shadow', 'palette'], 'after the range');
  assert.deepEqual(w({ exceptions: [ex()], frame: 5 }), ['palette'], 'inclusive start');
  assert.deepEqual(w({ exceptions: [ex()], frame: 15 }), ['palette'], 'inclusive end');
  assert.deepEqual(w({ exceptions: [ex({ id: 'other' })] }), ['text-shadow', 'palette'], 'wrong element id');
  assert.deepEqual(w({ exceptions: [ex({ id: 'hero' })] }), ['palette'], 'right element id');
  assert.deepEqual(w({ exceptions: [ex(), ex({ kind: 'palette' })] }), []);
});

test('exceptions: invalid entries ("*", no frameRange, bad range, empty reason, id "*", meta kinds) never match and are reported', () => {
  const bad: Array<[string, unknown]> = [
    ['kind *', { kind: '*', frameRange: [0, 99], reason: 'r' }],
    ['no frameRange', { kind: 'text-shadow', reason: 'r' }],
    ['inverted range', { kind: 'text-shadow', frameRange: [9, 1], reason: 'r' }],
    ['fractional range', { kind: 'text-shadow', frameRange: [1.5, 9], reason: 'r' }],
    ['empty reason', { kind: 'text-shadow', frameRange: [0, 99], reason: '' }],
    ['blank reason', { kind: 'text-shadow', frameRange: [0, 99], reason: '  \t' }],
    ['missing reason', { kind: 'text-shadow', frameRange: [0, 99] }],
    ['id *', { kind: 'text-shadow', frameRange: [0, 99], reason: 'r', id: '*' }],
    ['meta kind', { kind: 'style-escape', frameRange: [0, 99], reason: 'r' }],
    ['unknown kind', { kind: 'nonsense', frameRange: [0, 99], reason: 'r' }],
  ];
  for (const [label, entry] of bad) {
    assert.notEqual(styleExceptionProblem(entry), null, label);
    const r = strictRun([div({ textShadow: '1px 1px 0 #000' }, { id: 'hero' })], { exceptions: [entry as StyleException] });
    assert.deepEqual(kinds(r.violations), ['style-escape'], `${label}: reported`);
    assert.deepEqual(kinds(r.warnings), ['text-shadow'], `${label}: not honored`);
    assert.match(r.violations[0].msg, /invalid style exception #0/);
  }
  assert.equal(styleExceptionProblem(exc()), null);
});

test('exceptions: an unknown frame (undefined) never matches', () => {
  const r = strictRun([div({ textShadow: '1px 1px 0 #000' })], { exceptions: [exc()], frame: undefined });
  assert.deepEqual(r.violations, []);
  assert.deepEqual(kinds(r.warnings), ['text-shadow']);
});

// --------------------------------------------------------------------------------------------------------------
// shadows, radius, spacing: not checked
// --------------------------------------------------------------------------------------------------------------

test('box shadows (soft, blurred, any offset), corner radius and off-grid spacing produce neither violations nor warnings', () => {
  const r = strictRun([
    div({
      boxShadow: `${INK} 3px 7px 12px 0px, ${INK} 0px 0px 9px 2px`,
      borderTopLeftRadius: '12px',
      borderTopRightRadius: '50%',
      clipPath: 'circle(50% at 50% 50%)',
      marginTop: '10px',
      paddingLeft: '13px',
      columnGap: '6px',
    }),
  ]);
  assert.deepEqual(r.violations, []);
  assert.deepEqual(r.warnings, []);
});

// --------------------------------------------------------------------------------------------------------------
// palette
// --------------------------------------------------------------------------------------------------------------

test('palette (taste, WARNING): color, background-color and border colors must come from the palette', () => {
  const r = strictRun([
    div({ color: 'rgb(10, 200, 30)', backgroundColor: 'rgb(1, 2, 3)' }, { id: 'a', text: 'hello' }),
    div({ borderLeftStyle: 'solid', borderLeftWidth: '2px', borderLeftColor: 'rgb(9, 9, 9)' }, { id: 'b' }),
  ]);
  assert.deepEqual(kinds(r.warnings), ['palette', 'palette', 'palette']);
  assert.match(r.warnings[0].msg, /div#a color rgb\(10, 200, 30\)/);
  assert.match(r.warnings[1].msg, /background-color rgb\(1, 2, 3\)/);
  assert.match(r.warnings[2].msg, /border-left-color rgb\(9, 9, 9\)/);
});

test('palette: alpha is ignored, transparent and currentColor are skipped, 1-step rounding is tolerated', () => {
  const r = strictRun([
    div({ backgroundColor: 'rgba(17, 17, 17, 0.4)' }),
    div({ backgroundColor: 'transparent', color: 'currentcolor' }, { text: 't' }),
    div({ backgroundColor: 'rgba(200, 10, 10, 0)' }),
    div({ backgroundColor: 'rgb(18, 16, 17)' }),
  ]);
  assert.deepEqual(r.warnings, []);
  assert.deepEqual(kinds(strictRun([div({ backgroundColor: 'rgb(19, 17, 17)' })]).warnings), ['palette'], '2 steps off is a miss');
});

test('palette: a border color counts only where a border is painted; text color only on elements that own text', () => {
  const noBorder = strictRun([div({ borderTopStyle: 'none', borderTopWidth: '0px', borderTopColor: 'rgb(9, 9, 9)' })]);
  assert.deepEqual(noBorder.warnings, []);
  const zeroWidth = strictRun([div({ borderTopStyle: 'solid', borderTopWidth: '0px', borderTopColor: 'rgb(9, 9, 9)' })]);
  assert.deepEqual(zeroWidth.warnings, []);
  const container = strictRun([div({ color: 'rgb(9, 9, 9)' })]);
  assert.deepEqual(container.warnings, [], 'a container with an inherited text color is not checked');
  assert.deepEqual(kinds(strictRun([div({ color: 'rgb(9, 9, 9)' }, { text: 'owns text' })]).warnings), ['palette']);
  assert.deepEqual(strictRun([div({ color: 'rgb(9, 9, 9)' }, { text: '   ' })]).violations, [], 'whitespace is not text');
});

test('palette: SVG fill and stroke on painted shapes; none, currentColor and unpainted groups pass', () => {
  const shape = (style: MockStyle, tag = 'rect') => new MockElement(tag, { svg: true, style });
  const r = strictRun([
    shape({ fill: 'rgb(1, 2, 3)', stroke: 'rgb(4, 5, 6)' }),
    shape({ fill: INK, stroke: 'none' }),
    shape({ fill: 'none', stroke: RED }, 'path'),
    new MockElement('g', { svg: true, style: { fill: 'rgb(1, 2, 3)' } }),
    new MockElement('stop', { svg: true, style: { stopColor: 'rgb(7, 7, 7)' } }),
  ]);
  assert.deepEqual(kinds(r.warnings), ['palette', 'palette', 'palette']);
  assert.match(r.warnings[0].msg, /fill rgb\(1, 2, 3\)/);
  assert.match(r.warnings[1].msg, /stroke rgb\(4, 5, 6\)/);
  assert.match(r.warnings[2].msg, /stop-color rgb\(7, 7, 7\)/);
});

test('palette: a paint server fill, an unreadable color function and a gradient with off-palette stops fail closed', () => {
  const r = strictRun([
    new MockElement('rect', { svg: true, style: { fill: 'url(#grad)' } }),
    div({ backgroundColor: 'oklch(0.5 0.1 200)' }),
    div({ backgroundImage: `linear-gradient(${INK}, rgb(12, 99, 200))` }),
    div({ backgroundImage: `linear-gradient(${INK}, ${PAPER})` }),
    div({ backgroundImage: 'url("art.png")' }),
  ]);
  assert.deepEqual(kinds(r.warnings), ['palette', 'palette', 'palette']);
  assert.match(r.warnings[0].msg, /paint server/);
  assert.match(r.warnings[1].msg, /not a color the palette check can read/);
  assert.match(r.warnings[2].msg, /gradient color rgb\(12, 99, 200\)/);
});

test('palette: a missing, empty or unparseable palette is a config violation (technical, hard), never a silent skip', () => {
  for (const palette of [undefined, [], ['nope']]) {
    const r = strictRun([div({ backgroundColor: 'rgb(1, 2, 3)' })], { palette });
    assert.equal(kinds(r.violations)[0], 'style-config', JSON.stringify(palette));
  }
});

test('palette: the default profile ignores the palette (a green fixture)', () => {
  const r = defaultRun([div({ color: 'rgb(1, 2, 3)', backgroundColor: 'rgb(9, 9, 9)', borderTopLeftRadius: '12px', boxShadow: `${INK} 3px 3px 9px 0px` }, { text: 'x' })], { palette: PALETTE });
  assert.deepEqual(r.violations, []);
  assert.deepEqual(r.warnings, []);
});

// --------------------------------------------------------------------------------------------------------------
// other
// --------------------------------------------------------------------------------------------------------------

test('channel-strict: elements under display:none are not checked by the channel rules, the base taste checks still warn', () => {
  const hidden = new MockElement('div', {
    style: { display: 'none' },
    children: [div({ backgroundColor: 'rgb(1, 2, 3)', borderTopLeftRadius: '9px', textShadow: '1px 1px 0 #000' })],
  });
  const r = strictRun([hidden]);
  assert.deepEqual(r.violations, []);
  assert.deepEqual(kinds(r.warnings), ['text-shadow'], 'the palette and radius-like content is skipped, the text shadow still warns');
});

test('channel-strict: violations carry severity "error", warnings "warn"; default violations keep their original shape', () => {
  const s = strictRun([div({ textShadow: '1px 1px 0 #000' }, { attrs: { 'data-style-exempt': 'x' } })], { exceptions: [BAD_EXCEPTION] });
  assert.equal(s.violations[0].severity, 'error');
  assert.equal(s.warnings[0].severity, 'warn');
  const d = defaultRun([div({ textShadow: '1px 1px 0 #000' })]);
  assert.deepEqual(d.violations, [], 'default profile: the text shadow is a warning too');
  assert.equal(d.warnings[0].severity, 'warn');
});

// --------------------------------------------------------------------------------------------------------------
// mode handling: throw / report, end-of-render failure
// --------------------------------------------------------------------------------------------------------------

// A technical violation (an invalid typed exception in strict); taste checks and ignored escapes never produce one.
const oneViolation = (): StyleCheckResult => strictRun([div({}, { id: 'hero' })], { exceptions: [BAD_EXCEPTION] });
const tasteOnly = (): StyleCheckResult => strictRun([div({ textShadow: '1px 1px 0 #000', backgroundColor: 'rgb(1, 2, 3)' }, { id: 'hero' })]);

test('channel-strict + throw: violations go to the runtime (it cancels the render); default + report behaves as before', () => {
  const thrown = styleFrameOutcome(oneViolation(), { frame: 3, lastFrame: 79, mode: 'throw', strict: true });
  assert.equal(thrown.violations.length, 1);
  assert.equal(thrown.fail, null);
  const dflt = styleFrameOutcome(defaultRun([div({ textShadow: '1px 1px 0 #000' })]), { frame: 3, lastFrame: 79, mode: 'report', strict: false });
  assert.equal(dflt.violations.length, 0, 'a taste check is a warning: nothing for the runtime to throw on');
  assert.equal(dflt.lines.length, 1);
  assert.equal(dflt.fail, null);
  const taste = styleFrameOutcome(tasteOnly(), { frame: 3, lastFrame: 79, mode: 'throw', strict: true });
  assert.equal(taste.violations.length, 0, 'strict + throw: taste checks never throw');
  assert.equal(taste.fail, null);
});

test('channel-strict + report: every violation is logged, nothing is handed to the runtime, the render fails on the LAST frame', () => {
  const early = styleFrameOutcome(oneViolation(), { frame: 3, lastFrame: 79, mode: 'report', strict: true });
  assert.equal(early.violations.length, 0);
  assert.equal(early.fail, null);
  assert.equal(early.lines.length, 1);
  assert.match(early.lines[0], /^\[GUARD\] /);
  assert.deepEqual(JSON.parse(early.lines[0].slice('[GUARD] '.length)), {
    guard: 'style',
    frame: 3,
    msg: 'invalid style exception #0: kind "nope" cannot be excepted',
    kind: 'style-escape',
    severity: 'error',
  });
  const clean = strictRun([div({ color: INK }, { text: 'ok' })]);
  const last = styleFrameOutcome(clean, { frame: 79, lastFrame: 79, mode: 'report', strict: true });
  assert.ok(last.fail, 'violations from earlier frames fail the render at the last frame even though the last frame is clean');
  assert.match(last.fail!, /^STYLE @frame 79: channel-strict style recorded 1 violation\(s\) over 1 frame\(s\) in report mode; first: invalid style exception #0/);
});

test('channel-strict + report: a violation on the last frame itself fails; a fully clean render does not fail', () => {
  const last = styleFrameOutcome(oneViolation(), { frame: 79, lastFrame: 79, mode: 'report', strict: true });
  assert.match(last.fail ?? '', /recorded 1 violation/);
  resetStyleGuardState();
  const clean = strictRun([div({ color: INK }, { text: 'ok' })]);
  assert.equal(styleFrameOutcome(clean, { frame: 79, lastFrame: 79, mode: 'report', strict: true }).fail, null);
});

test('channel-strict + report: taste checks over every frame never fail the render, even on the last frame', () => {
  for (const frame of [0, 1, 2]) {
    const out = styleFrameOutcome(tasteOnly(), { frame, lastFrame: 2, mode: 'report', strict: true });
    assert.deepEqual(out.violations, []);
    assert.equal(out.fail, null);
  }
});

test('channel-strict + report: warnings alone never fail the render; a warning is logged once per distinct message', () => {
  const warnOnly = () => strictRun([div({ textShadow: '1px 1px 0 #000' }, { id: 'hero' })]);
  const a = styleFrameOutcome(warnOnly(), { frame: 1, lastFrame: 2, mode: 'report', strict: true });
  assert.equal(a.lines.length, 1);
  assert.match(a.lines[0], /"severity":"warn"/);
  const b = styleFrameOutcome(warnOnly(), { frame: 2, lastFrame: 2, mode: 'report', strict: true });
  assert.equal(b.lines.length, 0, 'deduplicated');
  assert.equal(b.fail, null);
});

test('channel-strict + report: ignored escapes (allow, data-style-exempt) are warnings and never fail the render; an invalid exception does', () => {
  const r = strictRun([div({}, { attrs: { 'data-style-exempt': '' } })], { allow: [{ id: 'a', reason: 'r' }] });
  assert.deepEqual(r.violations, []);
  assert.deepEqual(kinds(r.warnings), ['style-escape', 'style-escape']);
  const out = styleFrameOutcome(r, { frame: 5, lastFrame: 5, mode: 'report', strict: true });
  assert.equal(out.fail, null);
  const bad = strictRun([div({}, {})], { exceptions: [BAD_EXCEPTION, BAD_EXCEPTION] });
  resetStyleGuardState();
  assert.match(styleFrameOutcome(bad, { frame: 5, lastFrame: 5, mode: 'report', strict: true }).fail ?? '', /recorded 2 violation/);
});

// --------------------------------------------------------------------------------------------------------------
// pure helpers
// --------------------------------------------------------------------------------------------------------------

test('parseCssColor / classifyPaint / palette membership', () => {
  assert.deepEqual(parseCssColor('#f00'), { r: 255, g: 0, b: 0, a: 1 });
  assert.deepEqual(parseCssColor('#11111180'), { r: 17, g: 17, b: 17, a: 128 / 255 });
  assert.deepEqual(parseCssColor('rgb(17 17 17 / 50%)'), { r: 17, g: 17, b: 17, a: 0.5 });
  assert.deepEqual(parseCssColor('rgba(100%, 0%, 0%, 0.25)'), { r: 255, g: 0, b: 0, a: 0.25 });
  assert.equal(parseCssColor('oklch(0.5 0.1 20)'), null);
  assert.equal(parseCssColor('rgb(1, 2)'), null);
  assert.deepEqual(classifyPaint('currentColor'), { kind: 'skip' });
  assert.deepEqual(classifyPaint('none'), { kind: 'skip' });
  assert.deepEqual(classifyPaint('rgba(0, 0, 0, 0)'), { kind: 'skip' });
  assert.equal(classifyPaint('url(#g)').kind, 'paint-server');
  assert.equal(classifyPaint('color(display-p3 1 0 0)').kind, 'unknown');
  const { colors, invalid } = normalizePalette(['#111', 'bad']);
  assert.deepEqual(invalid, ['bad']);
  assert.equal(inPalette({ r: 17, g: 17, b: 17, a: 0.1 }, colors), true);
  assert.equal(inPalette({ r: 40, g: 17, b: 17, a: 1 }, colors), false);
});

test('parseShadowLayer', () => {
  assert.deepEqual(parseShadowLayer('rgb(17, 17, 17) 4px 4px 0px 0px'), { x: 4, y: 4, blur: 0, spread: 0, inset: false });
  assert.deepEqual(parseShadowLayer('inset #000 -2px 3px 5px 1px'), { x: -2, y: 3, blur: 5, spread: 1, inset: true });
  assert.deepEqual(parseShadowLayer('4px 4px red'), { x: 4, y: 4, blur: 0, spread: 0, inset: false });
});

test('strict tally: counts violations over frames and keeps the first message', () => {
  const t = newStrictTally();
  assert.equal(tallyFailure(t), null);
  addToTally(t, []);
  assert.equal(tallyFailure(t), null);
  addToTally(t, ['a', 'b']);
  addToTally(t, ['c']);
  assert.equal(tallyFailure(t), 'channel-strict style recorded 3 violation(s) over 2 frame(s) in report mode; first: a');
});

test('typed exceptions with a removed kind are valid no-ops (an old exception list does not start to fail)', () => {
  for (const kind of ['border-radius', 'spacing-grid', 'shadow-offset', 'box-shadow-blur', 'filter', 'box-shadow-glow', 'svg-blur']) {
    assert.equal(styleExceptionProblem({ kind, frameRange: [0, 10], reason: 'old exception' }), null, kind);
  }
  assert.match(styleExceptionProblem({ kind: 'nope', frameRange: [0, 10], reason: 'r' }) ?? '', /cannot be excepted/);
  const r = strictRun([div({ textShadow: '1px 1px 0 #000' })], { exceptions: [{ kind: 'border-radius' as never, frameRange: [0, 10], reason: 'old exception' }] });
  assert.deepEqual(r.violations, []);
  assert.deepEqual(kinds(r.warnings), ['text-shadow'], 'a removed-kind exception matches nothing');
});
