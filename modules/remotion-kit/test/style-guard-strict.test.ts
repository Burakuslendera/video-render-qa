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
  clipPathRounds,
  inPalette,
  newStrictTally,
  normalizePalette,
  offSpacingGrid,
  parseCssColor,
  parseShadowLayer,
  radiusNonZero,
  styleExceptionProblem,
  tallyFailure,
} from '../src/guards/style-rules.js';
import { MockElement, makeRoot, withMockComputedStyle, type MockStyle } from './harness/style-mock.js';

// Channel tokens as the channel theme would pass them.
const PALETTE = ['#111111', '#f5f0e6', '#ff3b30'];
const STRICT: StyleCheckOptions = {
  profile: 'channel-strict',
  palette: PALETTE,
  shadowOffsets: [[4, 4], [8, 8]],
  chamfer: 6,
  frame: 10,
};
const INK = 'rgb(17, 17, 17)';
const PAPER = 'rgb(245, 240, 230)';
const RED = 'rgb(255, 59, 48)';
const HARD = `${INK} 4px 4px 0px 0px`;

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
    div({ color: INK, backgroundColor: PAPER, boxShadow: HARD, borderTopStyle: 'solid', borderTopWidth: '2px', borderTopColor: INK, paddingLeft: '16px', marginTop: '8px' }, { text: 'title' }),
  ]);
  assert.deepEqual(r.violations, []);
  assert.deepEqual(r.warnings, []);
});

// --------------------------------------------------------------------------------------------------------------
// escape: allow
// --------------------------------------------------------------------------------------------------------------

test('channel-strict: allow is ignored for style kinds AND reported, even when no element violates', () => {
  const allow = [{ id: 'hero', reason: 'soft reveal' }, { id: '*', frameRange: [0, 99] as [number, number], reason: 'scene' }];
  const withBlur = strictRun([div({ filter: 'blur(4px)' }, { id: 'hero' })], { allow });
  assert.deepEqual(kinds(withBlur.violations), ['style-escape', 'style-escape', 'filter'], 'the blur still fails; both allow entries are escapes');
  assert.match(withBlur.violations[0].msg, /allow not permitted in channel-strict/);

  const clean = strictRun([div({ color: INK }, { id: 'hero', text: 'x' })], { allow });
  assert.deepEqual(kinds(clean.violations), ['style-escape', 'style-escape'], 'merely carrying allow is a violation');
});

test('default profile: the same allow entries suppress (the strict reading does not leak into default)', () => {
  const r = defaultRun([div({ filter: 'blur(4px)' }, { id: 'hero' })], { allow: [{ id: 'hero', reason: 'soft reveal' }] });
  assert.deepEqual(r.violations, []);
  assert.deepEqual(r.warnings, []);
});

// --------------------------------------------------------------------------------------------------------------
// escape: data-style-exempt
// --------------------------------------------------------------------------------------------------------------

test('channel-strict: data-style-exempt is ignored and reported for empty, "true", "*", reason text and kind lists', () => {
  for (const val of ['', 'true', '*', 'a documented reason', 'filter', 'filter, text-shadow']) {
    const r = strictRun([div({ filter: 'blur(4px)' }, { id: 'x', attrs: { 'data-style-exempt': val } })]);
    assert.deepEqual(kinds(r.violations), ['style-escape', 'filter'], `value "${val}"`);
    assert.match(r.violations[0].msg, /data-style-exempt, which is not permitted in channel-strict/);
  }
});

test('channel-strict: a descendant of an exempt carrier is checked normally and the carrier is reported once', () => {
  const child = div({ filter: 'blur(3px)' }, { id: 'child' });
  const carrier = new MockElement('section', { attrs: { 'data-style-exempt': 'whole scene' }, children: [child] });
  const r = strictRun([carrier]);
  assert.deepEqual(kinds(r.violations), ['style-escape', 'filter']);
});

// --------------------------------------------------------------------------------------------------------------
// the one legitimate exception: typed exceptions
// --------------------------------------------------------------------------------------------------------------

const exc = (over: Partial<StyleException> = {}): StyleException => ({ kind: 'filter', frameRange: [5, 15], reason: 'camera focus pull', note: 'scene 3', ...over });

test('exceptions: a valid typed exception suppresses exactly its kind, frame range and element', () => {
  const el = () => div({ filter: 'blur(4px)', textShadow: '1px 1px 0 #000' }, { id: 'hero' });
  const hit = strictRun([el()], { exceptions: [exc()] });
  assert.deepEqual(kinds(hit.violations), ['text-shadow'], 'filter excepted, text-shadow still fails');
  assert.deepEqual(kinds(strictRun([el()], { exceptions: [exc()], frame: 4 }).violations), ['filter', 'text-shadow'], 'before the range');
  assert.deepEqual(kinds(strictRun([el()], { exceptions: [exc()], frame: 16 }).violations), ['filter', 'text-shadow'], 'after the range');
  assert.deepEqual(kinds(strictRun([el()], { exceptions: [exc()], frame: 5 }).violations), ['text-shadow'], 'inclusive start');
  assert.deepEqual(kinds(strictRun([el()], { exceptions: [exc()], frame: 15 }).violations), ['text-shadow'], 'inclusive end');
  assert.deepEqual(kinds(strictRun([el()], { exceptions: [exc({ id: 'other' })] }).violations), ['filter', 'text-shadow'], 'wrong element id');
  assert.deepEqual(kinds(strictRun([el()], { exceptions: [exc({ id: 'hero' })] }).violations), ['text-shadow'], 'right element id');
  assert.deepEqual(strictRun([el()], { exceptions: [exc({ kind: 'filter' }), exc({ kind: 'text-shadow' })] }).violations, []);
});

test('exceptions: invalid entries ("*", no frameRange, bad range, empty reason, id "*", meta kinds) never match and are reported', () => {
  const bad: Array<[string, unknown]> = [
    ['kind *', { kind: '*', frameRange: [0, 99], reason: 'r' }],
    ['no frameRange', { kind: 'filter', reason: 'r' }],
    ['inverted range', { kind: 'filter', frameRange: [9, 1], reason: 'r' }],
    ['fractional range', { kind: 'filter', frameRange: [1.5, 9], reason: 'r' }],
    ['empty reason', { kind: 'filter', frameRange: [0, 99], reason: '' }],
    ['blank reason', { kind: 'filter', frameRange: [0, 99], reason: '  \t' }],
    ['missing reason', { kind: 'filter', frameRange: [0, 99] }],
    ['id *', { kind: 'filter', frameRange: [0, 99], reason: 'r', id: '*' }],
    ['meta kind', { kind: 'style-escape', frameRange: [0, 99], reason: 'r' }],
    ['unknown kind', { kind: 'nonsense', frameRange: [0, 99], reason: 'r' }],
  ];
  for (const [label, entry] of bad) {
    assert.notEqual(styleExceptionProblem(entry), null, label);
    const r = strictRun([div({ filter: 'blur(4px)' }, { id: 'hero' })], { exceptions: [entry as StyleException] });
    assert.deepEqual(kinds(r.violations), ['style-escape', 'filter'], `${label}: reported and not honored`);
    assert.match(r.violations[0].msg, /invalid style exception #0/);
  }
  assert.equal(styleExceptionProblem(exc()), null);
});

test('exceptions: an unknown frame (undefined) never matches', () => {
  const r = strictRun([div({ filter: 'blur(4px)' })], { exceptions: [exc()], frame: undefined });
  assert.deepEqual(kinds(r.violations), ['filter']);
});

// --------------------------------------------------------------------------------------------------------------
// box-shadow
// --------------------------------------------------------------------------------------------------------------

test('channel-strict: a single blurred box-shadow layer is a violation; default keeps only the 2-layer glow rule', () => {
  const single = `${INK} 4px 4px 12px 0px`;
  const strict = strictRun([div({ boxShadow: single })]);
  assert.deepEqual(kinds(strict.violations), ['box-shadow-blur']);
  assert.match(strict.violations[0].msg, /blur 12px/);
  assert.deepEqual(kinds(defaultRun([div({ boxShadow: single })]).violations), [], 'default: one blurred layer passes');
  assert.deepEqual(kinds(defaultRun([div({ boxShadow: `${single}, ${single}` })]).violations), ['box-shadow-glow']);
  assert.deepEqual(kinds(strictRun([div({ boxShadow: `${single}, ${single}` })]).violations), ['box-shadow-glow'], 'two blurred layers stay one glow finding');
});

test('channel-strict: every box-shadow layer must use an allowed offset', () => {
  assert.deepEqual(strictRun([div({ boxShadow: `${INK} 8px 8px 0px 0px, ${INK} 4px 4px 0px 0px` })]).violations, []);
  const off = strictRun([div({ boxShadow: `${INK} 4px 4px 0px 0px, ${INK} 5px 5px 0px 0px` })]);
  assert.deepEqual(kinds(off.violations), ['shadow-offset']);
  assert.match(off.violations[0].msg, /5px 5px/);
  assert.deepEqual(kinds(strictRun([div({ boxShadow: `${INK} 4px 5px 0px 0px` })]).violations), ['shadow-offset'], 'one axis off is off');
  assert.deepEqual(kinds(strictRun([div({ boxShadow: `inset ${INK} 3px 3px 0px 0px` })]).violations), ['shadow-offset'], 'inset layers count');
  assert.deepEqual(kinds(strictRun([div({ boxShadow: `${INK} 4px 4px 6px 0px` })]).violations), ['box-shadow-blur'], 'an allowed offset with blur fails on the blur');
});

test('channel-strict: shadowOffsets [] forbids every box-shadow; a missing token is a config violation', () => {
  assert.deepEqual(kinds(strictRun([div({ boxShadow: HARD })], { shadowOffsets: [] }).violations), ['shadow-offset']);
  assert.deepEqual(strictRun([div({})], { shadowOffsets: [] }).violations, []);
  const missing = strictRun([div({ boxShadow: HARD })], { shadowOffsets: undefined });
  assert.deepEqual(kinds(missing.violations), ['style-config']);
  assert.match(missing.violations[0].msg, /shadowOffsets/);
  assert.equal(kinds(strictRun([div({})], { shadowOffsets: [[1, Number.NaN]] }).violations)[0], 'style-config');
});

// --------------------------------------------------------------------------------------------------------------
// palette
// --------------------------------------------------------------------------------------------------------------

test('palette: color, background-color and border colors must come from the palette', () => {
  const r = strictRun([
    div({ color: 'rgb(10, 200, 30)', backgroundColor: 'rgb(1, 2, 3)' }, { id: 'a', text: 'hello' }),
    div({ borderLeftStyle: 'solid', borderLeftWidth: '2px', borderLeftColor: 'rgb(9, 9, 9)' }, { id: 'b' }),
  ]);
  assert.deepEqual(kinds(r.violations), ['palette', 'palette', 'palette']);
  assert.match(r.violations[0].msg, /div#a color rgb\(10, 200, 30\)/);
  assert.match(r.violations[1].msg, /background-color rgb\(1, 2, 3\)/);
  assert.match(r.violations[2].msg, /border-left-color rgb\(9, 9, 9\)/);
});

test('palette: alpha is ignored, transparent and currentColor are skipped, 1-step rounding is tolerated', () => {
  const r = strictRun([
    div({ backgroundColor: 'rgba(17, 17, 17, 0.4)' }),
    div({ backgroundColor: 'transparent', color: 'currentcolor' }, { text: 't' }),
    div({ backgroundColor: 'rgba(200, 10, 10, 0)' }),
    div({ backgroundColor: 'rgb(18, 16, 17)' }),
  ]);
  assert.deepEqual(r.violations, []);
  assert.deepEqual(kinds(strictRun([div({ backgroundColor: 'rgb(19, 17, 17)' })]).violations), ['palette'], '2 steps off is a miss');
});

test('palette: a border color counts only where a border is painted; text color only on elements that own text', () => {
  const noBorder = strictRun([div({ borderTopStyle: 'none', borderTopWidth: '0px', borderTopColor: 'rgb(9, 9, 9)' })]);
  assert.deepEqual(noBorder.violations, []);
  const zeroWidth = strictRun([div({ borderTopStyle: 'solid', borderTopWidth: '0px', borderTopColor: 'rgb(9, 9, 9)' })]);
  assert.deepEqual(zeroWidth.violations, []);
  const container = strictRun([div({ color: 'rgb(9, 9, 9)' })]);
  assert.deepEqual(container.violations, [], 'a container with an inherited text color is not checked');
  assert.deepEqual(kinds(strictRun([div({ color: 'rgb(9, 9, 9)' }, { text: 'owns text' })]).violations), ['palette']);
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
  assert.deepEqual(kinds(r.violations), ['palette', 'palette', 'palette']);
  assert.match(r.violations[0].msg, /fill rgb\(1, 2, 3\)/);
  assert.match(r.violations[1].msg, /stroke rgb\(4, 5, 6\)/);
  assert.match(r.violations[2].msg, /stop-color rgb\(7, 7, 7\)/);
});

test('palette: a paint server fill, an unreadable color function and a gradient with off-palette stops fail closed', () => {
  const r = strictRun([
    new MockElement('rect', { svg: true, style: { fill: 'url(#grad)' } }),
    div({ backgroundColor: 'oklch(0.5 0.1 200)' }),
    div({ backgroundImage: `linear-gradient(${INK}, rgb(12, 99, 200))` }),
    div({ backgroundImage: `linear-gradient(${INK}, ${PAPER})` }),
    div({ backgroundImage: 'url("art.png")' }),
  ]);
  assert.deepEqual(kinds(r.violations), ['palette', 'palette', 'palette']);
  assert.match(r.violations[0].msg, /paint server/);
  assert.match(r.violations[1].msg, /not a color the palette check can read/);
  assert.match(r.violations[2].msg, /gradient color rgb\(12, 99, 200\)/);
});

test('palette: a missing, empty or unparseable palette is a config violation, never a silent skip', () => {
  for (const palette of [undefined, [], ['nope']]) {
    const r = strictRun([div({ backgroundColor: 'rgb(1, 2, 3)' })], { palette });
    assert.equal(kinds(r.violations)[0], 'style-config', JSON.stringify(palette));
  }
});

test('palette: the default profile ignores the palette (a green fixture)', () => {
  const r = defaultRun([div({ color: 'rgb(1, 2, 3)', backgroundColor: 'rgb(9, 9, 9)', borderTopLeftRadius: '12px', boxShadow: `${INK} 3px 3px 9px 0px` }, { text: 'x' })], { palette: PALETTE, shadowOffsets: [], allowRadius: false });
  assert.deepEqual(r.violations, []);
  assert.deepEqual(r.warnings, []);
});

// --------------------------------------------------------------------------------------------------------------
// radius
// --------------------------------------------------------------------------------------------------------------

test('border-radius: any non-zero corner fails in channel-strict and names the chamfer; allowRadius lifts it', () => {
  const r = strictRun([div({ borderTopLeftRadius: '0px', borderBottomRightRadius: '8px 4px' }, { id: 'card' })]);
  assert.deepEqual(kinds(r.violations), ['border-radius']);
  assert.match(r.violations[0].msg, /border-radius 8px 4px/);
  assert.match(r.violations[0].msg, /chamfer of 6px/);
  assert.deepEqual(kinds(strictRun([div({ borderTopRightRadius: '50%' })]).violations), ['border-radius']);
  assert.deepEqual(strictRun([div({ borderTopLeftRadius: '0px', borderTopRightRadius: '0px' })]).violations, []);
  assert.deepEqual(strictRun([div({ borderTopLeftRadius: '8px' })], { allowRadius: true }).violations, []);
});

test('border-radius: a rounding clip-path is the same escape; a polygon chamfer is fine', () => {
  assert.deepEqual(kinds(strictRun([div({ clipPath: 'circle(50% at 50% 50%)' })]).violations), ['border-radius']);
  assert.deepEqual(kinds(strictRun([div({ clipPath: 'inset(0px round 12px)' })]).violations), ['border-radius']);
  assert.deepEqual(strictRun([div({ clipPath: 'polygon(6px 0, 100% 0, 100% 100%, 0 100%, 0 6px)' })]).violations, []);
  assert.deepEqual(strictRun([div({ clipPath: 'circle(50%)' })], { allowRadius: true }).violations, []);
});

// --------------------------------------------------------------------------------------------------------------
// spacing grid (WARN)
// --------------------------------------------------------------------------------------------------------------

test('spacing grid: off-grid margin, padding and gap are WARNINGS (never violations), once per element', () => {
  const r = strictRun([div({ marginTop: '10px', paddingLeft: '13px', columnGap: '6px', paddingTop: '16px', rowGap: 'normal', marginLeft: 'auto' }, { id: 'box' })]);
  assert.deepEqual(r.violations, []);
  assert.equal(r.warnings.length, 1);
  assert.equal(r.warnings[0].kind, 'spacing-grid');
  assert.equal(r.warnings[0].severity, 'warn');
  assert.match(r.warnings[0].msg, /margin-top 10px, padding-left 13px, column-gap 6px/);
});

test('spacing grid: on-grid values, sub-pixel slack and a custom spacingGrid', () => {
  assert.deepEqual(strictRun([div({ marginTop: '12px', paddingLeft: '0px', paddingTop: '16.3px', marginBottom: '-8px' })]).warnings, []);
  assert.equal(strictRun([div({ marginTop: '10px' })], { spacingGrid: 5 }).warnings.length, 0, 'a 5px grid accepts 10px');
  assert.equal(strictRun([div({ marginTop: '12px' })], { spacingGrid: 5 }).warnings.length, 1);
  assert.equal(strictRun([div({ marginTop: '10px' })], { exceptions: [exc({ kind: 'spacing-grid' })] }).warnings.length, 0, 'a typed exception silences the warning');
  assert.equal(defaultRun([div({ marginTop: '10px' })]).warnings.length, 0, 'default profile has no spacing rule');
});

// --------------------------------------------------------------------------------------------------------------
// other
// --------------------------------------------------------------------------------------------------------------

test('channel-strict: elements under display:none are not checked by the channel rules, the four base rules still are', () => {
  const hidden = new MockElement('div', {
    style: { display: 'none' },
    children: [div({ backgroundColor: 'rgb(1, 2, 3)', borderTopLeftRadius: '9px', filter: 'blur(5px)' })],
  });
  const r = strictRun([hidden]);
  assert.deepEqual(kinds(r.violations), ['filter']);
});

test('channel-strict: violations carry severity "error", warnings "warn"; default violations keep their original shape', () => {
  const s = strictRun([div({ filter: 'blur(2px)', marginTop: '10px' })]);
  assert.equal(s.violations[0].severity, 'error');
  assert.equal(s.warnings[0].severity, 'warn');
  const d = defaultRun([div({ filter: 'blur(2px)' })]);
  assert.equal('severity' in d.violations[0], false);
});

// --------------------------------------------------------------------------------------------------------------
// mode handling: throw / report, end-of-render failure
// --------------------------------------------------------------------------------------------------------------

const oneViolation = (): StyleCheckResult => strictRun([div({ filter: 'blur(4px)' }, { id: 'hero' })]);

test('channel-strict + throw: violations go to the runtime (it cancels the render); default + report behaves as before', () => {
  const thrown = styleFrameOutcome(oneViolation(), { frame: 3, lastFrame: 79, mode: 'throw', strict: true });
  assert.equal(thrown.violations.length, 1);
  assert.equal(thrown.fail, null);
  const dflt = styleFrameOutcome(defaultRun([div({ filter: 'blur(4px)' })]), { frame: 3, lastFrame: 79, mode: 'report', strict: false });
  assert.equal(dflt.violations.length, 1, 'the runtime logs it');
  assert.equal(dflt.fail, null);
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
    msg: 'div#hero uses blur(4)',
    kind: 'filter',
    el: 'div#hero',
    severity: 'error',
  });
  const clean = strictRun([div({ color: INK }, { text: 'ok' })]);
  const last = styleFrameOutcome(clean, { frame: 79, lastFrame: 79, mode: 'report', strict: true });
  assert.ok(last.fail, 'violations from earlier frames fail the render at the last frame even though the last frame is clean');
  assert.match(last.fail!, /^STYLE @frame 79: channel-strict style recorded 1 violation\(s\) over 1 frame\(s\) in report mode; first: div#hero uses blur/);
});

test('channel-strict + report: a violation on the last frame itself fails; a fully clean render does not fail', () => {
  const last = styleFrameOutcome(oneViolation(), { frame: 79, lastFrame: 79, mode: 'report', strict: true });
  assert.match(last.fail ?? '', /recorded 1 violation/);
  resetStyleGuardState();
  const clean = strictRun([div({ color: INK }, { text: 'ok' })]);
  assert.equal(styleFrameOutcome(clean, { frame: 79, lastFrame: 79, mode: 'report', strict: true }).fail, null);
});

test('channel-strict + report: warnings alone never fail the render; a warning is logged once per distinct message', () => {
  const warnOnly = () => strictRun([div({ marginTop: '10px' })]);
  const a = styleFrameOutcome(warnOnly(), { frame: 1, lastFrame: 2, mode: 'report', strict: true });
  assert.equal(a.lines.length, 1);
  assert.match(a.lines[0], /"severity":"warn"/);
  const b = styleFrameOutcome(warnOnly(), { frame: 2, lastFrame: 2, mode: 'report', strict: true });
  assert.equal(b.lines.length, 0, 'deduplicated');
  assert.equal(b.fail, null);
});

test('channel-strict + report: escapes (allow, data-style-exempt) fail the render at the end too', () => {
  const r = strictRun([div({}, { attrs: { 'data-style-exempt': '' } })], { allow: [{ id: 'a', reason: 'r' }] });
  assert.deepEqual(kinds(r.violations), ['style-escape', 'style-escape']);
  const out = styleFrameOutcome(r, { frame: 5, lastFrame: 5, mode: 'report', strict: true });
  assert.match(out.fail ?? '', /recorded 2 violation/);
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

test('parseShadowLayer / radiusNonZero / clipPathRounds / offSpacingGrid', () => {
  assert.deepEqual(parseShadowLayer('rgb(17, 17, 17) 4px 4px 0px 0px'), { x: 4, y: 4, blur: 0, spread: 0, inset: false });
  assert.deepEqual(parseShadowLayer('inset #000 -2px 3px 5px 1px'), { x: -2, y: 3, blur: 5, spread: 1, inset: true });
  assert.deepEqual(parseShadowLayer('4px 4px red'), { x: 4, y: 4, blur: 0, spread: 0, inset: false });
  assert.equal(radiusNonZero('0px'), false);
  assert.equal(radiusNonZero('0px 0px'), false);
  assert.equal(radiusNonZero('0.5px'), true);
  assert.equal(radiusNonZero('50%'), true);
  assert.equal(clipPathRounds('none'), false);
  assert.equal(clipPathRounds('inset(0px)'), false);
  assert.equal(clipPathRounds('inset(0px round 4px)'), true);
  assert.equal(offSpacingGrid(8, 4), false);
  assert.equal(offSpacingGrid(10, 4), true);
  assert.equal(offSpacingGrid(8.4, 4), false, 'slack 0.5px');
  assert.equal(offSpacingGrid(8.6, 4), true);
  assert.equal(offSpacingGrid(-6, 4), true);
  assert.equal(offSpacingGrid(10, 0), false, 'invalid grid never flags');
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
