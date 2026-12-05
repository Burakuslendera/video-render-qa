import { test } from 'node:test';
import assert from 'node:assert/strict';
import { cameraSpeedAt, filterProblem, gap, guardMessage, guardReportLine, insetOf, isAllowed, overlaps, printedNumber, shadowBlur, splitTopLevel, type CameraTrack } from '../src/index.js';

const R = (l: number, t: number, r: number, b: number) => ({ l, t, r, b });

test('overlap needs 2 px on both axes; touching and a 1 px graze are not overlaps', () => {
  assert.equal(overlaps(R(0, 0, 100, 30), R(100, 0, 200, 30)), false);
  assert.equal(overlaps(R(0, 0, 100, 30), R(99, 0, 200, 30)), false);
  assert.equal(overlaps(R(0, 0, 100, 30), R(98, 0, 200, 30)), true);
  assert.equal(overlaps(R(0, 0, 100, 30), R(50, 29, 200, 60)), false);
});

test('T10: gap is the axis separation, the corner distance on a diagonal, 0 on overlap', () => {
  assert.equal(gap(R(0, 0, 100, 30), R(104, 0, 200, 30)), 4);
  assert.equal(gap(R(0, 0, 100, 30), R(112, 5, 200, 30)), 12);
  assert.equal(gap(R(0, 0, 100, 30), R(103, 34, 200, 60)), 5);
  assert.equal(gap(R(0, 0, 100, 30), R(50, 10, 200, 60)), 0);
  // with minGap 8: 4 px fails, 12 px passes
  assert.ok(gap(R(0, 0, 100, 30), R(104, 0, 200, 30)) < 8);
  assert.ok(!(gap(R(0, 0, 100, 30), R(112, 0, 200, 30)) < 8));
});

test('printed numbers: decimal comma or point, last number wins', () => {
  assert.equal(printedNumber('0,93'), 0.93);
  assert.equal(printedNumber('-1.50'), -1.5);
  assert.equal(printedNumber('x 3 of 12,5'), 12.5);
  assert.ok(Number.isNaN(printedNumber('none')));
  assert.ok(Number.isNaN(printedNumber(null)));
});

test('inset() parsing in px and percent, 1 to 4 values', () => {
  const box = R(0, 0, 200, 100);
  assert.deepEqual(insetOf('inset(0px 100% 0px 0px)', box), { t: 0, r: 200, b: 0, l: 0 });
  assert.deepEqual(insetOf('inset(10px)', box), { t: 10, r: 10, b: 10, l: 10 });
  assert.deepEqual(insetOf('inset(10% 20px)', box), { t: 10, r: 20, b: 10, l: 20 });
  assert.equal(insetOf('polygon(0 0, 1px 1px, 0 1px)', box), null);
});

test('K-E4: runtime style classification', () => {
  assert.equal(filterProblem('none'), null);
  assert.equal(filterProblem('blur(0px)'), null);
  assert.equal(filterProblem('blur(4px)'), 'blur(4)');
  assert.ok(filterProblem('brightness(1.2) drop-shadow(0px 0px 4px rgb(255, 0, 0))'));
  assert.deepEqual(splitTopLevel('rgba(1, 2, 3, 0.5) 0px 0px 8px 0px, rgb(0, 0, 0) 4px 4px 0px 0px'), ['rgba(1, 2, 3, 0.5) 0px 0px 8px 0px', 'rgb(0, 0, 0) 4px 4px 0px 0px']);
  assert.equal(shadowBlur('rgba(1, 2, 3, 0.5) 0px 0px 8px 0px'), 8);
  assert.equal(shadowBlur('rgb(0, 0, 0) 4px 4px 0px 0px'), 0);
  assert.equal(shadowBlur('rgb(0, 0, 0) 4px 4px 0px 0px inset'), 0);
});

test('messages name the guard and the frame; report lines are parseable JSON', () => {
  assert.equal(guardMessage('edge', 30, ['a', { msg: 'b', id: 'x' }]), 'EDGE @frame 30: a | b');
  const line = guardReportLine('collision', 51, { msg: 'm', a: 'one', kind: 'overlap' });
  assert.ok(line.startsWith('[GUARD] '));
  assert.deepEqual(JSON.parse(line.slice('[GUARD] '.length)), { guard: 'collision', frame: 51, msg: 'm', a: 'one', kind: 'overlap' });
});

test('K-E2: allowlist suppresses exactly the id and the inclusive frame range', () => {
  const allow = [{ id: 'title', frameRange: [30, 45] as [number, number], reason: 'entry slide' }];
  assert.equal(isAllowed(allow, 'title', 30), true);
  assert.equal(isAllowed(allow, 'title', 45), true);
  assert.equal(isAllowed(allow, 'title', 29), false);
  assert.equal(isAllowed(allow, 'title', 46), false);
  assert.equal(isAllowed(allow, 'other', 40), false);
});

test('camera speed: moving frames read the step on either side, rest reads 0', () => {
  const track: CameraTrack = {
    at: (f) => ({ x: 960 + 10 * Math.min(20, Math.max(0, f - 20)), y: 540, zoom: 1, rot: 0 }),
    events: [],
    peakPxPerFrame: 10,
    speedViolations: [],
    durationInFrames: 80,
  };
  assert.equal(cameraSpeedAt(track, 5), 0);
  assert.equal(cameraSpeedAt(track, 19), 0);
  assert.equal(cameraSpeedAt(track, 20), 10);
  assert.equal(cameraSpeedAt(track, 40), 10);
  assert.equal(cameraSpeedAt(track, 41), 0);
});
