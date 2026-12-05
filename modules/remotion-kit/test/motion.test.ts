import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createMotion, defaultMotion, defaultMotionTokens, prog } from '../src/index.js';

// Independent reference: solve x(t) = x by plain bisection to machine precision, then evaluate y(t).
function referenceBezier(x1: number, y1: number, x2: number, y2: number) {
  const cx = (t: number) => 3 * (1 - t) * (1 - t) * t * x1 + 3 * (1 - t) * t * t * x2 + t * t * t;
  const cy = (t: number) => 3 * (1 - t) * (1 - t) * t * y1 + 3 * (1 - t) * t * t * y2 + t * t * t;
  return (x: number) => {
    if (x <= 0) return 0;
    if (x >= 1) return 1;
    let lo = 0;
    let hi = 1;
    for (let i = 0; i < 80; i++) {
      const mid = (lo + hi) / 2;
      if (cx(mid) < x) lo = mid;
      else hi = mid;
    }
    return cy((lo + hi) / 2);
  };
}

const synthetic = { easing: { cam: [0.25, 0.1, 0.1, 1], sym: [0.6, 0, 0.4, 1], out: [0.05, 0.7, 0.35, 1] } } as const;

test('injected tokens reproduce an independent reference bezier over 10001 samples', () => {
  const m = createMotion(synthetic as never);
  for (const token of ['cam', 'sym', 'out'] as const) {
    const ref = referenceBezier(...(synthetic.easing[token] as [number, number, number, number]));
    const f = m.ease(token);
    let worst = 0;
    for (let i = 0; i <= 10000; i++) {
      const x = i / 10000;
      worst = Math.max(worst, Math.abs(f(x) - ref(x)));
    }
    // the kit solver stops at 1e-6 in x; the reference is exact: the curves must agree to ~1e-5 in y
    assert.ok(worst < 5e-5, `${token}: worst deviation ${worst}`);
  }
});

test('solver is deterministic: identical input gives bit-identical output across instances', () => {
  const a = createMotion(synthetic as never);
  const b = createMotion(synthetic as never);
  for (let i = 0; i <= 10000; i++) {
    const x = i / 10000;
    assert.ok(Object.is(a.ease('cam')(x), b.ease('cam')(x)));
  }
});

test('outputs stay inside 0..1 for every token, monotone curves stay monotone', () => {
  const m = createMotion(synthetic as never);
  for (const token of ['cam', 'sym', 'out', 'lin'] as const) {
    const f = m.ease(token);
    let prev = -1;
    for (let i = 0; i <= 10000; i++) {
      const y = f(i / 10000);
      assert.ok(y >= 0 && y <= 1, `${token}(${i / 10000}) = ${y}`);
      assert.ok(y >= prev - 1e-9, `${token} not monotone at ${i}`);
      prev = y;
    }
    assert.equal(f(0), 0);
    assert.equal(f(1), 1);
  }
});

test('no module level binding: two instances with different tokens coexist and defaults stay untouched', () => {
  const a = createMotion(synthetic as never);
  const b = createMotion({ easing: { cam: [0.9, 0, 0.9, 1] } });
  assert.notEqual(a.ease('cam')(0.5), b.ease('cam')(0.5));
  assert.equal(defaultMotion.ease('cam')(0.5).toFixed(6), (0.5).toFixed(6)); // CSS ease-in-out is symmetric
  assert.deepEqual(defaultMotion.tokens.easing.cam, [0.42, 0, 0.58, 1]);
  assert.deepEqual(defaultMotionTokens.easing.cam, [0.42, 0, 0.58, 1]);
});

test('instances are frozen deeply', () => {
  const m = createMotion();
  assert.ok(Object.isFrozen(m) && Object.isFrozen(m.tokens) && Object.isFrozen(m.tokens.easing));
  assert.throws(() => {
    (m.tokens.easing.cam as unknown as number[])[0] = 1;
  });
});

test('overshoot control points are rejected', () => {
  assert.throws(() => createMotion({ easing: { out: [0.34, 1.56, 0.64, 1] } }), /no overshoot/);
  assert.throws(() => createMotion({ easing: { cam: [0.2, -0.2, 0.5, 1] } }), /no overshoot/);
  assert.throws(() => createMotion({ easing: { sym: [1.2, 0, 0.5, 1] } }), /x control points/);
});

test('injected parallax and items reach the instance; msToFrames follows fps', () => {
  const m = createMotion({ fps: 60, parallax: { far: 0.5 }, items: { rise: { ms: 500 } } });
  assert.equal(m.parallax.far, 0.5);
  assert.equal(m.parallax.mid, defaultMotionTokens.parallax.mid);
  assert.equal(m.items.rise.ms, 500);
  assert.equal(m.items.rise.dy, defaultMotionTokens.items.rise.dy);
  assert.equal(m.msToFrames(500), 30);
});

test('prog clamps and handles zero duration', () => {
  assert.equal(prog(5, 10, 10), 0);
  assert.equal(prog(15, 10, 10), 0.5);
  assert.equal(prog(25, 10, 10), 1);
  assert.equal(prog(9, 10, 0), 0);
  assert.equal(prog(10, 10, 0), 1);
});

test('audit PC: createMotion clones its input; changing the tokens object afterwards does not change the instance', () => {
  const tokens = { easing: { cam: [0.25, 0.1, 0.1, 1] as number[] }, camera: { maxSpeed: 50 } };
  const m = createMotion(tokens as never);
  const before = m.ease('cam')(0.37);
  tokens.easing.cam[0] = 0.9;
  tokens.easing.cam[3] = 0.2;
  tokens.camera.maxSpeed = 9999;
  assert.equal(m.ease('cam')(0.37), before);
  assert.equal(m.camera.maxSpeed, 50);
});
