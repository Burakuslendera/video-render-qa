import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  MAX_OVERLAPPING_FLOURISHES,
  MAX_PARALLAX_DEPTH,
  MIN_PARALLAX_DEPTH,
  MIN_REASON_LENGTH,
  auditCreativeBrief,
  contrastSpotlight,
  parallaxOffset,
  staggerDelay,
  toIntendedEvents,
  type CreativeAuditReport,
  type CreativeBrief,
  type CreativeDecision,
  type CreativeKind,
  type CreativeWarning,
  type IntendedEventKind,
  type StaggerCurve,
} from '../src/index.js';

function makeCleanBrief(): CreativeBrief {
  const kinds: CreativeKind[] = ['motion', 'depth', 'lighting'];
  const decisions: CreativeDecision[] = [
    {
      id: 'd-hero-enter',
      kind: kinds[0],
      reason: 'Ease hero title into the primary focal zone along the reading axis.',
      reversible: true,
      frames: [0, 24],
    },
    {
      id: 'd-bg-parallax',
      kind: kinds[1],
      reason: 'Separate background paper plane gently so foreground typography leads.',
      frames: [0, 60],
    },
    {
      id: 'd-key-spot',
      kind: kinds[2],
      reason: 'Dim secondary cards so the active metric stays unmistakable.',
      frames: [12, 48],
    },
  ];
  return {
    subject: 'Quarterly product walkthrough',
    mood: 'Calm editorial clarity',
    focalHierarchy: ['Primary metric card', 'Supporting chart', 'Caption strip'],
    decisions,
  };
}

test('auditCreativeBrief: clean brief passes with formatted summaryLines', () => {
  const brief = makeCleanBrief();
  const report: CreativeAuditReport = auditCreativeBrief(brief);

  assert.equal(report.verdict, 'PASS');
  assert.deepEqual(report.warnings, []);
  assert.deepEqual(report.summaryLines, [
    '[motion] d-hero-enter: Ease hero title into the primary focal zone along the reading axis.',
    '[depth] d-bg-parallax: Separate background paper plane gently so foreground typography leads.',
    '[lighting] d-key-spot: Dim secondary cards so the active metric stays unmistakable.',
  ]);
});

test('auditCreativeBrief: empty focalHierarchy produces WARN', () => {
  const brief: CreativeBrief = {
    ...makeCleanBrief(),
    focalHierarchy: [],
  };
  const report = auditCreativeBrief(brief);

  assert.equal(report.verdict, 'WARN');
  assert.ok(
    report.warnings.some((w: CreativeWarning) => w.code === 'missing-focal-hierarchy'),
    'expected missing-focal-hierarchy warning',
  );
});

test('auditCreativeBrief: short or vague reasons produce vague-reason WARN', () => {
  const shortReason = 'x'.repeat(Math.max(1, MIN_REASON_LENGTH - 1));
  const brief: CreativeBrief = {
    ...makeCleanBrief(),
    decisions: [
      {
        id: 'd-vague-exact',
        kind: 'motion',
        reason: 'looks cool',
      },
      {
        id: 'd-vague-punct',
        kind: 'typography',
        reason: '  Just Because!  ',
      },
      {
        id: 'd-short',
        kind: 'pacing',
        reason: shortReason,
      },
    ],
  };
  const report = auditCreativeBrief(brief);

  assert.equal(report.verdict, 'WARN');
  const vagueWarnings = report.warnings.filter((w) => w.code === 'vague-reason');
  assert.equal(vagueWarnings.length, 3);
  assert.deepEqual(
    vagueWarnings.map((w) => w.decisionId),
    ['d-vague-exact', 'd-vague-punct', 'd-short'],
  );
});

test('auditCreativeBrief: more than MAX_OVERLAPPING_FLOURISHES overlapping decisions triggers clutter-overlap WARN', () => {
  assert.equal(MAX_OVERLAPPING_FLOURISHES, 3);

  const overlapping: CreativeDecision[] = [
    {
      id: 'd1',
      kind: 'motion',
      reason: 'Establish lead headline motion on beat one.',
      frames: [10, 40],
    },
    {
      id: 'd2',
      kind: 'depth',
      reason: 'Shift midground card plane to separate layers.',
      frames: [15, 45],
    },
    {
      id: 'd3',
      kind: 'lighting',
      reason: 'Bring spotlight focus onto the callout panel.',
      frames: [20, 50],
    },
    {
      id: 'd4',
      kind: 'metaphor',
      reason: 'Overlay extra ink flourish on top of active card.',
      frames: [25, 35],
    },
  ];

  const report = auditCreativeBrief({
    ...makeCleanBrief(),
    decisions: overlapping,
  });

  assert.equal(report.verdict, 'WARN');
  const clutter = report.warnings.filter((w) => w.code === 'clutter-overlap');
  assert.equal(clutter.length, 1);
  assert.equal(clutter[0].decisionId, 'd4');
  assert.match(clutter[0].message, /4 creative decisions overlap/);

  // Non-overlapping windows stay PASS.
  const staggered: CreativeDecision[] = overlapping.map((d, idx) => ({
    ...d,
    frames: [idx * 30, idx * 30 + 20] as [number, number],
  }));
  const cleanReport = auditCreativeBrief({
    ...makeCleanBrief(),
    decisions: staggered,
  });
  assert.equal(cleanReport.verdict, 'PASS');
  assert.equal(cleanReport.warnings.length, 0);
});

test('auditCreativeBrief: reversible false triggers irreversible-surprise WARN', () => {
  const brief: CreativeBrief = {
    ...makeCleanBrief(),
    decisions: [
      {
        id: 'd-hard-cut',
        kind: 'pacing',
        reason: 'Hard cut into dark title card for tonal reset.',
        reversible: false,
        frames: [60, 62],
        intendedKind: 'cut',
      },
    ],
  };

  const report = auditCreativeBrief(brief);

  assert.equal(report.verdict, 'WARN');
  assert.equal(report.warnings.length, 1);
  assert.equal(report.warnings[0].code, 'irreversible-surprise');
  assert.equal(report.warnings[0].decisionId, 'd-hard-cut');
});

test('parallaxOffset: clamps depth, snaps to whole pixels, avoids -0, and is deterministic', () => {
  // Depth below MIN_PARALLAX_DEPTH clamps to MIN_PARALLAX_DEPTH.
  const low = parallaxOffset(100, -50, 0.01);
  const atMin = parallaxOffset(100, -50, MIN_PARALLAX_DEPTH);
  assert.deepEqual(low, atMin);
  assert.deepEqual(atMin, {
    x: Math.round(-100 * MIN_PARALLAX_DEPTH),
    y: Math.round(50 * MIN_PARALLAX_DEPTH),
  });

  // Depth above MAX_PARALLAX_DEPTH clamps to MAX_PARALLAX_DEPTH.
  const high = parallaxOffset(100, 50, 9.5);
  const atMax = parallaxOffset(100, 50, MAX_PARALLAX_DEPTH);
  assert.deepEqual(high, atMax);
  assert.deepEqual(atMax, {
    x: Math.round(-100 * MAX_PARALLAX_DEPTH),
    y: Math.round(-50 * MAX_PARALLAX_DEPTH),
  });

  // Whole-pixel rounding with fractional camera and custom factor.
  const snapped = parallaxOffset(33.33, -17.77, 0.75, 1.25);
  assert.equal(Number.isInteger(snapped.x), true);
  assert.equal(Number.isInteger(snapped.y), true);

  // Never returns -0.
  for (const [cx, cy, depth, factor] of [
    [0, 0, 1, 1],
    [0.1, 0.1, MIN_PARALLAX_DEPTH, 1],
    [-0, 0.001, 0.5, 0.1],
  ] as const) {
    const out = parallaxOffset(cx, cy, depth, factor);
    assert.equal(Object.is(out.x, -0), false, `unexpected -0 for x with (${cx}, ${cy})`);
    assert.equal(Object.is(out.y, -0), false, `unexpected -0 for y with (${cx}, ${cy})`);
  }

  // Depth 0 is the screen-space (hud) layer of the kit depth contract: no offset at all, never clamped up.
  assert.deepEqual(parallaxOffset(500, -300, 0), { x: 0, y: 0 });

  // Deterministic across repeated calls.
  const first = parallaxOffset(142.6, -88.4, 0.9, 0.8);
  const second = parallaxOffset(142.6, -88.4, 0.9, 0.8);
  assert.deepEqual(first, second);
});

test('staggerDelay: supports ease-out, beat, and cascade curves plus boundary inputs', () => {
  const curves: StaggerCurve[] = ['ease-out', 'beat', 'cascade'];

  for (const curve of curves) {
    // Boundary counts and indices.
    assert.equal(staggerDelay(0, 0, 30, curve), 0);
    assert.equal(staggerDelay(0, 1, 30, curve), 0);
    assert.equal(staggerDelay(2, 1, 30, curve), 0);
    assert.equal(staggerDelay(-1, 5, 30, curve), 0);
    assert.equal(staggerDelay(2, 5, 0, curve), 0);
    assert.equal(staggerDelay(2, 5, -10, curve), 0);

    // Monotonic whole-frame schedule from 0 to totalFrames.
    const delays = Array.from({ length: 5 }, (_, i) => staggerDelay(i, 5, 40, curve));
    assert.equal(delays[0], 0);
    assert.equal(delays[4], 40);
    for (let i = 0; i < delays.length; i++) {
      assert.equal(Number.isInteger(delays[i]), true);
      assert.equal(Object.is(delays[i], -0), false);
      if (i > 0) {
        assert.ok(delays[i] >= delays[i - 1], `${curve}: expected monotonic delays, got ${delays}`);
      }
    }

    // Index beyond count - 1 clamps to totalFrames.
    assert.equal(staggerDelay(99, 5, 40, curve), 40);
  }

  // Default curve is ease-out; ease-out is front-loaded and cascade is back-loaded.
  assert.equal(staggerDelay(2, 5, 40), staggerDelay(2, 5, 40, 'ease-out'));
  const midEaseOut = staggerDelay(2, 5, 40, 'ease-out');
  const midCascade = staggerDelay(2, 5, 40, 'cascade');
  assert.ok(midEaseOut > 20, `expected ease-out midpoint > 20, got ${midEaseOut}`);
  assert.ok(midCascade < 20, `expected cascade midpoint < 20, got ${midCascade}`);

  // Beat curve groups odd/even steps into tighter pairs than the gap between pairs.
  const beatDelays = Array.from({ length: 5 }, (_, i) => staggerDelay(i, 5, 100, 'beat'));
  const pairGap = beatDelays[1] - beatDelays[0];
  const betweenPairGap = beatDelays[2] - beatDelays[1];
  assert.ok(
    pairGap < betweenPairGap,
    `expected beat pair gap (${pairGap}) < between-pair gap (${betweenPairGap})`,
  );
});

test('contrastSpotlight: distinguishes focused subject from dimmed background', () => {
  assert.deepEqual(contrastSpotlight(true), { opacity: 1, scale: 1 });
  assert.deepEqual(contrastSpotlight(true, 0.1), { opacity: 1, scale: 1 });

  const bgDefault = contrastSpotlight(false);
  assert.deepEqual(bgDefault, { opacity: 0.35, scale: 0.97 });
  assert.ok(bgDefault.opacity < 1);
  assert.ok(bgDefault.scale < 1);

  assert.deepEqual(contrastSpotlight(false, 0.5), { opacity: 0.5, scale: 0.97 });
  assert.deepEqual(contrastSpotlight(false, -0.4), { opacity: 0, scale: 0.97 });
  assert.deepEqual(contrastSpotlight(false, 1.8), { opacity: 1, scale: 0.97 });
});

test('toIntendedEvents: emits valid intended decisions and reports every invalid one in rejected', () => {
  const flashKind: IntendedEventKind = 'flash';
  const holdKind: IntendedEventKind = 'hold';
  const decisions: CreativeDecision[] = [
    {
      id: 'ev-flash',
      kind: 'lighting',
      reason: '  Intentional 2-frame strobe accent on title reveal.  ',
      frames: [30, 31],
      intendedKind: flashKind,
    },
    {
      id: 'ev-reversed-range',
      kind: 'pacing',
      reason: 'Deliberate pause to let the audience read the chart.',
      frames: [150, 90],
      intendedKind: holdKind,
    },
    {
      id: 'skip-no-intended-kind',
      kind: 'motion',
      reason: 'Regular smooth camera pan across the canvas.',
      frames: [0, 30],
    },
    {
      id: 'skip-no-frames',
      kind: 'pacing',
      reason: 'Cutaway note without frame bounds should be omitted.',
      intendedKind: 'cutaway',
    },
    {
      id: 'skip-blank-reason',
      kind: 'lighting',
      reason: '    ',
      frames: [40, 42],
      intendedKind: 'pop',
    },
    {
      id: 'skip-non-finite',
      kind: 'lighting',
      reason: 'Invalid non-finite frame window should be skipped.',
      frames: [Number.NaN, 50],
      intendedKind: 'glitch',
    },
    {
      id: 'skip-negative-frames',
      kind: 'lighting',
      reason: 'Negative frame bounds must be excluded from intended-events/1.',
      frames: [-5, 10],
      intendedKind: 'flash',
    },
    {
      id: 'skip-fractional-frames',
      kind: 'pacing',
      reason: 'Fractional frame bounds must be excluded from intended-events/1.',
      frames: [1.5, 10.2],
      intendedKind: 'hold',
    },
  ];

  const manifest = toIntendedEvents(decisions);

  assert.equal(manifest.schema, 'intended-events/1');
  assert.deepEqual(manifest.events, [
    {
      id: 'ev-flash',
      kind: 'flash',
      frameRange: [30, 31],
      reason: 'Intentional 2-frame strobe accent on title reveal.',
    },
    {
      id: 'ev-reversed-range',
      kind: 'hold',
      frameRange: [90, 150],
      reason: 'Deliberate pause to let the audience read the chart.',
    },
  ]);

  // Nothing is dropped silently: every decision with an intendedKind that is not exported is listed with a code.
  assert.deepEqual(
    manifest.rejected.map((r) => [r.decision.id, r.code]),
    [
      ['skip-no-frames', 'missing-frames'],
      ['skip-blank-reason', 'vague-reason'],
      ['skip-non-finite', 'invalid-frames'],
      ['skip-negative-frames', 'invalid-frames'],
      ['skip-fractional-frames', 'invalid-frames'],
    ],
  );
  assert.ok(manifest.rejected.every((r) => r.reason.length > 0));
  assert.equal(manifest.coverageChecked, false);
});
