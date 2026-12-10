// Contract tests for the creative layer: caps mirrored from Python, cross-language loading of the exported
// file, kit depth-contract alignment, malformed-input hardening, and "the skill only names things that exist".
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { mkdtempSync, readdirSync, readFileSync, rmSync, statSync, writeFileSync, existsSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  INTENDED_MAX_COVERAGE_RATIO,
  INTENDED_MAX_FRAMES,
  MAX_PARALLAX_DEPTH,
  MIN_PARALLAX_DEPTH,
  auditCreativeBrief,
  contrastSpotlight,
  createMotion,
  depthOf,
  layerTransform,
  parallaxOffset,
  staggerDelay,
  toIntendedEvents,
  type CreativeBrief,
  type CreativeDecision,
  type IntendedEventKind,
} from '../src/index.js';

const here = dirname(fileURLToPath(import.meta.url));
const repoRoot = resolve(here, '../../..');
const read = (rel: string): string => readFileSync(join(repoRoot, rel), 'utf8');

const REASON = 'Deliberate beat that carries the story forward here.';

function ev(
  id: string,
  intendedKind: IntendedEventKind,
  frames: [number, number],
  reason: string = REASON,
): CreativeDecision {
  return { id, kind: 'pacing', reason, frames, intendedKind };
}

function briefOf(decisions: CreativeDecision[]): CreativeBrief {
  return { subject: 's', mood: 'm', focalHierarchy: ['primary'], decisions };
}

// ---------------------------------------------------------------- caps mirrored from Python

test('kit intended caps equal python/src/render_qa/intended.py (source of truth)', () => {
  const py = read('python/src/render_qa/intended.py');
  const dict = /DEFAULT_MAX_FRAMES:[^=]*=\s*\{([^}]*)\}/.exec(py);
  assert.ok(dict, 'DEFAULT_MAX_FRAMES not found in intended.py');
  const pyLimits: Record<string, number> = {};
  for (const m of dict[1].matchAll(/"(\w+)":\s*(\d+)/g)) pyLimits[m[1]] = Number(m[2]);
  assert.deepEqual({ ...INTENDED_MAX_FRAMES }, pyLimits);
  const ratio = /DEFAULT_MAX_COVERAGE_RATIO:[^=]*=\s*([0-9.]+)/.exec(py);
  assert.ok(ratio, 'DEFAULT_MAX_COVERAGE_RATIO not found in intended.py');
  assert.equal(INTENDED_MAX_COVERAGE_RATIO, Number(ratio[1]));
  // Both sides carry a threshold-source tag.
  assert.match(read('modules/remotion-kit/src/creative/index.ts'), /threshold-source:\s*S \(provisional, agent-set [0-9-]+, pending owner label; mirror of python\/src\/render_qa\/intended\.py DEFAULT_MAX_FRAMES/);
});

// ---------------------------------------------------------------- toIntendedEvents behaviour

test('toIntendedEvents: per-kind span caps are inclusive at the cap and reject one frame over', () => {
  for (const [kind, cap] of Object.entries(INTENDED_MAX_FRAMES) as Array<[IntendedEventKind, number]>) {
    const ok = toIntendedEvents([ev('ok', kind, [10, 10 + cap - 1])]);
    assert.equal(ok.events.length, 1, `${kind} at ${cap} frames must pass`);
    assert.equal(ok.rejected.length, 0);
    const bad = toIntendedEvents([ev('bad', kind, [10, 10 + cap])]);
    assert.equal(bad.events.length, 0, `${kind} at ${cap + 1} frames must be rejected`);
    assert.equal(bad.rejected.length, 1);
    assert.equal(bad.rejected[0].code, 'too-long');
    assert.equal(bad.rejected[0].decision.id, 'bad');
  }
});

test('toIntendedEvents: a 101-frame flash is rejected, never exported', () => {
  const out = toIntendedEvents([ev('long-flash', 'flash', [0, 100])]);
  assert.deepEqual(out.events, []);
  assert.equal(out.rejected.length, 1);
  assert.equal(out.rejected[0].code, 'too-long');
  assert.match(out.rejected[0].reason, /101 frames/);
});

test('toIntendedEvents: empty or vague reasons follow the same rule as auditCreativeBrief', () => {
  const reasons = ['', '   ', 'x', 'looks cool', '  Just Because!  ', 'fun', 'twelve char'];
  for (const reason of reasons) {
    const d = ev('r', 'flash', [0, 1], reason);
    const out = toIntendedEvents([d]);
    const audit = auditCreativeBrief(briefOf([d]));
    assert.equal(out.events.length, 0, `reason ${JSON.stringify(reason)} must be rejected`);
    assert.equal(out.rejected[0].code, 'vague-reason');
    assert.ok(audit.warnings.some((w) => w.code === 'vague-reason'), `audit must agree for ${JSON.stringify(reason)}`);
  }
  const good = ev('g', 'flash', [0, 1], 'Accent pulse on the metric reveal.');
  assert.equal(toIntendedEvents([good]).events.length, 1);
  assert.equal(auditCreativeBrief(briefOf([good])).verdict, 'PASS');
});

test('toIntendedEvents: coverage cap mirrors python per-group and overall checks', () => {
  // 100-frame clip, 25% = 25 frames. 15 + 10 flash frames = 25: accepted (ratio not > 0.25).
  const exact = toIntendedEvents([ev('a', 'flash', [0, 14]), ev('b', 'pop', [20, 29])], { totalFrames: 100 });
  assert.equal(exact.coverageChecked, true);
  assert.equal(exact.events.length, 2);
  // One more covered frame pushes the flicker group over the cap and is rejected, earlier ones stay.
  const over = toIntendedEvents(
    [ev('a', 'flash', [0, 14]), ev('b', 'pop', [20, 29]), ev('c', 'glitch', [40, 40])],
    { totalFrames: 100 },
  );
  assert.deepEqual(over.events.map((e) => e.id), ['a', 'b']);
  assert.deepEqual(over.rejected.map((r) => [r.decision.id, r.code]), [['c', 'coverage']]);
  // Overlapping ranges count once (unique frames).
  const overlap = toIntendedEvents([ev('a', 'flash', [0, 14]), ev('b', 'flash', [5, 14])], { totalFrames: 60 });
  assert.equal(overlap.events.length, 2);
  // Each group is under 25% but the overall union is not: 20 hold + 10 flash of 100 > 25 overall.
  const overall = toIntendedEvents([ev('h', 'hold', [0, 19]), ev('f', 'flash', [50, 59])], { totalFrames: 100 });
  assert.deepEqual(overall.rejected.map((r) => r.decision.id), ['f']);
  // Frames outside the scanned window do not count; frameOffset shifts the window.
  const outside = toIntendedEvents([ev('f', 'flash', [200, 214])], { totalFrames: 20 });
  assert.equal(outside.events.length, 1);
  const shifted = toIntendedEvents([ev('f', 'flash', [200, 214])], { totalFrames: 20, frameOffset: 200 });
  assert.equal(shifted.rejected.length, 1);
  // Without totalFrames the coverage check is explicitly not performed.
  const unchecked = toIntendedEvents([ev('a', 'flash', [0, 14]), ev('b', 'pop', [20, 34])]);
  assert.equal(unchecked.coverageChecked, false);
  assert.equal(unchecked.events.length, 2);
});

test('toIntendedEvents: bad kinds, ids, ranges and non-intended decisions', () => {
  const decisions = [
    { id: 'plain', kind: 'motion', reason: REASON, frames: [0, 500] },
    { id: 'no-frames', kind: 'pacing', reason: REASON, intendedKind: 'hold' },
    { id: 'bad-kind', kind: 'pacing', reason: REASON, frames: [0, 1], intendedKind: 'toString' },
    { id: '', kind: 'pacing', reason: REASON, frames: [0, 1], intendedKind: 'flash' },
    { id: 'inf', kind: 'pacing', reason: REASON, frames: [0, Number.POSITIVE_INFINITY], intendedKind: 'hold' },
    { id: 'nan', kind: 'pacing', reason: REASON, frames: [Number.NaN, 4], intendedKind: 'hold' },
    { id: 'neg', kind: 'pacing', reason: REASON, frames: [-1, 4], intendedKind: 'hold' },
    { id: 'frac', kind: 'pacing', reason: REASON, frames: [0.5, 4], intendedKind: 'hold' },
    { id: 'tuple3', kind: 'pacing', reason: REASON, frames: [0, 1, 2], intendedKind: 'hold' },
    { id: 'no-reason', kind: 'pacing', frames: [0, 4], intendedKind: 'hold' },
    { id: 'fine', kind: 'pacing', reason: REASON, frames: [9, 3], intendedKind: 'cut' },
  ] as unknown as CreativeDecision[];
  const out = toIntendedEvents(decisions);
  // 'fine' spans 7 frames: over the 3-frame cut cap, so nothing is exported and it is reported.
  assert.deepEqual(out.events, []);
  assert.deepEqual(
    out.rejected.map((r) => [r.decision.id, r.code]),
    [
      ['no-frames', 'missing-frames'],
      ['bad-kind', 'unknown-kind'],
      ['', 'invalid-id'],
      ['inf', 'invalid-frames'],
      ['nan', 'invalid-frames'],
      ['neg', 'invalid-frames'],
      ['frac', 'invalid-frames'],
      ['tuple3', 'invalid-frames'],
      ['no-reason', 'vague-reason'],
      ['fine', 'too-long'],
    ],
  );
  assert.equal(toIntendedEvents(null as unknown as CreativeDecision[]).events.length, 0);
});

// ---------------------------------------------------------------- auditCreativeBrief hardening

test('auditCreativeBrief: WARNs on intended events the QA caps would reject', () => {
  const brief = briefOf([
    ev('long', 'flash', [0, 100]),
    { id: 'nofr', kind: 'pacing', reason: REASON, intendedKind: 'hold' },
    ev('ok', 'hold', [200, 220]),
  ]);
  const codes = auditCreativeBrief(brief).warnings.map((w) => [w.code, w.decisionId]);
  assert.ok(codes.some(([c, id]) => c === 'intended-too-long' && id === 'long'));
  assert.ok(codes.some(([c, id]) => c === 'intended-invalid' && id === 'nofr'));
  assert.ok(!codes.some(([, id]) => id === 'ok'));

  const covered = auditCreativeBrief(
    briefOf([ev('a', 'flash', [0, 14]), ev('b', 'pop', [20, 34])]),
    { totalFrames: 100 },
  );
  assert.equal(covered.verdict, 'WARN');
  assert.ok(covered.warnings.some((w) => w.code === 'intended-coverage' && w.decisionId === 'b'));
  const noTotal = auditCreativeBrief(briefOf([ev('a', 'flash', [0, 14]), ev('b', 'pop', [20, 34])]));
  assert.equal(noTotal.verdict, 'PASS');
});

test('auditCreativeBrief: never throws on missing or malformed fields', () => {
  const nasty = [
    { id: 'no-reason', kind: 'motion' },
    { id: 'num-reason', kind: 'motion', reason: 42 },
    { id: 'inf-frames', kind: 'motion', reason: REASON, frames: [0, Number.POSITIVE_INFINITY] },
    { id: 'nan-frames', kind: 'motion', reason: REASON, frames: [Number.NaN, 3] },
    { id: 'bad-frames', kind: 'motion', reason: REASON, frames: 'oops' },
    null,
  ] as unknown as CreativeDecision[];
  const report = auditCreativeBrief({ subject: 's', mood: 'm', focalHierarchy: ['x'], decisions: nasty });
  assert.equal(report.verdict, 'WARN');
  assert.ok(report.warnings.filter((w) => w.code === 'vague-reason').length >= 2);
  assert.doesNotThrow(() => auditCreativeBrief({} as unknown as CreativeBrief));
  assert.doesNotThrow(() => auditCreativeBrief(undefined as unknown as CreativeBrief));
  assert.equal(auditCreativeBrief({} as unknown as CreativeBrief).verdict, 'WARN');
});

// ---------------------------------------------------------------- numeric helpers

test('parallaxOffset follows the kit depth contract (hud is screen space, snap only at scale 1)', () => {
  const m = createMotion();
  assert.equal(depthOf('hud', m), 0);
  assert.deepEqual(parallaxOffset(400, -250, depthOf('hud', m)), { x: 0, y: 0 });
  assert.deepEqual(parallaxOffset(400, -250, depthOf('hud', m), 1, 1.5), { x: 0, y: 0 });

  for (const layer of ['far', 'mid', 'fg'] as const) {
    const d = depthOf(layer, m);
    assert.ok(d >= MIN_PARALLAX_DEPTH && d <= MAX_PARALLAX_DEPTH, `${layer} depth must sit inside the clamp`);
    for (const [cx, cy] of [[123.4, -56.7], [0, 0], [-800.5, 33.3]]) {
      // Reference: the kit's own layerTransform relative to the screen centre, snapped at scale 1.
      const t = layerTransform({ x: cx, y: cy, zoom: 1, rot: 0 }, d, 1920, 1080, true)!;
      const got = parallaxOffset(cx, cy, d);
      assert.equal(got.x, t.tx - 960 === 0 ? 0 : t.tx - 960);
      assert.equal(got.y, t.ty - 540 === 0 ? 0 : t.ty - 540);
      assert.ok(Number.isInteger(got.x) && Number.isInteger(got.y));
    }
  }

  // Zoom != 1 changes the layer scale, so the offset follows layerTransform and is not rounded.
  const z = layerTransform({ x: 100.3, y: 7.7, zoom: 1.25, rot: 0 }, 0.65, 0, 0, true)!;
  assert.deepEqual(parallaxOffset(100.3, 7.7, 0.65, 1, 1.25), { x: z.tx, y: z.ty });
  assert.equal(Number.isInteger(z.tx), false);

  // factor 0 switches parallax off; non-finite inputs are neutral.
  assert.deepEqual(parallaxOffset(300, 300, 1, 0), { x: 0, y: 0 });
  assert.deepEqual(parallaxOffset(Number.NaN, Number.POSITIVE_INFINITY, 1), { x: 0, y: 0 });
  assert.deepEqual(parallaxOffset(100, 100, Number.NaN), { x: 0, y: 0 });
  assert.deepEqual(parallaxOffset(100, 100, 1, Number.NaN), parallaxOffset(100, 100, 1, 1));
});

test('staggerDelay and contrastSpotlight: NaN and Infinity are neutralised, revert values work', () => {
  for (const curve of ['ease-out', 'beat', 'cascade'] as const) {
    assert.equal(staggerDelay(Number.NaN, 5, 40, curve), 0);
    assert.equal(staggerDelay(2, Number.NaN, 40, curve), 0);
    assert.equal(staggerDelay(2, 5, Number.NaN, curve), 0);
    assert.equal(staggerDelay(2, 5, Number.POSITIVE_INFINITY, curve), 0);
    assert.equal(staggerDelay(Number.POSITIVE_INFINITY, 5, 40, curve), 0);
    assert.equal(staggerDelay(3, 5, 0, curve), 0); // documented revert
  }
  assert.deepEqual(contrastSpotlight(false, Number.NaN, Number.NaN), { opacity: 0.35, scale: 0.97 });
  assert.deepEqual(contrastSpotlight(false, Number.POSITIVE_INFINITY), { opacity: 0.35, scale: 0.97 });
  assert.deepEqual(contrastSpotlight(false, 0.5, 0.9), { opacity: 0.5, scale: 0.9 });
  assert.deepEqual(contrastSpotlight(false, 0.5, 4), { opacity: 0.5, scale: 1 });
  assert.deepEqual(contrastSpotlight(false, 1, 1), { opacity: 1, scale: 1 }); // documented revert
  assert.deepEqual(contrastSpotlight(true, 0.1, 0.1), { opacity: 1, scale: 1 });
});

// ---------------------------------------------------------------- cross-language contract

interface PythonRunner {
  cmd: string;
  args: string[];
  label: string;
}

function findPython(): PythonRunner | null {
  const candidates: PythonRunner[] = [
    { cmd: 'uv', args: ['run', '--no-project', 'python'], label: 'uv run python' },
    { cmd: 'python3', args: [], label: 'python3' },
    { cmd: 'python', args: [], label: 'python' },
    { cmd: 'py', args: ['-3'], label: 'py -3' },
  ];
  for (const c of candidates) {
    const probe = spawnSync(c.cmd, [...c.args, '-c', 'import sys; sys.exit(0 if sys.version_info >= (3, 9) else 1)'], {
      encoding: 'utf8',
      timeout: 60_000,
    });
    if (probe.status === 0) return c;
  }
  return null;
}

const PY_DRIVER = `
import json, sys
sys.path.insert(0, sys.argv[1])
from render_qa.intended import (IntendedError, load_intended, validate_coverage, FLICKER_KINDS, CUT_KINDS,
                                HOLD_KINDS, OFFSCREEN_KINDS)
path, total = sys.argv[2], int(sys.argv[3])
out = {"ok": True, "error": None, "events": []}
try:
    events = load_intended(path)
    validate_coverage(events, total, kinds=FLICKER_KINDS | CUT_KINDS)
    validate_coverage(events, total, kinds=HOLD_KINDS)
    validate_coverage(events, total, kinds=OFFSCREEN_KINDS)
    validate_coverage(events, total)
    out["events"] = [e.to_dict() for e in events]
except IntendedError as exc:
    out["ok"] = False
    out["error"] = str(exc)
print(json.dumps(out))
`;

test('cross-contract: python load_intended accepts everything the kit exports and rejects what the kit rejects', (t) => {
  const py = findPython();
  if (!py) {
    t.skip('no Python >= 3.9 found (tried: uv run python, python3, python, py -3); cross-language check not run');
    return;
  }
  const dir = mkdtempSync(join(tmpdir(), 'creative-contract-'));
  try {
    const total = 1000;
    const decisions: CreativeDecision[] = [
      ev('flash-15', 'flash', [10, 24]),
      ev('pop-1', 'pop', [40, 40]),
      ev('glitch-2', 'glitch', [60, 61]),
      ev('cut-3', 'cut', [100, 102]),
      ev('hold-90', 'hold', [200, 289]),
      ev('off-30', 'offscreen', [300, 329]),
      ev('cutaway-40', 'cutaway', [400, 439]),
      ev('flash-101', 'flash', [500, 600]), // must be rejected by the kit
      ev('flash-16', 'flash', [520, 535]), // must be rejected by the kit
    ];
    const exported = toIntendedEvents(decisions, { totalFrames: total });
    assert.deepEqual(exported.rejected.map((r) => r.decision.id), ['flash-101', 'flash-16']);
    assert.equal(exported.events.length, 7);

    const run = (file: string): { ok: boolean; error: string | null; events: Array<Record<string, unknown>> } => {
      const r = spawnSync(
        py.cmd,
        [...py.args, '-c', PY_DRIVER, join(repoRoot, 'python/src'), file, String(total)],
        { encoding: 'utf8', timeout: 120_000 },
      );
      assert.equal(r.status, 0, `python driver failed via ${py.label}: ${r.stderr}`);
      return JSON.parse(r.stdout.trim().split('\n').pop() as string);
    };

    const good = join(dir, 'intended-events.json');
    writeFileSync(good, JSON.stringify({ schema: exported.schema, events: exported.events }, null, 2));
    const loaded = run(good);
    assert.equal(loaded.ok, true, `python rejected the kit export: ${loaded.error}`);
    assert.deepEqual(
      loaded.events.map((e) => [e.id, e.kind, e.frame_range, e.reason]),
      exported.events.map((e) => [e.id, e.kind, e.frameRange, e.reason]),
    );

    // The same decisions the kit refused really are refused by Python (101-frame flash, 16-frame flash).
    for (const bad of ['flash-101', 'flash-16']) {
      const d = decisions.find((x) => x.id === bad)!;
      const file = join(dir, `${bad}.json`);
      writeFileSync(
        file,
        JSON.stringify({
          schema: 'intended-events/1',
          events: [{ id: d.id, kind: d.intendedKind, frameRange: d.frames, reason: d.reason }],
        }),
      );
      const r = run(file);
      assert.equal(r.ok, false, `python must reject ${bad}`);
      assert.match(r.error ?? '', /exceeds max_frames=15/);
    }

    // Coverage: the kit refuses a third flash at totalFrames 100, and Python refuses the file it would have been in.
    const cov = toIntendedEvents(
      [ev('a', 'flash', [0, 14]), ev('b', 'pop', [20, 34]), ev('c', 'glitch', [50, 54])],
      { totalFrames: 100 },
    );
    assert.deepEqual(cov.rejected.map((r) => r.decision.id), ['b']);
    const forced = join(dir, 'coverage.json');
    writeFileSync(
      forced,
      JSON.stringify({
        schema: 'intended-events/1',
        events: [ev('a', 'flash', [0, 14]), ev('b', 'pop', [20, 34])].map((d) => ({
          id: d.id,
          kind: d.intendedKind,
          frameRange: d.frames,
          reason: d.reason,
        })),
      }),
    );
    const r = spawnSync(py.cmd, [...py.args, '-c', PY_DRIVER, join(repoRoot, 'python/src'), forced, '100'], {
      encoding: 'utf8',
      timeout: 120_000,
    });
    assert.equal(r.status, 0, r.stderr);
    const covResult = JSON.parse(r.stdout.trim().split('\n').pop() as string);
    assert.equal(covResult.ok, false);
    assert.match(covResult.error, /coverage/);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

// ---------------------------------------------------------------- skill and docs only name real things

function walk(dir: string, out: string[] = []): string[] {
  for (const name of readdirSync(dir)) {
    if (name === 'node_modules' || name === 'dist' || name === '__pycache__' || name === '.venv') continue;
    const p = join(dir, name);
    if (statSync(p).isDirectory()) walk(p, out);
    else out.push(p);
  }
  return out;
}

let corpusCache: string | null = null;
/** Everything a skill token may legitimately refer to: kit src/tools, python src, pyproject. */
function corpus(): string {
  if (corpusCache === null) {
    const files = [
      ...walk(join(repoRoot, 'modules/remotion-kit/src')),
      ...walk(join(repoRoot, 'modules/remotion-kit/tools')),
      ...walk(join(repoRoot, 'python/src')),
      join(repoRoot, 'python/pyproject.toml'),
    ];
    corpusCache = files.map((f) => readFileSync(f, 'utf8')).join('\n');
  }
  return corpusCache;
}

const GENERATED_OUTPUTS = new Set(['intended-events.json']);

const AGENT_FACING = ['skills/creative-director/SKILL.md', '.claude/skills/creative-director/SKILL.md', 'AGENTS.md', 'docs/CREATIVE_DIRECTOR.md'];

function inlineTokens(md: string): string[] {
  const noFences = md.replace(/```[\s\S]*?```/g, '');
  return [...noFences.matchAll(/`([^`\n]+)`/g)].map((m) => m[1].trim());
}

function fencedCalls(md: string): string[] {
  const calls: string[] = [];
  for (const block of md.matchAll(/```[a-z]*\n([\s\S]*?)```/g)) {
    for (const m of block[1].matchAll(/(?<![.\w])(?<!new )([A-Za-z_]\w*)\(/g)) calls.push(m[1]);
  }
  return calls;
}

test('every command, flag, file and function named by the skill and docs exists in the repository', () => {
  const pyproject = read('python/pyproject.toml');
  const scripts = new Map<string, string>();
  for (const m of pyproject.matchAll(/^([\w-]+)\s*=\s*"render_qa\.(\w+):main"/gm)) scripts.set(m[1], m[2]);
  const text = corpus();
  const problems: string[] = [];

  for (const rel of AGENT_FACING) {
    const md = read(rel);
    for (const token of inlineTokens(md)) {
      const bare = token.replace(/\(\)$/, '').replace(/:$/, '');
      if (token.startsWith('uv run ')) {
        const parts = token.split(/\s+/).slice(2);
        const cmd = parts[0];
        const mod = scripts.get(cmd);
        if (!mod) {
          problems.push(`${rel}: unknown command ${cmd}`);
          continue;
        }
        const src = read(`python/src/render_qa/${mod}.py`);
        for (const flag of parts.filter((p) => p.startsWith('--'))) {
          if (!src.includes(`"${flag}"`)) problems.push(`${rel}: ${cmd} has no flag ${flag}`);
        }
        continue;
      }
      if (/^--[a-z-]+$/.test(token)) {
        if (!text.includes(`"${token}"`)) problems.push(`${rel}: unknown flag ${token}`);
        continue;
      }
      if (/\s/.test(token)) continue;
      if (/\.(md|json|mjs|ts|tsx|py|toml)$/.test(token) || /^(\.claude|skills|docs|python|modules)\//.test(token)) {
        if (GENERATED_OUTPUTS.has(token)) continue;
        const found = [repoRoot, dirname(join(repoRoot, rel)), join(repoRoot, 'docs')].some((base) => existsSync(resolve(base, token)));
        if (!found) problems.push(`${rel}: missing file ${token}`);
        continue;
      }
      const camel = /^[a-z]+[A-Z]\w*$/.test(bare) || /^[A-Z][a-z]+[A-Z]\w*$/.test(bare) || /^[A-Z0-9]+(_[A-Z0-9]+)+$/.test(bare);
      const kebab = /^[a-z]+(-[a-z]+)+$/.test(bare);
      if ((camel || kebab) && !text.includes(bare)) problems.push(`${rel}: unknown name ${bare}`);
    }
    for (const fn of fencedCalls(md)) {
      if (!text.includes(fn)) problems.push(`${rel}: unknown call ${fn}()`);
    }
  }
  assert.deepEqual(problems, []);
});

test('skill tables state the same caps the kit enforces', () => {
  const skill = read('skills/creative-director/SKILL.md');
  const rows = [...skill.matchAll(/^\| ((?:`\w+`(?:, )?)+) \| (\d+) \|/gm)];
  const seen = new Set<string>();
  for (const row of rows) {
    for (const kind of [...row[1].matchAll(/`(\w+)`/g)].map((m) => m[1])) {
      assert.ok(kind in INTENDED_MAX_FRAMES, `skill names unknown kind ${kind}`);
      assert.equal(Number(row[2]), INTENDED_MAX_FRAMES[kind as IntendedEventKind], `skill cap for ${kind}`);
      seen.add(kind);
    }
  }
  assert.deepEqual([...seen].sort(), Object.keys(INTENDED_MAX_FRAMES).sort(), 'every kind incl. cut and cutaway is tabled');
  assert.match(skill, new RegExp(`${INTENDED_MAX_COVERAGE_RATIO * 100}%`));
  // Only the tools that really read --intended are named as readers; no stale gate mappings.
  assert.doesNotMatch(skill, /frame-diff/);
  assert.doesNotMatch(skill, /EdgeGuard/);
  assert.doesNotMatch(skill, /`cut-jump`/);
  const readers = ['flicker_scan', 'screen_gates', 'stitch_audit'];
  for (const f of readdirSync(join(repoRoot, 'python/src/render_qa'))) {
    if (!f.endsWith('.py')) continue;
    const consumes = readFileSync(join(repoRoot, 'python/src/render_qa', f), 'utf8').includes('"--intended"');
    assert.equal(consumes, readers.includes(f.replace(/\.py$/, '')), `${f} --intended reader set changed; update the skill`);
  }
});

test('skill discoverability: .claude copy is byte-identical, AGENTS.md and README point at the skill', () => {
  const a = readFileSync(join(repoRoot, 'skills/creative-director/SKILL.md'));
  const b = readFileSync(join(repoRoot, '.claude/skills/creative-director/SKILL.md'));
  assert.ok(a.equals(b), '.claude/skills copy must be byte-identical to skills/');
  const agents = read('AGENTS.md');
  assert.match(agents, /skills\/creative-director\/SKILL\.md/);
  assert.match(agents, /Step 0/);
  assert.ok(agents.split('\n').length <= 30, 'AGENTS.md stays short');
  assert.match(read('README.md'), /skills\/creative-director\/SKILL\.md/);
  assert.match(read('README.md'), /AGENTS\.md/);
  // Front matter names the skill.
  assert.match(a.toString('utf8'), /^---\nname: creative-director\ndescription: .+\n---\n/);
});

test('style escapes appear only inside prohibitions, never as advice', () => {
  const escapes = [/id: '\*'/, /data-style-exempt/, /data-\*-exempt/, /data-\w+-exempt/, /lint-allow/, /disableLintRules/, /lintPreset: 'off'/, /preset 'off'/, /preset\s+`off`/];
  const negative = /\b(never|do not|don't|no style escapes|not a style exemption|stop and ask)\b/i;
  const positive = /\b(use (a )?guard `?allow|add `?(data-|lint-allow)|set `?disableLintRules|via guard `allow`)/i;
  for (const rel of AGENT_FACING.concat(['README.md'])) {
    const md = read(rel);
    // Sections by heading, then bullet-level for files that keep it in one section.
    const sections = md.split(/\n(?=#{1,6} )/);
    for (const section of sections) {
      const blocks = rel === 'AGENTS.md' || rel === 'README.md' ? section.split(/\n(?=- )/) : [section];
      for (const block of blocks) {
        if (!escapes.some((re) => re.test(block))) continue;
        assert.match(block, negative, `${rel}: escape mentioned without a prohibition:\n${block.slice(0, 200)}`);
        assert.doesNotMatch(block, positive, `${rel}: escape recommended`);
      }
    }
  }
  // The old advice must be gone.
  assert.doesNotMatch(read('docs/CREATIVE_DIRECTOR.md'), /via guard `allow`|Declare\*\* via guard/);
});
