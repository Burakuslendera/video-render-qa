// Creative direction helpers for Remotion compositions: brief auditing,
// pixel-snapped parallax, deterministic musical stagger, spotlight contrast,
// and intended-events/1 export. Pure deterministic math; no helper here throws
// on malformed input (bad values are reported, clamped, or neutralised).

import { layerTransform } from '../world/layerMath.js';

export type CreativeKind =
  | 'motion'
  | 'depth'
  | 'lighting'
  | 'typography'
  | 'pacing'
  | 'metaphor';

export type IntendedEventKind =
  | 'flash'
  | 'pop'
  | 'glitch'
  | 'cut'
  | 'hold'
  | 'offscreen'
  | 'cutaway';

export interface CreativeDecision {
  id: string;
  kind: CreativeKind;
  reason: string;
  reversible?: boolean;
  frames?: [number, number];
  intendedKind?: IntendedEventKind;
}

export interface CreativeBrief {
  subject: string;
  mood: string;
  focalHierarchy: readonly string[];
  decisions: readonly CreativeDecision[];
}

export interface CreativeWarning {
  code: string;
  decisionId?: string;
  message: string;
}

export interface CreativeAuditReport {
  verdict: 'PASS' | 'WARN';
  warnings: CreativeWarning[];
  summaryLines: string[];
}

export type StaggerCurve = 'ease-out' | 'beat' | 'cascade';

/** One entry of the exported `events` array; mirrors a Python `IntendedEvent` (camelCase `frameRange` is accepted). */
export interface IntendedEventRecord {
  id: string;
  kind: IntendedEventKind;
  frameRange: [number, number];
  reason: string;
}

export type IntendedRejectionCode =
  | 'missing-frames'
  | 'invalid-frames'
  | 'invalid-id'
  | 'unknown-kind'
  | 'vague-reason'
  | 'too-long'
  | 'coverage';

/** A decision that declares an `intendedKind` but cannot be exported as a valid intended event. */
export interface RejectedIntendedDecision {
  decision: CreativeDecision;
  code: IntendedRejectionCode;
  reason: string;
}

export interface IntendedEventsOptions {
  /** Length of the scanned window in frames; enables the combined-coverage check. Omit to skip coverage. */
  totalFrames?: number;
  /** First frame of the scanned window (Python `offset`); defaults to 0. */
  frameOffset?: number;
}

export interface IntendedEventsExport {
  schema: 'intended-events/1';
  events: IntendedEventRecord[];
  /** Never silently dropped: every invalid or out-of-limit intended decision is listed here. */
  rejected: RejectedIntendedDecision[];
  /** True when `totalFrames` was valid and the 25 percent coverage cap was evaluated. */
  coverageChecked: boolean;
}

export interface AuditOptions {
  /** Same meaning as in `IntendedEventsOptions`; enables the coverage WARN. */
  totalFrames?: number;
  frameOffset?: number;
}

// threshold-source: S (provisional, agent-set 2026-12-07, pending owner label; max simultaneous creative flourishes before visual clutter warning)
export const MAX_OVERLAPPING_FLOURISHES = 3;

// threshold-source: S (provisional, agent-set 2026-12-07, pending owner label; minimum character length for a non-vague creative decision rationale)
export const MIN_REASON_LENGTH = 12;

// threshold-source: S (provisional, agent-set 2026-12-07, pending owner label; lower clamp for parallax depth multiplier to avoid static collapse)
export const MIN_PARALLAX_DEPTH = 0.2;

// threshold-source: S (provisional, agent-set 2026-12-07, pending owner label; upper clamp for parallax depth multiplier to prevent excessive drift)
export const MAX_PARALLAX_DEPTH = 1.6;

// threshold-source: S (provisional, agent-set 2026-12-06, pending owner label; mirror of python/src/render_qa/intended.py DEFAULT_MAX_FRAMES, abuse cap on declared intended-event span lengths)
export const INTENDED_MAX_FRAMES: Readonly<Record<IntendedEventKind, number>> = {
  flash: 15,
  pop: 15,
  glitch: 15,
  cut: 3,
  hold: 180,
  offscreen: 180,
  cutaway: 180,
};

// threshold-source: S (provisional, agent-set 2026-12-06, pending owner label; mirror of python/src/render_qa/intended.py DEFAULT_MAX_COVERAGE_RATIO, abuse cap on declared intended-event coverage)
export const INTENDED_MAX_COVERAGE_RATIO = 0.25;

const FLICKER_AND_CUT_KINDS: ReadonlySet<IntendedEventKind> = new Set<IntendedEventKind>(['flash', 'pop', 'glitch', 'cut']);
const HOLD_KINDS: ReadonlySet<IntendedEventKind> = new Set<IntendedEventKind>(['hold']);
const OFFSCREEN_KINDS: ReadonlySet<IntendedEventKind> = new Set<IntendedEventKind>(['offscreen', 'cutaway']);
const ALL_INTENDED_KINDS: ReadonlySet<IntendedEventKind> = new Set<IntendedEventKind>(
  Object.keys(INTENDED_MAX_FRAMES) as IntendedEventKind[],
);
// Python validates each of these groups separately (flicker-scan: flicker+cut; screen-gates: hold, offscreen, all).
const COVERAGE_GROUPS: ReadonlyArray<ReadonlySet<IntendedEventKind>> = [
  FLICKER_AND_CUT_KINDS,
  HOLD_KINDS,
  OFFSCREEN_KINDS,
  ALL_INTENDED_KINDS,
];

const VAGUE_REASONS = new Set<string>([
  'looks cool',
  'nice',
  'aesthetic',
  'default',
  'just because',
  'fun',
]);

function normalizeZero(value: number): number {
  return value === 0 ? 0 : value;
}

function finiteOr(value: number, fallback: number): number {
  return typeof value === 'number' && Number.isFinite(value) ? value : fallback;
}

function asText(value: unknown): string {
  return typeof value === 'string' ? value : '';
}

function normalizeReasonForCheck(reason: string): string {
  return reason
    .trim()
    .toLowerCase()
    .replace(/[.!?]+$/g, '')
    .replace(/\s+/g, ' ');
}

/** The single "empty or vague reason" rule shared by `auditCreativeBrief` and `toIntendedEvents`. */
function isVagueReason(reason: unknown): boolean {
  const trimmed = asText(reason).trim();
  if (trimmed.length < MIN_REASON_LENGTH) {
    return true;
  }
  return VAGUE_REASONS.has(normalizeReasonForCheck(trimmed));
}

function normalizeFrameRange(frames: unknown): [number, number] | null {
  if (!Array.isArray(frames) || frames.length !== 2) {
    return null;
  }
  const [rawStart, rawEnd] = frames as [unknown, unknown];
  if (typeof rawStart !== 'number' || typeof rawEnd !== 'number') {
    return null;
  }
  if (!Number.isFinite(rawStart) || !Number.isFinite(rawEnd)) {
    return null;
  }
  return rawStart <= rawEnd ? [rawStart, rawEnd] : [rawEnd, rawStart];
}

function isValidTotalFrames(totalFrames: unknown): totalFrames is number {
  return typeof totalFrames === 'number' && Number.isInteger(totalFrames) && totalFrames > 0;
}

/** Unique covered frames of `events` of the given kinds inside [offset, offset + total - 1] (Python `validate_coverage`). */
function coveredFrames(
  events: readonly IntendedEventRecord[],
  kinds: ReadonlySet<IntendedEventKind>,
  total: number,
  offset: number,
): number {
  const last = offset + total - 1;
  const intervals: Array<[number, number]> = [];
  for (const ev of events) {
    if (!kinds.has(ev.kind)) continue;
    const lo = Math.max(ev.frameRange[0], offset);
    const hi = Math.min(ev.frameRange[1], last);
    if (lo <= hi) intervals.push([lo, hi]);
  }
  if (intervals.length === 0) return 0;
  intervals.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  let covered = 0;
  let [curLo, curHi] = intervals[0];
  for (const [lo, hi] of intervals.slice(1)) {
    if (lo <= curHi + 1) {
      if (hi > curHi) curHi = hi;
    } else {
      covered += curHi - curLo + 1;
      curLo = lo;
      curHi = hi;
    }
  }
  return covered + (curHi - curLo + 1);
}

function coverageViolation(
  events: readonly IntendedEventRecord[],
  total: number,
  offset: number,
): string | null {
  for (const group of COVERAGE_GROUPS) {
    const covered = coveredFrames(events, group, total, offset);
    if (covered / total > INTENDED_MAX_COVERAGE_RATIO) {
      const names = [...group].join('+');
      return `declared ${names} coverage ${covered}/${total} frames exceeds the ${INTENDED_MAX_COVERAGE_RATIO} cap (python intended.py DEFAULT_MAX_COVERAGE_RATIO)`;
    }
  }
  return null;
}

/** Shared validation: the rules Python `load_intended` + `validate_coverage` apply to the exported file. */
function evaluateIntendedDecisions(
  decisions: readonly CreativeDecision[],
  totalFrames: unknown,
  frameOffset: unknown,
): { events: IntendedEventRecord[]; rejected: RejectedIntendedDecision[]; coverageChecked: boolean } {
  const events: IntendedEventRecord[] = [];
  const rejected: RejectedIntendedDecision[] = [];
  const coverageChecked = isValidTotalFrames(totalFrames);
  const offset = Number.isInteger(frameOffset) && (frameOffset as number) >= 0 ? (frameOffset as number) : 0;

  const reject = (decision: CreativeDecision, code: IntendedRejectionCode, reason: string): void => {
    rejected.push({ decision, code, reason });
  };

  for (const decision of Array.isArray(decisions) ? decisions : []) {
    if (decision === null || typeof decision !== 'object') {
      continue;
    }
    // A decision without an intendedKind is an ordinary creative decision, not a declared event.
    if (decision.intendedKind === undefined) {
      continue;
    }
    if (
      typeof decision.intendedKind !== 'string' ||
      !Object.prototype.hasOwnProperty.call(INTENDED_MAX_FRAMES, decision.intendedKind)
    ) {
      reject(decision, 'unknown-kind', `unsupported intendedKind ${JSON.stringify(decision.intendedKind)}`);
      continue;
    }
    const kind = decision.intendedKind as IntendedEventKind;
    if (typeof decision.id !== 'string' || decision.id.length === 0) {
      reject(decision, 'invalid-id', 'decision id must be a non-empty string');
      continue;
    }
    if (decision.frames === undefined) {
      reject(decision, 'missing-frames', `intendedKind "${kind}" needs a frames range`);
      continue;
    }
    const range = normalizeFrameRange(decision.frames);
    if (range === null || !Number.isInteger(range[0]) || !Number.isInteger(range[1]) || range[0] < 0) {
      reject(decision, 'invalid-frames', 'frames must be two non-negative integers');
      continue;
    }
    if (isVagueReason(decision.reason)) {
      reject(
        decision,
        'vague-reason',
        `reason is empty or vague (min ${MIN_REASON_LENGTH} chars, non-generic); state the narrative job of the event`,
      );
      continue;
    }
    const length = range[1] - range[0] + 1;
    const limit = INTENDED_MAX_FRAMES[kind];
    if (length > limit) {
      reject(
        decision,
        'too-long',
        `${kind} spans ${length} frames, over the ${limit}-frame cap (python intended.py DEFAULT_MAX_FRAMES); shorten it or fix the render instead of declaring it`,
      );
      continue;
    }
    const record: IntendedEventRecord = {
      id: decision.id,
      kind,
      frameRange: range,
      reason: asText(decision.reason).trim(),
    };
    if (coverageChecked) {
      const violation = coverageViolation([...events, record], totalFrames as number, offset);
      if (violation !== null) {
        reject(decision, 'coverage', violation);
        continue;
      }
    }
    events.push(record);
  }

  return { events, rejected, coverageChecked };
}

interface OverlapEvent {
  frame: number;
  delta: 1 | -1;
  decisionId: string;
}

const INTENDED_WARNING_CODE: Partial<Record<IntendedRejectionCode, string>> = {
  'missing-frames': 'intended-invalid',
  'invalid-frames': 'intended-invalid',
  'invalid-id': 'intended-invalid',
  'unknown-kind': 'intended-invalid',
  'too-long': 'intended-too-long',
  coverage: 'intended-coverage',
  // 'vague-reason' is already reported as `vague-reason` for every decision.
};

/**
 * Audit a creative brief for clarity, hierarchy, clutter, reversibility, and
 * whether declared intended events fit the QA caps (per-kind length, 25 percent
 * coverage when `totalFrames` is given). Advisory only: never returns FAIL (only
 * PASS or WARN) and does not throw on missing or malformed fields.
 */
export function auditCreativeBrief(brief: CreativeBrief, options: AuditOptions = {}): CreativeAuditReport {
  const warnings: CreativeWarning[] = [];
  const summaryLines: string[] = [];

  const focal = Array.isArray(brief?.focalHierarchy) ? brief.focalHierarchy : [];
  const decisions: readonly CreativeDecision[] = Array.isArray(brief?.decisions) ? brief.decisions : [];

  if (focal.length === 0) {
    warnings.push({
      code: 'missing-focal-hierarchy',
      message: 'Creative brief must define at least one focal hierarchy item.',
    });
  }

  const overlapEvents: OverlapEvent[] = [];

  for (const decision of decisions) {
    if (decision === null || typeof decision !== 'object') {
      continue;
    }
    const id = String(decision.id);
    const trimmedReason = asText(decision.reason).trim();
    summaryLines.push(`[${String(decision.kind)}] ${id}: ${trimmedReason}`);

    if (isVagueReason(decision.reason)) {
      warnings.push({
        code: 'vague-reason',
        decisionId: id,
        message: `Decision "${id}" has a vague or too-short reason (min ${MIN_REASON_LENGTH} chars, non-generic).`,
      });
    }

    if (decision.reversible === false) {
      warnings.push({
        code: 'irreversible-surprise',
        decisionId: id,
        message: `Decision "${id}" is marked irreversible; ensure it is intentional and reviewable.`,
      });
    }

    const range = normalizeFrameRange(decision.frames);
    if (range) {
      overlapEvents.push({ frame: range[0], delta: 1, decisionId: id });
      overlapEvents.push({ frame: range[1], delta: -1, decisionId: id });
    }
  }

  if (overlapEvents.length > 0) {
    // Process starts (+1) before ends (-1) at the same frame so inclusive ranges overlap.
    overlapEvents.sort((a, b) => a.frame - b.frame || b.delta - a.delta);

    let activeCount = 0;
    let inOverflow = false;
    let peakCount = 0;
    let overflowStart = 0;
    let triggerId: string | undefined;

    for (const ev of overlapEvents) {
      activeCount += ev.delta;
      if (activeCount > MAX_OVERLAPPING_FLOURISHES) {
        if (!inOverflow) {
          inOverflow = true;
          peakCount = activeCount;
          overflowStart = ev.frame;
          triggerId = ev.decisionId;
        } else if (activeCount > peakCount) {
          peakCount = activeCount;
        }
      } else if (inOverflow) {
        warnings.push({
          code: 'clutter-overlap',
          decisionId: triggerId,
          message: `${peakCount} creative decisions overlap starting at frame ${overflowStart} (limit ${MAX_OVERLAPPING_FLOURISHES}).`,
        });
        inOverflow = false;
        peakCount = 0;
        triggerId = undefined;
      }
    }
  }

  const intended = evaluateIntendedDecisions(decisions, options?.totalFrames, options?.frameOffset);
  for (const item of intended.rejected) {
    const code = INTENDED_WARNING_CODE[item.code];
    if (code === undefined) continue;
    warnings.push({
      code,
      decisionId: String(item.decision.id),
      message: `Intended event "${String(item.decision.id)}" would be rejected by toIntendedEvents: ${item.reason}.`,
    });
  }

  return {
    verdict: warnings.length === 0 ? 'PASS' : 'WARN',
    warnings,
    summaryLines,
  };
}

/**
 * Compute the whole-pixel parallax offset of a layer at the given depth, using the
 * kit's depth contract (`layerTransform`: screen = centre + (p - cam * d) * s, s = 1 + (zoom - 1) * d).
 *
 * - `depth` is the numeric layer depth; for named layers pass `depthOf('far', motion)`.
 * - depth 0 is the screen-space (hud) layer and always returns `{ x: 0, y: 0 }`.
 * - Other depths are clamped to [MIN_PARALLAX_DEPTH, MAX_PARALLAX_DEPTH]; a non-finite depth is treated as 0.
 * - Whole-pixel snapping follows the kit `snapTranslate` rule: rounded only while the layer scale is exactly 1
 *   (`zoom === 1`); at any other zoom the offset stays fractional so zooms do not shimmer.
 * - Non-finite camera values are treated as 0. `factor` scales the camera displacement (0 turns parallax off).
 */
export function parallaxOffset(
  cameraX: number,
  cameraY: number,
  depth: number,
  factor = 1,
  zoom = 1,
): { x: number; y: number } {
  const d = finiteOr(depth, 0);
  if (d === 0) {
    return { x: 0, y: 0 };
  }
  const clampedDepth = Math.min(MAX_PARALLAX_DEPTH, Math.max(MIN_PARALLAX_DEPTH, d));
  const f = finiteOr(factor, 1);
  const t = layerTransform(
    { x: finiteOr(cameraX, 0) * f, y: finiteOr(cameraY, 0) * f, zoom: finiteOr(zoom, 1), rot: 0 },
    clampedDepth,
    0,
    0,
    true,
  );
  if (t === null) {
    return { x: 0, y: 0 };
  }
  return { x: normalizeZero(t.tx), y: normalizeZero(t.ty) };
}

function beatPosition(stepIndex: number): number {
  const evenSteps = Math.floor(stepIndex / 2);
  const oddSteps = Math.ceil(stepIndex / 2);
  return oddSteps * 0.35 + evenSteps;
}

/**
 * Deterministic, musically-paced entrance delay in whole frames.
 * Non-finite inputs return 0 (no delay); `totalFrames <= 0` is the "off" switch.
 */
export function staggerDelay(
  index: number,
  count: number,
  totalFrames: number,
  curve: StaggerCurve = 'ease-out',
): number {
  if (!Number.isFinite(index) || !Number.isFinite(count) || !Number.isFinite(totalFrames)) {
    return 0;
  }
  if (count <= 1 || index <= 0 || totalFrames <= 0) {
    return 0;
  }

  const t = Math.min(1, Math.max(0, index / (count - 1)));
  let eased: number;

  switch (curve) {
    case 'ease-out':
      eased = 1 - (1 - t) * (1 - t);
      break;
    case 'beat': {
      const clampedIndex = Math.min(count - 1, Math.max(0, Math.floor(index)));
      const totalBeat = beatPosition(count - 1);
      eased = totalBeat > 0 ? beatPosition(clampedIndex) / totalBeat : t;
      break;
    }
    case 'cascade':
      eased = t * t;
      break;
    default:
      eased = 1 - (1 - t) * (1 - t);
      break;
  }

  return normalizeZero(Math.round(totalFrames * eased));
}

/**
 * Compute focus/dim visual styling for spotlight contrast.
 * The focused subject is always `{ opacity: 1, scale: 1 }`. Supporting elements get
 * `dimOpacity` (clamped to [0, 1], default 0.35) and `dimScale` (clamped to [0, 1], default 0.97).
 * Non-finite values fall back to the defaults. To turn the effect off pass `dimOpacity = 1` and
 * `dimScale = 1` (never `0`, which hides supporting elements).
 */
export function contrastSpotlight(
  isFocused: boolean,
  dimOpacity = 0.35,
  dimScale = 0.97,
): { opacity: number; scale: number } {
  if (isFocused) {
    return { opacity: 1, scale: 1 };
  }
  return {
    opacity: Math.min(1, Math.max(0, finiteOr(dimOpacity, 0.35))),
    scale: Math.min(1, Math.max(0, finiteOr(dimScale, 0.97))),
  };
}

/**
 * Export creative decisions that carry an `intendedKind` to the intended-events/1 schema consumed by
 * `flicker-scan --intended` and `screen-gates --intended`, applying the same caps the Python loader enforces
 * (per-kind max span, 25 percent unique coverage per gate group when `options.totalFrames` is given).
 *
 * Nothing is dropped silently: an intended decision that is malformed, vague, too long, or over the coverage cap
 * is returned in `rejected` with a reason. Decisions without `intendedKind` are not events and are ignored.
 * Write only `{ schema, events }` to `intended-events.json`; `rejected` must be empty before QA runs.
 */
export function toIntendedEvents(
  decisions: readonly CreativeDecision[],
  options: IntendedEventsOptions = {},
): IntendedEventsExport {
  const { events, rejected, coverageChecked } = evaluateIntendedDecisions(
    decisions,
    options?.totalFrames,
    options?.frameOffset,
  );
  return {
    schema: 'intended-events/1',
    events,
    rejected,
    coverageChecked,
  };
}
