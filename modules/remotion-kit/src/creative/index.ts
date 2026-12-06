// Creative direction helpers for Remotion compositions: brief auditing,
// pixel-snapped parallax, deterministic musical stagger, spotlight contrast,
// and intended-events/1 export. Pure deterministic math; never throws on audit.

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

// threshold-source: S (owner, 2026-12-07, max simultaneous creative flourishes before visual clutter warning)
export const MAX_OVERLAPPING_FLOURISHES = 3;

// threshold-source: S (owner, 2026-12-07, minimum character length for a non-vague creative decision rationale)
export const MIN_REASON_LENGTH = 12;

// threshold-source: S (owner, 2026-12-07, lower clamp for parallax depth multiplier to avoid static collapse)
export const MIN_PARALLAX_DEPTH = 0.2;

// threshold-source: S (owner, 2026-12-07, upper clamp for parallax depth multiplier to prevent excessive drift)
export const MAX_PARALLAX_DEPTH = 1.6;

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

function normalizeReasonForCheck(reason: string): string {
  return reason
    .trim()
    .toLowerCase()
    .replace(/[.!?]+$/g, '')
    .replace(/\s+/g, ' ');
}

function isVagueReason(reason: string): boolean {
  const trimmed = reason.trim();
  if (trimmed.length < MIN_REASON_LENGTH) {
    return true;
  }
  return VAGUE_REASONS.has(normalizeReasonForCheck(trimmed));
}

function normalizeFrameRange(frames: [number, number]): [number, number] | null {
  const [rawStart, rawEnd] = frames;
  if (!Number.isFinite(rawStart) || !Number.isFinite(rawEnd)) {
    return null;
  }
  return rawStart <= rawEnd ? [rawStart, rawEnd] : [rawEnd, rawStart];
}

interface OverlapEvent {
  frame: number;
  delta: 1 | -1;
  decisionId: string;
}

/**
 * Audit a creative brief for clarity, hierarchy, clutter, and reversibility.
 * Advisory only: never throws and never returns FAIL (only PASS or WARN).
 */
export function auditCreativeBrief(brief: CreativeBrief): CreativeAuditReport {
  const warnings: CreativeWarning[] = [];
  const summaryLines: string[] = [];

  if (brief.focalHierarchy.length === 0) {
    warnings.push({
      code: 'missing-focal-hierarchy',
      message: 'Creative brief must define at least one focal hierarchy item.',
    });
  }

  const overlapEvents: OverlapEvent[] = [];

  for (const decision of brief.decisions) {
    const trimmedReason = decision.reason.trim();
    summaryLines.push(`[${decision.kind}] ${decision.id}: ${trimmedReason}`);

    if (isVagueReason(decision.reason)) {
      warnings.push({
        code: 'vague-reason',
        decisionId: decision.id,
        message: `Decision "${decision.id}" has a vague or too-short reason (min ${MIN_REASON_LENGTH} chars, non-generic).`,
      });
    }

    if (decision.reversible === false) {
      warnings.push({
        code: 'irreversible-surprise',
        decisionId: decision.id,
        message: `Decision "${decision.id}" is marked irreversible; ensure it is intentional and reviewable.`,
      });
    }

    if (decision.frames) {
      const range = normalizeFrameRange(decision.frames);
      if (range) {
        overlapEvents.push({ frame: range[0], delta: 1, decisionId: decision.id });
        overlapEvents.push({ frame: range[1], delta: -1, decisionId: decision.id });
      }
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

  return {
    verdict: warnings.length === 0 ? 'PASS' : 'WARN',
    warnings,
    summaryLines,
  };
}

/**
 * Compute pixel-snapped parallax offset for a layer at the given depth.
 * Clamps depth to [MIN_PARALLAX_DEPTH, MAX_PARALLAX_DEPTH] and snaps to whole
 * pixels to avoid subpixel blur.
 */
export function parallaxOffset(
  cameraX: number,
  cameraY: number,
  depth: number,
  factor = 1,
): { x: number; y: number } {
  const clampedDepth = Math.min(MAX_PARALLAX_DEPTH, Math.max(MIN_PARALLAX_DEPTH, depth));
  const x = normalizeZero(Math.round(-cameraX * clampedDepth * factor));
  const y = normalizeZero(Math.round(-cameraY * clampedDepth * factor));
  return { x, y };
}

function beatPosition(stepIndex: number): number {
  const evenSteps = Math.floor(stepIndex / 2);
  const oddSteps = Math.ceil(stepIndex / 2);
  return oddSteps * 0.35 + evenSteps;
}

/**
 * Deterministic, musically-paced entrance delay in whole frames.
 */
export function staggerDelay(
  index: number,
  count: number,
  totalFrames: number,
  curve: StaggerCurve = 'ease-out',
): number {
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
  }

  return normalizeZero(Math.round(totalFrames * eased));
}

/**
 * Compute focus/dim visual styling for spotlight contrast.
 */
export function contrastSpotlight(
  isFocused: boolean,
  dimOpacity = 0.35,
): { opacity: number; scale: number } {
  if (isFocused) {
    return { opacity: 1, scale: 1 };
  }
  return {
    opacity: Math.min(1, Math.max(0, dimOpacity)),
    scale: 0.97,
  };
}

/**
 * Export creative decisions with intendedKind, frames, and non-empty reason
 * directly to the intended-events/1 schema consumed by flicker-scan and screen-gates.
 */
export function toIntendedEvents(decisions: readonly CreativeDecision[]): {
  schema: 'intended-events/1';
  events: Array<{
    id: string;
    kind: IntendedEventKind;
    frameRange: [number, number];
    reason: string;
  }>;
} {
  const events: Array<{
    id: string;
    kind: IntendedEventKind;
    frameRange: [number, number];
    reason: string;
  }> = [];

  for (const decision of decisions) {
    if (!decision.intendedKind || !decision.frames) {
      continue;
    }
    const reason = decision.reason.trim();
    if (reason.length === 0) {
      continue;
    }
    const [rawStart, rawEnd] = decision.frames;
    if (
      !Number.isInteger(rawStart) ||
      !Number.isInteger(rawEnd) ||
      rawStart < 0 ||
      rawEnd < 0
    ) {
      continue;
    }
    const range: [number, number] =
      rawStart <= rawEnd ? [rawStart, rawEnd] : [rawEnd, rawStart];
    events.push({
      id: decision.id,
      kind: decision.intendedKind,
      frameRange: range,
      reason,
    });
  }

  return {
    schema: 'intended-events/1',
    events,
  };
}
