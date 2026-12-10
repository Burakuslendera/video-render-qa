import {
  stationCenter,
  type CameraEvent,
  type CameraMove,
  type CameraState,
  type CameraTrack,
  type DriftMode,
  type PathStep,
  type SpeedViolation,
  type Station,
} from '../contracts.js';
import type { Motion } from './create.js';

type HoldSeg = { kind: 'hold'; f0: number; f1: number; from: CameraState; mode: DriftMode; dy: number };
type MoveSeg = { kind: 'move'; f0: number; f1: number; from: CameraState; to: CameraState; move: CameraMove; e: (t: number) => number };
type Seg = HoldSeg | MoveSeg;

/**
 * Smallest zoom the camera ever reports. An overshooting ease can push the interpolated zoom through 0 (or below),
 * where the eye geometry divides by zero or mirrors the page; `compilePath` clamps to this value and warns.
 */
// threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; smallest zoom at which the eye geometry stays well defined)
export const MIN_CAMERA_ZOOM = 0.05;
// threshold-source: S (provisional, agent-set 2026-12-06, pending owner label; converts a unit zoom delta to an equivalent px/frame camera speed). One constant for compilePath and EdgeGuard.cameraSpeedAt.
export const ZOOM_SPEED_WEIGHT_PX = 1000;

export interface CompilePathOptions {
  /** Receives one message per segment faster than `camera.maxSpeed`. Default: `console.warn`. */
  onWarn?: (message: string) => void;
}

/**
 * Compile the path DSL into a camera track using the tokens of `m`.
 * Path example: [{hold: 120, drift:'push'}, {to:'s2', at:120, move:'pan', ms:1400}, {hold: 130}]
 * The camera starts at the centre of the first station. Holds are filler up to the next move's `at`.
 * Drift (push/slide) is zero with the neutral tokens; when set, it accumulates during a hold and the next move starts from the drifted state.
 * The track reports every segment whose peak speed exceeds `m.camera.maxSpeed` (T22): in `speedViolations` and as a warning.
 * Speed counts the zoom change too (`ZOOM_SPEED_WEIGHT_PX` = 1000 px per unit of zoom per frame, the same weight EdgeGuard uses; unlike EdgeGuard the pan part is not scaled by zoom), so a fast punch zoom reports.
 * A speed report is a warning, never an error. Zoom is clamped to `MIN_CAMERA_ZOOM`; a path that needed the clamp warns once.
 */
export function compilePath(stations: Station[], steps: PathStep[], durationInFrames: number, m: Motion, options: CompilePathOptions = {}): CameraTrack {
  if (!stations.length) throw new Error('path: at least one station is required');
  const cfg = m.camera;
  const fps = m.fps;
  const byId = new Map(stations.map((s) => [s.id, s]));
  const c0 = stationCenter(stations[0]);
  let cur: CameraState = { x: c0.x, y: c0.y, zoom: 1, rot: 0 };
  let f = 0;
  const segs: Seg[] = [];
  const events: CameraEvent[] = [];
  let pendingDrift: DriftMode | undefined;
  let pendingDy = 0;

  const driftAt = (s: HoldSeg, frame: number): CameraState => {
    const t = (frame - s.f0) / fps;
    if (s.mode === 'push') return { ...s.from, y: s.from.y + s.dy * t, zoom: s.from.zoom * (1 + (cfg.driftPush.pctPerSec / 100) * t) };
    if (s.mode === 'slide') return { ...s.from, x: s.from.x + (cfg.driftSlide.pctWidthPerSec / 100) * m.width * t };
    return s.from;
  };

  const pushHold = (until: number, mode: DriftMode, dy = 0) => {
    if (until <= f) return;
    const seg: HoldSeg = { kind: 'hold', f0: f, f1: until, from: cur, mode, dy };
    segs.push(seg);
    events.push({ kind: 'hold', f0: f, f1: until });
    cur = driftAt(seg, seg.f1);
    f = until;
  };

  for (const st of steps) {
    if ('hold' in st) {
      pendingDrift = st.drift ?? 'push';
      pendingDy = st.dy ?? 0;
      pushHold(f + st.hold, pendingDrift, pendingDy);
    } else {
      const move = st.move ?? 'pan';
      if (st.at > f) pushHold(st.at, pendingDrift ?? 'push', pendingDy);
      const target = byId.get(st.to);
      if (!target) throw new Error(`path: unknown station ${st.to}`);
      const tc = stationCenter(target);
      const moveTokens = cfg[move];
      const dur = Math.max(1, m.msToFrames(st.ms ?? moveTokens.ms));
      const toZoom = st.zoom ?? (move === 'punchZoom' ? cfg.punchZoom.zoom : 1);
      const to: CameraState = move === 'punchZoom' ? { x: cur.x, y: cur.y, zoom: toZoom, rot: 0 } : { x: tc.x, y: tc.y, zoom: toZoom, rot: 0 };
      segs.push({ kind: 'move', f0: f, f1: f + dur, from: cur, to, move, e: m.ease(moveTokens.ease) });
      events.push({ kind: 'move', move, to: st.to, f0: f, f1: f + dur, distPx: Math.hypot(to.x - cur.x, to.y - cur.y) });
      cur = to;
      f += dur;
    }
  }
  if (f < durationInFrames) pushHold(durationInFrames, pendingDrift ?? 'push', pendingDy);
  if (!segs.length) throw new Error('path: the path produced no segments');
  const last = segs[segs.length - 1];

  let clamped = false;
  const rawAt = (frame: number): CameraState => {
    const fr = Math.min(Math.max(frame, 0), last.f1);
    for (const s of segs) {
      if (fr <= s.f1 || s === last) {
        if (s.kind === 'hold') return driftAt(s, fr);
        const t = s.e((fr - s.f0) / (s.f1 - s.f0));
        return {
          x: s.from.x + (s.to.x - s.from.x) * t,
          y: s.from.y + (s.to.y - s.from.y) * t,
          zoom: s.from.zoom + (s.to.zoom - s.from.zoom) * t,
          rot: 0,
        };
      }
    }
    return cur;
  };

  const at = (frame: number): CameraState => {
    const c = rawAt(frame);
    if (c.zoom >= MIN_CAMERA_ZOOM) return c;
    clamped = true;
    return { ...c, zoom: MIN_CAMERA_ZOOM };
  };

  // peak speed (foreground px per frame; zoom change weighted), overall and per event
  const peakByEvent = new Array<number>(events.length).fill(0);
  let peak = 0;
  let prev = at(0);
  let ev = 0;
  for (let i = 1; i <= durationInFrames; i++) {
    const c = at(i);
    const speed = Math.hypot(c.x - prev.x, c.y - prev.y) + Math.abs(c.zoom - prev.zoom) * ZOOM_SPEED_WEIGHT_PX;
    peak = Math.max(peak, speed);
    while (ev < events.length - 1 && i > events[ev].f1) ev++;
    peakByEvent[ev] = Math.max(peakByEvent[ev], speed);
    prev = c;
  }
  const speedViolations: SpeedViolation[] = [];
  peakByEvent.forEach((p, eventIndex) => {
    if (p > cfg.maxSpeed) speedViolations.push({ event: events[eventIndex], eventIndex, peakPxPerFrame: p, limitPxPerFrame: cfg.maxSpeed });
  });
  const warn = options.onWarn ?? ((msg: string) => console.warn(msg));
  for (const v of speedViolations) {
    const what = v.event.kind === 'move' ? `${v.event.move} to ${v.event.to}` : 'hold';
    warn(`[path] camera speed ${v.peakPxPerFrame.toFixed(1)} px/frame exceeds ${v.limitPxPerFrame} in event ${v.eventIndex} (${what}, frames ${v.event.f0}-${v.event.f1})`);
  }
  if (clamped) warn(`[path] camera zoom reached 0 or below (an overshooting ease or a tiny zoom target) and is clamped to ${MIN_CAMERA_ZOOM}; raise the zoom target or soften the curve`);
  return { at, events, peakPxPerFrame: peak, speedViolations, durationInFrames };
}
