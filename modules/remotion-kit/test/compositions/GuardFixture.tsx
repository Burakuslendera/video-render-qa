import React from 'react';
import { useCurrentFrame } from 'remotion';
import type { CameraTrack } from '../../src/index.js';
import { CollisionGuard, DataGuard, EdgeGuard, OverflowGuard, RouteGuard, StyleGuard, TextFloorGuard } from '../../src/index.js';

/**
 * Synthetic violations for the per-frame guards (K-E1, K-E2, K-E4, T07, T10, T27, T29, T34). Each case is clean
 * until `START[case]` and violates from that frame on; `clean` never violates. Several cases can run together
 * (`cases`), which the report-mode test uses to list every violation of one render.
 */
export const GUARD_FIXTURE_DURATION = 80;
export const START: Record<string, number> = {
  overflow: 50,
  maxlines: 50,
  collision: 50,
  gap: 50,
  protect: 50,
  floor: 50,
  capture: 50,
  data: 50,
  edge: 30,
  edgeLate: 25,
  occluder: 40,
  route: 36,
  blur: 20,
  glow: 30,
  tshadow: 24,
  svgblur: 26,
  safe: 32,
  balance: 34,
  sum: 38,
  fit: 44,
};
export const GUARD_FIXTURE_CASES = Object.keys(START);

// Taste effects (warned) and allowed effects (soft shadows, SVG blur) are built at run time on purpose: the static lint cannot see them, the StyleGuard can.
const BLUR = ['blur', '(4px)'].join('');
const GLOW = ['0 0 8px #f00', '0 0 20px #f00'].join(', ');
const TEXT_SHADOW_KEY = ['text', 'Shadow'].join('');
const STD_KEY = ['std', 'Deviation'].join('');
const FE_BLUR = ['fe', 'GaussianBlur'].join('');
const HARD_STEPS = ['4px 4px 0 #000', '8px 8px 0 #666'].join(', ');
const MONO = '"Courier New", Courier, monospace';
const base: React.CSSProperties = { position: 'absolute', fontFamily: MONO, color: '#111', whiteSpace: 'nowrap' };

/** camera that pans 10 px/frame from frame 20 to frame 40 and rests otherwise */
export const panTrack: CameraTrack = {
  at: (f) => ({ x: 960 + 10 * Math.min(20, Math.max(0, f - 20)), y: 540, zoom: 1, rot: 0 }),
  events: [],
  peakPxPerFrame: 10,
  speedViolations: [],
  durationInFrames: GUARD_FIXTURE_DURATION,
};


export const GuardFixture: React.FC<{
  cases: string[];
  mode?: 'throw' | 'report';
  /** EdgeGuard variants for the edge cases */
  holdOnly?: boolean;
  allow?: Array<{ id: string; frameRange: [number, number]; reason: string }>;
  /** keep every element but never start a violation (false-positive check) */
  quiet?: boolean;
}> = ({ cases, mode, holdOnly = true, allow = [], quiet = false }) => {
  const f = useCurrentFrame();
  const has = (c: string) => cases.includes(c);
  const late = (c: string) => !quiet && f >= START[c];
  const on = late;
  const edgeCase = has('edge') || has('edgeLate');
  return (
    <div style={{ position: 'absolute', inset: 0, background: '#fff', overflow: 'hidden' }}>
      <div data-floor-exempt="" style={{ position: 'absolute', inset: 0 }}>
      {has('overflow') && (
        <div data-card="card" style={{ ...base, left: 20, top: 20, width: 200, height: 34, fontSize: 20, border: '1px solid #999' }}>
          {on('overflow') ? 'a text that is far too long for this card' : 'fits'}
        </div>
      )}
      {has('maxlines') && (
        <div data-max-lines="2" style={{ ...base, left: 20, top: 80, width: 232, fontSize: 20, whiteSpace: 'normal', lineHeight: '24px' }}>
          {on('maxlines') ? 'aaaa bbbb cccc dddd eeee ffff gggg hhhh iiii jjjj' : 'aaaa bbbb cccc dddd'}
        </div>
      )}
      {has('collision') && (
        <>
          <div data-label="first" style={{ ...base, left: 300, top: 20, width: 120, height: 30, fontSize: 20, background: '#ddd' }}>first</div>
          <div data-label="second" style={{ ...base, left: on('collision') ? 360 : 460, top: 24, width: 120, height: 30, fontSize: 20, background: '#ccc' }}>second</div>
        </>
      )}
      {has('gap') && (
        <>
          <div data-label="g1" style={{ ...base, left: 300, top: 80, width: 100, height: 30, fontSize: 20, background: '#ddd' }}>g1</div>
          <div data-label="g2" style={{ ...base, left: on('gap') ? 404 : 412, top: 80, width: 100, height: 30, fontSize: 20, background: '#ccc' }}>g2</div>
        </>
      )}
      {has('protect') && (
        <>
          <div data-protect="capture" style={{ position: 'absolute', left: 300, top: 130, width: 160, height: 80, background: '#eef' }} />
          <div data-label="card" style={{ ...base, left: on('protect') ? 400 : 480, top: 140, width: 100, height: 30, fontSize: 20, background: '#ccc' }}>card</div>
        </>
      )}
      {has('data') && (
        <div data-col-label="a" data-frac={on('data') ? 0.45 : 0.4} style={{ ...base, left: 20, top: 320, fontSize: 30 }}>
          0,40
        </div>
      )}
      {edgeCase && (
        <div data-label="title" style={{ ...base, left: late(has('edge') ? 'edge' : 'edgeLate') ? 560 : 400, top: 400, fontSize: 30 }}>
          WIDE TITLE
        </div>
      )}
      {has('occluder') && (
        <div data-label="note" style={{ ...base, left: on('occluder') ? 100 : 300, top: 330, fontSize: 24 }}>
          note
        </div>
      )}
      {has('route') && (
        <>
          <svg width="640" height="360" style={{ position: 'absolute', left: 0, top: 0 }}>
            <path d="M20 530 L620 530" stroke="#111" strokeWidth={3} fill="none" data-route="r1" data-ends-at="target" data-route-drawn={8 * f} />
          </svg>
          <div data-label="other" style={{ ...base, left: 300, top: quiet ? 450 : 515, width: 80, height: 30, fontSize: 20, background: '#ddd' }}>other</div>
          <div data-label="target" style={{ ...base, left: 520, top: 515, width: 80, height: 30, fontSize: 20, background: '#ddd' }}>target</div>
        </>
      )}
      {has('blur') && <div style={{ ...base, left: 450, top: 250, width: 60, height: 30, background: '#ccc', filter: on('blur') ? BLUR : 'none' }} />}
      {has('glow') && (
        <div style={{ ...base, left: 540, top: 250, width: 60, height: 30, background: '#ccc', boxShadow: on('glow') ? GLOW : HARD_STEPS }} />
      )}
      {has('tshadow') && <div style={{ ...base, left: 450, top: 290, fontSize: 20, [TEXT_SHADOW_KEY]: on('tshadow') ? '2px 2px 0 #999' : 'none' }}>shade</div>}
      {has('svgblur') && (
        <svg width="60" height="30" style={{ position: 'absolute', left: 540, top: 290 }}>
          <filter id="kit-fx">{React.createElement(FE_BLUR, { [STD_KEY]: on('svgblur') ? 3 : 0 })}</filter>
          <rect width="60" height="30" fill="#ccc" filter="url(#kit-fx)" />
        </svg>
      )}
      {has('safe') && (
        <div data-label="inset" style={{ ...base, left: 20, top: on('safe') ? 0 : 58, fontSize: 20 }}>
          inset
        </div>
      )}
      {has('balance') && (
        <>
          <div data-bal-state="b" data-k="1" data-max="30" data-theta={on('balance') ? 7 : 2} style={{ ...base, left: 20, top: 640, fontSize: 14 }}>beam</div>
          <span data-bal="b" data-num="l1" data-side="l" style={{ ...base, left: 80, top: 640, fontSize: 14 }}>5</span>
          <span data-bal="b" data-num="r1" data-side="r" data-final="3" style={{ ...base, left: 110, top: 640, fontSize: 14 }}>3</span>
        </>
      )}
      {has('sum') && (
        <>
          <div data-bal-state="s" data-k="1" data-max="30" data-theta={on('sum') ? -2 : -3} style={{ ...base, left: 20, top: 660, fontSize: 14 }}>beam2</div>
          <span data-bal="s" data-num="r1" data-side="r" data-final="3" style={{ ...base, left: 90, top: 660, fontSize: 14 }}>{on('sum') ? 2 : 3}</span>
          <span data-sum="s" style={{ ...base, left: 120, top: 660, fontSize: 14, opacity: on('sum') ? 1 : 0 }}>3</span>
        </>
      )}
      {has('fit') && (
        <div data-fit="" style={{ ...base, left: 200, top: 640, width: 100, overflow: 'hidden', fontSize: 16 }}>
          {on('fit') ? 'a very long unbreakable text' : 'short'}
        </div>
      )}
      {has('clean-extras') && (
        <>
          <div data-label="open" style={{ ...base, left: 300, top: 600, width: 120, height: 30, fontSize: 20, background: '#ddd' }}>open</div>
          <div data-hl="reveal" style={{ position: 'absolute', left: 300, top: 600, width: 120, height: 30, clipPath: 'inset(0 100% 0 0)' }} />
          <div data-label="unopened" style={{ ...base, left: 310, top: 605, width: 120, height: 30, fontSize: 20, clipPath: 'inset(0 100% 0 0)' }}>unopened</div>
          <div style={{ position: 'absolute', left: 300, top: 650, width: 100, height: 30, overflow: 'hidden' }}>
            <div data-label="cut-away" style={{ ...base, left: 150, top: 0, width: 60, height: 30, fontSize: 20, background: '#ddd' }}>cut</div>
          </div>
        </>
      )}
      </div>
      {has('floor') && (
        <div style={{ ...base, left: 20, top: 200, fontSize: on('floor') ? 14 : 40 }}>floor text</div>
      )}
      {has('capture') && (
        <div data-capture-text-px="14" data-capture-src-w="400" style={{ position: 'absolute', left: 20, top: 260, width: on('capture') ? 400 : 800, height: 40, background: '#eee' }} />
      )}
      <OverflowGuard mode={mode} />
      <CollisionGuard mode={mode} minGap={has('gap') ? 8 : 0} />
      <TextFloorGuard mode={mode} />
      <DataGuard mode={mode} />
      <EdgeGuard
        mode={mode}
        track={has('edgeLate') ? panTrack : undefined}
        holdOnly={holdOnly}
        safe={has('safe') ? { t: 12 } : undefined}
        allow={allow}
        occluders={has('occluder') ? [{ id: 'rail', rect: { l: 60, t: 310, r: 200, b: 380 } }] : []}
      />
      <RouteGuard mode={mode} />
      <StyleGuard mode={mode} />
    </div>
  );
};
