import React from 'react';
import { AbsoluteFill, useCurrentFrame } from 'remotion';
import {
  Caret,
  Cursor,
  InkArrow,
  InkRoute,
  NotebookThemeProvider,
  arrowGeometry,
  buildRoute,
  defaultNotebookTheme,
  type CursorKey,
  type HandSet,
} from '../../src/index.js';
import { MAC27 } from '../../assets/third_party/os-pointer/index.js';
import { HAND_SIZES } from './constants.js';
import { SLIDE, aimX, targetX } from './slide.js';
import { useProbe } from './probe.js';

const INK = defaultNotebookTheme.modes.light.ink;

/**
 * The ornek45 slide: an arrow points at a target that slides in from the right and becomes visible at
 * `SLIDE.visibleFrom`. 'old' is the old two-component pattern (a stem on a route fixed to the final position, a head
 * riding the target's moving x, no link to when the target appears); 'new' is one `InkArrow` over the moving route with
 * `targetVisibleFrom`.
 */
export const ArrowSlide: React.FC<{ variant: 'old' | 'new' }> = ({ variant }) => {
  const f = useCurrentFrame();
  const y = SLIDE.y;
  const start = { x: SLIDE.x0, y };
  const moving = buildRoute([start, { x: aimX(f), y }]);
  const s = (L: number) => Math.min(L, SLIDE.drawPerFrame * (f + 1));
  const visible = f >= SLIDE.visibleFrom;
  const arrow = defaultNotebookTheme.arrow;
  const headGeo = variant === 'old' ? arrowGeometry(moving, moving.length, arrow) : null;
  const fixed = buildRoute([start, { x: aimX(1e6), y }]);
  return (
    <AbsoluteFill style={{ background: '#ffffff' }}>
      <div style={{ position: 'absolute', left: targetX(f), top: y - SLIDE.size / 2, width: SLIDE.size, height: SLIDE.size, background: '#d03020', opacity: visible ? 1 : 0 }} />
      {variant === 'new' ? (
        <InkArrow route={moving} s={s(moving.length)} targetVisibleFrom={SLIDE.visibleFrom} />
      ) : (
        <>
          <InkRoute route={fixed} s={s(fixed.length)} head="none" origin={false} />
          {headGeo && (
            <svg style={{ position: 'absolute', left: 0, top: 0, width: 1, height: 1, overflow: 'visible' }}>
              <path d={headGeo.d} fill={INK} stroke={INK} strokeWidth={1.5} strokeLinejoin="round" />
            </svg>
          )}
        </>
      )}
    </AbsoluteFill>
  );
};

/** One caret opening at frame 5; reports the trim state of its path. */
export const CaretProbe: React.FC<{ openFrames?: number }> = ({ openFrames }) => {
  useProbe(() => {
    const p = document.querySelector<SVGPathElement>('[data-kit-caret]');
    return p ? { dash: parseFloat(p.getAttribute('stroke-dasharray') ?? 'NaN'), offset: parseFloat(p.getAttribute('stroke-dashoffset') ?? 'NaN'), total: p.getTotalLength() } : null;
  });
  return (
    <AbsoluteFill style={{ background: '#ffffff' }}>
      <Caret x={100} y={40} color="#000000" at={5} openFrames={openFrames} />
    </AbsoluteFill>
  );
};

/** A cursor that jumps 600 px in one frame (`jump`) or moves calmly; reports what `Cursor` warned about. */
export const CursorWarnProbe: React.FC<{ jump: boolean; limit?: number }> = ({ jump, limit }) => {
  const [warnings] = React.useState<string[]>([]);
  const path: CursorKey[] = jump ? [{ frame: 0, x: 100, y: 100 }, { frame: 1, x: 700, y: 100 }] : [{ frame: 0, x: 100, y: 100 }, { frame: 60, x: 700, y: 100 }];
  useProbe(() => ({ warnings }));
  return (
    <AbsoluteFill style={{ background: '#ffffff' }}>
      <Cursor path={path} maxSpeed={limit} onWarn={(m) => warnings.push(m)} />
    </AbsoluteFill>
  );
};

const KINDS = ['open', 'grab', 'point'] as const;

/** The three hands at size 300 on a mid-grey ground (white fill, black outline): their drawn heights are measured from pixels. */
export const HandSizes: React.FC<{ handScale?: Record<string, number>; carrying?: boolean; carrySize?: number }> = ({ handScale = { open: 1, grab: 1, point: 1 }, carrying = false, carrySize = 150 }) => {
  const theme = React.useMemo(
    () => ({ ...defaultNotebookTheme, cursor: { ...defaultNotebookTheme.cursor, handFill: '#ffffff', handStroke: '#000000', handShade: '#000000', size: HAND_SIZES.size, carrySize, handScale } }),
    [handScale, carrySize],
  );
  return (
    <NotebookThemeProvider theme={theme}>
      <AbsoluteFill style={{ background: HAND_SIZES.ground }}>
        {KINDS.map((k, i) => (
          <Cursor key={k} states={[{ frame: 0, kind: k }]} hands={MAC27 as unknown as HandSet} path={[{ frame: 0, x: i * HAND_SIZES.cell + HAND_SIZES.cell / 2, y: HAND_SIZES.y }]} ring={false} carrying={carrying} />
        ))}
      </AbsoluteFill>
    </NotebookThemeProvider>
  );
};
