import React, { useLayoutEffect, useRef } from 'react';
import { useCurrentFrame } from 'remotion';
import { Layer, MotionProvider, World, compilePath, createMotion, type DeepPartial, type MotionTokens } from '../../src/index.js';

/** Renders one Layer per depth name and logs each layer's computed transform matrix as `probe:{...}`. */
export const WorldProbe: React.FC<{ tokens: Record<string, unknown> }> = ({ tokens }) => {
  const m = React.useMemo(() => createMotion(tokens as DeepPartial<MotionTokens>), [tokens]);
  const track = React.useMemo(
    () =>
      compilePath(
        [
          { id: 'a', x: 0, y: 0, w: 1280, h: 720 },
          { id: 'b', x: 2000, y: 400, w: 1280, h: 720 },
        ],
        [{ hold: 10, drift: 'none' }, { to: 'b', at: 10, move: 'pan', ms: 1000 }],
        60,
        m,
      ),
    [m],
  );
  const frame = useCurrentFrame();
  const ref = useRef<HTMLDivElement>(null);
  useLayoutEffect(() => {
    const out: Record<string, string> = {};
    ref.current?.querySelectorAll<HTMLElement>('[data-depth]').forEach((el) => {
      out[el.dataset.depth!] = getComputedStyle(el.parentElement!).transform;
    });
    console.log('probe:' + JSON.stringify({ frame, cam: track.at(frame), layers: out }));
  });
  return (
    <MotionProvider motion={m}>
      <World track={track} background="#ddd">
        <div ref={ref}>
          {(['far', 'mid', 'fg'] as const).map((d) => (
            <Layer key={d} depth={d}>
              <div data-depth={d} style={{ position: 'absolute', left: 0, top: 0, width: 10, height: 10, background: '#444' }} />
            </Layer>
          ))}
        </div>
      </World>
    </MotionProvider>
  );
};
