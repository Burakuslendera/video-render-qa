import React from 'react';
import { AbsoluteFill } from 'remotion';
import {
  Cursor,
  NotebookThemeProvider,
  defaultNotebookTheme,
  type CursorKey,
  type HandSet,
} from '../../src/index.js';
import { MAC27 } from '../../assets/third_party/os-pointer/index.js';
import { HAND_SIZES } from './constants.js';
import { useProbe } from './probe.js';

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
