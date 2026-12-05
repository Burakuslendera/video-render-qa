import React from 'react';
import { kOf, useEye } from './eye.js';

/** DOM content printed on a surface at height z: the same projection as the 3D (scale k about the eye's page point). */
export const Lift: React.FC<{ z: number; children?: React.ReactNode; style?: React.CSSProperties }> = ({ z, children, style }) => {
  const e = useEye();
  const k = kOf(z, e.D);
  return (
    <div
      style={{
        position: 'absolute',
        left: 0,
        top: 0,
        width: 0,
        height: 0,
        transformOrigin: '0 0',
        transform: `translate(${e.ex}px, ${e.ey}px) scale(${k}) translate(${-e.ex}px, ${-e.ey}px)`,
        ...style,
      }}
    >
      {children}
    </div>
  );
};
