import React, { createContext, useContext } from 'react';
import { defaultMotion, type Motion } from './create.js';

const MotionCtx = createContext<Motion>(defaultMotion);

/** Provides a motion instance to World, Layer, NotebookGrid and the other kit components. */
export const MotionProvider: React.FC<{ motion: Motion; children?: React.ReactNode }> = ({ motion, children }) => (
  <MotionCtx.Provider value={motion}>{children}</MotionCtx.Provider>
);
export const useMotion = (): Motion => useContext(MotionCtx);
