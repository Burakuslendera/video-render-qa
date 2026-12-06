import React, { useEffect } from 'react';
import { Img, cancelRender, useCurrentFrame, useDelayRender, useVideoConfig } from 'remotion';
import { insertFrameName, insertProblems, insertWarnings, pngHeaderProblems } from './manifest.js';
import type { InsertManifest } from './manifest.js';

export interface Insert3DProps {
  /** the insert's `insert.json` */
  manifest: InsertManifest;
  /** folder URL of the frame files (for example `staticFile('inserts/jump')`); no trailing slash needed */
  src: string;
  /**
   * Position of the insert's top-left corner in composition pixels. At scale 1 both must be whole numbers: a
   * fractional offset resamples the frame and the colour, alpha and frame-code tests no longer apply to it.
   */
  x?: number;
  y?: number;
  /** Default 1. Any other scale resamples the frame: a documented scene choice, never used by the contract tests. */
  scale?: number;
  /** Pinned Blender version; another one logs a warning once, it does not stop the render. */
  expectBlender?: string;
}

const join = (base: string, file: string): string => `${base.replace(/\/+$/, '')}/${file}`;

interface FramesProps {
  manifest: InsertManifest;
  src: string;
  x: number;
  y: number;
  scale: number;
  frame: number;
}

/**
 * The picture without the manifest check. Only tests that must show what an unchecked clip does import this
 * (deep import, not exported from the package index); production code uses {@link Insert3D}.
 */
export const InsertFramesUnchecked: React.FC<FramesProps> = ({ manifest, src, x, y, scale, frame }) => {
  const w = manifest.width * scale;
  const h = manifest.height * scale;
  return (
    <Img
      src={join(src, insertFrameName(manifest, frame))}
      onLoad={(e) => {
        const im = e.currentTarget;
        if (im.naturalWidth !== manifest.width || im.naturalHeight !== manifest.height) {
          cancelRender(
            new Error(
              `Insert3D: frame ${frame} is ${im.naturalWidth}x${im.naturalHeight}, the manifest says ${manifest.width}x${manifest.height}`,
            ),
          );
        }
      }}
      style={{ position: 'absolute', left: x, top: y, width: w, height: h, maxWidth: 'none', display: 'block' }}
    />
  );
};

/**
 * The frame file itself must be an 8-bit RGBA PNG: its first 26 bytes are read (inside a delayRender, so the frame waits
 * for the answer) and a file of another colour type, such as RGB without alpha, stops the render. The manifest field
 * `colorMode` is only a claim; this reads the file.
 */
function useFrameHeaderCheck(url: string, frame: number, enabled: boolean): void {
  const { delayRender, continueRender } = useDelayRender();
  useEffect(() => {
    if (!enabled) return undefined;
    const h = delayRender(`Insert3D header of ${url}`);
    fetch(url, { headers: { Range: 'bytes=0-25' } })
      .then(async (res) => {
        if (!res.ok) throw new Error(`Insert3D: ${url} answered ${res.status}`);
        const problems = pngHeaderProblems(new Uint8Array(await res.arrayBuffer()).subarray(0, 26), frame);
        if (problems.length) throw new Error(`Insert3D: ${problems.join('; ')}`);
        continueRender(h);
      })
      .catch((e) => cancelRender(e));
    return undefined;
  }, [url, frame, enabled, delayRender, continueRender]);
}

/**
 * Shows a Blender insert (PNG RGBA frames, straight alpha) frame by frame. Put it inside a `<Sequence from={..}
 * durationInFrames={manifest.frames}>`: the sequence-local frame number is the file number, so a cut is exact and
 * there is no decoder, no seek and no clock. The render stops when the manifest has another frame rate, another
 * frame count than the enclosing duration, a deviating colour or determinism setting (see schema/insert-contract.json),
 * a frame file that is not an 8-bit RGBA PNG (no alpha channel), or a size that differs from the real file. 3D inserts carry no cursor and no notebook surface.
 */
export const Insert3D: React.FC<Insert3DProps> = ({ manifest, src, x = 0, y = 0, scale = 1, expectBlender }) => {
  const frame = useCurrentFrame();
  const { fps, durationInFrames } = useVideoConfig();
  const ctx = { fps, durationInFrames, expectBlender };
  const problems = insertProblems(manifest, ctx);
  if (scale === 1 && (!Number.isInteger(x) || !Number.isInteger(y))) {
    problems.push(`placement (${x}, ${y}) is not a whole pixel offset at scale 1`);
  }
  if (!(scale > 0)) problems.push(`scale ${scale} is not positive`);
  const readable = problems.length === 0 && frame >= 0 && frame < manifest.frames;
  useFrameHeaderCheck(readable ? join(src, insertFrameName(manifest, frame)) : '', frame, readable);
  if (problems.length) throw new Error(`Insert3D: ${problems.join('; ')}`);
  if (frame === 0) {
    for (const w of insertWarnings(manifest, ctx)) console.warn(`Insert3D: ${w}`);
  }
  if (frame < 0 || frame >= manifest.frames) {
    throw new Error(`Insert3D: local frame ${frame} is outside the insert's ${manifest.frames} frames`);
  }
  return <InsertFramesUnchecked manifest={manifest} src={src} x={x} y={y} scale={scale} frame={frame} />;
};
