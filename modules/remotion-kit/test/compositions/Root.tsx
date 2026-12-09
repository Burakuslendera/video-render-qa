import React from 'react';
import { Composition } from 'remotion';
import { WorldProbe } from './WorldProbe.js';
import { GridPan, GRID_PAN_DURATION } from './GridPan.js';
import { BigSurface, GrainOnly, ScaleProbe } from './SurfaceProbes.js';
import { GuardFixture, GUARD_FIXTURE_DURATION } from './GuardFixture.js';
import { StyleStrictFixture, STYLE_FIXTURE_DURATION } from './StyleStrictFixture.js';
import { A1Probe, CursorSheet, DepthScene, StageBare, StageProbe } from './DepthProbes.js';
import { ArrowSlide, CaretProbe, CursorWarnProbe, HandSizes } from './InkProbes.js';
import { HAND_SIZES } from './constants.js';
import { SLIDE } from './slide.js';
import { CoverageProbe, FitProbe, HighlightProbe } from './TypeProbes.js';
import { InsertProbe } from './InsertProbes.js';
import { Bridge2D3D } from './Bridge2D3D.js';
import { BRIDGE, bridgeDuration, type BridgeVariant } from './bridgeSpec.js';
import { BACKDROP_BENCH_FRAMES, BACKDROP_PROBE, BackdropPixels, BackdropProbe, BackdropReadback, BackdropReshown, BackdropScenes, BackdropTiming, probeRecipe, type BackdropControl, type PixelCase } from './BackdropProbes.js';
import { BackdropClocks, type ClockCase } from './BackdropClocks.js';
import { START_FRAME_PROBE, StartFrameProbe, type StartFrameComposited, type StartFrameParts } from './StartFrameProbe.js';

const a1Props = { zoomTo: 1, showLabel: false, snap: true, probe: false };

export const Root: React.FC = () => (
  <>
    <Composition id="WorldProbe" component={WorldProbe} durationInFrames={60} fps={30} width={1280} height={720} defaultProps={{ tokens: {} as Record<string, unknown> }} />
    <Composition id="GridPan" component={GridPan} durationInFrames={GRID_PAN_DURATION} fps={30} width={1280} height={720} defaultProps={{ kind: 'still', mode: 'light' }} />
    <Composition id="GrainOnly" component={GrainOnly} durationInFrames={60} fps={30} width={640} height={360} defaultProps={{ mode: 'light' as const }} />
    <Composition id="BigSurface" component={BigSurface} durationInFrames={1} fps={30} width={640} height={360} defaultProps={{ w: 8000, h: 7000 }} />
    <Composition id="ScaleProbe" component={ScaleProbe} durationInFrames={30} fps={30} width={640} height={360} />
    <Composition id="HighlightProbe" component={HighlightProbe} durationInFrames={5} fps={30} width={1280} height={360} defaultProps={{ text: 'marker lands on glyphs', fontSize: 48, mode: undefined as 'light' | 'dark' | undefined }} />
    <Composition id="FitProbe" component={FitProbe} durationInFrames={5} fps={30} width={1280} height={360} defaultProps={{ text: 'short', maxW: 600, fontSize: 40 }} />
    <Composition id="CoverageProbe" component={CoverageProbe} durationInFrames={5} fps={30} width={640} height={360} defaultProps={{ variant: 'latin' as const }} />
    <Composition id="GuardFixture" component={GuardFixture} durationInFrames={GUARD_FIXTURE_DURATION} fps={30} width={640} height={720} defaultProps={{ cases: ['clean'] as string[] }} />
    <Composition id="StyleStrictFixture" component={StyleStrictFixture} durationInFrames={STYLE_FIXTURE_DURATION} fps={30} width={640} height={300} defaultProps={{ cases: ['base'] as string[] }} />
    <Composition id="StageProbe" component={StageProbe} durationInFrames={1} fps={30} width={640} height={360} defaultProps={{ variant: 'flat' as 'flat' | 'paper' | 'frac' | 'tone' | 'basic' | 'toon' | 'ink' }} />
    <Composition id="StageBare" component={StageBare} durationInFrames={3} fps={30} width={640} height={360} />
    <Composition id="DepthScene" component={DepthScene} durationInFrames={10} fps={30} width={1280} height={720} />
    <Composition id="A1x1920" component={A1Probe} durationInFrames={11} fps={30} width={1920} height={1080} defaultProps={a1Props} />
    <Composition id="A1x1280" component={A1Probe} durationInFrames={11} fps={30} width={1280} height={720} defaultProps={a1Props} />
    <Composition id="A1x1080" component={A1Probe} durationInFrames={11} fps={30} width={1080} height={1920} defaultProps={a1Props} />
    <Composition id="ArrowSlide" component={ArrowSlide} durationInFrames={SLIDE.frames} fps={30} width={SLIDE.w} height={SLIDE.h} defaultProps={{ variant: 'new' as 'old' | 'new' }} />
    <Composition id="CaretProbe" component={CaretProbe} durationInFrames={20} fps={30} width={200} height={120} defaultProps={{ openFrames: undefined as number | undefined }} />
    <Composition id="CursorWarnProbe" component={CursorWarnProbe} durationInFrames={5} fps={30} width={800} height={200} defaultProps={{ jump: true, limit: undefined as number | undefined }} />
    <Composition id="HandSizes" component={HandSizes} durationInFrames={1} fps={30} width={HAND_SIZES.cell * 3} height={500} defaultProps={{ handScale: { open: 1, grab: 1, point: 1 } as Record<string, number> }} />
    <Composition id="CursorSheet" component={CursorSheet} durationInFrames={1} fps={30} width={300} height={320} defaultProps={{ handScale: { open: 1, grab: 1, point: 1 } as Record<string, number> }} />
    <Composition id="InsertProbe" component={InsertProbe} durationInFrames={60} fps={30} width={640} height={360} defaultProps={{ fixture: 'insert-unit' as const, from: 5, x: 100, y: 50, mode: 'checked' as const }} />
    <Composition id="InsertProbe24" component={InsertProbe} durationInFrames={60} fps={24} width={640} height={360} defaultProps={{ fixture: 'insert-unit' as const, from: 5, x: 100, y: 50, mode: 'checked' as const }} />
    {(['jump', 'fall', 'both'] as BridgeVariant[]).map((variant) => (
      <Composition
        key={variant}
        id={`Bridge2D3D-${variant}`}
        component={Bridge2D3D as unknown as React.FC<Record<string, unknown>>}
        durationInFrames={bridgeDuration(variant)}
        fps={BRIDGE.fps}
        width={BRIDGE.w}
        height={BRIDGE.h}
        defaultProps={{ variant }}
      />
    ))}
    <Composition id="StartFrameProbe" component={StartFrameProbe} durationInFrames={START_FRAME_PROBE.frames} fps={30} width={START_FRAME_PROBE.width} height={START_FRAME_PROBE.height} defaultProps={{ composited: 'none' as StartFrameComposited, parts: 'text' as StartFrameParts }} />
    <Composition id="BackdropProbe" component={BackdropProbe} durationInFrames={BACKDROP_PROBE.frames} fps={BACKDROP_PROBE.fps} width={BACKDROP_PROBE.width} height={BACKDROP_PROBE.height} defaultProps={{ recipe: probeRecipe('plaster'), control: 'none' as BackdropControl }} />
    <Composition id="BackdropPixels" component={BackdropPixels} durationInFrames={1} fps={30} width={96} height={54} defaultProps={{ cases: [] as PixelCase[] }} />
    <Composition id="BackdropReadback" component={BackdropReadback} durationInFrames={BACKDROP_PROBE.frames} fps={BACKDROP_PROBE.fps} width={BACKDROP_PROBE.width} height={BACKDROP_PROBE.height} defaultProps={{ recipe: probeRecipe('grid') }} />
    <Composition id="BackdropReshown" component={BackdropReshown} durationInFrames={4} fps={30} width={64} height={36} defaultProps={{ recipe: probeRecipe('grid', 'engine') }} />
    <Composition id="BackdropScenes" component={BackdropScenes} durationInFrames={24} fps={30} width={64} height={36} defaultProps={{ recipe: probeRecipe('grid', 'engine'), count: 24, control: 'kit' as 'kit' | 'strict' | 'leak' }} />
    <Composition id="BackdropTiming" component={BackdropTiming} durationInFrames={1} fps={30} width={1920} height={1080} defaultProps={{ recipe: probeRecipe('plaster', 'engine'), specialize: true }} />
    {([[1920, 1080], [2560, 1440], [3840, 2160]] as const).map(([w, h]) => (
      <Composition key={h} id={`BackdropBench${h}`} component={BackdropProbe} durationInFrames={BACKDROP_BENCH_FRAMES} fps={30} width={w} height={h} defaultProps={{ recipe: probeRecipe('plaster', 'engine'), control: 'none' as BackdropControl }} />
    ))}
    <Composition id="BackdropClocks" component={BackdropClocks} durationInFrames={1} fps={30} width={160} height={90} defaultProps={{ cases: [] as ClockCase[] }} />
  </>
);
