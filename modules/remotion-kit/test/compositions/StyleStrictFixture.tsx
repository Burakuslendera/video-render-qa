import React from 'react';
import { useCurrentFrame } from 'remotion';
import { StyleGuard } from '../../src/index.js';
import type { StyleException } from '../../src/guards/StyleGuard.js';

/**
 * Synthetic channel-style violations for the StyleGuard profiles. Each case is clean until `STYLE_START[case]` and
 * violates from that frame on; `quiet` keeps every element but never starts a violation. The channel tokens below
 * are what a channel theme would pass as props.
 */
export const STYLE_FIXTURE_DURATION = 40;
export const STYLE_START: Record<string, number> = {
  blur1: 20, // a text-shadow (taste check, WARN)
  palette: 22, // an off-palette background (taste check, WARN)
  offset: 24, // a soft, odd-offset box-shadow (allowed: no finding)
  radius: 26, // a rounded corner (allowed: no finding)
  exempt: 10, // a data-style-exempt attribute appears (technical in strict: a violation)
  spacing: 28, // padding off the 4 px grid (allowed: no finding)
};
export const STYLE_FIXTURE_CASES = Object.keys(STYLE_START);

export const CHANNEL_PALETTE = ['#111111', '#f5f0e6', '#ff3b30'];

const HARD = '4px 4px 0 #111111, 8px 8px 0 #ff3b30';
const MONO = '"Courier New", Courier, monospace';
const box: React.CSSProperties = { position: 'absolute', width: 120, height: 40, fontFamily: MONO, fontSize: 20, color: '#111111', background: '#f5f0e6' };

export const StyleStrictFixture: React.FC<{
  cases: string[];
  mode?: 'throw' | 'report';
  profile?: 'default' | 'channel-strict';
  quiet?: boolean;
  /** value of the data-style-exempt attribute (the `exempt` case) */
  exemptValue?: string;
  allow?: Array<{ id: string; frameRange?: [number, number]; reason: string }>;
  exceptions?: StyleException[];
}> = ({ cases, mode, profile = 'channel-strict', quiet = false, exemptValue = 'a reason', allow, exceptions }) => {
  const f = useCurrentFrame();
  const has = (c: string) => cases.includes(c);
  const on = (c: string) => !quiet && f >= STYLE_START[c];
  return (
    <div style={{ position: 'absolute', inset: 0, background: '#f5f0e6', color: '#111111' }}>
      <div data-style-id="base" style={{ ...box, left: 20, top: 20, boxShadow: HARD, border: '2px solid #111111', padding: 8 }}>
        base
      </div>
      {has('blur1') && (
        <div data-style-id="blur1" style={{ ...box, left: 160, top: 20, textShadow: on('blur1') ? '2px 2px 0 #999999' : 'none' }} />
      )}
      {has('palette') && <div data-style-id="palette" style={{ ...box, left: 300, top: 20, background: on('palette') ? '#12c8a0' : '#f5f0e6' }} />}
      {has('offset') && <div data-style-id="offset" style={{ ...box, left: 20, top: 100, boxShadow: on('offset') ? '5px 7px 12px #111111' : '4px 4px 0 #111111' }} />}
      {has('radius') && <div data-style-id="radius" style={{ ...box, left: 160, top: 100, borderRadius: on('radius') ? 8 : 0 }} />}
      {has('exempt') && (
        <div data-style-id="exempt" {...(on('exempt') ? { 'data-style-exempt': exemptValue } : {})} style={{ ...box, left: 300, top: 100 }} />
      )}
      {has('spacing') && <div data-style-id="spacing" style={{ ...box, left: 20, top: 180, padding: on('spacing') ? 10 : 8 }} />}
      <StyleGuard
        mode={mode}
        profile={profile}
        palette={CHANNEL_PALETTE}
        allow={allow}
        exceptions={exceptions}
      />
    </div>
  );
};
