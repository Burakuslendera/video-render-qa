import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  resolveTextFloorMode,
  TEXT_FLOOR_MIN_OPACITY,
  TEXT_FLOOR_PX,
} from '../src/guards/TextFloorGuard.js';
import { resolveGuardMode } from '../src/guards/runtime.js';

test('TextFloorGuard defaults to report (warn) mode when mode and guardMode are unset', () => {
  assert.equal(resolveTextFloorMode(undefined, () => ({})), 'report');
  assert.equal(resolveTextFloorMode(undefined, () => null), 'report');
  assert.equal(
    resolveTextFloorMode(undefined, () => {
      throw new Error('outside remotion context');
    }),
    'report',
  );
  assert.equal(resolveGuardMode(resolveTextFloorMode(undefined, () => ({}))), 'report');
});

test('TextFloorGuard throws when mode="throw" or input prop guardMode="throw" is set', () => {
  assert.equal(resolveTextFloorMode('throw', () => ({})), 'throw');
  assert.equal(resolveTextFloorMode('throw', () => ({ guardMode: 'report' })), 'throw');
  assert.equal(resolveTextFloorMode(undefined, () => ({ guardMode: 'throw' })), 'throw');
  assert.equal(resolveGuardMode(resolveTextFloorMode('throw', () => ({}))), 'throw');
  assert.equal(
    resolveGuardMode(resolveTextFloorMode(undefined, () => ({ guardMode: 'throw' }))),
    'throw',
  );
});

test('TextFloorGuard explicit mode="report" overrides guardMode="throw"', () => {
  assert.equal(resolveTextFloorMode('report', () => ({ guardMode: 'throw' })), 'report');
  assert.equal(resolveTextFloorMode(undefined, () => ({ guardMode: 'report' })), 'report');
});

test('TextFloorGuard exposes expected default floor and opacity thresholds', () => {
  assert.equal(TEXT_FLOOR_PX, 28);
  assert.equal(TEXT_FLOOR_MIN_OPACITY, 0.35);
});
