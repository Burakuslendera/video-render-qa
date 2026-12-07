import { test } from 'node:test';
import assert from 'node:assert/strict';
import { getActiveLintPreset, getActiveProfile, setActiveStyleKitSettings } from '../src/profile.js';

// This file never calls applyStyleKitConfig, so the module starts unconfigured (order matters: the last test sets it).

const globals = globalThis as Record<string, unknown>;

test('unconfigured: profile default, preset technical-only', () => {
  assert.equal(getActiveProfile(), 'default');
  assert.equal(getActiveLintPreset(), 'technical-only');
});

test('the bundle define is read when no config was applied in this process; garbage falls back to default', () => {
  try {
    globals.__REMOTION_KIT_PROFILE__ = 'channel-strict';
    globals.__REMOTION_KIT_LINT_PRESET__ = 'strict';
    assert.equal(getActiveProfile(), 'channel-strict');
    assert.equal(getActiveLintPreset(), 'strict');
    globals.__REMOTION_KIT_PROFILE__ = 'whatever';
    globals.__REMOTION_KIT_LINT_PRESET__ = 'whatever';
    assert.equal(getActiveProfile(), 'default');
    assert.equal(getActiveLintPreset(), 'technical-only');
  } finally {
    delete globals.__REMOTION_KIT_PROFILE__;
    delete globals.__REMOTION_KIT_LINT_PRESET__;
  }
});

test('settings applied in this process win over the define', () => {
  globals.__REMOTION_KIT_PROFILE__ = 'default';
  try {
    setActiveStyleKitSettings('channel-strict', 'strict');
    assert.equal(getActiveProfile(), 'channel-strict');
    assert.equal(getActiveLintPreset(), 'strict');
  } finally {
    delete globals.__REMOTION_KIT_PROFILE__;
  }
});
