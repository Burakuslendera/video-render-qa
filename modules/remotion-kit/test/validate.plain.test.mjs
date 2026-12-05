// Runs under plain `node --test` (no TypeScript loader): the validator and schema are dependency-free.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { validateNotebookTheme, assertNotebookTheme } from '../schema/validate.mjs';

const valid = JSON.parse(fs.readFileSync(new URL('./fixtures/theme-valid.json', import.meta.url), 'utf8'));

test('plain node: a valid theme passes', () => {
  assert.deepEqual(validateNotebookTheme(valid).errors, []);
});

test('plain node: a theme without grid.fadeFloor is rejected', () => {
  const t = structuredClone(valid);
  delete t.grid.fadeFloor;
  assert.equal(validateNotebookTheme(t).ok, false);
  assert.throws(() => assertNotebookTheme(t), /fadeFloor/);
});
