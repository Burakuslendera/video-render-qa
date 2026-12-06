import assert from 'node:assert/strict';
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { renderToDir } from './insert.js';
import type { BridgeVariant } from '../compositions/bridgeSpec.js';

const kitRoot = path.resolve(import.meta.dirname, '..', '..');
export const outRoot = path.join(kitRoot, '.kit-test-out', `bridge-${process.pid}`);
export const segDir = path.join(kitRoot, 'test', 'segments');
const idOf = (v: BridgeVariant): string => `Bridge2D3D-${v}`;

const cache = new Map<string, Promise<string>>();
/** Renders frames [from, to] of a variant once per key and returns the directory (files f<NNNN>.png). */
export function render(variant: BridgeVariant, from: number, to: number, props: Record<string, unknown> = {}, tag = ''): Promise<string> {
  const key = `${variant}-${from}-${to}-${JSON.stringify(props)}-${tag}`;
  let p = cache.get(key);
  if (!p) {
    const dir = path.join(outRoot, String(cache.size).padStart(3, '0'));
    p = renderToDir(idOf(variant), from, to, { variant, ...props }, dir).then((e) => {
      assert.equal(e, null, String(e));
      return dir;
    });
    cache.set(key, p);
  }
  return p;
}

export const files = (dir: string): string[] => fs.readdirSync(dir).filter((n) => n.endsWith('.png')).sort();
export const hashes = (dir: string): string[] => files(dir).map((f) => crypto.createHash('sha256').update(fs.readFileSync(path.join(dir, f))).digest('hex'));
export const frameNo = (f: string): number => Number(/(\d+)\.png$/.exec(f)![1]);

/** Copies frames [a, b] of a rendered directory into a new directory (a consecutive window for the tools). */
export function windowOf(dir: string, a: number, b: number, tag: string): string {
  const out = path.join(outRoot, `win-${tag}`);
  fs.rmSync(out, { recursive: true, force: true });
  fs.mkdirSync(out, { recursive: true });
  for (const f of files(dir)) if (frameNo(f) >= a && frameNo(f) <= b) fs.copyFileSync(path.join(dir, f), path.join(out, f));
  return out;
}

