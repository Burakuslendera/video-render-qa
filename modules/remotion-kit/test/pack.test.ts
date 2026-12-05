import { test } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { spawnSync } from 'node:child_process';

const kitRoot = path.resolve(import.meta.dirname, '..');
const npm = process.platform === 'win32' ? 'npm.cmd' : 'npm';

// F20: the studio consumes the kit as a packed tarball. Pack must build dist/ (prepack) and ship only what the exports need.
test('npm pack builds dist, ships the declared files and the exports resolve inside the tarball', () => {
  const out = fs.mkdtempSync(path.join(os.tmpdir(), 'kit-pack-'));
  try {
    const packed = spawnSync(npm, ['pack', '--json', '--pack-destination', out], { cwd: kitRoot, encoding: 'utf8', shell: process.platform === 'win32' });
    assert.equal(packed.status, 0, packed.stderr);
    const info = JSON.parse(packed.stdout.slice(packed.stdout.indexOf('[')))[0];
    const files: string[] = info.files.map((f: { path: string }) => f.path);
    for (const needed of ['package.json', 'README.md', 'dist/index.js', 'dist/index.d.ts', 'dist/config.js', 'dist/config.d.ts', 'tools/lint-banned-motion.mjs', 'tools/lint-banned-motion.d.mts', 'tools/kit-lint.mjs', 'schema/validate.mjs', 'schema/validate.d.mts', 'schema/notebook-theme.schema.json']) {
      assert.ok(files.includes(needed), `tarball lacks ${needed}`);
    }
    assert.ok(!files.some((f) => f.startsWith('src/') || f.startsWith('test/') || f.startsWith('node_modules/')), 'tarball must not contain sources, tests or node_modules');
    const pkg = JSON.parse(fs.readFileSync(path.join(kitRoot, 'package.json'), 'utf8'));
    const targets: string[] = [];
    for (const v of Object.values(pkg.exports) as unknown[]) {
      if (typeof v === 'string') targets.push(v);
      else for (const t of Object.values(v as Record<string, string>)) targets.push(t);
    }
    for (const t of targets) assert.ok(files.includes(t.replace(/^\.\//, '')), `export target ${t} missing from tarball`);
    // unpack and import the config entry the way a consumer would
    const unpack = path.join(out, 'unpacked');
    fs.mkdirSync(unpack);
    const tar = spawnSync('tar', ['-xzf', info.filename, '-C', 'unpacked'], { cwd: out, encoding: 'utf8' });
    assert.equal(tar.status, 0, tar.stderr);
    const pkgRoot = path.join(unpack, 'package');
    const entry = spawnSync(process.execPath, ['--input-type=module', '-e', `import('file://${path.join(pkgRoot, 'dist', 'config.js').replace(/\\/g, '/')}').then(m=>{if(typeof m.applyStyleKitConfig!=='function')process.exit(2)})`], { encoding: 'utf8' });
    assert.equal(entry.status, 0, entry.stderr);
  } finally {
    fs.rmSync(out, { recursive: true, force: true });
  }
});
