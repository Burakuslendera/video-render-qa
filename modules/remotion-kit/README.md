# remotion-kit

Neutral Remotion component kit for code-generated video: motion instances and camera paths, a strict theme
schema with a neutral default, the notebook surface, type tools, layout guards that run on every frame,
2.5D depth, ink and a cursor. The kit holds components and mechanisms only; identity (themes, measured
motion tokens, words) lives in the consuming project and is passed in as props.

The Blender/mjbx 3D path of this repository is unaffected; this module is an addition.

## Install and test

```sh
npm run test:kit                  # from the repository root: npm ci + lint + typecheck + tests in this module
npm --prefix modules/remotion-kit run build   # dist/ (ESM + d.ts), also run by `prepack`
```

The kit has its own lockfile. Versions are the studio's: remotion 4.0.547, react 19.2, three 0.187,
@react-three/fiber 9.8.2, typescript 5.9.3.

Tests that drive a real Remotion CLI or browser need a Chrome headless shell: set `KIT_BROWSER_EXECUTABLE`
to its path, otherwise those tests are skipped with a stated reason (everything else still runs).

## Packing

Consumers take the kit as a packed tarball (`npm pack`); `prepack` builds `dist/`. The package ships `dist/`,
`tools/`, `assets/` and this README only. The pack smoke test (`test/pack.test.ts`) checks that every export
target is in the tarball and that the packed config entry imports.

## Serial renders and the banned-motion lint on every render path

In `remotion.config.ts`:

```ts
import {Config} from '@remotion/cli/config';
import {applyStyleKitConfig} from '@video-render-qa/remotion-kit/config';

applyStyleKitConfig(Config);   // concurrency 1 + banned-motion lint during bundling
```

The lint runs over `src`, `style` and `scenes` (override with `lintDirs`) when the bundle is built, so
`npx remotion render` and `npx remotion still` fail before the first frame when a banned pattern is present.
A `--concurrency` other than 1 on the command line also fails the bundle.

Standalone: `node tools/kit-lint.mjs <dir|file>...` (exit 1 with findings). An exception is an
inline `lint-allow: <rule-id>` comment on the same line and must be justified in review.

## Banned-motion rules

spring, elastic/back/bounce easing, overshoot (key or cubic-bezier ordinate outside 0..1), motion blur, trail,
CSS blur filters, drop-shadow, text-shadow, SVG blur primitives, multi-layer blurred box-shadow (glow),
animated grain, bloom/chromatic aberration, CSS `text-transform` upper/lower case (locale-wrong for some
languages; use the locale-aware helper), `Math.random` (breaks determinism; use the seeded generator), mascot
or character imagery (also as asset file names).

## Blind spots

| What | Why it is not caught | What covers it |
|---|---|---|
| Styles built at runtime from variables | the lint is static | the runtime style guard (per frame, computed styles) |
| `renderMedia()` or `renderStill()` called from your own script | the API does not read `remotion.config.ts` | pass `concurrency: 1` yourself and call the lint first; studio render scripts do |
| A render started with a different config file (`--config`) | the helper only protects configs that call it | review of the command line |
| Pixel effects produced by a shader or an image asset | not visible in source text | visual review of the affected frames |
| A lint-allow comment | by design | review |
| Raster captures (screenshots) | guards see DOM boxes, not pixels in an image | capture metadata and protected regions (guards) |
