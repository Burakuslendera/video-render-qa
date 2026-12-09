// Threshold-source tags (docs/THRESHOLDS.md) for constants of the generator's render core that the generator itself
// does not tag. tools/import-backdrop-glsl.mjs inserts each tag as a trailing comment on the constant's line and fails
// when a mapped constant is not found, so a re-import keeps the tags and a renamed constant is noticed.
// Both values are design choices of the backdrop (how saturated the mineral and ink colours may get), not measurements.
export const THRESHOLD_TAGS = {
  MINERAL_CHROMA_MAX:
    'threshold-source: S (provisional, agent-set 2026-12-09, pending owner label; design choice, not a measurement: OKLCH chroma bound of the mineral palette)',
  RISO_INK_CHROMA_MAX:
    'threshold-source: S (provisional, agent-set 2026-12-09, pending owner label; design choice, not a measurement: OKLCH chroma bound of risograph inks, a little above the mineral bound and still far from neon)',
};

/** Appends ` // <tag>` to the `export const NAME = ...;` line of every mapped constant; throws when one is missing. */
export function applyThresholdTags(src, tags = THRESHOLD_TAGS) {
  let out = src;
  for (const [name, tag] of Object.entries(tags)) {
    const re = new RegExp(`^(export const ${name} = [^\n]*?;[^\n]*?)[ \t]*$`, 'm');
    if (!re.test(out)) throw new Error(`threshold tag map: core/render.js has no line "export const ${name} = ...;"`);
    if (out.includes(`${name} = `) && new RegExp(`^export const ${name} = [^\n]*threshold-source:`, 'm').test(out)) {
      throw new Error(`threshold tag map: ${name} already carries a threshold-source tag in the generator output`);
    }
    out = out.replace(re, `$1 // ${tag}`);
  }
  return out;
}
