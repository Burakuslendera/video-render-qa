// Browser-safe on purpose (no Node imports): the guards that run inside the composition read the profile from here.
// The Node-side config helper (`./config.ts`) writes it, and also injects it as a webpack define so the bundle sees it.

/**
 * Kit profile.
 * - `'default'`: the kit gives the AI technical freedom. Lint preset, `disableLintRules` and `lint-allow` work as configured for technical rules; the mascot checks (error severity) can be neither disabled nor allowed in any profile.
 * - `'channel-strict'`: for a channel with a fixed look. Lint preset is forced to `strict`; style rules cannot be
 *   disabled (`disableLintRules`, `--disable`) or allowed (`lint-allow`); choosing preset `technical-only` or `off`
 *   is an error. A `lint-allow` for a technical rule needs a written reason (`lint-allow: <id> -- <reason>`).
 */
export type StyleKitProfile = 'default' | 'channel-strict';

/** Effective lint preset (see `StyleKitConfigOptions.lintPreset`). */
export type StyleKitLintPreset = 'technical-only' | 'strict' | 'off';

/** Webpack define names that carry the effective settings into the browser bundle. */
export const PROFILE_DEFINE = '__REMOTION_KIT_PROFILE__';
export const LINT_PRESET_DEFINE = '__REMOTION_KIT_LINT_PRESET__';

declare const __REMOTION_KIT_PROFILE__: string | undefined;
declare const __REMOTION_KIT_LINT_PRESET__: string | undefined;

let configured: { profile: StyleKitProfile; preset: StyleKitLintPreset } | undefined;

/** Called by `applyStyleKitConfig`; records the effective settings for this process. */
export function setActiveStyleKitSettings(profile: StyleKitProfile, preset: StyleKitLintPreset): void {
  configured = { profile, preset };
}

/**
 * The active kit profile: the one passed to `applyStyleKitConfig` in this process, else the one injected into the
 * bundle at build time, else `'default'` (no kit config was applied).
 */
export function getActiveProfile(): StyleKitProfile {
  if (configured) return configured.profile;
  const injected = typeof __REMOTION_KIT_PROFILE__ !== 'undefined' ? __REMOTION_KIT_PROFILE__ : undefined;
  return injected === 'channel-strict' ? 'channel-strict' : 'default';
}

/**
 * The effective lint preset (`'strict'` under `channel-strict`), resolved the same way as `getActiveProfile()`.
 * `'technical-only'` when no kit config was applied.
 */
export function getActiveLintPreset(): StyleKitLintPreset {
  if (configured) return configured.preset;
  const injected = typeof __REMOTION_KIT_LINT_PRESET__ !== 'undefined' ? __REMOTION_KIT_LINT_PRESET__ : undefined;
  return injected === 'strict' || injected === 'off' ? injected : 'technical-only';
}
