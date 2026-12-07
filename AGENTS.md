# Agent instructions

Applies to any coding agent (Codex, Gemini, Claude, others). `CLAUDE.md` holds the repository rules (English only,
no private material, never bypass hooks); read it too.

## Video scenes: use the Creative Director skill

When you design, build or review a 2D/2.5D video scene, or use `@video-render-qa/remotion-kit`, read
`skills/creative-director/SKILL.md` first (Claude Code also finds it at `.claude/skills/creative-director/SKILL.md`,
a byte-identical copy). Rationale and reference: `docs/CREATIVE_DIRECTOR.md`.

- **Step 0 is yours, not the user's.** Keep the kit lint preset as the project sets it (default `technical-only`;
  follow `strict` or a channel profile, never loosen). Write every deliberate flash, pop, glitch, cut, hold, offscreen
  or cutaway beat to `intended-events.json` with `toIntendedEvents` (spans: 15 / 3 / 180 frames; at most 25% of the
  clip), make `rejected` empty, then run `uv run flicker-scan --intended` and `uv run screen-gates --intended`.
- **No style escapes.** Never add or suggest guard `allow` entries (`id: '*'`), `data-style-exempt` or other
  `data-*-exempt` attributes, `lint-allow:` comments, `disableLintRules`, or `lintPreset: 'off'`. A failing style
  check means change the design; if an exemption still seems needed, ask the user.
- Do not declare a bug as an intended event to silence it; fix the render.
