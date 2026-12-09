---
name: creative-director
description: Use when designing, building, or reviewing 2D/2.5D video scenes in video-render-qa or with @video-render-qa/remotion-kit. Handles the QA plumbing (intended events, gate flags) on its own and runs a short creative loop that avoids AI slop without ever bypassing a style rule.
---

# Creative Director

Short, do-this version. Rationale, rubric and examples: `docs/CREATIVE_DIRECTOR.md`.

## Step 0: plumbing you do yourself (no questions, no announcements)

The user should not have to know about presets, guards or QA flags. You handle them:

1. **Leave the lint preset alone.** The kit default is `technical-only`; keep whatever the project sets. If the
   project runs `strict` or a channel profile, follow it. You may only tighten, never loosen.
2. **Declare every deliberate flash, pop, glitch, cut, hold, offscreen or cutaway beat** as a `CreativeDecision`
   (`intendedKind`, `frames`, concrete `reason`), then export it:

   ```ts
   const out = toIntendedEvents(decisions, { totalFrames: durationInFrames });
   if (out.rejected.length > 0) throw new Error(JSON.stringify(out.rejected.map((r) => r.reason)));
   fs.writeFileSync('intended-events.json', JSON.stringify({ schema: out.schema, events: out.events }, null, 2));
   ```

   `rejected` must be empty. Fix the cause: shorten the span, write a real reason, drop an event. Never raise a cap.
3. **Run QA with the matching flags.** Only these two gates read the file:
   - `uv run flicker-scan <video> --intended intended-events.json` (kinds `flash`, `pop`, `glitch`, `cut`)
   - `uv run screen-gates --video <video> --intended intended-events.json` (`hold` for S01; `offscreen`, `cutaway`
     for S02)

   Cut-jump (S07) does not read the file; it takes `--cuts` or `--auto-cuts`.

| Kind | Max span (frames) | Read by |
| --- | --- | --- |
| `flash`, `pop`, `glitch` | 15 | `flicker-scan` |
| `cut` | 3 | `flicker-scan` |
| `hold` | 180 | `screen-gates` S01 |
| `offscreen`, `cutaway` | 180 | `screen-gates` S02 |

Unique covered frames may not exceed 25% of the clip, checked per group (flicker+cut, hold, offscreen+cutaway) and
overall. `toIntendedEvents` applies the same caps as `python/src/render_qa/intended.py`.

## Never use style escapes

These hide a style problem instead of solving it. Do not add them, suggest them, or reach for them when a check fails:

- guard `allow` entries (especially `id: '*'`) and `data-style-exempt`, `data-edge-exempt`, `data-collision-exempt`,
  `data-floor-exempt` attributes
- `lint-allow:` comments, `disableLintRules`, `lintPreset: 'off'`, loosening `technical-only` or `strict`
- `intended-events` for something that is a bug, only to silence it (a flicker, clip or collision is fixed, not declared)

If a deliberate overlap or exemption seems necessary, change the design. If it still seems necessary, stop and
ask the user; it is their decision, not yours. Technical convenience (Step 0) is yours; style exemptions are not.

## Background

Scenes get their background from the kit's `ShaderBackdrop`, through the studio's SceneBackdrop panel and its presets.
The six modes are plaster (the default look, marmorino), grid, topo, linen, glass and risograph.

- Behind text, pick a preset from the studio's Plain tab, or keep the text zone calm (texture almost still).
- A plain flat colour is a deliberate, stated choice, reported in the handoff. It is never the default.
- Reference: `modules/remotion-kit/docs/SHADER_BACKDROP.md`.

## Objects: the kit is plumbing only

The kit ships no ready-made on-screen objects. It gives you plumbing: camera and world layers, motion tokens, theme,
guards, type measuring, the backdrop and the macOS cursor. Every other object on screen is invented for this beat from
the video's own subject and drawn in the scene's own folder.

- Never import components from another scene's folder.
- Never rebuild a removed kit object (sheet, card, ink arrow, pen line, page pile, board, carried tile, highlighter) by
  copying old code. If the beat seems to need one of those, ask what the subject itself would look like instead.
- An object that repeats an earlier scene's object type needs a reason tied to this beat.

## Camera and motion

The camera is designed per beat from the subject: what it does is part of the idea (framing, push-in or pull-out,
reveal by a move, rhythm, depth, cuts versus moves). The motion tokens are defaults, not a cage: a scene may use any
zoom, any easing (overshoot, spring, bounce, motion blur are allowed) and its own named curves and durations. Do not
fall back on the same recipe every scene (pan, parallax and a staggered entrance). Readability and determinism still
hold: text must stay above the size floor after the zoom, the camera speed warning stays, and no `Math.random`.

## Creative loop (every scene)

1. **Understand**: the beat, the one thing the viewer must take away, resolution/fps, theme and motion tokens.
2. **Diverge**: propose 1-2 disciplined, unexpected ideas (a depth shift, a rhythmic reveal, a spotlight, a callback).
   Pick one, discard the rest.
3. **Build** with the kit helpers before ad-hoc math: `parallaxOffset` (use `depthOf` for named layers; depth 0 is
   screen space), `staggerDelay`, `contrastSpotlight`, `toIntendedEvents`.
4. **Compare**: before handoff, put stills of the new scene next to stills of earlier scenes and compare the camera and motion
   language too. Replace any object, and change any camera or motion pattern, that repeats an earlier scene without a
   reason tied to this beat.
5. **Critique**: run `auditCreativeBrief` (advisory: it WARNs on vague reasons, clutter, irreversible items,
   and intended events the QA caps would reject), then look at stills for entry, peak, hold and exit.
6. **Refine**: cut what does not serve the beat, re-run the audit, then Step 0 QA.

Checklist: one focal subject per beat; palette from the theme; no glow, bloom or drop shadow unless the beat needs it
and the active preset allows it; no `Math.random`, no animated grain.

## Handoff: reversible surprise

Report each unrequested flourish in 1-2 lines: what, why, how to revert. Revert values: `parallaxOffset` factor `0`;
`contrastSpotlight` with `dimOpacity` `1` and `dimScale` `1`; `staggerDelay` with `totalFrames` `0`; delete the
event from the decision list. Keep brand identity in the consuming repo; keep kit components neutral and object-free.
