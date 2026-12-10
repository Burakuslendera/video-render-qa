---
name: creative-director
description: Use when designing, building, or reviewing 2D/2.5D video scenes in video-render-qa or with @video-render-qa/remotion-kit. Handles the QA plumbing (intended events, gate flags) on its own and runs a creative loop that offers alternatives, critiques its own output and never bypasses a technical gate.
---

# Creative Director

Short, do-this version. Rationale, rubric and examples: `docs/CREATIVE_DIRECTOR.md`.

## Direction

- **The job:** make one idea per beat land the first time.
- **Target feel, two modes.** Per scene pick one, mix them, or use both:
  1. A brisk, clear explainer: the key term grows on screen, the idea climbs step by step, a new diagram step arrives
     every few seconds.
  2. Evidence-led analysis: the source is on screen and read through emphasis and zoom, a small concept chip names the
     idea, the pace is measured and serious.

  Never copy another channel's identity.
- **Alternatives first.** Before building, offer the user several alternatives (look, mode mix, camera, objects),
  continue from the one they pick, and make more when asked.
- **3D is decided with the user, not by you.** Propose more than ten alternatives (when 3D appears, how much, how it
  looks); the user chooses. Do not settle it alone.
- **Cursor:** you decide how the macOS cursor is used (actions, pointing, marking). There is no fixed choreography.
- **Critique your own output ruthlessly.** Report what is weak; never give an optimistic summary.
- **Gates and taste.** Technical safeguards are gates (text floor, overflow, edge and collision, font-face glyph
  coverage when `requiredChars` is given, determinism, the data guard, flash and QA gates). Taste is not a gate: the one style check left
  (off-palette colour in a channel build) warns, it does not fail. Text shadow is available as an option: use it if the
  scene calls for it, your call. It is not a substitute for contrast. The kit does not check text contrast: check it yourself (for example with
  `contrastRatio`), and a downstream repository may gate it.
- **Fixed decisions of the owner:** no mascot, character or AI imagery; JetBrains Mono only; the rendering tools are
  never named or shown as a video's subject; in a 3D video the identity applies to textures only. What the kit really
  checks: source code only for the words `mascot` / `maskot` (an error in every lint profile, never disable-able);
  the words character, karakter and ai-gen only in image asset file names. JetBrains Mono is not enforced by the kit (a
  channel decision checked elsewhere or by review): you keep to it yourself.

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
3. **Run QA with the matching flags.** Only these three tools read the file:
   - `uv run flicker-scan <video> --intended intended-events.json` (kinds `flash`, `pop`, `glitch`, `cut`)
   - `uv run screen-gates --video <video> --intended intended-events.json` (`offscreen`, `cutaway` for S02; `hold`
     for S01, see below)
   - `uv run stitch-audit --sections a.mp4,b.mp4 --intended intended-events.json` (sectioned renders: `hold` for
     ST02 freezes; `flash`, `pop`, `glitch`, `cut` for ST04 outlier runs)

   S01 still reports static windows and blank runs: a warning by default, a failure only with `--strict-style`. The
   dead-hold rule is no longer a scene rule, so do not shape a scene around it. `hold` declarations cover both static
   and blank runs.

   Cut-jump (S07) does not read the file; it takes `--cuts` or `--auto-cuts`.

| Kind | Max span (frames) | Read by |
| --- | --- | --- |
| `flash`, `pop`, `glitch` | 15 | `flicker-scan`, `stitch-audit` ST04 |
| `cut` | 3 | `flicker-scan`, `stitch-audit` ST04 |
| `hold` | 180 | `screen-gates` S01, `stitch-audit` ST02 |
| `offscreen`, `cutaway` | 180 | `screen-gates` S02 |

Unique covered frames may not exceed 25% of the clip, checked per group (flicker+cut, hold, offscreen+cutaway) and
overall. `toIntendedEvents` applies the same caps as `python/src/render_qa/intended.py`.

## Escapes are for technical gates only

Taste is not a gate, so a taste check (the channel palette) never needs an escape: leave the warning, or change the
look if you disagree with it. Escapes are for technical gates only, and these hide a real problem instead of solving it.
Do not add them, suggest them, or reach for them when a technical check fails:

- guard `allow` entries (especially `id: '*'`) and the `data-edge-exempt`, `data-collision-exempt`,
  `data-floor-exempt` attributes (`data-style-exempt` is never needed: style findings only warn)
- `lint-allow:` comments, `disableLintRules`, `lintPreset: 'off'`, loosening `technical-only` or `strict` (the mascot
  checks cannot be disabled or allowed in any profile; naming them is itself an error)
- `intended-events` for something that is a bug, only to silence it (a flicker, clip or collision is fixed, not declared)

If a deliberate overlap or exemption seems necessary, change the design. If it still seems necessary, stop and
ask the user; it is their decision, not yours. Technical convenience (Step 0) is yours; exemptions are not.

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
2. **Diverge**: offer the user several alternatives (look, mode mix, camera, objects), as many as the beat needs and
   more when asked. Continue from the one they pick.
3. **Build** the chosen idea with the camera, motion and objects the beat asks for (see "Camera and motion" and
   "Direction"). The kit helpers (`parallaxOffset`, `staggerDelay`, `contrastSpotlight`, `toIntendedEvents`) are
   optional tools, not steps of a recipe: reach for one only when the idea needs it. `depthOf` names layers (depth 0 is
   screen space).
4. **Compare**: before handoff, put stills of the new scene next to stills of earlier scenes and compare the camera and motion
   language too. Replace any object, and change any camera or motion pattern, that repeats an earlier scene without a
   reason tied to this beat.
5. **Critique**: run `auditCreativeBrief` (advisory: it WARNs on vague reasons, clutter, irreversible items,
   and intended events the QA caps would reject), then look at stills for entry, peak, hold and exit.
6. **Refine**: cut what does not serve the beat, re-run the audit, then Step 0 QA. Report what is still weak.

Determinism is a gate: no `Math.random`; grain and every other animation are a pure function of the frame. The rest of
the look is your taste. Only a few things are even warned about: camera speed and cursor speed over their `maxSpeed`, (in a channel build)
off-palette colours, text under the size floor (`TextFloorGuard` reports by default), and the S01/S02/S03/S07 QA warnings. Text shadow is free.
Blur, glow, bloom, box and drop shadows, corner radius, shadow offsets and spacing are not checked at all.

## Handoff: reversible surprise

Report each unrequested flourish in 1-2 lines: what, why, how to revert. Revert values: `parallaxOffset` factor `0`;
`contrastSpotlight` with `dimOpacity` `1` and `dimScale` `1`; `staggerDelay` with `totalFrames` `0`; delete the
event from the decision list. Keep brand identity in the consuming repo; keep kit components neutral and object-free.
