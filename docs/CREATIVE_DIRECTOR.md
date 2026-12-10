# Creative Director Architecture

How this repository gets high-craft, surprising, disciplined video visuals without locking every project into one house style, without sliding into generic AI slop, and without asking the user to understand the QA plumbing.

The agent-facing, action-oriented version lives in [skills/creative-director/SKILL.md](../skills/creative-director/SKILL.md) (also at `.claude/skills/creative-director/SKILL.md`, byte-identical, and referenced from the root `AGENTS.md`). This document is the rationale, the rubric, and the reference.

## 1. Why this exists: the slop vs. freedom paradox

- **Hard aesthetic bans** remove obvious cliches but freeze every video inside one look. Any deliberate flash, dramatic hold or layered overlap trips a style rule and gets flattened.
- **Zero creative guidance** defaults an AI to statistical slop: glow and drop-shadow soup, neon gradients, the same pan-parallax-stagger recipe in every scene, text walls with no focal point, flat pacing.

The fix is not a longer ban list. It is separating **technical integrity** (non-negotiable, invisible to the user) from **creative direction** (autonomous, legible, reversible), and giving the agent craft primitives that make disciplined visuals easier to build than slop.

There is one more failure mode, in the other direction: an agent that meets a failing check and "fixes" it by suppressing the check. The skill therefore does two things at once. It makes the technical plumbing automatic (section 3), and it forbids style escapes outright (section 4).

## 2. Three layers

```text
Layer 3  skills/creative-director/SKILL.md   Step 0 plumbing + short creative loop + no-escape rule
Layer 2  modules/remotion-kit/src/creative/  auditCreativeBrief, parallaxOffset, staggerDelay,
                                             contrastSpotlight, toIntendedEvents
Layer 1  technical floor                     kit lint preset (technical-only by default), final-mux,
                                             flicker-scan --intended, screen-gates --intended,
                                             S -> WARN threshold sources (docs/THRESHOLDS.md)
```

Layer 1 catches broken engineering, not taste. Measured or contract limits (`M`) fail hard; style or provisional bounds (`S`) default to `WARN` unless strict mode is requested ([THRESHOLDS.md](THRESHOLDS.md)).

Layer 2 helpers are pure and deterministic. None throws on malformed input; bad values are reported, clamped, or neutralised (NaN and Infinity included).

| Helper | What it really does |
| --- | --- |
| `auditCreativeBrief(brief, { totalFrames? })` | Advisory, PASS or WARN only. Warns on: no focal hierarchy, empty or vague `reason` (under 12 characters or a generic phrase), irreversible items, more than 3 overlapping decisions, and intended events that `toIntendedEvents` would reject (invalid, over the per-kind cap, over the coverage cap when `totalFrames` is given). It does not judge visual quality. |
| `parallaxOffset(camX, camY, depth, factor = 1, zoom = 1)` | Uses the kit depth contract (`layerTransform`). Depth `0` (hud, screen space) returns `{x: 0, y: 0}`. Other depths clamp to 0.2..1.6. Rounds to whole pixels only when the layer scale is exactly 1 (the `snapTranslate` rule). Use `depthOf(layer, motion)` to get a depth from a layer name. |
| `staggerDelay(index, count, totalFrames, curve)` | Whole-frame entrance delay; curves `ease-out`, `beat`, `cascade`. `totalFrames <= 0` turns it off. |
| `contrastSpotlight(isFocused, dimOpacity = 0.35, dimScale = 0.97)` | Focused: `{opacity: 1, scale: 1}`. Others: clamped dim values. `dimOpacity = 1, dimScale = 1` turns it off. |
| `toIntendedEvents(decisions, { totalFrames?, frameOffset? })` | Exports `{ schema, events, rejected, coverageChecked }`. See section 3. |

### API change note

`toIntendedEvents` used to skip invalid decisions silently and return `{ schema, events }`. It now also returns `rejected` (`[{ decision, code, reason }]`) and `coverageChecked`; an intended decision with no `frames`, a vague reason, a bad range, an unknown kind, or a span over the cap is listed there. `auditCreativeBrief` gained an optional second argument and no longer throws on a missing `reason`. `parallaxOffset` gained an optional fifth argument (`zoom`) and now returns zero for depth 0. `contrastSpotlight` gained `dimScale`.

## 3. The "magic": Step 0 the agent does by itself

A user who hands this kit to an AI should not need to know about presets, guard allow lists, intended-event files or QA flags. The skill makes the agent do the following without asking:

1. **Keep the preset.** The kit default is `technical-only`. If the project selects `strict` or a channel profile the agent follows it. It may tighten, never loosen.
2. **Declare deliberate events** through `toIntendedEvents` into `intended-events.json`, and treat a non-empty `rejected` list as a defect to fix.
3. **Run the gates with the right flags**: `flicker-scan --intended` and `screen-gates --intended`. Only these two read the file.

Event kinds and caps (mirrors `python/src/render_qa/intended.py`; the kit constants `INTENDED_MAX_FRAMES` and `INTENDED_MAX_COVERAGE_RATIO` are tagged `threshold-source: S` and checked against the Python source by a test):

| Kind | Max span (frames) | Consumed by |
| --- | --- | --- |
| `flash`, `pop`, `glitch` | 15 | `flicker-scan` |
| `cut` | 3 | `flicker-scan` (classified as a source cut) |
| `hold` | 180 | `screen-gates` S01 |
| `offscreen`, `cutaway` | 180 | `screen-gates` S02 |

Unique covered frames may not exceed 25% of the clip, checked per group (flicker+cut, hold, offscreen+cutaway) and overall, exactly as the Python gates do. Pass `totalFrames` to have the kit apply this check at export time; without it the check only happens later in Python. The cut-jump gate (S07) is not driven by this file; it uses `--cuts` or `--auto-cuts`.

Keep ranges tight and reasons concrete so frames outside the declared window are still caught.

## 4. Escapes are for technical gates only

Taste is not a gate: the one taste check left (the channel palette, in a channel build) only warns and never needs an escape. Escapes are for technical gates only. Technical convenience is the agent's; exemptions are not. The skill lists these as things never to add, suggest, or use to make a failing technical check pass:

- guard `allow` entries (above all `id: '*'`) and the `data-edge-exempt`, `data-collision-exempt`, `data-floor-exempt` attributes (`data-style-exempt` is never needed: style findings only warn)
- `lint-allow:` comments, `disableLintRules`, `lintPreset: 'off'`, or any loosening of the active preset
- declaring a bug in `intended-events.json` to silence it

| Situation | Action |
| --- | --- |
| Text clip, overflow, unintended collision, edge breach | Fix the layout. Never exempt it. |
| Deliberate overlap or exemption that seems needed | Redesign. If it still seems needed, stop and ask the user. |
| Unintended flicker, render glitch, frozen stream | Fix the render or timeline. Never declare it. |
| Intentional flash, cut, hold, offscreen beat tied to the story | Declare it with `toIntendedEvents` and run the gates with `--intended`. |

Declaring an intended event is not a style exemption. It is bounded (caps above), needs a reason, and still lets the gates catch everything outside the window.

## 5. Anti-slop rubric

Use it while critiquing a scene. A slop signal without a defensible narrative reason gets replaced.

| Slop signal | Why it fails | Craft alternative |
| --- | --- | --- |
| Purposeless glow or blur (neon halos, heavy shadows, frosted glass) | Muddy edges, low contrast, default-template look | Tonal contrast, clean type, `parallaxOffset` depth, `contrastSpotlight` dimming |
| The same camera and motion recipe every scene (pan, parallax, staggered entrance; bounce on everything) | Fatigue; nothing feels designed for its beat | Design the camera from the subject (push, pull, reveal by move, cut); spring, overshoot and motion blur are allowed, spend them where the beat needs them |
| Crowded layout with no focal hierarchy | The viewer cannot tell where to look within 2-3 seconds | One anchor per beat, scannable copy, negative space |
| Robotic uniform staggers | Mechanical, ignores reading weight | `staggerDelay` with eased or beat cadence |
| Undeclared flashes or holds | Indistinguishable from render glitches | Declare them with `toIntendedEvents` |

Fast critique questions: Can you point to the single anchor in each beat? If you delete a glow or secondary animation, is the story clearer? Is there rhythm between arrival, hold and transition? Does every unusual flash or hold have both a narrative reason and a machine-readable declaration?

The loop (Understand, Diverge, Build, Compare, Critique, Refine) is in the skill. The exit check of each step: you can name the one thing the viewer must take away; one concept chosen and the rest discarded; every curve, layer and hold maps to a narrative job; every decorative element audited for clarity; stills compared with earlier scenes; a clean technical floor plus a reversible-surprise summary.

## 6. Objects are invented, not imported

Since 2026-12-09 the kit has no ready-made object components. Design agents kept rebuilding the same on-screen objects because the kit offered them; the result was scenes that looked alike. The kit is plumbing only (camera, world layers, motion, theme, guards, type measuring, backdrop, the macOS cursor). Each object is designed for the beat from the video's own subject and lives in the scene's own folder. A scene never imports from another scene's folder, and a removed kit object is never rebuilt by copying old code. In the loop, a Compare step puts stills of the new scene next to earlier scenes before handoff; an object that repeats an earlier scene's object type is replaced unless the beat needs it.

## 7. Camera and motion are designed too

Since 2026-12-09 the kit no longer limits camera and motion language: any zoom (push-in, pull-out, punch zoom) and any easing, including spring, bounce, overshoot and motion blur, are allowed, and a scene may define its own named curves (`tokens.curves`) and durations. The motion tokens are defaults, not a cage. What stays: text above the size floor after the zoom (reported by `TextFloorGuard`), the camera speed warning (zoom counts toward the speed) and determinism (no `Math.random`; grain and every other animation must be a pure function of the frame, so animated grain is allowed when it is frame-deterministic). Glow, bloom, blur, soft and drop shadows, corner radius and spacing are not banned and not checked; text shadow is free too (your call per scene; a shadow never replaces contrast, and the kit does not check contrast, so the agent checks it itself), and only off-palette colours (in a channel build) warn. The camera and cursor speed warnings stay. The Compare step also compares camera and motion language with earlier scenes.

## 8. Reversible surprise contract

Every unrequested flourish must be reported in 1-2 lines (what, why, how to revert), carry a non-empty narrative reason ("looks nicer" is not one), and be isolated in a parameter, token or event entry so it reverts in one small edit.

Revert values: `parallaxOffset` factor `0`; `contrastSpotlight` with `dimOpacity` `1` and `dimScale` `1` (never `0`, which hides the elements); `staggerDelay` with `totalFrames` `0`; remove the decision from the event list.

Example handoff:

```text
Creative flourish:
- Added a 2.5D depth split (parallaxOffset) and an 18-frame hold on the climax chart so the viewer can read
  the inflection point before the callout.
- Declared the hold through toIntendedEvents (kind hold) for screen-gates --intended.
- Revert: parallax factor 0 and delete the hold decision.
```

## 9. Direction: why the skill is written this way

The skill's Direction section follows decisions of the owner. Two target feels exist because the channel needs both: a brisk, clear explainer (key term grows, the idea climbs step by step, a new diagram step every few seconds) and evidence-led analysis (the source on screen, read through emphasis and zoom, a small concept chip, measured pace). Per scene the agent picks one, mixes them, or uses both; never another channel's identity. The agent offers alternatives (look, mode mix, camera, objects) and the user chooses, because taste is the user's call and one unrequested guess wastes a render. 3D is decided with the user: the agent proposes more than ten alternatives (when it appears, how much, how it looks) instead of settling it alone. The cursor is free: the agent decides how it is used, with no fixed choreography. Self-critique is ruthless: the agent reports what is weak and never gives an optimistic summary, since an optimistic summary hides exactly what the user needs to judge.

## Related

- [THRESHOLDS.md](THRESHOLDS.md): `M` vs `S` classification and the `S -> WARN` policy.
- [REMOTION_RENDER_RULES.md](REMOTION_RENDER_RULES.md): Remotion rendering and determinism rules.
- [GATE_RESULT.md](GATE_RESULT.md): QA gate output contract.
- [../modules/remotion-kit/README.md](../modules/remotion-kit/README.md): kit presets, lint and guards.
