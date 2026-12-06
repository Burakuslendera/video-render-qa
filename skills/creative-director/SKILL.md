---
name: creative-director
description: Guide AI agents producing 2D/2.5D video scenes in video-render-qa to avoid AI slop while proactively proposing disciplined, unexpected creative flourishes.
---

# Creative Director Skill

Use this skill when designing, building, or reviewing 2D/2.5D video scenes in `video-render-qa`
(especially with `@video-render-qa/remotion-kit`). Your goal is to produce deliberate, memorable
visual storytelling without generic AI slop (uniform timing, cluttered palettes, gratuitous
glow/blur/bounce, or flat visual hierarchy).

## 5-Step Creative Loop

Run this loop for every scene or sequence:

1. **Understand**
   - Extract the narrative beat, viewer takeaway, target resolution/FPS, and active `NotebookTheme`
     and motion tokens.
   - Identify the single primary subject of the shot and the text or data that must stay readable
     during holds and camera moves.
   - Confirm technical constraints up front: serial determinism (`concurrency: 1`), active lint
     preset (`technical-only` vs `strict`), and required per-frame guards.

2. **Diverge (1-2 Unexpected Ideas)**
   - Before writing scene code, propose 1-2 disciplined, unexpected creative flourishes that
     reinforce the story beat.
   - Favor structural craft over visual noise: a measured 2.5D depth shift, a rhythmic reveal
     cadence, a contrast spotlight that guides the eye, or a deliberate visual callback.
   - Reject flourishes that add clutter, violate theme restraint, or fight typography legibility.

3. **Build with `remotion-kit` Craft Helpers**
   - Reach for kit helpers before writing ad-hoc inline math:
     - `parallaxOffset`: deterministic 2.5D layer offsets from camera displacement and depth factors.
     - `staggerDelay`: rhythmic, non-uniform entrance cadence for grouped elements.
     - `contrastSpotlight`: focus/recede weights so the primary subject leads while supporting
       elements step back cleanly.
     - `toIntendedEvents`: emit an `intended-events/1` declaration for any deliberate flash, pop,
       glitch, hold, or offscreen beat.
   - Compose with existing kit primitives (`createMotion`, `compilePath`, `NotebookGrid`,
     `Highlighter`, `InkRoute`, `Stage`, and layout/style guards).

4. **Self-Critique (`auditCreativeBrief` + Visual Inspection)**
   - Run `auditCreativeBrief` on the scene brief and creative parameters to catch structural slop
     signals before rendering.
   - Inspect rendered stills at key beats: entry, peak action, steady hold, and transition/exit.
   - Confirm per-frame guards (`OverflowGuard`, `CollisionGuard`, `TextFloorGuard`, `DataGuard`,
     `EdgeGuard`, `RouteGuard`, `StyleGuard`) pass with no unintended exemptions.

5. **Refine**
   - Tighten holds that drag and separate transitions that crowd each other.
   - Remove any effect that does not serve the beat or fails the anti-slop checklist.
   - Re-run `auditCreativeBrief` and re-inspect modified frames before handing off.

## Anti-Slop Checklist

Verify every item before considering a scene ready:

- [ ] **Focal hierarchy**: One clear primary subject per beat; supporting elements recede via
      scale, placement, or `contrastSpotlight` rather than competing at equal visual weight.
- [ ] **Rhythmic stagger**: Multi-element groups enter with intentional cadence (`staggerDelay`)
      instead of simultaneous pops or robotic uniform grids.
- [ ] **Restrained palette**: Colors come from the active `NotebookTheme` mode with controlled
      accents; no competing highlights, rainbow gradients, or arbitrary hex overrides.
- [ ] **Justified blur, shadow, and spring**: Default to crisp, overshoot-free motion and flat or
      paper depth. Introduce blur, drop-shadow, or spring/overshoot only when narratively
      justified, explicitly permitted by the active lint preset or exemption, and visually checked.
- [ ] **`intended-events/1` declaration**: Every deliberate flash, pop, glitch, extended hold, or
      offscreen transition is declared via `toIntendedEvents` so QA gates (`flicker-scan`,
      `cut-jump`, `EdgeGuard`) separate intentional craft from accidental defects.
- [ ] **Determinism and legibility**: No `Math.random`, no animated grain, no CSS `text-transform`
      case hacks, and all rendered copy stays above the `TextFloorGuard` floor.

## Declaring Intentional Events (`intended-events/1`)

When a creative flourish triggers a signal that QA checks normally flag as a defect, declare it
explicitly with `toIntendedEvents` instead of disabling QA gates globally:

| Event kind | When to declare | Typical QA gate affected |
| --- | --- | --- |
| `flash` | Deliberate exposure/accent pulse on a beat | `flicker-scan` |
| `pop` | Intentional hard snap or abrupt scale/opacity hit | `flicker-scan`, `cut-jump` |
| `glitch` | Stylized frame-level disruption with explicit range | `flicker-scan`, `frame-diff` |
| `hold` | Extended static beat for reading or dramatic pause | `frame-diff`, pacing audit |
| `offscreen` | Intentional bleed or camera exit outside safe area | `EdgeGuard` |

Keep each declared range tight (exact start and end frames plus a concise reason) so accidental
regressed frames outside that window are still caught.

## Reversible Surprise Rule

Proactive creativity must always leave the user in control:

- Keep every creative flourish modular and easy to revert (isolated props/tokens, theme-safe
  defaults, zero destructive rewrites of user copy or narrative structure).
- Summarize any proactive creative addition in **1-2 lines** in your handoff: state what you added,
  why it serves the beat, and how to tone it down or turn it off.
- Example: *"Added a 3-frame `staggerDelay` cascade and a subtle `contrastSpotlight` dim on
  supporting cards to anchor the opening metric; set stagger and dim to `0` to revert."*

## Working Norms

- Keep project identity (brand colors, custom copy, measured studio motion tokens) in the
  consuming repository; keep kit components neutral and prop-driven.
- Prefer small, testable scene adjustments over speculative full rewrites.
- See `docs/CREATIVE_DIRECTOR.md` for full craft standards, anti-slop rationale, and schema
  details.
