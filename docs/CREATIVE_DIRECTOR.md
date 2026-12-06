# Creative Director Architecture

This document defines how this repository produces high-craft, surprising, and disciplined video visuals without locking every project into a single house style or sliding into generic AI slop.

## 1. Why This Exists: The Slop vs. Freedom Paradox

Automated video pipelines fail at both extremes:

- **Hard aesthetic bans** eliminate obvious visual cliches, but they freeze every video inside one rigid look. Any deliberate flash, dramatic hold, bold color contrast, or layered overlap trips a style rule and gets flattened.
- **Zero creative guidance** defaults AI agents to statistical AI slop: purposeless glow and drop-shadow soup, neon-purple gradients, generic spring bounce on every card, dense text walls with no focal hierarchy, and flat pacing with zero visual contrast.

Neither extreme scales across different topics, tones, or forked repositories. A technical explainer, a fast-cut product reveal, and a moody data story should not share one frozen template, yet none of them should look like an unedited default prompt output.

The fix is not a longer list of banned styles. The fix is separating **technical integrity** (non-negotiable, invisible) from **creative direction** (autonomous, legible, and reversible), backed by craft primitives that make disciplined visuals easier to build than slop.

## 2. Three-Layer Architecture

```text
+-------------------------------------------------------------------+
| Layer 3: Portable Creative Director Loop                          |
|   skills/creative-director/SKILL.md                               |
|   Autonomous 5-step loop (Understand -> Diverge -> Build ->       |
|   Critique -> Refine) + Reversible Surprise Contract              |
+-------------------------------------------------------------------+
| Layer 2: High-Craft 2D/2.5D Primitives + Anti-Slop Critic         |
|   modules/remotion-kit/src/creative/                              |
|   auditCreativeBrief, parallaxOffset, staggerDelay,               |
|   contrastSpotlight, toIntendedEvents                             |
+-------------------------------------------------------------------+
| Layer 1: Invisible Technical Floor                                |
|   technical-only lint preset, final-mux,                          |
|   flicker-scan --intended, screen-gates --intended,               |
|   S -> WARN threshold sources (docs/THRESHOLDS.md)                |
+-------------------------------------------------------------------+
```

### Layer 1: Invisible Technical Floor

Layer 1 catches broken engineering, not creative taste. It stays out of the way of deliberate visual choices while blocking real delivery defects:

- **`technical-only` lint preset:** Blocks real defects (broken imports, unsafe patterns, runtime hazards) without dictating aesthetic style.
- **`final-mux`:** Enforces audio/video container integrity, sync, and delivery specs on the final render.
- **`flicker-scan --intended` and `screen-gates --intended`:** Detect accidental strobing, frozen frames, and screen defects while honoring declared creative events (`intended-events/1`).
- **`S -> WARN` threshold sources:** As defined in `docs/THRESHOLDS.md`, measured physical/contract limits (`M`) fail hard, while style or provisional bounds (`S`) default to `WARN` unless strict mode is explicitly requested.

### Layer 2: High-Craft 2D/2.5D Primitives + Anti-Slop Critic

Located in `modules/remotion-kit` (`creative/`), Layer 2 gives scenes deterministic, composable craft helpers so high-craft composition is cheaper than improvising ad-hoc effects:

| Helper | Role |
| --- | --- |
| `auditCreativeBrief` | Checks a scene brief before or during build for missing narrative intent, undeclared flourishes, or anti-slop red flags. |
| `parallaxOffset` | Computes deterministic 2.5D depth offsets across foreground, midground, and background layers from camera progress. |
| `staggerDelay` | Produces weighted, rhythm-aware entrance delays instead of flat robotic intervals. |
| `contrastSpotlight` | Guides viewer focus by dimming and receding supporting elements while elevating the active anchor. |
| `toIntendedEvents` | Serializes declared flashes, dramatic holds, and intentional transitions into `intended-events/1` JSON for Layer 1 gates. |

### Layer 3: Portable Creative Director Loop

`skills/creative-director/SKILL.md` packages the creative workflow into a portable skill. Anyone who forks this repository gets surprising, disciplined visual direction out of the box -- without having to prompt "be creative" or hand-hold every transition.

## 3. The 5-Step Autonomous Loop

```text
[1. Understand] -> [2. Diverge] -> [3. Build with Intent]
                                            |
                                            v
                    [5. Refine] <--- [4. Visual Critique]
                         |                  ^
                         +-- slop found? ---+
```

Every visual task runs through five explicit steps before handoff. Each step has a concrete output and exit check:

1. **Understand**
   - Extract the core message, audience, beat timing, and hard constraints (aspect ratio, duration, audio cues, brand or technical limits).
   - Exit check: You can name the single thing the viewer must feel or understand in each beat before choosing any layout.
2. **Diverge**
   - Propose 1-2 unexpected, disciplined visual ideas that serve the message (for example: a 2.5D depth reveal, a stark typographic contrast cut, or a spotlighted diagram beat) instead of settling for the first generic card stack.
   - Exit check: Pick one coherent visual concept and discard competing gimmicks.
3. **Build with Intent**
   - Implement the chosen direction using Layer 2 primitives (`parallaxOffset`, `staggerDelay`, `contrastSpotlight`, `toIntendedEvents`).
   - Exit check: Every motion curve, depth layer, color contrast, and hold maps to a stated narrative job.
4. **Visual Critique**
   - Run the Anti-Slop Rubric (Section 4) and `auditCreativeBrief` against the scene.
   - Exit check: Every decorative element, animation, and layout density choice is audited for clarity and focal hierarchy.
5. **Refine**
   - Strip elements that fail critique, tighten beat pacing, declare intentional flashes/holds/overlaps, and verify against Layer 1 technical gates (`technical-only`, `flicker-scan --intended`, `screen-gates --intended`, `final-mux`).
   - Exit check: Clean technical floor pass plus a concise Reversible Surprise summary.

## 4. Anti-Slop Rubric (Concrete Signals vs. Craft Alternatives)

Use this rubric during Step 4 (Visual Critique). If a slop signal appears without a defensible narrative reason, replace it before shipping.

| Slop Signal | Why It Fails | Craft Alternative |
| --- | --- | --- |
| **Purposeless glow / blur** (neon halos, heavy drop shadows, frosted glass everywhere) | Muddy edges, low contrast, looks like a default template. | Create separation through tonal contrast, clean typography, `parallaxOffset` depth, or `contrastSpotlight` dimming. |
| **Bounce-on-everything** (generic spring overshoot on every card, badge, and label) | Visual fatigue; nothing feels important when everything bounces. | Reserve overshoot for one focal arrival per beat; use damped, weighted easing for secondary elements. |
| **Crowded layouts with no focal hierarchy** (text walls, equal-weight tiles, competing callouts) | Viewer cannot tell where to look first within a 2-3 second beat. | Pick one primary anchor per beat, cut copy to scannable phrases, use negative space and `contrastSpotlight`. |
| **Robotic uniform staggers** (identical fixed frame offset on every list item) | Feels mechanical and ignores reading weight or musical pacing. | Use `staggerDelay` with weighted or eased cadence aligned to narration beats and reading order. |
| **Undeclared flashes / holds** (unexplained strobe cuts, sudden freezes, accidental overlaps) | Indistinguishable from render glitches; breaks QA trust. | Declare deliberate flashes and holds via `toIntendedEvents` (`intended-events/1`) and intentional overlaps via guard `allow` / `data-*-exempt`. |

### Fast Critique Checklist

Before treating a scene as done, answer four questions:

- **Focal point:** Can you point to the single primary anchor in every beat?
- **Subtraction test:** If you delete a glow, gradient, or secondary animation, does the story get clearer? If yes, delete it.
- **Pacing contrast:** Is there a clear rhythm between arrival, reading hold, and transition rather than constant uniform motion?
- **Gate honesty:** Does every unusual flash, hold, or overlap have both a narrative reason and a machine-readable declaration?

## 5. Reversible Surprise Contract

Autonomous creativity only works when the owner stays in control. Every unrequested creative flourish must satisfy four rules:

1. **1-2 line summary:** Report each unrequested flourish in 1-2 concise lines at handoff so the owner sees what was added without hunting through diffs.
2. **Non-empty narrative reason:** State why the flourish serves the story or beat (for example: "2-frame contrast flash marks the metric inflection point"). "Looks nicer" or "adds polish" is not a valid reason.
3. **Explicit QA declaration:** Any unusual flash, dramatic hold, or deliberate layout overlap must be declared through:
   - `intended-events/1` JSON (produced by `toIntendedEvents` and passed to `flicker-scan --intended` and `screen-gates --intended`), or
   - explicit guard opt-outs (`allow` props or `data-*-exempt` attributes on the specific element).
4. **Clean reversibility:** Keep flourishes isolated in clear parameters, tokens, or event declarations so the owner can tone down or revert any surprise in one small edit without breaking layout structure or disabling Layer 1 gates.

### When to Declare vs. When to Fix

Never use `intended-events/1` or guard exemptions to silence an accidental bug. Declare an exception only when the visual effect is intentional and tied to a beat:

| Situation | Action |
| --- | --- |
| Accidental text clip, broken overflow, or unintended element collision | **Fix the layout.** Do not add `allow` or `data-*-exempt`. |
| Deliberate layered badge, editorial overlap, or depth-stacked graphic | **Declare** via guard `allow` or `data-*-exempt` with a narrative note. |
| Unintended frame flicker, render glitch, or frozen video stream | **Fix the render or timeline.** Do not mask it in `intended-events/1`. |
| Intentional contrast flash, impact beat, or reading hold | **Declare** via `toIntendedEvents` (`intended-events/1`) and pass `--intended` to QA gates. |

### Declaration and Verification Flow

```text
Scene creative brief -> auditCreativeBrief(...) -> pass/fix slop findings
Declared flashes/holds -> toIntendedEvents(...) -> intended-events.json
QA verification -> flicker-scan --intended intended-events.json
                -> screen-gates --intended intended-events.json
Deliberate overlaps -> guard `allow` prop or `data-*-exempt` attribute
```

### Example Handoff Entry

```text
Creative flourish:
- Added a 2.5D depth split (`parallaxOffset`) and 18-frame hold on the climax
  chart to give the viewer time to read the inflection point before the callout.
- Declared hold in `intended-events/1` via `toIntendedEvents` for
  `screen-gates --intended`.
- Revert: set parallax factor to `0` and remove the hold event entry.
```

## Related Docs

- `docs/THRESHOLDS.md` -- `M` vs `S` threshold classification and `S -> WARN` policy.
- `docs/REMOTION_RENDER_RULES.md` -- Remotion rendering and determinism rules.
- `docs/GATE_RESULT.md` -- QA gate output contract.
- `skills/creative-director/SKILL.md` -- Portable Creative Director skill workflow.
