# os-pointer: provenance

| File | What it is | Origin |
|---|---|---|
| `hands.ts` | three hand pointers (point, grab, open) as SVG path data | traced by script from a screenshot sheet of an operating system's pointer set; units are px at scale 1, hotspot at the centroid of the hand's interior |
| `arrow.ts` | the arrow pointer outline | measured from a screen recording of an operating system's pointer |

Status: third party design artwork, not original to this repository. It is kept in this isolated folder on purpose.

- **Licence:** not reviewed. Do not publish or distribute this folder outside the private repository until the licence
  question is answered (tracked as the public release review item KNOWN-E7).
- **Swappable:** nothing else imports these files except `src/cursor/`. The `Cursor` takes a shape registry
  (`shapes`) and a hand set (`hands`) as props, so a replacement set (own artwork or a licensed one) is a props change.
  Delete the folder and the built-in neutral arrow remains.
- **Colours:** the artwork carries geometry only. Fill, outline and shade colours come from the theme (`cursor.handFill`,
  `cursor.handStroke`, `cursor.handShade`).
