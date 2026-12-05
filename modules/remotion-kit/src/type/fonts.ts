import { useEffect, useState } from 'react';
import { cancelRender, continueRender, delayRender } from 'remotion';

/** The part of a FontFace the coverage check reads. */
export interface FaceInfo {
  family: string;
  status: string;
  unicodeRange: string;
  weight: string;
}

/** Parses a CSS `unicode-range` value (`U+0000-00FF, U+0131, U+01??`) to inclusive code point ranges. */
export function parseUnicodeRange(range: string): Array<[number, number]> {
  const out: Array<[number, number]> = [];
  for (const part of range.split(',')) {
    const m = /^\s*U\+([0-9a-f?]+)(?:-([0-9a-f]+))?\s*$/i.exec(part);
    if (!m) continue;
    if (m[1].includes('?')) out.push([parseInt(m[1].replace(/\?/g, '0'), 16), parseInt(m[1].replace(/\?/g, 'F'), 16)]);
    else if (m[2]) out.push([parseInt(m[1], 16), parseInt(m[2], 16)]);
    else out.push([parseInt(m[1], 16), parseInt(m[1], 16)]);
  }
  return out;
}

const unquote = (family: string) => family.trim().replace(/^["']|["']$/g, '');

function weightMatches(faceWeight: string, want: string): boolean {
  const w = Number(want);
  const nums = faceWeight.split(/\s+/).map(Number).filter((n) => !Number.isNaN(n));
  if (nums.length === 0 || Number.isNaN(w)) return faceWeight === want || faceWeight === 'normal' && want === '400' || faceWeight === 'bold' && want === '700';
  return nums.length === 1 ? nums[0] === w : w >= nums[0] && w <= nums[1];
}

/**
 * Code points of `required` that no LOADED face of `family` at `weight` covers through its unicode-range (X9).
 * A face without a unicode-range covers everything. `document.fonts.check` cannot tell: it answers true for a
 * face that is loaded even when the glyph falls back to another font, so the ranges are compared instead.
 */
export function missingCodePoints(faces: FaceInfo[], family: string, weight: string, required: number[]): number[] {
  const fam = unquote(family);
  const ranges = faces
    .filter((f) => unquote(f.family) === fam && f.status === 'loaded' && weightMatches(f.weight, weight))
    .map((f) => (f.unicodeRange && f.unicodeRange.trim() ? parseUnicodeRange(f.unicodeRange) : [[0, 0x10ffff] as [number, number]]));
  return required.filter((cp) => !ranges.some((rs) => rs.some(([a, b]) => cp >= a && cp <= b)));
}

export const codePointsOf = (chars: string): number[] => [...new Set(Array.from(chars).map((c) => c.codePointAt(0)!))];
const hex = (cp: number) => `U+${cp.toString(16).toUpperCase().padStart(4, '0')}`;

export interface UseFontsOptions {
  /** Characters every listed face must cover (e.g. the locale's required glyph list). Empty = no coverage check. */
  requiredChars?: string;
}

/**
 * Holds the render until the listed faces are loaded (`delayRender`) and then checks that they cover
 * `requiredChars` (X9, F4): a subset without the locale's glyphs would silently render them in a fallback
 * font. A gap fails the render with the family, weight and missing code points. `families` maps a family to its
 * weights, e.g. `{ 'My Mono': ['400', '700'] }`. Returns true once loaded. Call once per composition.
 */
export function useFonts(families: Record<string, string[]>, options: UseFontsOptions = {}): boolean {
  const [ready, setReady] = useState(false);
  const required = options.requiredChars ?? '';
  const key = JSON.stringify(families);
  useEffect(() => {
    const handle = delayRender('fonts');
    const cps = codePointsOf(required);
    const sample = required || ' ';
    const jobs = Object.entries(families).flatMap(([fam, weights]) => weights.map((w) => document.fonts.load(`${w} 32px "${fam}"`, sample)));
    Promise.all(jobs)
      .then(() => document.fonts.ready)
      .then(() => {
        if (cps.length === 0) return;
        const faces: FaceInfo[] = Array.from(document.fonts as unknown as Iterable<FontFace>).map((f) => ({ family: f.family, status: f.status, unicodeRange: f.unicodeRange, weight: f.weight }));
        const gaps: string[] = [];
        for (const [fam, weights] of Object.entries(families)) {
          for (const w of weights) {
            const miss = missingCodePoints(faces, fam, w, cps);
            if (miss.length) gaps.push(`${fam} ${w}: ${miss.map(hex).join(' ')}`);
          }
        }
        if (gaps.length) throw new Error(`useFonts: faces do not cover the required glyphs (they would render in a fallback font): ${gaps.join('; ')}`);
      })
      .then(
        () => {
          setReady(true);
          continueRender(handle);
        },
        (e: unknown) => cancelRender(e instanceof Error ? e : new Error(String(e))),
      );
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key, required]);
  return ready;
}
