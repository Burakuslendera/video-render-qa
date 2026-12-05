/** Parses #rgb, #rrggbb, rgb() and rgba(). Returns [r,g,b] in 0..255 or null. */
export function parseColor(input: string): [number, number, number] | null {
  const s = input.trim();
  let m = /^#([0-9a-f]{3})$/i.exec(s);
  if (m) return [...m[1]].map((c) => parseInt(c + c, 16)) as [number, number, number];
  m = /^#([0-9a-f]{6})(?:[0-9a-f]{2})?$/i.exec(s);
  if (m) return [0, 2, 4].map((i) => parseInt(m![1].slice(i, i + 2), 16)) as [number, number, number];
  m = /^rgba?\(\s*(\d+(?:\.\d+)?)\s*[, ]\s*(\d+(?:\.\d+)?)\s*[, ]\s*(\d+(?:\.\d+)?)/i.exec(s);
  if (m) return [Number(m[1]), Number(m[2]), Number(m[3])];
  return null;
}

export function hexToRgb(hex: string): [number, number, number] {
  const rgb = parseColor(hex);
  if (!rgb) throw new Error(`color: cannot parse "${hex}"`);
  return rgb;
}

export const rgbaOf = (color: string, a: number): string => {
  const [r, g, b] = hexToRgb(color);
  return `rgba(${r},${g},${b},${a})`;
};

const lin = (c: number) => {
  const v = c / 255;
  return v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4;
};
/** WCAG relative luminance. */
export function luminance(color: string): number {
  const [r, g, b] = hexToRgb(color);
  return 0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b);
}
/** WCAG contrast ratio, 1..21. */
export function contrastRatio(a: string, b: string): number {
  const la = luminance(a);
  const lb = luminance(b);
  return (Math.max(la, lb) + 0.05) / (Math.min(la, lb) + 0.05);
}

/** Picks whichever of `dark` / `light` reads better on `fill` (higher WCAG contrast ratio). */
export function contrastText(fill: string, dark: string, light: string): string {
  return contrastRatio(fill, dark) >= contrastRatio(fill, light) ? dark : light;
}
