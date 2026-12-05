/** clip-path polygon with the top-right corner cut at 45 degrees; undefined for c <= 0. */
export const chamferPolygon = (c: number): string | undefined =>
  c > 0 ? `polygon(0 0, calc(100% - ${c}px) 0, 100% ${c}px, 100% 100%, 0 100%)` : undefined;
