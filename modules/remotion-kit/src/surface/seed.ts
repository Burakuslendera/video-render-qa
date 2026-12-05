/** Seeded PRNG and 1-D periodic value noise. Everything in surface/ is a pure function of its seed (no Math.random: frame determinism). */
export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export const hash = (s: string): number => {
  let h = 2166136261;
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return h >>> 0;
};

/** periodic smooth noise on [0,1) with `n` lattice cells, value in [-1,1] */
export function periodicNoise(seed: number, n: number): (u: number) => number {
  const r = mulberry32(seed);
  const v = Array.from({ length: n }, () => r() * 2 - 1);
  return (u: number) => {
    const x = ((((u % 1) + 1) % 1) * n);
    const i = Math.floor(x);
    const f = x - i;
    const s = f * f * (3 - 2 * f);
    return v[i % n] * (1 - s) + v[(i + 1) % n] * s;
  };
}
