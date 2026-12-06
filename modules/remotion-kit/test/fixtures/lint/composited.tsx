// #137 lint fixture: lines 4-6 must hit will-change-transform, lines 8-11 transform-3d, the rest is clean.
export const tx = 3, ty = 4;
export const styles = [
  { willChange: 'transform' },
  { 'will-change': 'opacity, transform' },
  `.layer { will-change: transform; }`,
  { willChange: 'opacity' },
  { transform: `translate3d(${tx}px, ${ty}px, 0) scale(1)` },
  { transform: 'translateZ(0)' },
  { transform: 'perspective(100px) rotate3d(0, 0, 1, 2deg)' },
  { transform: 'matrix3d(1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1)' },
  { transform: `translate(${tx}px, ${ty}px) scale(1)` },
];
