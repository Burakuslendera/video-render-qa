/**
 * The one snap rule shared by World layers and the 2.5D stage eye (K-E5, A1).
 * Whole-pixel translation keeps text and lines crisp at scale 1. At any other scale the layer is
 * resampled anyway, and rounding the translation while the scale changes every frame adds a +-0.5 px
 * sawtooth to the motion; so the translation is only rounded when the scale is exactly 1.
 */
export function snapTranslate(tx: number, ty: number, scale: number): { tx: number; ty: number } {
  if (scale !== 1) return { tx, ty };
  return { tx: Math.round(tx), ty: Math.round(ty) };
}
