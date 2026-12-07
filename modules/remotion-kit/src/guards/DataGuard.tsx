import React from 'react';
import { effOpacity } from './dom.js';
import { printedNumber } from './geom.js';
import { useFrameGuard, type GuardMode, type Violation } from './runtime.js';

/**
 * Data-consistency assert, per frame. It reads only the DOM (printed text and applied geometry), not component
 * state, so a bug in a component cannot hide from it. Numbers may be printed with a decimal comma or point.
 *  1. balance: for every `[data-bal-state=id]` (attributes `data-k`, `data-max`, `data-theta`), theta must equal
 *     clamp(k x (sum of visible left readings - sum of visible right readings)) within the rounding tolerance.
 *     Readings are `[data-bal=id][data-num]` with `data-side` l or r; a reading is visible at opacity >= 0.05.
 *  2. sum chip `[data-sum=id]`: when visible, every right reading is visible and final (`data-final`) and the
 *     printed sum equals the printed parts.
 *  3. column `[data-col-label]`: when visible, its printed value equals the drawn fraction (`data-frac`) within 0.005;
 *     `[data-col-total]`: when visible, every label is visible and the printed total equals the printed labels.
 */
const vis = (el: Element) => effOpacity(el) >= 0.05;
const A = (el: Element, n: string) => el.getAttribute(n);
const FIX_BAL = 'the drawn beam must agree with legible printed readings; derive data-theta and the readings from the same numbers (theta = clamp(k x (left - right)))';
const FIX_SUM = 'the sum chip must appear only after every reading is visible and final, and must equal the printed parts; reveal it later or fix the parts';
const FIX_COL = 'a printed column value must match the drawn segment fraction and the total must equal the printed labels; derive both from the same data';

export function checkData(root: ParentNode = document): Violation[] {
  const bad: Violation[] = [];
  root.querySelectorAll<HTMLElement>('[data-bal-state]').forEach((st) => {
    const id = A(st, 'data-bal-state')!;
    const k = parseFloat(A(st, 'data-k')!);
    const mx = parseFloat(A(st, 'data-max')!);
    const th = parseFloat(A(st, 'data-theta')!);
    const chips = Array.from(root.querySelectorAll<HTMLElement>(`[data-bal="${id}"][data-num]`));
    let net = 0;
    let n = 0;
    for (const c of chips) {
      if (!vis(c)) continue;
      const v = printedNumber(c.textContent);
      n++;
      if (Number.isNaN(v)) {
        bad.push({ msg: `bal ${id}: chip ${A(c, 'data-num')} unreadable "${c.textContent}"`, id, kind: 'balance', fix: FIX_BAL });
        continue;
      }
      net += A(c, 'data-side') === 'l' ? v : -v;
    }
    const exp = Math.max(-mx, Math.min(mx, k * net));
    if (Math.abs(exp - th) > k * 0.005 * Math.max(1, n) + 0.05) bad.push({ msg: `bal ${id}: beam ${th.toFixed(2)} deg but visible readings give ${exp.toFixed(2)} deg (net ${net.toFixed(2)})`, id, kind: 'balance', fix: FIX_BAL });
    root.querySelectorAll<HTMLElement>(`[data-sum="${id}"]`).forEach((sc) => {
      if (!vis(sc)) return;
      const right = chips.filter((c) => A(c, 'data-side') === 'r');
      let sum = 0;
      for (const c of right) {
        if (!vis(c)) {
          bad.push({ msg: `bal ${id}: sum shown while reading ${A(c, 'data-num')} is hidden`, id, kind: 'sum', fix: FIX_SUM });
          continue;
        }
        const v = printedNumber(c.textContent);
        const fin = printedNumber(A(c, 'data-final'));
        if (Math.abs(v - fin) > 1e-6) bad.push({ msg: `bal ${id}: sum shown while ${A(c, 'data-num')} reads ${v} (final ${fin})`, id, kind: 'sum', fix: FIX_SUM });
        sum += v;
      }
      const s = printedNumber(sc.textContent);
      if (Math.abs(s - sum) > 0.0051) bad.push({ msg: `bal ${id}: sum chip ${s} != printed parts ${sum.toFixed(2)}`, id, kind: 'sum', fix: FIX_SUM });
    });
  });
  const labels = Array.from(root.querySelectorAll<HTMLElement>('[data-col-label]'));
  let csum = 0;
  let allVis = labels.length > 0;
  for (const l of labels) {
    if (!vis(l)) {
      allVis = false;
      continue;
    }
    const v = printedNumber(l.textContent);
    const fr = parseFloat(A(l, 'data-frac')!);
    if (Math.abs(v - fr) > 0.005) bad.push({ msg: `column: label "${l.textContent}" but segment drawn at ${fr.toFixed(3)}`, kind: 'label', fix: FIX_COL });
    csum += v;
  }
  root.querySelectorAll<HTMLElement>('[data-col-total]').forEach((tl) => {
    if (!vis(tl)) return;
    if (!allVis) bad.push({ msg: `column: total "${tl.textContent}" shown before every segment label`, kind: 'total', fix: FIX_COL });
    const tv = printedNumber(tl.textContent);
    if (Math.abs(tv - csum) > 0.0051) bad.push({ msg: `column: total ${tv} != printed labels ${csum.toFixed(2)}`, kind: 'total', fix: FIX_COL });
  });
  return bad;
}

export const DataGuard: React.FC<{ mode?: GuardMode }> = ({ mode }) => {
  useFrameGuard('data', () => checkData(), mode);
  return null;
};
