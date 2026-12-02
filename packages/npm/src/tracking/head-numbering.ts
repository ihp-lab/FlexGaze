// Small numbers for heads, as a viewer reads them. Along a video the numbers stay with the heads (with their tracks, or
// any other ids): a new head takes the smallest number free, from left to right among heads appearing together, and
// keeps it until it is gone. A single picture numbers its heads by their detection scores (`byScore`) or by their
// places (`leftToRight`).

import type { Box } from "../contracts/types.js";

/** Small numbers that stay with heads. `Id` tells heads apart, such as track numbers or the boxes themselves. */
export class HeadNumbering<Id = number> {
  readonly #numbers = new Map<Id, number>();

  /** Returns numbers 1, 2, 3 … for `boxes` by their detection `scores`, highest first; equal scores go from left to
   *  right. */
  static byScore(boxes: readonly Readonly<Box>[], scores: readonly number[]): number[] {
    const numbers = new Array<number>(boxes.length);
    boxes
      .map((box, n): [Readonly<Box>, number] => [box, n])
      .sort((a, b) => scores[b[1]] - scores[a[1]] || leftFirst(a[0], b[0]))
      .forEach(([, n], k) => (numbers[n] = k + 1));
    return numbers;
  }

  /** Returns numbers 1, 2, 3 … for `boxes`, by their centers from left to right. */
  static leftToRight(boxes: readonly Readonly<Box>[]): number[] {
    const numbers = new Array<number>(boxes.length);
    boxes
      .map((box, n): [Readonly<Box>, number] => [box, n])
      .sort((a, b) => leftFirst(a[0], b[0]))
      .forEach(([, n], k) => (numbers[n] = k + 1));
    return numbers;
  }

  /** Returns the numbers of a frame's heads, by their ids and boxes; `alive` holds the ids still present, and the
   *  numbers of the others are freed. */
  update(ids: readonly Id[], boxes: readonly Readonly<Box>[], alive: ReadonlySet<Id>): number[] {
    for (const id of [...this.#numbers.keys()]) if (!alive.has(id)) this.#numbers.delete(id);
    const used = new Set(this.#numbers.values());
    const fresh = ids
      .map((id, n): [Id, Readonly<Box>] => [id, boxes[n]])
      .filter(([id]) => !this.#numbers.has(id))
      .sort((a, b) => leftFirst(a[1], b[1]));
    let number = 1;
    for (const [id] of fresh) {
      while (used.has(number)) number++;
      this.#numbers.set(id, number);
      used.add(number);
    }
    // Every id has a number now.
    return ids.map((id) => this.#numbers.get(id)!);
  }

  /** Returns every number in use, in order. */
  activeNumbers(): number[] {
    return [...this.#numbers.values()].sort((a, b) => a - b);
  }

  /** Forgets every number. */
  reset(): void {
    this.#numbers.clear();
  }
}

/** Compares two boxes by their centers: the one further left first, then the one higher up. */
function leftFirst(a: Readonly<Box>, b: Readonly<Box>): number {
  return centerX(a) - centerX(b) || centerY(a) - centerY(b);
}

function centerX(b: Readonly<Box>): number {
  return (b[0] + b[2]) / 2;
}

function centerY(b: Readonly<Box>): number {
  return (b[1] + b[3]) / 2;
}
