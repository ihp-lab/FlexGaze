// The arrows' standard length on screen: the length in pixels, through the camera matrix alone with no lens distortion,
// of an arrow along the camera's x axis at the median depth, that of a head whose box has the median longer side, the
// standard side. It is MAX_HEAD_SCALE times that median, at most PICTURE_FRACTION of the picture's longer side, and at
// least MIN_HEAD_SCALE times the median. Distant heads get 1.5 head boxes; heads close to the camera, whose boxes fill
// much of the picture, get shorter arrows. The drawing gives every arrow of a picture the one length in meters that
// this standard length is at the standard side's depth, so that perspective draws nearer heads' arrows longer and
// farther ones shorter. The standard length and the standard side together are the arrow standard. A video keeps the
// longer sides of its latest head boxes so that its arrow standard holds steady from frame to frame; a single picture
// takes its own boxes.

import type { Box } from "../contracts/types.js";

/** Options of an estimate. */
export interface ArrowLengthOptions {
  /** The picture's longer side in pixels; without it the length has no cap by the picture's size. */
  readonly pictureSide?: number;
  /** A factor on the length (1). */
  readonly factor?: number;
}

/** An arrow standard, plain data: the arrows' standard length and the standard side it is taken from, both in pixels.
 *  `Overlay.show` and `GazeArrow` take it. */
export interface ArrowStandard {
  /** The arrows' standard length: the on-screen length, through the camera matrix alone with no lens distortion, of an
   *  arrow along the camera's x axis at the depth of a head whose box has the standard side. */
  readonly length: number;
  /** The standard side: the median longer side of the head boxes the standard length is taken from. */
  readonly side: number;
}

/** The longer sides of the latest head boxes, and the arrow standard they give. For a video, one estimator takes each
 *  frame's boxes (`add`), and `standard`, given to `Overlay.show`, keeps the arrows' length steady from frame to frame;
 *  a single picture takes `ArrowLengthEstimator.forBoxes` of its own boxes. */
export class ArrowLengthEstimator {
  /** The length in median head box sides, for heads far enough away. */
  static readonly MAX_HEAD_SCALE = 1.5;
  /** The least length in median head box sides, for heads close to the camera. */
  static readonly MIN_HEAD_SCALE = 0.7;
  /** The fraction of the picture's longer side the length keeps to, down to MIN_HEAD_SCALE. */
  static readonly PICTURE_FRACTION = 0.12;

  readonly #maxSides: number = 300;
  readonly #sides: number[] = [];

  /** @param options.maxSides how many sides are kept (300): a whole number from 0 up, where 0 keeps none; anything else
   *    throws a TypeError. */
  constructor({ maxSides }: { readonly maxSides?: number } = {}) {
    if (maxSides !== undefined && !(Number.isSafeInteger(maxSides) && maxSides >= 0))
      throw new TypeError(
        `ArrowLengthEstimator: maxSides must be a whole number of zero or more, got ${String(maxSides)}`,
      );
    if (maxSides !== undefined) this.#maxSides = maxSides;
  }

  /** How many sides are kept. */
  get maxSides(): number {
    return this.#maxSides;
  }

  /** A copy of the sides kept, oldest first. */
  get sides(): number[] {
    return [...this.#sides];
  }

  /** Returns the arrow standard, a new object, for head `boxes` in pixels: as `forSides` gives it for their longer
   *  sides. */
  static forBoxes(boxes: readonly Readonly<Box>[], options?: ArrowLengthOptions): ArrowStandard {
    return ArrowLengthEstimator.forSides(boxes.map(longerSide), options);
  }

  /** Returns the arrow standard, a new object, for head boxes of longer sides `sides` in pixels: the standard side is
   *  their median, and the standard length PICTURE_FRACTION of `pictureSide`, kept between MIN_HEAD_SCALE and
   *  MAX_HEAD_SCALE times the median, then times `factor`. Without sides both are 0. */
  static forSides(
    sides: readonly number[],
    { pictureSide = Infinity, factor = 1 }: ArrowLengthOptions = {},
  ): ArrowStandard {
    if (!sides.length) return { length: 0, side: 0 };
    const median = medianOf(sides);
    const scale = Math.min(
      ArrowLengthEstimator.MAX_HEAD_SCALE,
      Math.max(ArrowLengthEstimator.MIN_HEAD_SCALE, (ArrowLengthEstimator.PICTURE_FRACTION * pictureSide) / median),
    );
    return { length: factor * scale * median, side: median };
  }

  /** Keeps the longer sides of `boxes`, forgetting the oldest beyond `maxSides`. */
  add(boxes: readonly Readonly<Box>[]): void {
    for (const b of boxes) this.#sides.push(longerSide(b));
    if (this.#sides.length > this.#maxSides) this.#sides.splice(0, this.#sides.length - this.#maxSides);
  }

  /** Returns the arrow standard, a new object, for the sides kept, as `forSides` gives it. */
  standard(options?: ArrowLengthOptions): ArrowStandard {
    return ArrowLengthEstimator.forSides(this.#sides, options);
  }
}

/** Returns the median of `values`, of which there is at least one. */
function medianOf(values: readonly number[]): number {
  const sorted = [...values].sort((a, b) => a - b),
    middle = sorted.length >> 1;
  return sorted.length % 2 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
}

function longerSide(box: Readonly<Box>): number {
  return Math.max(box[2] - box[0], box[3] - box[1]);
}
