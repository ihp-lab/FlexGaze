// Directions in camera coordinates (x right, y down, z forward): a gaze's yaw and pitch, the check a direction given to
// the package passes, and the small vector functions the patch camera and the drawing share. A direction given to the
// package is three finite numbers, not all 0, of any length; `readDirection` checks it and brings it to a scale at
// which its length can be taken from the sum of its squares.

import type { Direction } from "../contracts/types.js";
import { describeValue } from "../errors/error-classification.js";

/** The largest component, below `above` and above `below`, of a direction that is used as it is: none of its squares,
 *  nor any product with a rotation, overflows, and none that matters underflows. */
const SAFE_SQUARING_RANGE = Object.freeze({ below: 2 ** -500, above: 2 ** 500 });

/** Returns the yaw of a direction in degrees: 0 looking straight at the camera, positive toward the image's right.
 *  Throws a RangeError for a `direction` whose `[0]`, `[1]` and `[2]` are not three finite numbers or are all 0.
 *  @param direction the gaze in camera coordinates, of any finite length but 0. */
export function yawDegrees(direction: Readonly<Direction>): number {
  readDirection(direction, "a gaze direction");
  return (Math.atan2(direction[0], -direction[2]) * 180) / Math.PI;
}

/** Returns the pitch of a direction in degrees, positive looking up. Throws a RangeError for a `direction` whose
 *  `[0]`, `[1]` and `[2]` are not three finite numbers or are all 0.
 *  @param direction the gaze in camera coordinates, of any finite length but 0. */
export function pitchDegrees(direction: Readonly<Direction>): number {
  readDirection(direction, "a gaze direction");
  return (Math.atan2(-direction[1], Math.hypot(direction[0], direction[2])) * 180) / Math.PI;
}

/** Returns `direction[0]`, `[1]` and `[2]`, divided by the largest of them when that one is so large or so small that
 *  their squares would overflow or underflow, so that the length of what is returned can be taken from its squares.
 *  Throws a RangeError, whose message begins with `subject`, when they are not three finite numbers or are all 0. */
export function readDirection(direction: ArrayLike<number>, subject: string): Direction {
  const x = direction[0],
    y = direction[1],
    z = direction[2];
  if (![x, y, z].every(Number.isFinite) || (x === 0 && y === 0 && z === 0))
    throw new RangeError(
      `${subject} is three finite numbers, not all 0, got [${[x, y, z].map(describeValue).join(", ")}]`,
    );
  const largest = Math.max(Math.abs(x), Math.abs(y), Math.abs(z));
  return largest > SAFE_SQUARING_RANGE.below && largest < SAFE_SQUARING_RANGE.above
    ? [x, y, z]
    : [x / largest, y / largest, z / largest];
}

/** Returns `a` divided by its length, `Math.hypot` of its components. */
export function unit(a: ArrayLike<number>): Direction {
  const n = Math.hypot(a[0], a[1], a[2]);
  return [a[0] / n, a[1] / n, a[2] / n];
}

/** Returns the length of `a`, the square root of the sum of its squares. */
export function norm(a: ArrayLike<number>): number {
  return Math.sqrt(dot(a, a));
}

/** Returns the dot product of `a` and `b`. */
export function dot(a: ArrayLike<number>, b: ArrayLike<number>): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

/** Returns the cross product of `a` and `b`. */
export function cross(a: ArrayLike<number>, b: ArrayLike<number>): Direction {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}

/** Returns `a` times `s`. */
export function scale(a: ArrayLike<number>, s: number): Direction {
  return [a[0] * s, a[1] * s, a[2] * s];
}

/** Returns the sum of `a` and `b`. */
export function add(a: ArrayLike<number>, b: ArrayLike<number>): Direction {
  return [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
}
