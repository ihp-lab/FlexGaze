// The head patch: what the FlexGaze model sees of one head. A virtual camera turned to look straight at the head box's
// center, resampled into a HeadPatch.SIDE x HeadPatch.SIDE patch; with lens distortion the image is read through the
// lens model as taken, never undistorted first.
//   1. c is the unit ray through the box center;
//   2. R has the rows right, down, c with down = c x (1, 0, 0), so the patch keeps the camera's x axis level;
//   3. the window side is the shorter of the box's width and height, measured on z = 1 after its four edge midpoints
//      are turned into rays and rotated by R;
//   4. patch pixel (j, i) looks along R^T ((j + 0.5 - 112) / f, (i + 0.5 - 112) / f, 1) with f = 224 / window and reads
//      the image bilinearly in float64. Each neighbor outside the image counts as 0, rays behind the camera read black,
//      and values round half up.
// With lens distortion the box points become rays through the lens model and every patch ray is projected through it
// onto the image as taken (as cv2.projectPoints does), which is then read once. Without distortion the projection is
// the matrix alone. Boxes are [x0, y0, x1, y1] in continuous image coordinates, where pixel u spans [u, u + 1). A box
// whose patch camera cannot be made this way, as when a lens model folds the box back, giving rays that are not finite
// or an edge behind the patch camera, is refused with a RangeError.

import { Camera } from "../camera/camera.js";
import type { Box, CameraIntrinsics, Direction, Frame } from "../contracts/types.js";
import { cross, dot, readDirection, unit } from "../core/direction.js";
import { isUint8Array, readFrame } from "../core/inputs.js";
import { describeValue } from "../errors/error-classification.js";

/** A 3 x 3 rotation, row by row; frozen, rows included. */
export type Rotation = readonly [Readonly<Direction>, Readonly<Direction>, Readonly<Direction>];

/** `HeadPatch.sampleInto` without its checks, for the package's own calls, whose frame `readFrame` has read and whose
 *  `out` holds 3 x SIDE x SIDE bytes from `offset` (0 when left out, otherwise a whole number from 0 up), outside the
 *  frame's bytes. Set by the class's static block. */
export let sampleIntoUnchecked: (patch: HeadPatch, frame: Frame, out: Uint8Array, offset?: number) => void;

/** The side of a head patch in pixels. */
const SIDE = 224;

/** The patch camera of one head box, with a frozen rotation of its own. It keeps a camera of its own, copied from the
 *  one given (a `Camera` included). */
export class HeadPatch {
  /** The side of a head patch in pixels. */
  static readonly SIDE = SIDE;

  /** The rotation of the patch camera, rows right, down and forward. */
  readonly rotation: Rotation;
  /** The side of the patch window on the plane z = 1 of the patch camera. */
  readonly windowSide: number;
  readonly #camera: Camera;

  static {
    sampleIntoUnchecked = (patch, frame, out, offset = 0) => patch.#sample(frame, out, offset);
  }

  /** Creates the patch camera of `box` for `camera`. Throws a RangeError for a box without positive width and height,
   *  and for a box the camera's lens model gives no patch camera: a rotation that is not finite, or a window whose side
   *  is not a positive finite number measured on rays in front of the patch camera. */
  constructor(camera: CameraIntrinsics, box: Readonly<Box>) {
    const [x0, y0, x1, y1] = box;
    if (!(box.length === 4 && box.every(Number.isFinite) && x1 > x0 && y1 > y0)) {
      throw new RangeError(`a head box needs positive width and height, got ${box}`);
    }
    const ownCamera = new Camera(camera.matrix, camera.distortion);
    const middleX = (x0 + x1) / 2,
      middleY = (y0 + y1) / 2;
    const forward = unit(ownCamera.ray(middleX, middleY));
    const down = unit(cross(forward, [1, 0, 0]));
    const right = unit(cross(down, forward));
    const turned = (u: number, v: number): Direction => {
      const r = ownCamera.ray(u, v);
      return [dot(right, r), dot(down, r), dot(forward, r)];
    };
    const leftEdge = turned(x0, middleY),
      rightEdge = turned(x1, middleY);
    const topEdge = turned(middleX, y0),
      bottomEdge = turned(middleX, y1);
    const width = Math.abs(rightEdge[0] / rightEdge[2] - leftEdge[0] / leftEdge[2]);
    const height = Math.abs(bottomEdge[1] / bottomEdge[2] - topEdge[1] / topEdge[2]);
    const rotation = [right, down, forward];
    const windowSide = Math.min(width, height);
    if (
      !rotation.every((row) => row.every(Number.isFinite)) ||
      ![leftEdge, rightEdge, topEdge, bottomEdge].every((ray) => ray[2] > 0) ||
      !(Number.isFinite(windowSide) && windowSide > 0)
    ) {
      throw new RangeError(`the camera's lens model gives the head box ${box} no patch camera`);
    }
    this.rotation = Object.freeze<Rotation>([Object.freeze(right), Object.freeze(down), Object.freeze(forward)]);
    this.windowSide = windowSide;
    this.#camera = ownCamera;
  }

  /** Cuts the head patch into `out` as planar RGB bytes, 3 x SIDE x SIDE of them from `offset`. The frame is read as it
   *  is; it must hold width x height x 4 RGBA bytes. `out` must be a Uint8Array whose bytes from `offset` lie outside
   *  the frame's bytes: an `out` of another kind is a TypeError, one whose bytes overlap the frame's in the same buffer
   *  a RangeError, and neither is written to. */
  sampleInto(frame: Frame, out: Uint8Array, offset = 0): void {
    const read = readFrame(frame);
    if (!isUint8Array(out)) throw new TypeError("a head patch's out must be a Uint8Array");
    if (typeof offset !== "number")
      throw new TypeError(`a head patch's offset must be a number, got ${describeValue(offset)}`);
    if (!(Number.isSafeInteger(offset) && offset >= 0))
      throw new RangeError(`a head patch's offset must be a whole number of zero or more, got ${offset}`);
    const length: unknown = out.length;
    if (!(typeof length === "number" && length - offset >= 3 * SIDE * SIDE))
      throw new RangeError(
        `a head patch takes ${3 * SIDE * SIDE} bytes of out from offset ${offset}, and out holds ${describeValue(length)}`,
      );
    const { data, width, height } = read;
    if (out.buffer === data.buffer) {
      const start = Math.max(out.byteOffset + offset, data.byteOffset),
        end = Math.min(out.byteOffset + offset + 3 * SIDE * SIDE, data.byteOffset + width * height * 4);
      if (start < end)
        throw new RangeError(
          `a head patch's out from offset ${offset} shares bytes ${start} to ${end - 1} of its buffer with the frame it reads`,
        );
    }
    this.#sample(read, out, offset);
  }

  /** Returns R^T d, normalized: a direction `d` in the patch camera's coordinates, as predicted for this patch, turned
   *  into the camera's coordinates. Any `d` of three finite numbers, not all 0, gives a unit vector; any other `d` is a
   *  RangeError. */
  toCameraFrame(direction: ArrayLike<number>): Direction {
    const [a, b, c] = this.rotation;
    const d = readDirection(direction, "a direction in the patch camera's frame");
    return unit([
      a[0] * d[0] + b[0] * d[1] + c[0] * d[2],
      a[1] * d[0] + b[1] * d[1] + c[1] * d[2],
      a[2] * d[0] + b[2] * d[1] + c[2] * d[2],
    ]);
  }

  /** Cuts the patch into `out` as `sampleInto` does, from a frame `readFrame` has read, into an `out` that holds 3 x
   *  SIDE x SIDE bytes from `offset`. */
  #sample(frame: Frame, out: Uint8Array, offset: number): void {
    const ownCamera = this.#camera,
      R = this.rotation,
      side = SIDE;
    const { data, width, height } = frame;
    const [[fx, skew, cx], [, fy, cy]] = ownCamera.matrix;
    const distorted = ownCamera.distortion != null,
      at = [0, 0];
    const focal = side / this.windowSide,
      half = side / 2,
      plane = side * side;
    for (let i = 0; i < side; i++) {
      const v = (i + 0.5 - half) / focal;
      for (let j = 0; j < side; j++) {
        const u = (j + 0.5 - half) / focal,
          o = offset + i * side + j;
        const z = u * R[0][2] + v * R[1][2] + R[2][2];
        let r = 0,
          g = 0,
          b = 0;
        if (z > 0) {
          let px: number, py: number;
          if (distorted) {
            const iz = 1 / z;
            ownCamera.normalizedToPixel(
              (u * R[0][0] + v * R[1][0] + R[2][0]) * iz,
              (u * R[0][1] + v * R[1][1] + R[2][1]) * iz,
              at,
            );
            px = at[0];
            py = at[1];
          } else {
            const x = (u * R[0][0] + v * R[1][0] + R[2][0]) / z;
            const y = (u * R[0][1] + v * R[1][1] + R[2][1]) / z;
            px = fx * x + skew * y + cx;
            py = fy * y + cy;
          }
          const xa = Math.floor(px),
            ya = Math.floor(py);
          if (xa >= -1 && ya >= -1 && xa < width && ya < height) {
            const ax = px - xa,
              ay = py - ya;
            const w00 = (1 - ax) * (1 - ay),
              w01 = ax * (1 - ay),
              w10 = (1 - ax) * ay,
              w11 = ax * ay;
            const left = xa >= 0,
              right = xa + 1 < width,
              top = ya >= 0,
              bottom = ya + 1 < height;
            const p = (ya * width + xa) * 4,
              q = p + width * 4;
            if (top && left) {
              r += w00 * data[p];
              g += w00 * data[p + 1];
              b += w00 * data[p + 2];
            }
            if (top && right) {
              r += w01 * data[p + 4];
              g += w01 * data[p + 5];
              b += w01 * data[p + 6];
            }
            if (bottom && left) {
              r += w10 * data[q];
              g += w10 * data[q + 1];
              b += w10 * data[q + 2];
            }
            if (bottom && right) {
              r += w11 * data[q + 4];
              g += w11 * data[q + 5];
              b += w11 * data[q + 6];
            }
          }
        }
        out[o] = Math.round(r);
        out[o + plane] = Math.round(g);
        out[o + 2 * plane] = Math.round(b);
      }
    }
  }
}
