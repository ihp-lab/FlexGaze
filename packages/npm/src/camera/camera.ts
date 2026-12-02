// Cameras: intrinsics in OpenCV's convention, with optional lens distortion in OpenCV's model. The matrix is in
// OpenCV's convention, where the center of pixel (u, v) is at (u, v). Rays are directions in the camera's coordinates
// on the plane z = 1, with x to the right of the image, y down and z forward.
//
// The lens model is OpenCV's, with coefficients (k1, k2, p1, p2[, k3[, k4, k5, k6[, s1, s2, s3, s4[, τx, τy]]]]) in the
// order cv2.calibrateCamera returns them. With distortion, `ray` computes what cv2.undistortPoints computes (five fixed
// iterations) and `project` what cv2.projectPoints computes, step for step in float64. Both read only fx, fy, cx and cy
// of the matrix, as OpenCV does, so a skew in the matrix is ignored. Without distortion both use the whole matrix, skew
// included.

import type { CameraIntrinsics, Direction } from "../contracts/types.js";
import { describeValue } from "../errors/error-classification.js";
import { parseCalibration, parseDistortion } from "./calibration-text.js";
import { DISTORTION_COUNTS, FILM_DIAGONAL_MM } from "./camera-constants.js";
import { focalLength35mmFromExif } from "./exif.js";

/** A calibration read from text: the camera matrix and the distortion coefficients as given, all zeros included. */
export interface ParsedCalibration {
  matrix: number[][];
  distortion: number[] | null;
}

const UNDISTORT_ITERATIONS = 5;

/** A camera: its 3 x 3 matrix and distortion coefficients. Pixel centers are at integers in the matrix; boxes and image
 *  positions elsewhere are continuous, pixel u covering [u, u + 1). The constructor checks only the number of
 *  distortion coefficients and that they are finite numbers. */
export class Camera implements CameraIntrinsics {
  /** The numbers of distortion coefficients OpenCV uses: k1 k2 p1 p2 [k3 [k4 k5 k6 [s1 s2 s3 s4 [tx ty]]]]. */
  static readonly DISTORTION_COUNTS: readonly [4, 5, 8, 12, 14] = DISTORTION_COUNTS;
  /** The diagonal of 35 mm film in millimeters, by which 35 mm equivalent focal lengths are defined. */
  static readonly FILM_DIAGONAL_MM: number = FILM_DIAGONAL_MM;

  /** The 3 x 3 camera matrix, row by row; a frozen copy of the one given, rows included. */
  readonly matrix: readonly (readonly number[])[];
  /** The distortion coefficients, frozen, or null for none or all zeros. */
  readonly distortion: readonly number[] | null;
  #k: number[] | null = null;
  #tilt: number[] | null = null;
  #untilt: number[] | null = null;

  /** @param matrix the 3 x 3 camera matrix, row by row.
   *  @param distortion distortion coefficients in OpenCV's order, or null for a pinhole camera. All zeros is the same
   *    as null. */
  constructor(matrix: readonly (readonly number[])[], distortion: ArrayLike<number> | null = null) {
    this.matrix = Object.freeze(matrix.map((row) => Object.freeze([...row])));
    this.distortion = readDistortion(distortion);
    if (this.distortion !== null) {
      const k = new Array<number>(14).fill(0);
      this.distortion.forEach((c, n) => {
        k[n] = c;
      });
      this.#k = k;
      if (k[12] !== 0 || k[13] !== 0) {
        const { tilt, untilt } = tiltMatrices(k[12], k[13]);
        this.#tilt = tilt;
        this.#untilt = untilt;
      }
    }
  }

  /** Makes a pinhole camera centered on a `width` x `height` image with the given diagonal field of view. */
  static fromDiagonalFov(width: number, height: number, diagonalFovDegrees: number): Camera {
    checkImageSize(width, height);
    const fov: unknown = diagonalFovDegrees;
    if (!(typeof fov === "number" && Number.isFinite(fov) && fov > 0 && fov < 180)) {
      throw new RangeError(`a field of view is between 0 and 180 degrees, got ${describeValue(fov)}`);
    }
    const focalLength = Math.hypot(width, height) / 2 / Math.tan((fov * (Math.PI / 180)) / 2);
    return Camera.fromFocalLength(width, height, focalLength);
  }

  /** Makes a pinhole camera centered on a `width` x `height` image with a focal length in pixels. */
  static fromFocalLength(width: number, height: number, focalLength: number): Camera {
    checkImageSize(width, height);
    if (!(Number.isFinite(focalLength) && focalLength > 0)) {
      throw new RangeError(`a focal length is a positive finite number, got ${focalLength}`);
    }
    return new Camera([
      [focalLength, 0, (width - 1) / 2],
      [0, focalLength, (height - 1) / 2],
      [0, 0, 1],
    ]);
  }

  /** Makes a pinhole camera centered on a `width` x `height` image with a 35 mm equivalent focal length in millimeters
   *  (the FILM_DIAGONAL_MM convention). */
  static fromFocalLength35mm(width: number, height: number, focalLength35mm: number): Camera {
    checkImageSize(width, height);
    const focal: unknown = focalLength35mm;
    if (typeof focal !== "number") {
      throw new RangeError(`a 35 mm equivalent focal length is a number, got ${describeValue(focal)}`);
    }
    return Camera.fromFocalLength(width, height, (focal * Math.hypot(width, height)) / FILM_DIAGONAL_MM);
  }

  /** Reads a camera calibration pasted as text, such as what Python prints for the matrix and coefficients
   *  `cv2.calibrateCamera` returns, or an OpenCV YAML file. Only the numbers count: the first nine are the matrix row
   *  by row and the rest, if any, the distortion coefficients. The result keeps the numbers as given (all-zero
   *  coefficients included); `new Camera(matrix, distortion)` makes the camera. Throws an Error whose message is a
   *  sentence meant for the person who pasted the text. */
  static parseCalibration(text: string): ParsedCalibration {
    return parseCalibration(text);
  }

  /** Reads distortion coefficients pasted on their own; null when the text holds no number. Throws like
   *  `Camera.parseCalibration`. */
  static parseDistortion(text: string): number[] | null {
    return parseDistortion(text);
  }

  /** Returns the 35 mm equivalent focal length in millimeters from a JPEG's or PNG's EXIF, or null; what
   *  `Camera.fromFocalLength35mm` takes. Every malformed or unsupported input gives null.
   *  @param bytes the encoded file.
   *  @param width the decoded, orientation-corrected image width.
   *  @param height the decoded, orientation-corrected image height. */
  static focalLength35mmFromExif(bytes: Uint8Array, width: number, height: number): number | null {
    return focalLength35mmFromExif(bytes, width, height);
  }

  /** Returns the same camera for the image scaled by `factor`: fx, fy and the skew scale by it, the principal point
   *  keeps its place relative to the image's edges, and the lens is unchanged. */
  scaled(factor: number): Camera {
    if (!(Number.isFinite(factor) && factor > 0)) {
      throw new RangeError(`a scale factor is a positive finite number, got ${factor}`);
    }
    return scaleCamera(this, { x: factor, y: factor });
  }

  /** Returns the ray [x, y, 1] on z = 1 through the continuous image position (u, v), through the lens. Pixel u spans
   *  [u, u + 1), the convention of head boxes. */
  ray(u: number, v: number): Direction {
    if (this.#k === null) {
      const [[fx, skew, cx], [, fy, cy]] = this.matrix;
      const y = (v - 0.5 - cy) / fy;
      return [(u - 0.5 - cx - skew * y) / fx, y, 1];
    }
    const k = this.#k;
    const [[fx, , cx], [, fy, cy]] = this.matrix;
    const ifx = 1 / fx,
      ify = 1 / fy;
    const pu = u - 0.5,
      pv = v - 0.5;
    let x = (pu - cx) * ifx,
      y = (pv - cy) * ify;
    if (this.#untilt !== null) {
      const m = this.#untilt;
      const a = m[0] * x + m[1] * y + m[2],
        b = m[3] * x + m[4] * y + m[5],
        c = m[6] * x + m[7] * y + m[8];
      const invProj = c ? 1 / c : 1;
      x = invProj * a;
      y = invProj * b;
    }
    const x0 = x,
      y0 = y;
    for (let n = 0; n < UNDISTORT_ITERATIONS; n++) {
      const r2 = x * x + y * y;
      const icdist = (1 + ((k[7] * r2 + k[6]) * r2 + k[5]) * r2) / (1 + ((k[4] * r2 + k[1]) * r2 + k[0]) * r2);
      if (icdist < 0) {
        // OpenCV gives up on a position the lens model folds back and returns it undistorted.
        x = (pu - cx) * ifx;
        y = (pv - cy) * ify;
        break;
      }
      const deltaX = 2 * k[2] * x * y + k[3] * (r2 + 2 * x * x) + k[8] * r2 + k[9] * r2 * r2;
      const deltaY = k[2] * (r2 + 2 * y * y) + 2 * k[3] * x * y + k[10] * r2 + k[11] * r2 * r2;
      x = (x0 - deltaX) * icdist;
      y = (y0 - deltaY) * icdist;
    }
    return [x, y, 1];
  }

  /** Returns where the point [x, y, z] in the camera's coordinates (z > 0) appears, as the image position [u, v] with
   *  pixel centers at integers. */
  project(point: ArrayLike<number>): [number, number] {
    if (this.#k === null) {
      const [[fx, skew, cx], [, fy, cy]] = this.matrix;
      const x = point[0] / point[2],
        y = point[1] / point[2];
      return [fx * x + skew * y + cx, fy * y + cy];
    }
    const iz = point[2] ? 1 / point[2] : 1;
    const [u, v] = this.normalizedToPixel(point[0] * iz, point[1] * iz);
    return [u, v];
  }

  /** Writes into `out`, and returns, the image position of a normalized point (x, y) on z = 1, through the lens. With
   *  distortion this is cv2.projectPoints for that point; without it, the matrix alone. */
  normalizedToPixel(x: number, y: number, out: number[] = [0, 0]): number[] {
    const [[fx, skew, cx], [, fy, cy]] = this.matrix;
    const k = this.#k;
    if (k === null) {
      out[0] = fx * x + skew * y + cx;
      out[1] = fy * y + cy;
      return out;
    }
    const r2 = x * x + y * y,
      r4 = r2 * r2,
      r6 = r4 * r2;
    const a1 = 2 * x * y,
      a2 = r2 + 2 * x * x,
      a3 = r2 + 2 * y * y;
    const cdist = 1 + k[0] * r2 + k[1] * r4 + k[4] * r6;
    const icdist2 = 1 / (1 + k[5] * r2 + k[6] * r4 + k[7] * r6);
    let xd = x * cdist * icdist2 + k[2] * a1 + k[3] * a2 + k[8] * r2 + k[9] * r4;
    let yd = y * cdist * icdist2 + k[2] * a3 + k[3] * a1 + k[10] * r2 + k[11] * r4;
    if (this.#tilt !== null) {
      const m = this.#tilt;
      const a = m[0] * xd + m[1] * yd + m[2],
        b = m[3] * xd + m[4] * yd + m[5],
        c = m[6] * xd + m[7] * yd + m[8];
      const invProj = c ? 1 / c : 1;
      xd = invProj * a;
      yd = invProj * b;
    }
    out[0] = xd * fx + cx;
    out[1] = yd * fy + cy;
    return out;
  }
}

/** Returns the same camera for the image scaled by `scale.x` across and `scale.y` down, both positive and finite: the
 *  first row of the matrix (fx, the skew and cx) scales with `x`, the second (fy and cy) with `y`, the principal point
 *  keeps its place relative to the image's edges, and the lens is unchanged. */
export function scaleCamera(camera: Camera, scale: { readonly x: number; readonly y: number }): Camera {
  const { x, y } = scale;
  const [[fx, skew, cx], [k10, fy, cy], third] = camera.matrix;
  return new Camera(
    [[fx * x, skew * x, (cx + 0.5) * x - 0.5], [k10 * y, fy * y, (cy + 0.5) * y - 0.5], [...third]],
    camera.distortion,
  );
}

/** Returns `length`, the length of a list of distortion coefficients, when it is one of DISTORTION_COUNTS; otherwise a
 *  RangeError. */
export function checkedDistortionLength(length: unknown): number {
  if (!(DISTORTION_COUNTS as readonly unknown[]).includes(length)) {
    throw new RangeError(
      `lens distortion has ${DISTORTION_COUNTS.join(", ")} coefficients, got ${describeValue(length)}`,
    );
  }
  return length as number;
}

/** Returns the coefficients as a frozen array, or null for none or all zeros. Each is taken as it is given and must be
 *  a finite number: nothing else (null, a string, a boolean) is converted into one. */
function readDistortion(distortion: ArrayLike<unknown> | null | undefined): readonly number[] | null {
  if (distortion === null || distortion === undefined) return null;
  const given: unknown[] = Array.from(distortion);
  checkedDistortionLength(given.length);
  if (!given.every((c) => typeof c === "number" && Number.isFinite(c))) {
    throw new RangeError(`lens distortion coefficients are finite numbers, got ${given.map(describeValue).join(",")}`);
  }
  const coefficients = given as number[];
  return coefficients.some((c) => c !== 0) ? Object.freeze(coefficients) : null;
}

/** Returns the projection onto a tilted sensor and its inverse, as OpenCV's computeTiltProjectionMatrix. */
function tiltMatrices(tauX: number, tauY: number): { tilt: number[]; untilt: number[] } {
  const cX = Math.cos(tauX),
    sX = Math.sin(tauX),
    cY = Math.cos(tauY),
    sY = Math.sin(tauY);
  const rotX = [1, 0, 0, 0, cX, sX, 0, -sX, cX];
  const rotY = [cY, 0, -sY, 0, 1, 0, sY, 0, cY];
  const r = multiply(rotY, rotX);
  const projZ = [r[8], 0, -r[2], 0, r[8], -r[5], 0, 0, 1];
  const inv = 1 / r[8];
  const invProjZ = [inv, 0, inv * r[2], 0, inv, inv * r[5], 0, 0, 1];
  const rT = [r[0], r[3], r[6], r[1], r[4], r[7], r[2], r[5], r[8]];
  return { tilt: multiply(projZ, r), untilt: multiply(rT, invProjZ) };
}

/** Throws a RangeError unless an image's width and height, as they are given, are both positive finite numbers: nothing
 *  else (a string, a boolean, null) is converted into one. */
function checkImageSize(width: unknown, height: unknown): void {
  const valid = (side: unknown): boolean => typeof side === "number" && Number.isFinite(side) && side > 0;
  if (!(valid(width) && valid(height))) {
    throw new RangeError(
      `an image's width and height are positive finite numbers, got ${describeValue(width)} x ${describeValue(height)}`,
    );
  }
}

/** Returns a * b for 3 x 3 matrices stored row by row, summed in OpenCV's order. */
function multiply(a: readonly number[], b: readonly number[]): number[] {
  const out = new Array<number>(9);
  for (let i = 0; i < 3; i++) {
    for (let j = 0; j < 3; j++) {
      let s = 0;
      for (let k = 0; k < 3; k++) s += a[3 * i + k] * b[3 * k + j];
      out[3 * i + j] = s;
    }
  }
  return out;
}
