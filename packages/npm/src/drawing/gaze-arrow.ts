// Where a drawn gaze arrow and its cone stand in 3D. An arrow's root lies on the camera ray through the head box's
// center, at the depth where a GazeArrow.HEAD_HEIGHT_METERS tall head would appear as large as the box's longer side.
// Every arrow drawn with the same arrow standard (from `ArrowLengthEstimator`) has one length in meters: the length at
// which an arrow along the camera's x axis, at the depth of a head whose box has the standard side, projects to the
// standard length in pixels through the camera matrix alone (fx pixels per meter at unit depth).
// Perspective does the rest: arrows of nearer heads show longer, of farther heads shorter, and a gaze toward or away
// from the camera shows foreshortened. An arrow that would come closer to the camera than GazeArrow.MIN_DEPTH_FRACTION
// of its head's depth is shortened to stop there. The cone around an arrow is a spherical sector of the same length
// whose half-angle holds a chosen coverage of a von Mises-Fisher distribution, with no cap on the angle (`vmfHalfAngle`
// from `flexgaze`, after scaling kappa by `KAPPA_SCALE`). `coneOutline` gives a cone's outline on the picture for flat
// drawing. Image positions are in the camera matrix's convention, with pixel centers at integers.

import type { Box, Direction } from "../contracts/types.js";
import { add, cross, norm, readDirection, scale } from "../core/direction.js";
import type { ArrowStandard } from "./arrow-length-estimator.js";

/** The members of a camera that drawing reads; a `Camera` from `flexgaze` or any object of this shape. */
export interface CameraLike {
  /** 3 x 3 camera matrix in OpenCV's convention. */
  readonly matrix: readonly (readonly number[])[];
  /** Distortion coefficients in OpenCV's order, or null. */
  readonly distortion: readonly number[] | null;
  /** Returns the ray [x, y, 1] through the continuous image position (u, v), where pixel u spans [u, u + 1). */
  ray(u: number, v: number): readonly number[];
  /** Returns the image position [u, v] of a point in camera coordinates, with pixel centers at integers. */
  project(point: readonly number[]): readonly number[];
}

/** One gaze arrow and its cone standing in camera coordinates, with frozen copies of its root and direction. */
export class GazeArrow {
  /** The height of a head in meters, which sets how far away a head box is. */
  static readonly HEAD_HEIGHT_METERS = 0.23;
  /** The nearest an arrow or cone comes to the camera, as a fraction of its head's depth: the one case in which an
   *  arrow is shorter than the length its arrow standard gives. */
  static readonly MIN_DEPTH_FRACTION = 0.6;

  /** The arrow's root in meters. */
  readonly origin: Readonly<Direction>;
  /** The arrow's unit direction. */
  readonly direction: Readonly<Direction>;
  /** The arrow's length in meters; the cone has the same length. */
  readonly length: number;
  /** The cone's half-angle in radians, 0 for none. */
  readonly halfAngle: number;

  /** The arrow for a head seen by `camera`: `head.box` is the head box in pixels, `head.direction` the gaze in camera
   *  coordinates of any finite length but 0, and `head.halfAngle` the cone's half-angle in radians (0, no cone, when
   *  left out). The root lies on the camera ray through the box center at the depth where a HEAD_HEIGHT_METERS tall
   *  head is as large as the box's longer side. The length in meters is the one at which an arrow along the camera's x
   *  axis, at the depth where a head is as large as `standard.side`, projects to `standard.length` pixels through the
   *  camera matrix alone, with no lens distortion; it depends on the arrow standard only, so arrows made with the same
   *  standard have one length. `standard` is in pixels (from `ArrowLengthEstimator`); a `standard.side` not above 0 is
   *  the head box's own longer side. When the gaze points toward the camera, arrow and cone are shortened so that no
   *  part of them comes closer to the camera than MIN_DEPTH_FRACTION of the head's depth. Throws a RangeError for a
   *  `head.direction` whose `[0]`, `[1]` and `[2]` are not three finite numbers or are all 0. */
  constructor(
    camera: CameraLike,
    head: { readonly box: Readonly<Box>; readonly direction: readonly number[]; readonly halfAngle?: number },
    standard: ArrowStandard,
  ) {
    const {
      box: [x0, y0, x1, y1],
      direction,
      halfAngle = 0,
    } = head;
    const within = readDirection(direction, "a gaze arrow's direction");
    const { length: standardLength, side: standardSide } = standard;
    const fx = camera.matrix[0][0];
    const side = Math.max(x1 - x0, y1 - y0);
    const depth = (GazeArrow.HEAD_HEIGHT_METERS * fx) / side;
    const origin = scale(camera.ray((x0 + x1) / 2, (y0 + y1) / 2), depth);
    const unit = scale(within, 1 / norm(within));
    // The depth of a head as large as the standard side, where the length along the camera's x axis projects to the
    // standard length.
    const standardDepth = standardSide > 0 ? (GazeArrow.HEAD_HEIGHT_METERS * fx) / standardSide : depth;
    let length = (standardLength * standardDepth) / fx;
    // The nearest the arrow's tip or the cone's sector comes to the camera, per meter of length.
    const away = Math.acos(Math.min(1, Math.max(-1, -unit[2])));
    const nearest = Math.min(unit[2], -Math.cos(Math.max(0, away - halfAngle)));
    const minDepthFraction = GazeArrow.MIN_DEPTH_FRACTION;
    if (origin[2] + length * nearest < minDepthFraction * origin[2])
      length = ((1 - minDepthFraction) * origin[2]) / -nearest;
    this.origin = Object.freeze(origin);
    this.direction = Object.freeze(unit);
    this.length = length;
    this.halfAngle = halfAngle;
  }

  /** Returns the cone's outline on the picture seen by `camera`, for flat drawing: the spherical sector of the arrow's
   *  length around its direction, apex at its root, as image positions [u, v] in order around it. */
  coneOutline(camera: CameraLike): (readonly number[])[] {
    const { origin, direction, length, halfAngle } = this;
    const points: (readonly number[])[] = [origin, add(origin, scale(direction, length))];
    for (const fraction of [1 / 3, 2 / 3, 1]) {
      for (const r of coneRim(direction, fraction * halfAngle)) points.push(add(origin, scale(r, length)));
    }
    return convexHull(points.filter((p) => p[2] > 1e-6).map((p) => camera.project(p)));
  }
}

/** Returns `points` unit directions at `halfAngle` radians around `axis`. */
function coneRim(axis: readonly number[], halfAngle: number, points = 32): Direction[] {
  const a = scale(axis, 1 / norm(axis));
  const helper = Math.abs(a[0]) < 0.9 ? [1, 0, 0] : [0, 1, 0];
  let u = cross(a, helper);
  u = scale(u, 1 / norm(u));
  const v = cross(a, u);
  const c = Math.cos(halfAngle),
    s = Math.sin(halfAngle);
  return Array.from({ length: points }, (_, n) => {
    const t = n * ((2 * Math.PI) / points);
    return add(scale(a, c), scale(add(scale(u, Math.cos(t)), scale(v, Math.sin(t))), s));
  });
}

/** Returns the convex hull of 2D `points`, in order around it (Andrew's monotone chain). */
function convexHull(points: readonly (readonly number[])[]): (readonly number[])[] {
  const p = [...points].sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const half = (list: readonly (readonly number[])[]): (readonly number[])[] => {
    const out: (readonly number[])[] = [];
    for (const q of list) {
      while (out.length >= 2 && turn(out[out.length - 2], out[out.length - 1], q) <= 0) out.pop();
      out.push(q);
    }
    out.pop();
    return out;
  };
  return [...half(p), ...half(p.reverse())];
}

function turn(o: readonly number[], a: readonly number[], b: readonly number[]): number {
  return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
}
