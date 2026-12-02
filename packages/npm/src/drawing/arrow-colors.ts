// The colors of drawn gaze arrows and cones, by the angle between the gaze and the axis back to the camera
// (`awayAngleFraction`, `arrowColor`): orange looking straight at the camera, magenta across it, blue straight away,
// interpolated in CIELAB (D65, the 2 degree observer).

import { norm, readDirection } from "../core/direction.js";

/** The color stops: looking at the camera, across, away. */
export const ARROW_COLOR_STOPS: readonly string[] = Object.freeze(["#ff7a00", "#e8177d", "#1f4fff"]);

const XYZ_FROM_RGB = [
  [0.412453, 0.35758, 0.180423],
  [0.212671, 0.71516, 0.072169],
  [0.019334, 0.119193, 0.950227],
];
const RGB_FROM_XYZ = (() => {
  const [[a, b, c], [d, e, f], [g, h, i]] = XYZ_FROM_RGB;
  const det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
  return [
    [e * i - f * h, c * h - b * i, b * f - c * e],
    [f * g - d * i, a * i - c * g, c * d - a * f],
    [d * h - e * g, b * g - a * h, a * e - b * d],
  ].map((row) => row.map((v) => v / det));
})();
const D65_WHITE = [0.95047, 1, 1.08883];
const ARROW_COLOR_STOPS_LAB = ARROW_COLOR_STOPS.map((hex) =>
  srgbToLab([1, 3, 5].map((n) => parseInt(hex.slice(n, n + 2), 16) / 255)),
);

/** Returns the angle between `gaze` and the axis back to the camera as a fraction of 180 degrees: 0 looking straight at
 *  the camera, 0.5 across, 1 straight away. Throws a RangeError for a `gaze` whose `[0]`, `[1]` and `[2]` are not three
 *  finite numbers or are all 0.
 *  @param gaze the gaze in camera coordinates, of any finite length but 0. */
export function awayAngleFraction(gaze: readonly number[]): number {
  const within = readDirection(gaze, "a gaze direction");
  return Math.acos(Math.min(1, Math.max(-1, -within[2] / norm(within)))) / Math.PI;
}

/** Returns the arrow color at `fraction` (from `awayAngleFraction`, clamped to 0 to 1), as sRGB [r, g, b] from 0 to
 *  1. */
export function arrowColor(fraction: number): [number, number, number] {
  const s = Math.min(1, Math.max(0, fraction)) * (ARROW_COLOR_STOPS_LAB.length - 1);
  const i = Math.min(Math.floor(s), ARROW_COLOR_STOPS_LAB.length - 2),
    f = s - i;
  return labToSrgb(ARROW_COLOR_STOPS_LAB[i].map((v, k) => v + f * (ARROW_COLOR_STOPS_LAB[i + 1][k] - v)));
}

/** Returns "#rrggbb" for sRGB [r, g, b] from 0 to 1. */
export function hexColor(rgb: readonly number[]): string {
  return (
    "#" +
    rgb
      .map((c) =>
        Math.round(c * 255)
          .toString(16)
          .padStart(2, "0"),
      )
      .join("")
  );
}

function srgbToLab(rgb: readonly number[]): [number, number, number] {
  const linear = rgb.map((c) => (c > 0.04045 ? ((c + 0.055) / 1.055) ** 2.4 : c / 12.92));
  const [x, y, z] = multiplyMatrixVector(XYZ_FROM_RGB, linear)
    .map((v, k) => v / D65_WHITE[k])
    .map((v) => (v > 0.008856 ? Math.cbrt(v) : 7.787 * v + 16 / 116));
  return [116 * y - 16, 500 * (x - y), 200 * (y - z)];
}

function labToSrgb([l, a, b]: readonly number[]): [number, number, number] {
  const y = (l + 16) / 116;
  const xyz = [a / 500 + y, y, Math.max(0, y - b / 200)].map(
    (v, k) => (v > 0.2068966 ? v ** 3 : (v - 16 / 116) / 7.787) * D65_WHITE[k],
  );
  const [red, green, blue] = multiplyMatrixVector(RGB_FROM_XYZ, xyz).map((c) =>
    Math.min(1, Math.max(0, c > 0.0031308 ? 1.055 * c ** (1 / 2.4) - 0.055 : c * 12.92)),
  );
  return [red, green, blue];
}

function multiplyMatrixVector(m: readonly (readonly number[])[], v: readonly number[]): number[] {
  return m.map((row) => row[0] * v[0] + row[1] * v[1] + row[2] * v[2]);
}
