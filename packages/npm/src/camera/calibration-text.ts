// Reading camera calibrations pasted as text, such as what Python prints for the camera matrix and distortion
// coefficients cv2.calibrateCamera returns, or an OpenCV YAML file: only the numbers count. Brackets, commas, line
// breaks, `array(...)`, `dtype=float64` and labels such as `K =`, `mtx:` or `k1 =` are skipped, and a word never
// contributes a number (the 1 of k1 and the 64 of float64 are part of the word). The number right after `rows`, `cols`,
// `dims`, `YAML`, `rms`, `ret` or `error` is a size, a version or a fit error rather than a calibration value and is
// skipped too. The first nine numbers are the 3 x 3 camera matrix row by row and the rest, if any, are the distortion
// coefficients in OpenCV's order. Errors carry a sentence meant for the person who pasted the text. `Camera` offers
// these as `Camera.parseCalibration` and `Camera.parseDistortion`.

import { DISTORTION_COUNTS } from "./camera-constants.js";
import type { ParsedCalibration } from "./camera.js";

const TOKEN = /[A-Za-z_][A-Za-z0-9_]*|[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?|\S/g;
const NUMBER = /^[+-]?(?:\d|\.\d)/;
const NOT_FINITE = new Set(["nan", "inf", "infinity"]);
const LABEL_BEFORE_NON_VALUE = new Set(["rows", "cols", "dims", "yaml", "rms", "ret", "error"]);
const PUNCTUATION_AFTER_LABEL = new Set([":", "=", "%"]);
const COUNTS: readonly number[] = DISTORTION_COUNTS;

/** Reads a camera calibration pasted as text. The first nine numbers are the matrix row by row and the rest, if any,
 *  the distortion coefficients. Throws an Error whose message is a sentence meant for the person who pasted the
 *  text. */
export function parseCalibration(text: string): ParsedCalibration {
  const values = numbersIn(text);
  if (values.length === 0) {
    throw new Error("No numbers found.");
  }
  if (values.length < 9) {
    throw new Error(`Found ${plural(values.length, "number")}; the camera matrix needs 9.`);
  }
  const extra = values.length - 9;
  if (extra !== 0 && !COUNTS.includes(extra)) {
    throw new Error(
      `${extra === 1 ? "1 number follows" : `${extra} numbers follow`} the matrix; distortion takes ${counts()}.`,
    );
  }
  const [fx, skew, cx, k10, fy, cy, k20, k21, k22] = values;
  if (k20 !== 0 || k21 !== 0 || k22 !== 1) {
    throw new Error(
      `The matrix's third row is ${formatNumber(k20)} ${formatNumber(k21)} ${formatNumber(k22)}, not 0 0 1.`,
    );
  }
  if (k10 !== 0) {
    throw new Error(`The matrix's second row starts with ${formatNumber(k10)}, not 0.`);
  }
  if (!(fx > 0)) throw new Error(`fx must be positive, but it is ${formatNumber(fx)}.`);
  if (!(fy > 0)) throw new Error(`fy must be positive, but it is ${formatNumber(fy)}.`);
  return {
    matrix: [
      [fx, skew, cx],
      [k10, fy, cy],
      [k20, k21, k22],
    ],
    distortion: extra === 0 ? null : values.slice(9),
  };
}

/** Reads distortion coefficients pasted on their own; null when the text holds no number. Throws like
 *  `parseCalibration`. */
export function parseDistortion(text: string): number[] | null {
  const values = numbersIn(text);
  if (values.length === 0) return null;
  if (!COUNTS.includes(values.length)) {
    throw new Error(`Found ${plural(values.length, "distortion coefficient")}; expected ${counts()}.`);
  }
  return values;
}

/** Returns every calibration value in `text`, in order. */
function numbersIn(text: string): number[] {
  const values: number[] = [];
  let skipNext = false;
  for (const [token] of String(text).replace(/−/g, "-").matchAll(TOKEN)) {
    if (NUMBER.test(token)) {
      const value = Number(token);
      if (!Number.isFinite(value)) throw new Error(`${token} is too large.`);
      if (skipNext) skipNext = false;
      else values.push(value);
    } else if (/^[A-Za-z_]/.test(token)) {
      const word = token.toLowerCase();
      if (NOT_FINITE.has(word)) throw new Error(`The text contains ${token}.`);
      skipNext = LABEL_BEFORE_NON_VALUE.has(word);
    } else if (!PUNCTUATION_AFTER_LABEL.has(token)) {
      skipNext = false;
    }
  }
  return values;
}

/** Returns `n` and a word, the word in the plural unless `n` is 1. */
function plural(n: number, word: string): string {
  return `${n} ${word}${n === 1 ? "" : "s"}`;
}

/** Returns the distortion coefficient counts as a person reads them: "4, 5, 8, 12 or 14". */
function counts(): string {
  return `${COUNTS.slice(0, -1).join(", ")} or ${COUNTS.at(-1)}`;
}

/** Returns a number as a person would write it, at most six significant digits. */
function formatNumber(n: number): string {
  return String(Number(n.toPrecision(6)));
}
