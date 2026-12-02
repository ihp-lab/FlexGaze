// The built-in gaze smoother: a Gaussian of `sigma` frames over a track's readings, using only the readings up to the
// frame smoothed unless `centered`. Directions are averaged as vectors and renormalized, boxes and cone half-angles
// averaged with the weights normalized. A track's missing frames simply have no reading. Sigma 0 gives the reading
// itself. It keeps no state between calls, so one smoother serves every track and every kind of head.

import type { Box } from "../contracts/types.js";
import type { GazeSmoother, SmoothedGaze } from "./gaze-smoother.js";
import type { HeadReading, TrackedHead } from "./head-tracker.js";

/** Options of a `GaussianGazeSmoother`. */
export interface GaussianGazeSmootherOptions {
  /** The Gaussian's standard deviation in frames; 0 or less gives the reading at the frame itself. */
  readonly sigma: number;
  /** Whether the readings after the frame are used too (default false: only those up to it). */
  readonly centered?: boolean;
}

/** Smooths a track's readings with a Gaussian over frames. */
export class GaussianGazeSmoother implements GazeSmoother {
  readonly #sigma: number;
  readonly #centered: boolean = false;

  /** Makes a smoother that averages a track's readings with a Gaussian of `sigma` frames, over the readings after the
   *  frame too when `centered`.
   *  @throws {TypeError} when `sigma` is not a finite number.
   *  @throws {TypeError} when `centered` is neither undefined nor a boolean. */
  constructor({ sigma, centered }: GaussianGazeSmootherOptions) {
    if (!Number.isFinite(sigma)) throw new TypeError("GaussianGazeSmoother: sigma must be a finite number of frames");
    this.#sigma = sigma;
    if (centered !== undefined) {
      if (typeof centered !== "boolean") throw new TypeError("GaussianGazeSmoother: centered must be a boolean");
      this.#centered = centered;
    }
  }

  /** The Gaussian's standard deviation in frames. */
  get sigma(): number {
    return this.#sigma;
  }

  /** Whether the readings after the frame are used too. */
  get centered(): boolean {
    return this.#centered;
  }

  /** Returns `readings` smoothed at `frameIndex` over the readings at or before it (all of them when `centered`); null
   *  when no reading is at `frameIndex`. Where the weighted directions cancel out, the direction of the reading at
   *  `frameIndex` is kept. `halfAngle` gives each reading's cone. */
  smooth<H extends TrackedHead>(
    readings: readonly HeadReading<H>[],
    frameIndex: number,
    halfAngle: (reading: HeadReading<H>) => number,
  ): SmoothedGaze | null {
    const sigma = this.#sigma,
      centered = this.#centered;
    const here = readings.find((reading) => reading.frameIndex === frameIndex);
    if (!here) return null;
    const own = here.direction;
    if (!(sigma > 0))
      return { box: [...here.box] as Box, direction: [own[0], own[1], own[2]], halfAngle: halfAngle(here) };
    const direction = [0, 0, 0],
      box = [0, 0, 0, 0];
    let total = 0,
      angle = 0;
    for (const reading of readings) {
      const offset = reading.frameIndex - frameIndex;
      if (offset > 0 && !centered) continue;
      const weight = Math.exp(-0.5 * (offset / sigma) ** 2);
      for (let k = 0; k < 3; k++) direction[k] += weight * reading.direction[k];
      for (let k = 0; k < 4; k++) box[k] += weight * reading.box[k];
      angle += weight * halfAngle(reading);
      total += weight;
    }
    const length = Math.hypot(...direction);
    return {
      box: [box[0] / total, box[1] / total, box[2] / total, box[3] / total],
      direction:
        length > 0 ? [direction[0] / length, direction[1] / length, direction[2] / length] : [own[0], own[1], own[2]],
      halfAngle: angle / total,
    };
  }
}
