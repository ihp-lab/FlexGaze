// What a gaze smoother is: it smooths one track's readings into a head's gaze at one frame. `GaussianGazeSmoother` is
// the built-in one; any object of this shape, a class or an object literal, serves in its place, and a class may be a
// `HeadTracker` and a `GazeSmoother` at once. Smoothing runs on the thread that consumes the results, the same way in
// every mode of `FlexGaze`.

import type { Box, Direction } from "../contracts/types.js";
import type { HeadReading, TrackedHead } from "./head-tracker.js";

/** Smooths a track's readings into a head's gaze at one frame. */
export interface GazeSmoother<H extends TrackedHead = TrackedHead> {
  /** Returns `readings`, one track's readings oldest first (as `HeadTrack.readings` gives them), smoothed at frame
   *  `frameIndex` from their `box` and `direction`; `halfAngle` gives each reading's cone half-angle. Null where the
   *  smoother gives nothing at that frame, such as when no reading is at it.
   *
   *  The result is a function of the arguments: given the same readings, frame and half-angles again it gives the same
   *  result, however often and in whatever order the calls come. Callers rely on this. A picture is drawn again at a
   *  frame already drawn, when only the look changes, and the readings are smoothed again; after a seek, or whenever
   *  the caller resets its tracker, the tracks start over and their readings begin at the frame of the reset, which may
   *  be earlier than frames smoothed before. A smoother that filters recursively, such as an exponential or a One Euro
   *  filter, runs its filter over `readings` on each call rather than keeping state between calls. */
  smooth(
    readings: readonly HeadReading<H>[],
    frameIndex: number,
    halfAngle: (reading: HeadReading<H>) => number,
  ): SmoothedGaze | null;
}

/** A head's gaze smoothed at one frame: its box, direction and cone half-angle. */
export interface SmoothedGaze {
  box: Box;
  direction: Direction;
  halfAngle: number;
}
