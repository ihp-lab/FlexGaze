// What a head tracker is: it links the heads of each frame of a video or a camera into tracks across frames, and hands
// out each track's readings, which a `GazeSmoother` smooths over time and a `HeadNumbering` numbers by their track ids.
// `GreedyHeadTracker` is the built-in one; any object of this shape, a class or an object literal, serves in its place.
// Tracking runs on the thread that consumes the results, the same way in every mode of `FlexGaze`.

import type { Box } from "../contracts/types.js";

/** Links heads across frames into tracks. */
export interface HeadTracker<H extends TrackedHead = TrackedHead> {
  /** The live tracks by id, read-only. */
  readonly tracks: ReadonlyMap<number, HeadTrack<H>>;
  /** Links `heads`, the heads of frame `frameIndex`, to the tracks; `frameIndex` is later than every frame given since
   *  the tracker was made or last reset. Returns one track id per head, in the order of `heads`. The ids are distinct
   *  within the call, and when it returns each of them is a key of `tracks` whose track's last reading is that head's
   *  reading at `frameIndex`, with `headIndex` its place in `heads`. */
  update(heads: readonly H[], frameIndex: number): number[];
  /** Forgets every track; the next `update` may give any frame index. Called after a seek, or whenever frames go
   *  back. */
  reset(): void;
}

/** What a tracker needs of each head: its box and gaze direction. Any other fields ride along in the readings (see
 *  `HeadReading.head`). */
export interface TrackedHead {
  readonly box: Box;
  readonly direction: readonly number[];
}

/** One live track, read-only: its id and its latest readings. */
export interface HeadTrack<H extends TrackedHead = TrackedHead> {
  readonly id: number;
  /** The latest readings, oldest first, at most one per frame. */
  readonly readings: readonly HeadReading<H>[];
}

/** A head as a track holds it at one frame. A reading never changes once a tracker has handed it out, so whoever reads
 *  it, a smoother keeping what it worked out for a reading included, can rely on it.
 *
 *  `box` and `direction` are the geometry that linking and smoothing read: frozen copies of the head's box and
 *  direction, taken when the head was given, so changing the head afterward changes neither. `head` carries the head's
 *  other fields: for a plain record (its prototype is null or has no prototype of its own, as for an object literal or
 *  `Object.create(null)`), a frozen copy of its own fields on the same prototype, whose `box` and `direction` are the
 *  reading's; for any other object, such as an instance of a class, the object given itself, neither frozen nor
 *  changed, so its methods, accessors and private fields work and read the object as it is when they are called. It is
 *  typed read-only either way; `instanceof` narrows a class head back to its class. */
export interface HeadReading<H extends TrackedHead = TrackedHead> {
  readonly box: Readonly<Box>;
  readonly direction: readonly number[];
  readonly head: Readonly<H>;
  /** The frame index the head was given at. */
  readonly frameIndex: number;
  /** The head's place among that frame's heads. */
  readonly headIndex: number;
}
