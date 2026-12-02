// The built-in head tracker. Every frame's heads are matched greedily, best score first, to the tracks seen within the
// last `maxGap` + 1 frames. A track's box is carried forward at its velocity (the moves of its last boxes, halved for
// each frame beyond the first so a long gap does not overshoot); a head matches when its box overlaps the carried box
// by IoU >= 0.3, or failing that, when its center lies within 0.6 box sides of it and the sides differ by less than a
// factor of 1.6. A track takes at most one head per frame; a head left over starts a new track, numbered from 0 up
// since the tracker was made or last reset.
//
// `tracks` is a view without the methods that change a map, and its tracks show only their id and readings: each read
// of a track's readings gives a new array of the frozen readings, made as `HeadReading` describes. Linking reads only
// the readings' own box and direction, so nothing a caller does to the heads it gave or to the readings it reads
// changes later linking.

import type { Box } from "../contracts/types.js";
import { iou } from "../core/boxes.js";
import type { HeadReading, HeadTrack, HeadTracker, TrackedHead } from "./head-tracker.js";

const IOU_GATE = 0.3;
const CENTER_GATE = 0.6;
const SIZE_GATE = 1.6;

/** Head tracks across frames, linked greedily by carried boxes. */
export class GreedyHeadTracker<H extends TrackedHead = TrackedHead> implements HeadTracker<H> {
  /** The most frames a head may go unseen and keep its track, a whole number from 0 up; may be changed between frames,
   *  and `update` refuses any other value with a TypeError before it changes anything. */
  maxGap = 15;
  readonly #maxReadingsPerTrack: number = 48;
  readonly #tracks = new Map<number, Track<H>>();
  readonly #view = new TrackMap<H>(this.#tracks);
  #nextId = 0;
  /** The frame index of the last `update` since the tracker was made or last reset, or null for none. */
  #lastFrameIndex: number | null = null;

  /** @param options.maxGap the most frames a head may go unseen and keep its track (15): a whole number from 0 up;
   *    anything else throws a TypeError.
   *  @param options.maxReadingsPerTrack readings kept per track, enough for the widest smoothing (48): a whole number
   *    from 1 up, so that every track `update` returns holds the frame's reading; anything else throws a TypeError. */
  constructor({
    maxGap,
    maxReadingsPerTrack,
  }: { readonly maxGap?: number; readonly maxReadingsPerTrack?: number } = {}) {
    if (maxReadingsPerTrack !== undefined && !(Number.isSafeInteger(maxReadingsPerTrack) && maxReadingsPerTrack >= 1))
      throw new TypeError(
        `GreedyHeadTracker: maxReadingsPerTrack must be a positive whole number, got ${String(maxReadingsPerTrack)}`,
      );
    if (maxGap !== undefined) this.maxGap = checkedMaxGap(maxGap);
    if (maxReadingsPerTrack !== undefined) this.#maxReadingsPerTrack = maxReadingsPerTrack;
  }

  /** Readings kept per track. */
  get maxReadingsPerTrack(): number {
    return this.#maxReadingsPerTrack;
  }

  /** The live tracks by id: a read-only view of them, the same object for the tracker's life, that shows the tracks as
   *  they are now. */
  get tracks(): ReadonlyMap<number, HeadTrack<H>> {
    return this.#view;
  }

  /** Links the heads of frame `frameIndex`, later than every frame given since the tracker was made or last reset;
   *  returns their track ids in order, as `HeadTracker.update` describes. A `frameIndex` that is not a finite number,
   *  or not later than the last one given, throws a TypeError before anything changes. */
  update(heads: readonly H[], frameIndex: number): number[] {
    const maxGap = checkedMaxGap(this.maxGap);
    if (!Number.isFinite(frameIndex))
      throw new TypeError(`GreedyHeadTracker: frameIndex must be a finite number, got ${String(frameIndex)}`);
    const last = this.#lastFrameIndex;
    if (last !== null && !(frameIndex > last))
      throw new TypeError(`GreedyHeadTracker: frameIndex ${frameIndex} is not later than frame ${last}`);
    const readings = heads.map((head, i) => readingOf(head, frameIndex, i));
    this.#lastFrameIndex = frameIndex;
    const candidates: [number, number, number][] = [];
    for (const [id, track] of this.#tracks) {
      const gap = frameIndex - track.lastFrameIndex;
      if (gap > maxGap + 1) {
        this.#tracks.delete(id);
        continue;
      }
      const carried = track.carriedBox(gap);
      readings.forEach(({ box }, i) => {
        const overlap = iou(box, carried);
        const ratio = longerSide(box) / Math.max(longerSide(carried), 1e-6);
        const distance =
          Math.hypot((box[0] + box[2] - carried[0] - carried[2]) / 2, (box[1] + box[3] - carried[1] - carried[3]) / 2) /
          Math.max(longerSide(carried), 1e-6);
        let score: number | null = null;
        if (overlap >= IOU_GATE) score = 1 + overlap - 0.01 * gap;
        else if (distance <= CENTER_GATE && ratio >= 1 / SIZE_GATE && ratio <= SIZE_GATE)
          score = 1 - distance - 0.01 * gap;
        if (score !== null) candidates.push([score, i, id]);
      });
    }
    // Best score first; ties go to the later head, then the later track, as a reverse sort of tuples does.
    candidates.sort((a, b) => b[0] - a[0] || b[1] - a[1] || b[2] - a[2]);
    const ids: (number | null)[] = new Array<number | null>(heads.length).fill(null),
      taken = new Set<number>();
    for (const [, i, id] of candidates) {
      if (ids[i] !== null || taken.has(id)) continue;
      ids[i] = id;
      taken.add(id);
    }
    return readings.map((reading, i) => {
      let id = ids[i];
      let track: Track<H>;
      if (id === null) {
        id = this.#nextId++;
        track = new Track<H>(id, reading.box, frameIndex);
        this.#tracks.set(id, track);
      } else {
        // Every linked id is a live track: tracks gone stale were dropped before linking.
        track = this.#tracks.get(id)!;
        track.follow(reading.box, frameIndex);
      }
      track.record(reading, this.#maxReadingsPerTrack);
      return id;
    });
  }

  /** Forgets every track; ids start again from 0, and the next `update` may give any frame index. */
  reset(): void {
    this.#tracks.clear();
    this.#nextId = 0;
    this.#lastFrameIndex = null;
  }
}

/** A track as the tracker keeps it: its readings and what linking moves along. It is never handed out; callers see its
 *  `view`. */
class Track<H extends TrackedHead> {
  readonly id: number;
  /** What callers see of this track: a frozen object of its id and its readings, and nothing that moves it. */
  readonly view: HeadTrack<H>;
  #lastBox: Readonly<Box>;
  #lastFrameIndex: number;
  #velocity: [number, number] = [0, 0];
  readonly #readings: HeadReading<H>[] = [];

  /** @param box a frozen box, which nothing changes. */
  constructor(id: number, box: Readonly<Box>, frameIndex: number) {
    this.id = id;
    const track = this;
    this.view = Object.freeze({
      id,
      get readings(): HeadReading<H>[] {
        return track.readings;
      },
    });
    this.#lastBox = box;
    this.#lastFrameIndex = frameIndex;
  }

  /** A copy of the readings, oldest first. */
  get readings(): HeadReading<H>[] {
    return this.#readings.slice();
  }

  /** The frame index the track was last seen at. */
  get lastFrameIndex(): number {
    return this.#lastFrameIndex;
  }

  /** Returns the last box carried forward by `frames` frames at the track's velocity. */
  carriedBox(frames: number): Box {
    const v = this.#velocity,
      last = this.#lastBox;
    const shift = [v[0] * frames * 0.5 ** Math.max(0, frames - 1), v[1] * frames * 0.5 ** Math.max(0, frames - 1)];
    return [last[0] + shift[0], last[1] + shift[1], last[2] + shift[0], last[3] + shift[1]];
  }

  /** Moves the track to `box`, a frozen box, at frame `frameIndex`, updating its velocity. */
  follow(box: Readonly<Box>, frameIndex: number): void {
    const k = frameIndex - this.#lastFrameIndex;
    const before = this.#lastBox,
      v = this.#velocity;
    const move = [
      ((box[0] + box[2]) / 2 - (before[0] + before[2]) / 2) / k,
      ((box[1] + box[3]) / 2 - (before[1] + before[3]) / 2) / k,
    ];
    this.#velocity = [0.5 * v[0] + 0.5 * move[0], 0.5 * v[1] + 0.5 * move[1]];
    this.#lastBox = box;
    this.#lastFrameIndex = frameIndex;
  }

  /** Keeps `reading`, forgetting the oldest beyond `maxReadings`. */
  record(reading: HeadReading<H>, maxReadings: number): void {
    this.#readings.push(reading);
    if (this.#readings.length > maxReadings) this.#readings.shift();
  }
}

/** The tracker's live tracks as a read-only map of their views: it reads through to the tracker's map and has none of
 *  the methods that change one. */
class TrackMap<H extends TrackedHead> implements ReadonlyMap<number, HeadTrack<H>> {
  readonly #tracks: ReadonlyMap<number, Track<H>>;

  constructor(tracks: ReadonlyMap<number, Track<H>>) {
    this.#tracks = tracks;
  }

  get size(): number {
    return this.#tracks.size;
  }

  get(id: number): HeadTrack<H> | undefined {
    return this.#tracks.get(id)?.view;
  }

  has(id: number): boolean {
    return this.#tracks.has(id);
  }

  forEach(
    callback: (track: HeadTrack<H>, id: number, map: ReadonlyMap<number, HeadTrack<H>>) => void,
    thisArg?: unknown,
  ): void {
    for (const [id, track] of this.#tracks) callback.call(thisArg, track.view, id, this);
  }

  *entries(): MapIterator<[number, HeadTrack<H>]> {
    for (const [id, track] of this.#tracks) yield [id, track.view];
  }

  keys(): MapIterator<number> {
    return this.#tracks.keys();
  }

  *values(): MapIterator<HeadTrack<H>> {
    for (const track of this.#tracks.values()) yield track.view;
  }

  [Symbol.iterator](): MapIterator<[number, HeadTrack<H>]> {
    return this.entries();
  }
}

/** Returns `maxGap` when it is a whole number from 0 up; otherwise throws a TypeError. */
function checkedMaxGap(maxGap: unknown): number {
  if (!(Number.isSafeInteger(maxGap) && (maxGap as number) >= 0))
    throw new TypeError(`GreedyHeadTracker: maxGap must be a whole number from 0 up, got ${String(maxGap)}`);
  return maxGap as number;
}

/** Returns the frozen reading of `head`, the frame's `headIndex`-th head at `frameIndex`, as `HeadReading` describes
 *  it. */
function readingOf<H extends TrackedHead>(head: H, frameIndex: number, headIndex: number): HeadReading<H> {
  const box = Object.freeze([...head.box] as Box),
    direction = Object.freeze([...head.direction]);
  return Object.freeze({
    box,
    direction,
    head: isPlainRecord(head) ? frozenCopy(head, box, direction) : head,
    frameIndex,
    headIndex,
  });
}

function longerSide(box: Readonly<Box>): number {
  return Math.max(box[2] - box[0], box[3] - box[1]);
}

/** Returns whether `head` is a plain record: its prototype is null or has no prototype of its own, as for an object
 *  literal or `Object.create(null)`. Such an object carries no private fields and no internal slots that a copy of its
 *  own properties would lose. */
function isPlainRecord(head: object): boolean {
  const prototype = Object.getPrototypeOf(head) as object | null;
  return prototype === null || Object.getPrototypeOf(prototype) === null;
}

/** Returns a frozen copy of the own fields of `head`, on its prototype, holding `box` and `direction` in place of its
 *  own. */
function frozenCopy<H extends TrackedHead>(head: H, box: Readonly<Box>, direction: readonly number[]): Readonly<H> {
  const fields: PropertyDescriptorMap = Object.getOwnPropertyDescriptors(head);
  fields.box = { value: box, enumerable: true, writable: true, configurable: true };
  fields.direction = { value: direction, enumerable: true, writable: true, configurable: true };
  return Object.freeze(Object.create(Object.getPrototypeOf(head) as object | null, fields) as H);
}
