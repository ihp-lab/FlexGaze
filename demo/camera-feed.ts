// The owner of one of the demo's cameras: the camera input, or the camera taking photos. Every way such a camera is
// turned on, switched, suspended while the page is hidden, given up after a failure or turned off goes through its
// CameraFeed, which alone holds the request in progress, the generation that tells what is still current, the camera
// opened and its state. A request replaced by a newer one, or given up by a suspend, a failure or a close, is aborted
// at once and resolves to false once its camera is stopped; only the latest request reports a failure. The requests of
// all feeds run one after another, so that two requests never wait for a camera at once.
//
// Whoever takes frames from the camera stamps each with the generation and takes frames only while the feed is ready; a
// frame whose stamp is no longer the generation is neither shown nor reported.

import { CameraSource } from "./sources.js";

/** Where a feed's camera stands: off; opening, while a request is in progress; open, the camera of the latest request
 *  running, or turned off while the page is hidden until it is shown; failed, stopped after an error, to be tried
 *  again. */
export type CameraState = "off" | "opening" | "open" | "failed";

/** What a CameraFeed tells: `onOpen(camera, { keepCalibration })` follows every request whose camera opened, with the
 *  feed ready unless the page is hidden. `keepCalibration` is true only when resume() opened the same device again (as
 *  its device id shows) and the feed was neither off nor failed since; a camera opened by open() is always calibrated
 *  afresh. `onEnded(camera)` follows the open camera stopping by itself, the feed failed by then. */
export interface CameraFeedOptions {
  onOpen?: (camera: CameraSource, handover: { keepCalibration: boolean }) => void;
  onEnded?: (camera: CameraSource) => void;
}

// The work of every feed under way: a request waits for all of it begun before, then adds its own.
let underWay: Promise<void> = Promise.resolve();

export class CameraFeed {
  #state: CameraState = "off";
  #source: CameraSource | null = null;
  // The device the latest request asked for, as it asked: null for the browser's choice. resume() asks for it again.
  #requestedDeviceId: string | null = null;
  // The device id of the camera that opened last, kept once the feed is off or failed; null until a camera opened, or
  // when the camera told none.
  #lastOpenedDeviceId: string | null = null;
  // Raised by every request, suspend, failure and close.
  #generation = 0;
  // Aborts the request in progress; null while none is.
  #pending: AbortController | null = null;
  // Settles once the latest request has ended, however it ended.
  #requesting: Promise<void> = Promise.resolve();
  #suspended = false;
  // Settles once the suspend that turned the camera off has wound down: the camera off and the request it gave up
  // ended.
  #suspending: Promise<void> = Promise.resolve();
  readonly #onOpen: CameraFeedOptions["onOpen"];
  readonly #onEnded: CameraFeedOptions["onEnded"];

  constructor({ onOpen, onEnded }: CameraFeedOptions = {}) {
    this.#onOpen = onOpen;
    this.#onEnded = onEnded;
  }

  get state(): CameraState {
    return this.#state;
  }

  /** The camera, once a request opened it; kept while a request switches or reopens it, null while the feed is off or
   *  failed. */
  get source(): CameraSource | null {
    return this.#source;
  }

  /** The device the latest request asked for, as it asked: null for the browser's choice. Try again makes that request
   *  again. */
  get requestedDeviceId(): string | null {
    return this.#requestedDeviceId;
  }

  /** The device to show as chosen: the one the latest request asked for, or, for the browser's choice, the device of
   *  the camera that opened last; null when no camera that told its device has opened. */
  get deviceId(): string | null {
    return this.#requestedDeviceId ?? this.#lastOpenedDeviceId;
  }

  /** The number that tells what is still current: a request or a frame taken from the camera is current only while this
   *  stays the same. */
  get generation(): number {
    return this.#generation;
  }

  /** Whether the camera is off while the page is hidden, for resume() to open again. */
  get suspended(): boolean {
    return this.#suspended;
  }

  /** Whether frames may be taken from the camera: the camera of the latest request is open and running. It becomes
   *  ready only as `onOpen` is called, which hands it over before any frame is taken. */
  get ready(): boolean {
    return this.#state === "open" && !this.#suspended;
  }

  /** Turns the camera on, or switches it to `deviceId` (null for the browser's choice). Resolves to true once it
   *  opened, to false when the request was given up first; rejects when it could not be opened, the feed failed by
   *  then. */
  open(deviceId: string | null = null): Promise<boolean> {
    this.#suspended = false;
    return this.#ask(deviceId, "open");
  }

  /** Opens the camera again once the page is shown, asking for the device the latest request asked for; as open()
   *  otherwise. Resolves to false at once when the camera is not suspended. */
  resume(): Promise<boolean> {
    if (!this.#suspended) return Promise.resolve(false);
    this.#suspended = false;
    return this.#ask(this.#requestedDeviceId, "resume");
  }

  /** Turns the camera off while the page is hidden. A request in progress is given up, for resume() to make again, and
   *  frames taken before are no longer current. Resolves once the camera is off and the request given up has ended; a
   *  second suspend returns the promise of the first. */
  suspend(): Promise<void> {
    if (this.#suspended) return this.#suspending;
    if (this.#state === "off" || this.#state === "failed") return Promise.resolve();
    this.#raise();
    this.#pending?.abort();
    this.#pending = null;
    const suspending = this.#source?.suspend();
    this.#suspended = true;
    this.#suspending = this.#addUnderWay(Promise.all([suspending, this.#requesting]).then(() => {}));
    return this.#suspending;
  }

  /** Gives the camera up after a failure: turns it off and fails the feed. Resolves once the camera is off and the
   *  request given up has ended. */
  fail(): Promise<void> {
    return this.#end("failed");
  }

  /** Turns the camera off. Resolves once it is off and the request given up has ended. */
  close(): Promise<void> {
    return this.#end("off");
  }

  /** Makes a request for `deviceId` on behalf of open() or resume(), as `reason` says. The request switches the camera
   *  kept to `deviceId`, or opens one when there is none; it begins once the work of every feed begun before it has
   *  ended, unless it is given up first. */
  #ask(deviceId: string | null, reason: CameraRequest["reason"]): Promise<boolean> {
    const generation = this.#raise();
    this.#pending?.abort();
    const controller = (this.#pending = new AbortController());
    this.#state = "opening";
    this.#requestedDeviceId = deviceId;
    const request = underWay.then(() =>
      generation === this.#generation ? this.#request({ generation, reason, deviceId, controller }) : false,
    );
    this.#requesting = request.then(
      () => {},
      () => {},
    );
    return this.#addUnderWay(request);
  }

  /** The request numbered `generation` (see #ask()), begun in its turn. */
  async #request({ generation, reason, deviceId, controller }: CameraRequest): Promise<boolean> {
    const current = this.#source;
    const { signal } = controller;
    let opened: CameraSource | void;
    try {
      opened = await (current ? current.openDevice(deviceId, { signal }) : CameraSource.open(deviceId, { signal }));
    } catch (error) {
      if (generation !== this.#generation) return false;
      await this.#turnOff("failed");
      throw error;
    }
    if (generation !== this.#generation) {
      // A camera opened afresh for a request given up as it opened.
      await opened?.close();
      return false;
    }
    const source = (opened ?? current)!;
    this.#pending = null;
    this.#source = source;
    source.onEnded = () => this.#ended(source, generation);
    this.#state = "open";
    // Only a camera reopened once the page is shown keeps its calibration, and only when its device id confirms the
    // same device.
    const keepCalibration =
      reason === "resume" && !!current && !!source.deviceId && source.deviceId === this.#lastOpenedDeviceId;
    this.#lastOpenedDeviceId = source.deviceId || null;
    // A camera that opens while the page is hidden is off until the page is shown.
    if (document.hidden) this.suspend();
    this.#onOpen?.(source, { keepCalibration });
    return true;
  }

  /** Raises the generation and returns it. */
  #raise(): number {
    return ++this.#generation;
  }

  /** Counts `work` among the work of every feed under way (see #ask()) and returns it. */
  #addUnderWay<T>(work: Promise<T>): Promise<T> {
    underWay = Promise.allSettled([underWay, work]).then(() => {});
    return work;
  }

  /** Turns the camera off, leaving the feed `state`; resolves once it is off and the request given up has ended. */
  #end(state: "off" | "failed"): Promise<void> {
    return this.#addUnderWay(Promise.all([this.#turnOff(state), this.#requesting]).then(() => {}));
  }

  /** Turns the camera off, leaving the feed `state`, and gives up the request in progress; resolves once the camera is
   *  off. */
  #turnOff(state: "off" | "failed"): Promise<void> {
    this.#raise();
    this.#pending?.abort();
    this.#pending = null;
    const closing = this.#source?.close() ?? Promise.resolve();
    this.#source = null;
    this.#suspended = false;
    this.#state = state;
    return closing;
  }

  /** Handles the camera of request `generation` stopping by itself: fails the feed only while that camera is still the
   *  one open and nothing was asked of the feed since. */
  #ended(source: CameraSource, generation: number): void {
    if (source !== this.#source || this.#state !== "open" || generation !== this.#generation) return;
    this.fail();
    this.#onEnded?.(source);
  }
}

/** A request of a feed: its generation, whether open() or resume() asked for it, the device it asks for (null for the
 *  browser's choice), and the controller that gives it up. */
interface CameraRequest {
  generation: number;
  reason: "open" | "resume";
  deviceId: string | null;
  controller: AbortController;
}
