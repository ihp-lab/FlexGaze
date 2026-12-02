// The three pictures the demo reads: an image, a video file and a camera. Each has an `element` to show (a canvas), a
// `width` and `height` (a video also a `poster`, its first frame, or null), and `capture()`, which resolves to {
// bitmap, returnBitmap } for the frame to process next. The video and the camera call `onFrame` when a frame is ready.
// The canvas shows only processed frames, handed back with their predictions to `present()`, so the drawing always
// belongs to the frame under it.
//
// `openVideo` reads MP4 and MOV files with WebCodecs (webcodecs-video-source.js, loaded only then). A camera plays
// through a <video> laid under the canvas, which stays opaque: browsers may skip the frames of a video they consider
// invisible.
//
// A video never skips a frame and plays as fast as frames are processed, but never faster than the file's own pace
// unless it is set to play as fast as computed. A camera keeps running; FlexGaze takes the newest frame each time, and
// frames that arrive while it is busy are dropped.

import type { VideoFrameStamp, WebCodecsVideoSource } from "./webcodecs-video-source.js";

/** A frame to process: `returnBitmap` asks FlexGaze to hand the bitmap back for present(). A video's frame carries its
 *  `stamp`, which goes back to present() with the bitmap. */
export interface Capture {
  bitmap: ImageBitmap;
  returnBitmap: boolean;
  stamp?: VideoFrameStamp;
}

/** A camera the browser lists. */
export interface CameraDevice {
  deviceId: string;
  label: string;
}

/** What present() draws on: the source's canvas. */
export interface Presenter {
  element: HTMLCanvasElement;
}

/** How a promise settled. */
export type Outcome<T> = { value: T } | { error: unknown };

// The largest picture every supported browser draws and reads: at most this many pixels a side and in all. FlexGaze,
// asked to shrink a larger image, shrinks it within both, and an image is shown within both.
const SHRUNK_SIDE = 4096;
const SHRUNK_AREA = 16777216;

const RATE_WINDOW_MS = 5000;
// The errors a source's capture() rejects with for a frame it gives up itself; see frameGivenUp().
const GIVEN_UP = new WeakSet<object>();

/** Frames per second from the mean step between the frames of the last five seconds, or null with fewer than two. */
export class FpsMeter {
  readonly #times: number[] = [];

  tick(now: number = performance.now()): void {
    this.#times.push(now);
  }

  rate(now: number = performance.now()): number | null {
    while (this.#times.length && this.#times[0] <= now - RATE_WINDOW_MS) this.#times.shift();
    // With no times the span is NaN, and unused.
    const span = this.#times.at(-1)! - this.#times[0];
    return this.#times.length >= 2 && span > 0 ? ((this.#times.length - 1) * 1000) / span : null;
  }
}

export class ImageSource {
  readonly #bitmap: ImageBitmap;
  readonly #width: number;
  readonly #height: number;
  readonly #element: HTMLCanvasElement;

  constructor(bitmap: ImageBitmap, shown: ImageBitmap) {
    this.#bitmap = bitmap;
    this.#width = bitmap.width;
    this.#height = bitmap.height;
    // `shown` is always closed here; open() closes `bitmap` when this fails.
    try {
      const { width, height } = shown;
      const scale = Math.min(1, SHRUNK_SIDE / Math.max(width, height), Math.sqrt(SHRUNK_AREA / (width * height)));
      this.#element = canvas(Math.max(1, Math.floor(width * scale)), Math.max(1, Math.floor(height * scale)));
      this.#element.getContext("2d")!.drawImage(shown, 0, 0, this.#element.width, this.#element.height);
    } finally {
      shown.close();
    }
  }

  get width(): number {
    return this.#width;
  }

  get height(): number {
    return this.#height;
  }

  /** The picture as shown: the image at its own size, or scaled down to fit SHRUNK_SIDE and SHRUNK_AREA. `width` and
   *  `height` stay the image's own, which FlexGaze reads and the drawing over the picture is laid out in. */
  get element(): HTMLCanvasElement {
    return this.#element;
  }

  /** Resolves once the file is decoded; rejects when it is not an image the browser can read. The FlexGaze model reads
   *  the file's values unconverted, as OpenCV decodes them; the picture shown is decoded with the browser's color
   *  conversion. Once `signal` aborts, nothing more is decoded, and the opening rejects with the signal's reason. */
  static async open(file: Blob, { signal }: { signal?: AbortSignal } = {}): Promise<ImageSource> {
    signal?.throwIfAborted();
    const bitmap = await createImageBitmap(file, { imageOrientation: "from-image", colorSpaceConversion: "none" });
    let shown: ImageBitmap | undefined;
    try {
      signal?.throwIfAborted();
      shown = await createImageBitmap(file, { imageOrientation: "from-image" });
      signal?.throwIfAborted();
    } catch (error) {
      shown?.close();
      bitmap.close();
      throw error;
    }
    try {
      return new ImageSource(bitmap, shown);
    } catch (error) {
      bitmap.close();
      throw error;
    }
  }

  async capture(): Promise<Capture> {
    return { bitmap: await createImageBitmap(this.#bitmap), returnBitmap: false };
  }

  close(): void {
    this.#bitmap.close();
  }
}

export class CameraSource {
  readonly video = hiddenVideo();
  readonly element = canvas(0, 0);
  stream: MediaStream | null = null;
  // The device of the camera that answered an opening last: the one it tells, or else the one asked for; null when
  // neither names one.
  deviceId: string | null = null;
  closed = false;
  onFrame: (() => void) | null = null;
  onEnded: (() => void) | null = null;
  inputRate = new FpsMeter();
  // Set once a camera is running.
  width = 0;
  height = 0;
  #opening = 0;
  // The openings under way, each until its camera answered and what it opened was stopped or kept.
  readonly #openings = new Set<Promise<void>>();
  // Whether a frame was drawn on the canvas.
  #pictured = false;
  // Ends the wait of the opening in progress, which then rejects as given up; null while none waits.
  #interrupt: (() => void) | null = null;
  // Zero until start(); canceling it then cancels nothing.
  #handle = 0;
  // Called for every frame the camera presents once started.
  readonly #watch = () => {
    this.#handle = this.video.requestVideoFrameCallback(this.#watch);
    this.inputRate.tick();
    this.onFrame?.();
  };

  /** Resolves once the camera is running; rejects when it cannot be opened, and as given up when `signal` aborts first
   *  (see openDevice()). */
  static async open(deviceId: string | null = null, { signal }: { signal?: AbortSignal } = {}): Promise<CameraSource> {
    const source = new CameraSource();
    await source.openDevice(deviceId, { signal });
    return source;
  }

  /** The cameras the browser lists, as [{ deviceId, label }]. */
  static async devices(): Promise<CameraDevice[]> {
    const all = await navigator.mediaDevices.enumerateDevices();
    return all
      .filter((d) => d.kind === "videoinput")
      .map((d, n) => ({ deviceId: d.deviceId, label: d.label || `Camera ${n + 1}` }));
  }

  /** Resolves to the camera's current frame. Rejects as given up (see frameGivenUp()) while the camera is off or has no
   *  frame yet; any other rejection is a failure. */
  async capture(): Promise<Capture> {
    if (!this.stream || this.video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA)
      throw givenUpError("The camera is off.");
    try {
      return { bitmap: await createImageBitmap(this.video), returnBitmap: true };
    } catch (error) {
      if ((error as DOMException).name === "InvalidStateError") throw givenUpError("The camera has no frame yet.");
      throw error;
    }
  }

  /** Draws a processed frame on the canvas, as present() does. */
  present(bitmap: ImageBitmap): void {
    this.#pictured = true;
    present.call(this, bitmap);
  }

  /** Switches to a camera, stopping the current one first. Rejects as given up (an AbortError) when the source is
   *  closed or suspended, another camera is asked for, or `signal` aborts before this one opens; the caller knows such
   *  a rejection by its own request having been given up, not by the error. A camera that stops by itself before this
   *  resolves rejects with a NotReadableError. Whenever it rejects after the camera answered, the camera it opened is
   *  stopped and taken off the video. `onEnded` is called only for the stream this opened, while it is still the
   *  source's stream and no other opening was asked for since. `deviceId` becomes the device the camera tells, or else
   *  the one asked for (null for the browser's choice), and the input frame rate is counted afresh. The camera is asked
   *  for only once every opening given up before has ended. */
  async openDevice(deviceId: string | null, { signal }: { signal?: AbortSignal } = {}): Promise<void> {
    const supersededError = () => new DOMException("The camera was closed.", "AbortError");
    if (signal?.aborted) throw supersededError();
    this.#giveUp();
    const opening = this.#opening;
    const abandon = () => {
      if (opening === this.#opening) this.#giveUp();
    };
    signal?.addEventListener("abort", abandon, { once: true });
    try {
      await this.#openingsEnded();
      if (this.closed || opening !== this.#opening) throw supersededError();
      const open = this.#open(deviceId, opening, supersededError);
      const ended = () => this.#openings.delete(open);
      this.#openings.add(open);
      open.then(ended, ended);
      await open;
    } finally {
      signal?.removeEventListener("abort", abandon);
    }
  }

  /** Turns the camera off while the page is hidden; openDevice() opens a camera again. Resolves once every opening
   *  under way has ended and its camera is stopped. */
  async suspend(): Promise<void> {
    this.#giveUp();
    this.stop();
    this.#stopTracks();
    await this.#openingsEnded();
  }

  /** Watches the camera's frames, asking for each to be processed as it comes; a watch already running is stopped
   *  first. */
  start(): void {
    this.stop();
    this.#handle = this.video.requestVideoFrameCallback(this.#watch);
  }

  stop(): void {
    this.video.cancelVideoFrameCallback(this.#handle);
  }

  /** Turns the camera off for good. Resolves once every opening under way has ended and its camera is stopped. */
  async close(): Promise<void> {
    this.closed = true;
    this.#giveUp();
    this.stop();
    this.#stopTracks();
    this.video.srcObject = null;
    await this.#openingsEnded();
  }

  /** Gives up the opening in progress, if any: its openDevice() rejects as given up. */
  #giveUp(): void {
    this.#opening++;
    const interrupt = this.#interrupt;
    this.#interrupt = null;
    interrupt?.();
  }

  /** Resolves once no opening is under way, those begun meanwhile included. */
  async #openingsEnded(): Promise<void> {
    while (this.#openings.size) await Promise.allSettled([...this.#openings]);
  }

  /** Runs the opening numbered `opening` that openDevice() waits for; see openDevice(). */
  async #open(deviceId: string | null, opening: number, supersededError: () => DOMException): Promise<void> {
    this.#stopTracks();
    const superseded = () => this.closed || opening !== this.#opening;
    const stoppedError = () => new DOMException("The camera stopped while it was opening.", "NotReadableError");
    const video = {
      width: { ideal: 1280 },
      height: { ideal: 720 },
      ...(deviceId ? { deviceId: { exact: deviceId } } : {}),
    };
    let stream: MediaStream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({ video, audio: false });
    } catch (error) {
      throw superseded() ? supersededError() : error;
    }
    try {
      if (superseded()) throw supersededError();
      const track = stream.getVideoTracks()[0];
      // The wait for the video to play also ends when the camera stops or the opening is given up.
      let end!: (error: Error) => void;
      const interrupted = new Promise<never>((_, reject) => (end = reject));
      interrupted.catch(() => {});
      const interrupt = () => end(supersededError());
      let opened = false;
      track.addEventListener("ended", () => {
        if (!opened) end(stoppedError());
        else if (this.stream === stream && opening === this.#opening) this.onEnded?.();
      });
      const stopped = () => track.readyState === "ended";
      if (stopped()) throw stoppedError();
      this.stream = stream;
      this.deviceId = track.getSettings().deviceId || deviceId || null;
      this.video.srcObject = stream;
      this.#interrupt = interrupt;
      try {
        await Promise.race([this.video.play(), interrupted]);
      } finally {
        if (this.#interrupt === interrupt) this.#interrupt = null;
      }
      if (superseded()) throw supersededError();
      if (stopped()) throw stoppedError();
      opened = true;
      // The input frame rate is that of the camera opened, none of the camera before it.
      this.inputRate = new FpsMeter();
      this.width = this.video.videoWidth;
      this.height = this.video.videoHeight;
      // A canvas no frame was drawn on takes the camera's size; one with a picture keeps its size until present() draws
      // the next frame.
      if (!this.#pictured && (this.element.width !== this.width || this.element.height !== this.height)) {
        Object.assign(this.element, { width: this.width, height: this.height });
      }
    } catch (error) {
      stream.getTracks().forEach((track) => track.stop());
      if (this.stream === stream) this.stream = null;
      if (this.video.srcObject === stream) this.video.srcObject = null;
      throw superseded() ? supersededError() : error;
    }
  }

  #stopTracks(): void {
    this.stream?.getTracks().forEach((track) => track.stop());
    this.stream = null;
  }
}

/** Runs the steps of a video source one at a time, each to its end before the next begins, so that a step that calls
 *  out (onFrame, onChange) and is called back meets no other step half done. `post` queues a step (a call of the
 *  source's own, or an event) and runs the queue unless a step is running. `step` runs the part of an async method that
 *  goes on after a wait, at once, as a step of its own (or as part of the running step). `turn` resolves once the steps
 *  queued before it have run. A step that throws from `post` is reported and the queue goes on; one that throws from
 *  `step` throws to its caller once the queue has run. */
export class SerialExecutor {
  readonly #queue: (() => void)[] = [];
  #running = false;

  post(step: () => void): void {
    this.#queue.push(step);
    if (this.#running) return;
    this.#running = true;
    this.#runQueue();
  }

  step<T>(body: () => T): T {
    if (this.#running) return body();
    this.#running = true;
    try {
      return body();
    } finally {
      this.#runQueue();
    }
  }

  turn(): Promise<void> {
    return new Promise((resolve) => this.post(resolve));
  }

  /** Runs the steps queued, including those queued meanwhile, then marks the executor idle. */
  #runQueue(): void {
    try {
      for (let next = this.#queue.shift(); next; next = this.#queue.shift()) {
        try {
          next();
        } catch (error) {
          reportError(error);
        }
      }
    } finally {
      this.#running = false;
    }
  }
}

/** Draws a processed frame on a source's canvas; the bitmap is closed, drawn or not. */
export function present(this: Presenter, bitmap: ImageBitmap): void {
  try {
    if (this.element.width !== bitmap.width || this.element.height !== bitmap.height) {
      Object.assign(this.element, { width: bitmap.width, height: bitmap.height });
    }
    this.element.getContext("2d")!.drawImage(bitmap, 0, 0);
  } finally {
    bitmap.close();
  }
}

/** Opens a video source for the file, decoded with WebCodecs. Rejects when the file is not an MP4 or MOV file the
 *  browser decodes, and when its decoding fails while it opens. Once `signal` aborts, the opening stops and rejects
 *  with the signal's reason after whatever was opened is closed. */
export async function openVideo(file: Blob, { signal }: { signal?: AbortSignal } = {}): Promise<WebCodecsVideoSource> {
  signal?.throwIfAborted();
  try {
    if (!("VideoDecoder" in window && "EncodedVideoChunk" in window) || !(await isoMedia(file)))
      throw new Error("The file is not a video this page decodes.");
    signal?.throwIfAborted();
    const { WebCodecsVideoSource } = await import("./webcodecs-video-source.js");
    return await WebCodecsVideoSource.open(file, { signal });
  } catch (error) {
    throw signal?.aborted ? signal.reason : error;
  }
}

/** Resolves to { value } or { error } once `promise` settles. */
export function settled<T>(promise: Promise<T>): Promise<Outcome<T>> {
  return promise.then(
    (value) => ({ value }),
    (error: unknown) => ({ error }),
  );
}

/** An AbortError saying that a source gave up a frame itself, which frameGivenUp() recognizes. */
export function givenUpError(message: string): DOMException {
  const error = new DOMException(message, "AbortError");
  GIVEN_UP.add(error);
  return error;
}

/** Whether `error` is a source's capture() giving up a frame itself (after a seek, a step, a stop or a camera switch,
 *  or with no new frame to take). Any other rejection, the browser's own AbortErrors included, is a failure. */
export function frameGivenUp(error: unknown): boolean {
  return GIVEN_UP.has(error as object);
}

/** Returns a frame rate as text: whole numbers from 10 up, one decimal below. */
export function formatRate(rate: number): string {
  return rate >= 10 ? String(Math.round(rate)) : rate.toFixed(1);
}

export function canvas(width: number, height: number): HTMLCanvasElement {
  return Object.assign(document.createElement("canvas"), { width, height });
}

function hiddenVideo() {
  const video = document.createElement("video");
  Object.assign(video, { muted: true, playsInline: true, disablePictureInPicture: true });
  video.className = "demo-feed";
  return video;
}

/** Whether the file starts like an ISO base media file (MP4, MOV): its first box is one of these. */
async function isoMedia(file: Blob): Promise<boolean> {
  const head = new Uint8Array(await file.slice(4, 8).arrayBuffer());
  return ["ftyp", "moov", "mdat", "free", "skip", "wide"].includes(String.fromCharCode(...head));
}
