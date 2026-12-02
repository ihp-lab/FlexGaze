// What both stages of the pipeline share: loading, the queue of frames, canceling and releasing. A stage is made by the
// worker's entry script once the worker is told to load, and from then on it is handed every message the caller's
// thread sends.
//
// Frames: a frame waiting its turn is held only by its record, and the queue holds just its id, so a cancel that
// removes the record lets go of the frame's pixels at once, and the calls the caller's thread lets in flight bound the
// pixels held. One loop works through the queue in the order frames came, while there are any. A frame that has not
// started is answered "cancelled" by its cancel at once; a frame that has started is aborted where it runs, and is
// answered "cancelled" once its work there has settled. Every frame taken ends in exactly one "result", "error",
// "too-large" or "cancelled" message. A frame's work that rejects outside its own error handling is reported as
// "fatal", and the queue goes on.
//
// Services: the stage's Startup creates the store and the fetch from the load's specs in this worker, each only when
// this stage first needs it, so a stage with no file to fetch never creates a fetch.
//
// Releasing: the stage aborts its loading signal and cancels every frame it holds. From then on no frame is taken: one
// that arrives later has its ImageBitmap closed and is not answered, since the caller's thread settles every call still
// in flight once the workers are gone. Once loading and the frames in hand have ended, the stage closes everything it
// holds side by side, each failure swallowed on its own, and answers "closed"; the caller's thread then ends the
// worker.

import { messageOf, packageFailure, toWire } from "../errors/error-classification.js";
import type { LoadProgress } from "../estimator/common-options.js";
import { Startup } from "../loading/startup.js";
import { WebGpuDevices } from "../runtime/webgpu-devices.js";
import type { FrameMessage, FromWorker, LoadMessage, StageMessage } from "./protocol.js";

/** How a stage reaches the caller's thread and the other stage. */
export interface StageLink {
  /** Posts to the caller's thread. */
  post(message: FromWorker, transfer?: Transferable[]): void;
  /** This worker's end of the channel between the stages. */
  readonly port: MessagePort;
}

/** One stage of the pipeline, holding the frames of type `Held` it is given. */
export abstract class PipelineStage<Held extends { readonly id: number }> {
  protected readonly link: StageLink;
  /** Aborted by "release"; downloads, session starts and the factories' contexts take its signal. */
  protected readonly loadController = new AbortController();
  /** This stage's WebGPU devices: the ones its Startup starts, and the adapter probe its runtime import asks. */
  protected readonly webGpu = new WebGpuDevices();
  /** This stage's load, on the loading signal. */
  protected readonly startup: Startup;
  /** The frames this stage holds and has not answered. */
  readonly #frames = new Map<number, HeldFrame<Held>>();
  /** The ids of the frames waiting their turn, in the order they came. */
  readonly #waiting = new Set<number>();
  /** What works through the waiting frames, while there are any. */
  #serving: Promise<void> | null = null;
  #loaded: Promise<void> = Promise.resolve();
  #releasing: Promise<void> | null = null;

  protected constructor(link: StageLink, load: LoadMessage) {
    this.link = link;
    this.startup = new Startup({
      cache: load.cache === null ? null : { kind: "spec", spec: load.cache },
      cacheSharesNoBuffers: load.cacheSharesNoBuffers,
      fetch: load.fetch === null ? null : { kind: "spec", spec: load.fetch },
      webGpu: this.webGpu,
      verifyBackends: load.role === "detect" && load.verifyBackends,
      signal: this.loadController.signal,
      report: (progress) => this.report(progress),
      failed: (error) => this.postError(error),
    });
  }

  /** Loads; a load that fails is answered by an "error" without an id. */
  start(): void {
    this.#loaded = this.load();
    this.#loaded.catch((error: unknown) => this.postError(error));
  }

  /** Handles a message from the caller's thread: a frame is recorded and queued; a cancel is handled here when this
   *  stage holds the frame and otherwise passed on; "release" releases. */
  receive(message: StageMessage): void {
    if (message.type === "frame") {
      this.receiveFrame(message);
    } else if (message.type === "cancel") {
      if (!this.cancel(message.id)) this.passCancelOn(message.id);
    } else {
      this.#release().catch((error: unknown) => this.postFatal(error));
    }
  }

  /** Downloads, starts and answers "ready". */
  protected abstract load(): Promise<void>;

  /** Runs this stage's work on the frame `id` when its turn comes. */
  protected abstract work(id: number): Promise<void>;

  /** Returns what this stage started and closes when it releases. */
  protected abstract owned(): readonly { close(): Promise<void> }[];

  /** Takes a frame the caller's thread sent. */
  protected abstract receiveFrame(message: FrameMessage): void;

  /** Passes on the cancel of a frame this stage does not hold. A stage with no stage after it does nothing: the frame
   *  has been answered already. */
  protected passCancelOn(id: number): void {}

  /** Records a frame and queues it for its turn, starting the loop when nothing is working through the queue. `bitmap`
   *  is the ImageBitmap the frame carries, closed when the frame is answered before its turn. Once releasing has begun,
   *  the frame is not taken: its ImageBitmap is closed at once. */
  protected queue(message: Held, bitmap: ImageBitmap | undefined): void {
    if (this.loadController.signal.aborted) {
      bitmap?.close();
      return;
    }
    const id = message.id;
    this.#frames.set(id, { message, controller: new AbortController(), started: false, bitmap });
    this.#waiting.add(id);
    if (this.#serving !== null) return;
    this.#serving = this.#serve().finally(() => {
      this.#serving = null;
    });
  }

  /** Returns the message of the frame `id` as its turn comes, taken out of its record, with the signal that aborts its
   *  work; or null when the frame has been answered before its turn. */
  protected take(id: number): { message: Held; signal: AbortSignal } | null {
    const frame = this.#frames.get(id);
    if (frame === undefined || frame.message === null) return null;
    const message = frame.message;
    frame.message = null;
    frame.started = true;
    return { message, signal: frame.controller.signal };
  }

  /** Lets go of the record of the frame `id`, about to be answered. */
  protected forget(id: number): void {
    this.#frames.delete(id);
  }

  /** Cancels a held frame: answers it at once when it has not started, otherwise aborts it where it runs. Returns
   *  whether this stage holds the frame. */
  protected cancel(id: number): boolean {
    const frame = this.#frames.get(id);
    if (frame === undefined) return false;
    if (frame.started) frame.controller.abort();
    else this.#drop(id, frame);
    return true;
  }

  /** Tells the caller's thread a step of loading. */
  protected report(progress: LoadProgress): void {
    this.link.post({ type: "progress", progress });
  }

  /** Answers an error: a frame's with its id (stage "inference"), loading's without one (stage "start"). An error the
   *  stage's steps classified crosses as it is; anything else is classified for that stage first. */
  protected postError(error: unknown, id?: number): void {
    const stage = id === undefined ? "start" : "inference";
    this.link.post({
      type: "error",
      ...(id === undefined ? {} : { id }),
      error: toWire(packageFailure(stage, null, error), { stage }),
    });
  }

  /** Tells the caller's thread that this worker can no longer be relied on. */
  protected postFatal(error: unknown): void {
    this.link.post({ type: "fatal", message: `A pipeline worker failed: ${messageOf(error)}` });
  }

  /** Returns `promise`, or rejects with the loading signal's reason once that signal aborts. */
  protected untilAborted<T>(promise: Promise<T>): Promise<T> {
    const signal = this.loadController.signal;
    if (signal.aborted) return Promise.reject(signal.reason);
    return new Promise<T>((resolve, reject) => {
      const onAbort = (): void => reject(signal.reason);
      signal.addEventListener("abort", onAbort, { once: true });
      promise.then(resolve, reject).finally(() => signal.removeEventListener("abort", onAbort));
    });
  }

  /** Works through the waiting frames one at a time, in the order they came, until none is left. */
  async #serve(): Promise<void> {
    for (let next = this.#waiting.values().next(); !next.done; next = this.#waiting.values().next()) {
      const id = next.value;
      this.#waiting.delete(id);
      try {
        await this.work(id);
      } catch (error) {
        this.postFatal(error);
      }
    }
  }

  /** Answers a frame that has not started as canceled, now, letting go of its pixels. */
  #drop(id: number, frame: HeldFrame<Held>): void {
    this.#frames.delete(id);
    this.#waiting.delete(id);
    frame.message = null;
    frame.controller.abort();
    frame.bitmap?.close();
    this.link.post({ type: "cancelled", id });
  }

  /** Stops loading, cancels the frames this stage holds, lets loading and the frames in hand end, then closes what this
   *  stage started and what its load created side by side, and answers "closed" once all of that has settled. */
  #release(): Promise<void> {
    this.#releasing ??= (async () => {
      this.loadController.abort(new DOMException("The pipeline was closed.", "AbortError"));
      for (const id of [...this.#frames.keys()]) this.cancel(id);
      await this.#loaded.catch(() => {});
      while (this.#serving !== null) await this.#serving;
      const closing = this.owned().map((started) =>
        Promise.resolve()
          .then(() => started.close())
          .catch(() => {}),
      );
      await Promise.all([...closing, this.startup.release()]);
      this.link.post({ type: "closed" });
    })();
    return this.#releasing;
  }
}

/** A frame a stage holds: its message until its turn comes, its cancel, whether its turn has come, and the ImageBitmap
 *  it carries. */
interface HeldFrame<Held> {
  message: Held | null;
  controller: AbortController;
  started: boolean;
  bitmap: ImageBitmap | undefined;
}
