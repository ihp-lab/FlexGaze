// Accepting the `estimate` calls of one FlexGaze, the same way whichever engine runs the frames. A call's options and
// image are read first, and every refusal rejects the returned promise (nothing is thrown synchronously), in this order
// of checks:
//   1. the coordinator is closing: an InvalidStateError;
//   2. the engine can no longer run: the engine's failure, the same object for every call;
//   3. options or an image that cannot work: the TypeError or RangeError reading them threw (an InvalidStateError for a
//      closed ImageBitmap);
//   4. the call's signal has aborted: its reason;
//   5. as many calls are in flight as the engine's `maxInFlight`: a BusyError;
//   6. the engine does not take the image: what its `submit` throws.
// The image is the caller's through all of these and the library's once `submit` returns. A call is in flight from just
// before `submit` until the engine ends it, and its promise settles at that same moment: a cancel only asks the engine
// to stop the frame's work, so a call made as soon as a canceled one has settled finds its place free.

import { Closeable } from "../core/closeable.js";
import { readEstimateOptions } from "../core/inputs.js";
import type { ReadEstimate } from "../core/inputs.js";
import type { AcceptedCall, FrameCall, GazeEngine } from "../engine/gaze-engine.js";
import { closedError } from "../errors/error-classification.js";
import { BusyError } from "../errors/errors.js";
import type { DeviceInfo, EstimateOptions, GazeResult } from "./common-options.js";

/** The calls of one FlexGaze: it accepts each call, hands it to the engine, counts the calls in flight, and closes the
 *  engine once. */
export class EstimateCoordinator<Image, Options extends EstimateOptions, Result extends GazeResult> extends Closeable {
  readonly #engine: GazeEngine<Image, Result>;
  #inFlight = 0;

  private constructor(engine: GazeEngine<Image, Result>) {
    super();
    this.#engine = engine;
  }

  /** Whether the engine is the worker pipeline. */
  get pipeline(): boolean {
    return this.#engine.pipeline;
  }

  /** The most calls in flight at once. */
  get maxInFlight(): number {
    return this.#engine.maxInFlight;
  }

  /** The backend the model started on. */
  get modelBackend(): string {
    return this.#engine.modelBackend;
  }

  /** The backend the detector started on, "self", or null without a detector. */
  get detectorBackend(): string | null {
    return this.#engine.detectorBackend;
  }

  /** The device the model started on, as far as FlexGaze can tell, or null. */
  get modelDevice(): DeviceInfo | null {
    return this.#engine.modelDevice;
  }

  /** The device the detector started on, as far as FlexGaze can tell, or null. */
  get detectorDevice(): DeviceInfo | null {
    return this.#engine.detectorDevice;
  }

  /** Returns the coordinator of an engine a load has just given. When the load's signal has aborted by then, the engine
   *  is not handed over after all: it is closed, and once it is, the promise rejects with the signal's reason. The
   *  signal is asked synchronously, after the load's last wait. */
  static fromStartedEngine<Image, Options extends EstimateOptions, Result extends GazeResult>(
    engine: GazeEngine<Image, Result>,
    options: { signal?: AbortSignal } = {},
  ): EstimateCoordinator<Image, Options, Result> | Promise<never> {
    const { signal } = options;
    if (!signal?.aborted) return new EstimateCoordinator<Image, Options, Result>(engine);
    return engine
      .close()
      .catch(() => {})
      .then(() => {
        throw signal.reason;
      });
  }

  /** Accepts a call and hands it to the engine, or rejects it with the image still the caller's. */
  estimate(image: Image, options: Options): Promise<Result> {
    const engine = this.#engine;
    let read: { call: ReadEstimate; image: Image } | null = null,
      invalid: unknown = null;
    try {
      const call = readEstimateOptions(options, { hasDetector: engine.hasDetector });
      read = { call, image: engine.readImage(image) };
    } catch (error) {
      invalid = error;
    }
    if (this.closing) return Promise.reject(closedError("FlexGaze"));
    if (engine.failure !== null) return Promise.reject(engine.failure);
    if (read === null) return Promise.reject(invalid);
    const {
      call: { accepted, signal },
      image: taken,
    } = read;
    if (signal?.aborted) return Promise.reject(signal.reason);
    const busy = this.#busy();
    if (busy !== null) return Promise.reject(busy);
    const call = new PendingCall<Result>(accepted, {
      signal,
      onEnd: () => {
        this.#inFlight -= 1;
      },
    });
    this.#inFlight += 1;
    let submitted: { cancel(): void };
    try {
      submitted = engine.submit(taken, call);
    } catch (error) {
      this.#inFlight -= 1;
      return Promise.reject(error);
    }
    call.listen(submitted);
    return call.promise;
  }

  /** Closes the engine: it cancels the calls in flight, waits for them to end and releases what it holds. */
  protected override release(): Promise<void> {
    return this.#engine.close();
  }

  /** Returns a BusyError when as many calls are in flight as the engine's `maxInFlight`, otherwise null. */
  #busy(): BusyError | null {
    const maxInFlight = this.#engine.maxInFlight;
    if (this.#inFlight < maxInFlight) return null;
    return new BusyError(
      maxInFlight === 1
        ? "1 estimate call is already in flight"
        : `${maxInFlight} estimate calls are already in flight`,
      { stage: "inference" },
    );
  }
}

/** One accepted call. The engine ends it once, and its place among the calls in flight is freed and its promise settled
 *  at that moment; its signal's abort only asks the engine to cancel the frame. */
class PendingCall<Result> implements FrameCall<Result> {
  readonly accepted: AcceptedCall;
  readonly signal: AbortSignal | undefined;
  /** The caller's promise. */
  readonly promise: Promise<Result>;
  readonly #resolve: (result: Result) => void;
  readonly #reject: (reason: unknown) => void;
  readonly #onEnd: () => void;
  #ended = false;
  #submitted: { cancel(): void } | null = null;
  readonly #onAbort = (): void => this.#submitted?.cancel();

  /** @param options.onEnd called once, when the engine ends the call. */
  constructor(accepted: AcceptedCall, options: { signal: AbortSignal | undefined; onEnd: () => void }) {
    this.accepted = accepted;
    this.signal = options.signal;
    const { promise, resolve, reject } = Promise.withResolvers<Result>();
    this.promise = promise;
    this.#resolve = resolve;
    this.#reject = reject;
    this.#onEnd = options.onEnd;
  }

  /** Records that the engine has taken the call: from now on the signal's abort asks it to cancel the frame. */
  listen(submitted: { cancel(): void }): void {
    if (this.#ended) return;
    this.#submitted = submitted;
    this.signal?.addEventListener("abort", this.#onAbort, { once: true });
  }

  deliver(result: Result): boolean {
    if (!this.#end()) return false;
    if (this.signal?.aborted) {
      this.#reject(this.signal.reason);
      return false;
    }
    this.#resolve(result);
    return true;
  }

  fail(error: unknown, options: { crashed?: boolean } = {}): void {
    if (!this.#end()) return;
    this.#reject(this.signal?.aborted && options.crashed !== true ? this.signal.reason : error);
  }

  /** Ends the call once: stops listening and frees its place. Returns whether it was still in flight. */
  #end(): boolean {
    if (this.#ended) return false;
    this.#ended = true;
    this.signal?.removeEventListener("abort", this.#onAbort);
    this.#onEnd();
    return true;
  }
}
