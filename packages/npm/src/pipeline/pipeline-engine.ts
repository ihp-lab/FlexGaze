// The caller's thread's side of the pipeline: two workers running worker.js, one reading pixels and finding heads, the
// other running the FlexGaze model, joined by a MessageChannel. Frames sent one after another are worked on at the same
// time, one in each stage, and their results come back in the order they were sent.
//
// Options: `readPipelineSettings` reads what loading needs before anything begins. Descriptors and backends are copies,
// each file's address resolved to an absolute URL against where `FlexGaze.create` was called (a worker would resolve it
// against its own script), and `runtime.env` and the options of the specs are copied with structuredClone, so changing
// the caller's options afterward changes nothing; options that cannot cross to a worker refuse the load.
//
// Loading: each worker is told to hold a Web Lock until it ends, and the caller's thread waits for the same lock, which
// it is granted only once the worker has let it go, so a worker that ends without a word (as when the browser ends it
// for want of memory) is noticed. Nothing loads until both workers hold their locks and both waits are queued. A worker
// that does not answer within HANDSHAKE_MS fails the load. Where a worker cannot hold its lock or the caller's thread
// cannot wait for it, the load rejects with an UnsupportedEnvironmentError; a wait that fails once loading has begun is
// a crash.
//
// Failing: a worker that fails before its script has run means this environment cannot run the pipeline. While loading,
// any failure rejects the load. Once running, any failure the pipeline cannot go on after (a worker ending without a
// word, an uncaught error in a worker, a message that cannot be read, a worker's task failing outside a frame) is one
// WorkerCrashError: every frame in flight fails with it, `onCrash` is told once, the workers are released and ended,
// and `failure` holds it from then on. A crash while `close` waits for the frames in flight also settles the close.
//
// Releasing is one path, whatever ends the pipeline (`close`, a load that fails or is canceled, a crash): a worker that
// has not been told to load holds nothing and is ended at once, as is a worker that failed; every other worker is told
// to release, stops loading, cancels its frames, closes what it holds, says so, and is then ended. Nothing is ended on
// a timer: a release that never ends keeps the pipeline's promises pending.
//
// `terminate()` only asks the browser to end a worker. A worker is gone once the caller's thread is granted its lock,
// which the browser does only when the worker's context is destroyed. The caller's thread tracks each worker's end as a
// WatchState. Once releasing has begun, what the pipeline settles (the rejection of a load that failed or was canceled,
// the calls still in flight, and `close()`) waits until every worker whose end can be seen is gone.
//
// Frames: a frame counts as in flight until a worker answers it, and a worker answers a canceled frame only once its
// work there has settled. Closing cancels every frame in flight as the frame's own cancel does, and each call so
// answered rejects with an AbortError. Once no frame is in flight, the workers are released; `close()` settles once
// they are gone, and at once after a crash whose workers are gone.

import type { HeadDetectorSpec } from "../contracts/detector.js";
import type { FetchSpec, FileStoreSpec } from "../contracts/services.js";
import type { Frame, PinnedFile } from "../contracts/types.js";
import { invokeCallback } from "../core/callbacks.js";
import {
  isHeadDetector,
  isOrtNamespace,
  readCallback,
  readDetectorSpec,
  readFetchChoice,
  readFlag,
  readRuntimeSpec,
  readStoreChoice,
  resolveSpecFile,
} from "../core/inputs.js";
import type { CommonSettings } from "../core/inputs.js";
import { copyFrame } from "../engine/frame-steps.js";
import type { FrameCall, GazeEngine } from "../engine/gaze-engine.js";
import { PixelReader, browserReadLimit, readBrowserImage } from "../engine/pixel-reader.js";
import {
  ImageTooLargeError,
  clearedError,
  closedError,
  describeValue,
  failure,
  fromWire,
} from "../errors/error-classification.js";
import { ModelLoadError, UnsupportedEnvironmentError, WorkerCrashError } from "../errors/errors.js";
import type { FlexGazeError, LoadItem } from "../errors/errors.js";
import type { BrowserGazeResult } from "../estimator/browser-options.js";
import type { BackendSpec, DeviceInfo, LoadProgress } from "../estimator/common-options.js";
import type { ReadRuntimeSpec } from "../runtime/runtime-loader.js";
import type { FrameMessage, FromWorker, ReadyMessage, ToWorker, WireImage } from "./protocol.js";

/** What loading reads from the caller's options before it begins. The parts the workers load are copies, every file's
 *  address an absolute URL; the signal and callbacks are the caller's own. */
export interface PipelineSettings {
  readonly backends: BackendSpec[];
  readonly model: PinnedFile;
  readonly detector: HeadDetectorSpec | null;
  readonly cache: FileStoreSpec | null;
  /** Where each worker imports ONNX Runtime from, or null for each to import onnxruntime-web itself. */
  readonly runtime: ReadRuntimeSpec | null;
  readonly detectorRetainsNoFrames: boolean;
  readonly cacheSharesNoBuffers: boolean;
  readonly fetch: FetchSpec | null;
  readonly verifyBackends: boolean;
  readonly signal: AbortSignal | undefined;
  readonly onProgress: ((progress: LoadProgress) => void) | undefined;
  readonly onCrash: ((error: WorkerCrashError) => void) | undefined;
}

/** How long new workers have to run their script and take their Web Locks. */
const HANDSHAKE_MS = 30000;

/** The two stages, in the order their workers are made: the gaze worker last, so the newest worker is the one that runs
 *  FlexGaze. */
const ROLES = ["detect", "gaze"] as const;

/** Why the pipeline cannot run without Web Locks; the end of a sentence. */
const WEB_LOCKS_NOTICE = "which the pipeline needs to notice a worker that stops.";

/** The pipeline engine of the browser entry's FlexGaze. */
export class PipelineEngine implements GazeEngine<ImageBitmap | Frame, BrowserGazeResult> {
  readonly pipeline = true;
  readonly maxInFlight = 2;
  readonly hasDetector: boolean;
  /** What `readPipelineSettings` read from the caller's options when `FlexGaze.create` was called. */
  readonly #settings: PipelineSettings;
  readonly #locks: LockManager;
  /** Settles loading: fulfilled with this engine once both workers are ready, rejected once the workers of a load that
   *  failed are gone. */
  readonly #loaded = Promise.withResolvers<PipelineEngine>();
  readonly #workers: StageWorker[] = [];
  /** The frames submitted and not yet answered by a worker, by id. */
  readonly #calls = new Map<number, FrameCall<BrowserGazeResult>>();
  readonly #onLoadAbort = (): void => this.#failLoading(this.#settings.signal?.reason);
  /** Fulfilled once the workers are ended and every one whose end can be seen is gone. */
  readonly #gone = Promise.withResolvers<void>();
  #nextId = 0;
  #modelBackend = "";
  #detectorBackend: string | null = null;
  #modelDevice: DeviceInfo | null = null;
  #detectorDevice: DeviceInfo | null = null;
  /** Whether loading has yet to settle. */
  #loading = true;
  /** Whether the workers have been told to load. */
  #loadingStarted = false;
  /** The error the engine can no longer run after, once it has failed. */
  #failure: FlexGazeError | null = null;
  /** Whether `close()` has been called. */
  #closing = false;
  /** Whether the workers are being released and ended (`#shutDown`). */
  #shuttingDown = false;
  #handshakeTimer: ReturnType<typeof setTimeout> | null = null;

  private constructor(locks: LockManager, settings: PipelineSettings) {
    this.hasDetector = settings.detector !== null;
    this.#settings = settings;
    this.#locks = locks;
  }

  get modelBackend(): string {
    return this.#modelBackend;
  }

  get detectorBackend(): string | null {
    return this.#detectorBackend;
  }

  get modelDevice(): DeviceInfo | null {
    return this.#modelDevice;
  }

  get detectorDevice(): DeviceInfo | null {
    return this.#detectorDevice;
  }

  get failure(): FlexGazeError | null {
    return this.#failure;
  }

  /** Starts the workers, loads the models in them, and resolves with the running engine. `FlexGaze.create` has read the
   *  options (`readPipelineSettings`, which gave `settings`), checked the environment (`checkEnvironment`, which gave
   *  `locks`) and checked that the signal has not aborted. A load that fails or is canceled rejects once its workers
   *  are gone. */
  static start(locks: LockManager, settings: PipelineSettings): Promise<PipelineEngine> {
    return new PipelineEngine(locks, settings).#start();
  }

  /** Returns the Web Locks of this thread; throws an UnsupportedEnvironmentError (stage "environment") when this thread
   *  lacks module workers, MessageChannel or Web Locks, which the pipeline needs. */
  static checkEnvironment(): LockManager {
    if (typeof Worker === "undefined" || typeof MessageChannel === "undefined") {
      throw new UnsupportedEnvironmentError("This environment has no module workers.", { stage: "environment" });
    }
    const locks = typeof navigator === "undefined" ? undefined : (navigator as { locks?: LockManager }).locks;
    if (!locks)
      throw new UnsupportedEnvironmentError(`This environment has no Web Locks, ${WEB_LOCKS_NOTICE}`, {
        stage: "environment",
      });
    return locks;
  }

  readImage(image: unknown): ImageBitmap | Frame {
    return readBrowserImage(image);
  }

  /** Sends the frame to the detect worker: an ImageBitmap transferred, a Frame copied (just the bytes its data views)
   *  and the copy's buffer transferred. When posting throws, nothing is transferred and the error is thrown; once
   *  posted, the frame counts as in flight until a worker answers it. */
  submit(image: ImageBitmap | Frame, call: FrameCall<BrowserGazeResult>): { cancel(): void } {
    if (this.#shuttingDown) throw this.#failure ?? closedError("FlexGaze");
    const id = ++this.#nextId;
    const { camera, boxes, maxHeads, returnBitmap, shrinkIfTooLarge } = call.accepted;
    let wireImage: WireImage, transfer: Transferable[];
    if (PixelReader.isImageBitmap(image)) {
      wireImage = { kind: "bitmap", bitmap: image };
      transfer = [image];
    } else {
      const copy = copyFrame(image);
      wireImage = { kind: "frame", ...copy };
      transfer = [copy.data.buffer];
    }
    const message: FrameMessage = {
      type: "frame",
      id,
      image: wireImage,
      camera: { matrix: camera.matrix, distortion: camera.distortion },
      boxes,
      maxHeads,
      returnBitmap,
      shrinkIfTooLarge,
    };
    this.#post("detect", message, transfer);
    this.#calls.set(id, call);
    return {
      cancel: () => {
        if (!this.#shuttingDown) this.#post("detect", { type: "cancel", id });
      },
    };
  }

  /** Cancels every frame in flight, each as its own cancel does, waits for them to be answered, then releases and ends
   *  the workers (`#shutDown`). Fulfills once the workers are gone. */
  close(): Promise<void> {
    if (!this.#closing) {
      this.#closing = true;
      if (!this.#shuttingDown) {
        try {
          for (const id of this.#calls.keys()) this.#post("detect", { type: "cancel", id });
        } catch {
          this.#shutDown(null);
        }
        if (this.#calls.size === 0) this.#shutDown(null);
      }
    }
    return this.#gone.promise;
  }

  /** Makes both workers and tells each to hold its lock; loading goes on as they answer. A signal that has already
   *  aborted stops loading before any worker is made. */
  #start(): Promise<PipelineEngine> {
    const signal = this.#settings.signal;
    if (signal?.aborted) {
      this.#failLoading(signal.reason);
      return this.#loaded.promise;
    }
    signal?.addEventListener("abort", this.#onLoadAbort, { once: true });
    for (const role of ROLES) {
      let worker: Worker;
      try {
        worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
      } catch (error) {
        this.#shutDown(null);
        if (this.#endLoading()) {
          this.#rejectLoading(
            new UnsupportedEnvironmentError(`This environment cannot start a module worker: ${describeValue(error)}`, {
              stage: "environment",
              cause: error,
            }),
          );
        }
        return this.#loaded.promise;
      }
      const stageWorker = new StageWorker(role, worker, lockName());
      this.#workers.push(stageWorker);
      worker.onmessage = ({ data }: MessageEvent<FromWorker>) => this.#receive(stageWorker, data);
      worker.onmessageerror = () =>
        this.#fault(stageWorker, "unreadable", "A message from a pipeline worker could not be read.");
      worker.onerror = (event: ErrorEvent) => {
        event.preventDefault();
        this.#fault(stageWorker, "error", event.message || "A pipeline worker failed.");
      };
      worker.postMessage({ type: "hold", name: stageWorker.lock } satisfies ToWorker);
    }
    this.#handshakeTimer = setTimeout(() => {
      if (this.#loadingStarted || !this.#loading) return;
      const silent = this.#workers.some((stageWorker) => !stageWorker.alive);
      this.#die(
        silent
          ? new UnsupportedEnvironmentError(`A pipeline worker did not start within ${HANDSHAKE_MS / 1000} s.`, {
              stage: "environment",
            })
          : new WorkerCrashError("A pipeline worker stopped while starting.", { stage: "crash", item: null }),
        null,
      );
    }, HANDSHAKE_MS);
    return this.#loaded.promise;
  }

  #receive(stageWorker: StageWorker, message: FromWorker): void {
    if (stageWorker.ended) {
      if (message.type === "result") message.bitmap?.close();
      return;
    }
    if (message.type === "alive") {
      stageWorker.alive = true;
    } else if (message.type === "held") {
      if (stageWorker.watch === "unheld") this.#watch(stageWorker);
    } else if (message.type === "unlocked") {
      this.#die(
        new UnsupportedEnvironmentError(`A pipeline worker cannot hold a Web Lock, ${WEB_LOCKS_NOTICE}`, {
          stage: "environment",
        }),
        null,
      );
    } else if (message.type === "progress") {
      if (message.progress.state === "starting") stageWorker.starting = message.progress.item;
      if (this.#loading) invokeCallback(this.#settings.onProgress, message.progress);
    } else if (message.type === "ready") {
      stageWorker.ready = { backends: message.backends, devices: message.devices };
      if (this.#loading && this.#workers.every((worker) => worker.ready !== null)) {
        const gaze = this.#worker("gaze").ready,
          detect = this.#worker("detect").ready;
        this.#modelBackend = gaze?.backends.model ?? "";
        this.#detectorBackend = detect?.backends.detector ?? null;
        this.#modelDevice = frozenDevice(gaze?.devices.model);
        this.#detectorDevice = frozenDevice(detect?.devices.detector);
        if (this.#endLoading()) this.#loaded.resolve(this);
      }
    } else if (message.type === "result") {
      const { predictions, headsFound, width, height, bitmap } = message;
      const answered = this.#answer(message.id, (call) => {
        if (
          !call.deliver(
            bitmap ? { predictions, headsFound, width, height, bitmap } : { predictions, headsFound, width, height },
          )
        )
          bitmap?.close();
      });
      if (!answered) bitmap?.close();
    } else if (message.type === "error") {
      if (message.id === undefined) {
        if (this.#loading) this.#failLoading(fromWire(message.error));
        return;
      }
      const error = message.error;
      this.#answer(message.id, (call) => call.fail(fromWire(error)));
    } else if (message.type === "too-large") {
      const refusal = message.message;
      this.#answer(message.id, (call) => call.fail(new ImageTooLargeError(refusal)));
    } else if (message.type === "cancelled") {
      this.#answer(message.id, (call) => call.fail(clearedError("FlexGaze")));
    } else if (message.type === "closed") {
      this.#end(stageWorker);
    } else {
      this.#fault(stageWorker, "fatal", message.message);
    }
  }

  /** Waits for the lock a worker holds, which is granted only once the worker has let it go, which it does only by
   *  ending. The wait counts once it is seen queued behind the worker's hold. A wait that fails, or is not seen queued,
   *  leaves the worker's end unobservable, unless it is granted after all. */
  #watch(stageWorker: StageWorker): void {
    const lock = stageWorker.lock;
    let failed = false;
    const fail = (error: unknown): void => {
      if (failed) return;
      failed = true;
      if (stageWorker.watch === "watched") {
        stageWorker.watch = "unobservable";
        // Ended already: the wait is made again, as for a worker whose wait failed before it was ended.
        if (stageWorker.ended) this.#watchAgain(stageWorker);
      }
      this.#watchFailed(error);
    };
    try {
      stageWorker.watch = "watched";
      this.#locks
        .request(lock, () => {
          stageWorker.markGone();
          this.#workerGone(stageWorker);
        })
        .catch(fail);
      this.#locks.query().then((snapshot) => {
        if (failed || this.#shuttingDown) return;
        if (!(snapshot.pending ?? []).some((request) => request.name === lock)) {
          fail(new Error(`the wait for ${lock} is not queued`));
          return;
        }
        stageWorker.lockWaitQueued = true;
        this.#load();
      }, fail);
    } catch (error) {
      fail(error);
    }
  }

  /** Tells the workers to load, each with its end of the channel, once both hold their locks and both waits are queued.
   *  A failure to do so fails loading like any other. */
  #load(): void {
    if (
      this.#loadingStarted ||
      !this.#loading ||
      this.#workers.length < ROLES.length ||
      !this.#workers.every((stageWorker) => stageWorker.lockWaitQueued)
    )
      return;
    this.#loadingStarted = true;
    if (this.#handshakeTimer !== null) clearTimeout(this.#handshakeTimer);
    this.#handshakeTimer = null;
    const {
      backends,
      model,
      detector,
      cache,
      runtime,
      detectorRetainsNoFrames,
      cacheSharesNoBuffers,
      fetch,
      verifyBackends,
    } = this.#settings;
    try {
      const channel = new MessageChannel();
      this.#post(
        "detect",
        {
          type: "load",
          role: "detect",
          runtime,
          backends,
          detector,
          cache,
          cacheSharesNoBuffers,
          fetch,
          detectorRetainsNoFrames,
          readLimit: browserReadLimit(),
          verifyBackends,
        },
        [channel.port1],
      );
      this.#worker("detect").loadSent = true;
      this.#post("gaze", { type: "load", role: "gaze", runtime, backends, model, cache, cacheSharesNoBuffers, fetch }, [
        channel.port2,
      ]);
      this.#worker("gaze").loadSent = true;
    } catch (error) {
      this.#failLoading(failure("start", null, error));
    }
  }

  /** Takes the frame `id`, ended in its worker, out of those in flight and ends its call with `settle`. A close waiting
   *  for the frames in flight goes on once none is left. Returns whether the frame was in flight. */
  #answer(id: number, settle: (call: FrameCall<BrowserGazeResult>) => void): boolean {
    const call = this.#calls.get(id);
    this.#calls.delete(id);
    try {
      if (call !== undefined) settle(call);
    } finally {
      if (this.#closing && this.#calls.size === 0) this.#shutDown(null);
    }
    return call !== undefined;
  }

  /** Takes every frame still in flight out of those in flight now, and ends each with `error`, the engine's failure,
   *  once the workers are gone, a call whose signal aborted included; an answer a worker still gives for one of them is
   *  not taken. */
  #failCallsOnceGone(error: FlexGazeError): void {
    const calls = [...this.#calls.values()];
    this.#calls.clear();
    void this.#gone.promise.then(() => {
      for (const call of calls) call.fail(error, { crashed: true });
    });
  }

  /** Fails loading: releases the workers, and rejects with `reason` once they are gone. */
  #failLoading(reason: unknown): void {
    if (!this.#endLoading()) return;
    this.#rejectLoading(reason);
    this.#shutDown(null);
  }

  /** Rejects loading with `reason` once the workers are gone. */
  #rejectLoading(reason: unknown): void {
    void this.#gone.promise.then(() => this.#loaded.reject(reason));
  }

  /** Ends loading, once: returns whether loading was still pending, so the caller settles it. */
  #endLoading(): boolean {
    if (!this.#loading) return false;
    this.#loading = false;
    this.#settings.signal?.removeEventListener("abort", this.#onLoadAbort);
    if (this.#handshakeTimer !== null) clearTimeout(this.#handshakeTimer);
    this.#handshakeTimer = null;
    return true;
  }

  /** Handles a granted lock: the worker is gone. */
  #workerGone(stageWorker: StageWorker): void {
    const item = this.#loading ? stageWorker.starting : null;
    this.#fault(
      stageWorker,
      "ended",
      this.#loading
        ? `A pipeline worker stopped while ${item ? `starting the ${item}` : "loading"}.`
        : "A pipeline worker stopped.",
    );
  }

  /** Handles a wait for a worker's lock that fails: before the workers load, this environment cannot run the pipeline;
   *  afterward the pipeline can no longer notice a worker that stops, which is a crash. Once the workers are being
   *  released, the worker is waited for again when it is ended. */
  #watchFailed(error: unknown): void {
    if (this.#shuttingDown) return;
    if (!this.#loadingStarted) {
      this.#die(
        new UnsupportedEnvironmentError(
          `The caller's thread cannot wait for a pipeline worker's Web Lock (${describeValue(error)}), ${WEB_LOCKS_NOTICE}`,
          { stage: "environment", cause: error },
        ),
        null,
      );
    } else {
      this.#die(
        new WorkerCrashError(`The pipeline can no longer notice a worker that stops: ${describeValue(error)}`, {
          stage: "crash",
          item: null,
          cause: error,
        }),
        null,
      );
    }
  }

  /** Handles a worker failure the pipeline cannot go on after. While the workers are released, the worker is ended at
   *  once: it cannot be relied on to finish its release. */
  #fault(stageWorker: StageWorker, fault: Fault, message: string): void {
    if (this.#shuttingDown) {
      this.#end(stageWorker);
      return;
    }
    if (!this.#loading) {
      this.#die(new WorkerCrashError(message, { stage: "crash", item: null }), stageWorker);
      return;
    }
    const item = stageWorker.starting;
    if (fault === "ended") this.#die(new WorkerCrashError(message, { stage: "crash", item }), stageWorker);
    else if (fault === "error" && !stageWorker.alive)
      this.#die(new UnsupportedEnvironmentError(message, { stage: "environment" }), stageWorker);
    else this.#die(new ModelLoadError(message, { stage: "start", item }), stageWorker);
  }

  /** Stops the engine for good: releases the workers, ending `faulted` (the worker that failed, if any) at once, and
   *  once they are gone settles everything with `error`, a close waiting for the frames in flight included. A crash of
   *  the running pipeline is told to `onCrash` at once, whether or not a close was waiting. */
  #die(error: FlexGazeError, faulted: StageWorker | null): void {
    if (this.#shuttingDown) return;
    this.#failure = error;
    const loading = this.#endLoading();
    if (loading) this.#rejectLoading(error);
    this.#failCallsOnceGone(error);
    this.#shutDown(faulted);
    if (!loading && error instanceof WorkerCrashError) invokeCallback(this.#settings.onCrash, error);
  }

  /** Releases and ends the workers, once, whatever ends the pipeline. A worker not told to load holds nothing and is
   *  ended at once, as is `faulted`; every other worker is told to release what it holds, and is ended once it says it
   *  has (or fails meanwhile). `#gone` is fulfilled once every worker whose end can be seen (one told to load, or one
   *  being watched) is gone, after any frame still in flight then has failed with the engine's failure or, without one,
   *  an AbortError. */
  #shutDown(faulted: StageWorker | null): void {
    if (this.#shuttingDown) return;
    this.#shuttingDown = true;
    if (this.#handshakeTimer !== null) clearTimeout(this.#handshakeTimer);
    this.#handshakeTimer = null;
    for (const stageWorker of this.#workers) {
      if (stageWorker === faulted || !stageWorker.loadSent) {
        this.#end(stageWorker);
        continue;
      }
      try {
        stageWorker.worker.postMessage({ type: "release" } satisfies ToWorker);
      } catch {
        this.#end(stageWorker);
      }
    }
    const seen = this.#workers.filter(
      (stageWorker) => stageWorker.loadSent || stageWorker.watch === "watched" || stageWorker.watch === "gone",
    );
    void Promise.all(seen.map((stageWorker) => stageWorker.gone)).then(() => {
      const left = [...this.#calls.values()];
      this.#calls.clear();
      for (const call of left) call.fail(this.#failure ?? clearedError("FlexGaze"));
      this.#gone.resolve();
    });
  }

  /** Ends one worker, which lets go of everything it holds. A worker told to load whose wait for its lock failed is
   *  waited for again. */
  #end(stageWorker: StageWorker): void {
    if (stageWorker.ended) return;
    stageWorker.ended = true;
    stageWorker.worker.terminate();
    if (stageWorker.loadSent && stageWorker.watch === "unobservable") this.#watchAgain(stageWorker);
  }

  /** Waits once more for the lock of an ended worker whose first wait failed. */
  #watchAgain(stageWorker: StageWorker): void {
    try {
      this.#locks.request(stageWorker.lock, () => stageWorker.markGone()).catch(() => {});
    } catch {
      // The worker's end cannot be seen.
    }
  }

  #post(role: Role, message: ToWorker, transfer: Transferable[] = []): void {
    this.#worker(role).worker.postMessage(message, transfer);
  }

  #worker(role: Role): StageWorker {
    const stageWorker = this.#workers.find((worker) => worker.role === role);
    if (stageWorker === undefined) throw new Error(`the pipeline has no ${role} worker`);
    return stageWorker;
  }
}

/** Returns the pipeline's settings from the options `FlexGaze.create` read, beyond those every mode shares: `runtime` a
 *  RuntimeSpec or left out (an ONNX Runtime namespace is refused: the workers import the runtime themselves),
 *  `detector` a spec or null (a started detector is refused), `cache` a FileStoreSpec or null,
 *  `detectorRetainsNoFrames` a boolean or left out, `cacheSharesNoBuffers` a boolean or left out, `fetch` a FetchSpec
 *  or left out, `onCrash` a function or left out. `runtime.env` and the options of the specs are copied with
 *  structuredClone. The workers fetch from a script of their own, so the addresses of `runtime.wasm` and the spec's
 *  file are resolved here, against the base URL of the place `FlexGaze.create` was called from, as `common.model`'s
 *  already is. Throws a TypeError for options that cannot work or cannot cross to a worker.
 *  @param options.base that base URL, or undefined where there is none. */
export function readPipelineSettings(
  fields: Readonly<
    Record<
      "detector" | "cache" | "runtime" | "detectorRetainsNoFrames" | "cacheSharesNoBuffers" | "fetch" | "onCrash",
      unknown
    >
  >,
  common: CommonSettings,
  options: { base: string | undefined },
): PipelineSettings {
  const { base } = options;
  const { runtime, detector, cache, fetch, onCrash } = fields;
  if (isOrtNamespace(runtime)) throw new TypeError("the pipeline does not take an ONNX Runtime namespace as runtime");
  const runtimeSpec =
    runtime === undefined
      ? null
      : readRuntimeSpec(runtime, base, "runtime must be a RuntimeSpec { moduleUrl, wasm?, env? } or left out");
  if (detector === undefined) throw new TypeError("detector must be given: a HeadDetectorSpec or null");
  if (detector !== null && isHeadDetector(detector)) {
    throw new TypeError("the pipeline does not take a started HeadDetector as detector");
  }
  const detectorSpec = detector === null ? null : resolveSpecFile(readDetectorSpec(detector), base);
  const store = readStoreChoice(cache, {
    acceptsStore: false,
    storeRefusal: "the pipeline does not take a FileStore as cache",
  });
  const detectorRetainsNoFrames = readFlag(fields.detectorRetainsNoFrames, "detectorRetainsNoFrames");
  const cacheSharesNoBuffers = readFlag(fields.cacheSharesNoBuffers, "cacheSharesNoBuffers");
  const fetcher = readFetchChoice(fetch, {
    acceptsFunction: false,
    functionRefusal: "the pipeline does not take a fetch function as fetch",
  });
  const crash = readCallback<(error: WorkerCrashError) => void>(onCrash, "onCrash");
  return {
    backends: common.backends,
    model: common.model,
    detector: detectorSpec,
    cache: store?.kind === "spec" ? store.spec : null,
    runtime: runtimeSpec,
    detectorRetainsNoFrames,
    cacheSharesNoBuffers,
    fetch: fetcher?.kind === "spec" ? fetcher.spec : null,
    verifyBackends: common.verifyBackends,
    signal: common.signal,
    onProgress: common.onProgress,
    onCrash: crash,
  };
}

/** A stage's name. */
type Role = (typeof ROLES)[number];

/** What went wrong with a worker: it ended without a word, threw an uncaught error, sent a message that could not be
 *  read, or reported a failure of its own. */
type Fault = "ended" | "error" | "unreadable" | "fatal";

/** What the caller's thread can see of a worker's end. "unheld": the worker has not said it holds its lock, so there is
 *  nothing to wait for. "watched": the wait for its lock is queued, and is granted once the worker is gone.
 *  "unobservable": that wait failed, so its end cannot be seen. "gone": the wait was granted. */
type WatchState = "unheld" | "watched" | "unobservable" | "gone";

/** One of the pipeline's workers and how far it has come. */
class StageWorker {
  readonly role: Role;
  readonly worker: Worker;
  /** The name of the Web Lock it holds until it ends. */
  readonly lock: string;
  /** Its script has run. */
  alive = false;
  /** It holds its Web Lock, and the caller's thread's wait for that lock is queued. */
  lockWaitQueued = false;
  /** What it last reported starting. */
  starting: LoadItem | null = null;
  /** What it said once it had started what it loads. */
  ready: Pick<ReadyMessage, "backends" | "devices"> | null = null;
  /** It has been ended (`terminate()`); its messages are no longer read. */
  ended = false;
  /** It was told to load, so it may hold what it loaded until it is gone. */
  loadSent = false;
  /** What the caller's thread can see of its end. */
  watch: WatchState = "unheld";
  /** Fulfilled once it is seen to be gone. */
  readonly #gone = Promise.withResolvers<void>();

  constructor(role: Role, worker: Worker, lock: string) {
    this.role = role;
    this.worker = worker;
    this.lock = lock;
  }

  /** Fulfilled once it is seen to be gone. */
  get gone(): Promise<void> {
    return this.#gone.promise;
  }

  /** Marks the worker gone: the caller's thread has been granted its lock. */
  markGone(): void {
    this.watch = "gone";
    this.#gone.resolve();
  }
}

/** Returns a Web Lock name of its own. */
function lockName(): string {
  return `flexgaze-worker-${typeof crypto.randomUUID === "function" ? crypto.randomUUID() : `${Date.now()}-${Math.random()}`}`;
}

/** Returns a device a worker reported, frozen as the instance hands it out (the clone that crossed is the instance's
 *  own), or null when it reported none. */
function frozenDevice(device: DeviceInfo | undefined): DeviceInfo | null {
  return device === undefined ? null : Object.freeze(device);
}
