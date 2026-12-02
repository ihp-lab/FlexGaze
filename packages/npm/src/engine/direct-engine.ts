// The engine that runs frames on the caller's thread, one at a time: the shared frame steps on the model it started and
// on a detector it started from a spec, or on one the caller started and lends it (used as it is: never warmed up or
// closed here). The browser and Node.js entries differ only in the DirectPlatform they give it: the images they take,
// the WebGPU devices a load may make, and the ONNX Runtime they import when the caller gives none.
//
// Loading: the missing files are downloaded, ONNX Runtime is imported unless the caller gave a namespace, and then the
// detector and the model start, one after the other, each on the first backend that runs it and each reading its stored
// file only as it starts. Whether loading was canceled is asked again after every wait. When loading stops (canceled,
// or failed), its own work is stopped and waited for, and then everything it holds is closed side by side before the
// promise rejects.
//
// Frames: a frame ends once its work has really stopped, and its call settles then. Each frame works under a signal of
// its own that aborts when its call's signal does or when the engine closes. A detector may keep the frame it is given
// and change it later, so unless the call gave boxes or the detector retains no frame (a built-in one, or one the
// caller vouches for), every head patch is cut as soon as detection ends; otherwise the model reads the engine's own
// pixels batch by batch. However a frame's work ends, its image is released unless handed back.
//
// Closing: the frame in flight is canceled and ends first (its call rejects with an AbortError, unless its own signal
// aborted); then the detector started here, the model, and the services and WebGPU devices the load created are closed
// side by side. Closing rejects only with the model's failure to release.

import type { HeadDetector } from "../contracts/detector.js";
import type { Frame } from "../contracts/types.js";
import { invokeCallback } from "../core/callbacks.js";
import { clearedError, runtimeAllocationFailureMark } from "../errors/error-classification.js";
import type { FlexGazeError } from "../errors/errors.js";
import type { DeviceInfo, GazeResult } from "../estimator/common-options.js";
import { isPackageDetector } from "../loading/builtin-instances.js";
import { Startup, awaitAllOrThrow } from "../loading/startup.js";
import type { FlexGazeModel } from "../model/flexgaze-model.js";
import type { OrtNamespace } from "../runtime/ort.js";
import { importRuntimeModule } from "../runtime/runtime-loader.js";
import { copyFrame, findHeads, gazeOfHeads, inferenceFailure } from "./frame-steps.js";
import type {
  AcceptedCall,
  DirectEngineSettings,
  DirectPlatform,
  FrameCall,
  GazeEngine,
  TakenImage,
} from "./gaze-engine.js";

/** What `submit` hands back: nothing to do on a cancel, since the call's signal already reaches the frame's own
 *  signal. */
const NOTHING_TO_CANCEL: { cancel(): void } = Object.freeze({ cancel(): void {} });

/** A started model, and detector if any, running one frame at a time on the caller's thread. */
export class DirectEngine<Image, Result extends GazeResult> implements GazeEngine<Image, Result> {
  readonly pipeline = false;
  readonly maxInFlight = 1;
  readonly modelBackend: string;
  readonly detectorBackend: string | null;
  readonly modelDevice: DeviceInfo | null;
  readonly detectorDevice: DeviceInfo | null;
  readonly hasDetector: boolean;
  /** Never set: on the caller's thread a failed frame fails only its own call. */
  readonly failure: FlexGazeError | null = null;
  readonly #model: FlexGazeModel;
  readonly #detector: HeadDetector | null;
  readonly #ownsDetector: boolean;
  /** Whether the detector retains no frame once `detect` settles: a built-in one, or one the caller vouches for. */
  readonly #detectorRetainsNoFrames: boolean;
  readonly #platform: DirectPlatform<Image>;
  /** The load's Startup, which closes the services and devices it created. */
  readonly #startup: Startup;
  /** The frames in flight, each settled once it has ended. */
  readonly #active = new Set<Promise<void>>();
  /** Aborted by `close`, with the AbortError the frames it cancels fail with. */
  readonly #closing = new AbortController();

  /** @param started what loading started, which the engine runs and releases.
   *  @param services.startup the load's Startup, which closes the services and devices it created.
   *  @param services.platform what the entry gives the engine: how it takes and reads its images, its WebGPU devices
   *    and its ONNX Runtime import. */
  private constructor(started: Started, services: EngineServices<Image>) {
    this.modelBackend = started.modelBackend;
    this.detectorBackend = started.detectorBackend;
    this.modelDevice = started.modelDevice;
    this.detectorDevice = started.detectorDevice;
    this.hasDetector = started.detector !== null;
    this.#model = started.model;
    this.#detector = started.detector;
    this.#ownsDetector = started.ownsDetector;
    this.#detectorRetainsNoFrames = started.detectorRetainsNoFrames;
    this.#startup = services.startup;
    this.#platform = services.platform;
  }

  /** Downloads, checks and stores what `settings` name, starts the detector and the model, and resolves with the engine
   *  running them. A load that fails or is canceled rejects once its work has stopped and everything it holds is
   *  closed. */
  static async start<Image, Result extends GazeResult>(
    settings: DirectEngineSettings,
    platform: DirectPlatform<Image>,
  ): Promise<DirectEngine<Image, Result>> {
    const outer = settings.signal;
    outer?.throwIfAborted();
    // Aborted by the caller's signal, or by the first failure, whose error becomes the reason.
    const controller = new AbortController();
    const signal = controller.signal;
    const onOuterAbort = (): void => controller.abort(outer?.reason);
    outer?.addEventListener("abort", onOuterAbort, { once: true });
    const startup = new Startup({
      cache: settings.cache,
      cacheSharesNoBuffers: settings.cacheSharesNoBuffers,
      fetch: settings.fetch,
      webGpu: platform.webGpu,
      verifyBackends: settings.verifyBackends,
      signal,
      report: (progress) => invokeCallback(settings.onProgress, progress),
      failed: (error) => controller.abort(error),
    });
    const held: { close(): Promise<void> }[] = [];
    try {
      const started = await load(settings, {
        startup,
        held,
        signal,
        importRuntime: () => platform.importRuntime({ signal }),
      });
      signal.throwIfAborted();
      return new DirectEngine<Image, Result>(started, { startup, platform });
    } catch (error) {
      const reason = signal.aborted ? signal.reason : error;
      controller.abort(reason);
      const closing = held.map((part) =>
        Promise.resolve()
          .then(() => part.close())
          .catch(() => {}),
      );
      await Promise.all([...closing, startup.release()]);
      throw reason;
    } finally {
      outer?.removeEventListener("abort", onOuterAbort);
    }
  }

  readImage(image: unknown): Image {
    return this.#platform.readImage(image);
  }

  submit(image: Image, call: FrameCall<Result>): { cancel(): void } {
    const taken = this.#platform.takeImage(image, call.accepted);
    const running = this.#run(taken, call);
    this.#active.add(running);
    const ended = (): void => {
      this.#active.delete(running);
    };
    running.then(ended, ended);
    return NOTHING_TO_CANCEL;
  }

  /** Cancels the frames in flight and waits for them to end, lets go of what reading images keeps between frames, then
   *  closes the detector started here, the model, and the services and devices the load created, side by side. */
  async close(): Promise<void> {
    this.#closing.abort(clearedError("FlexGaze"));
    await Promise.allSettled([...this.#active]);
    this.#platform.release();
    const detector = this.#ownsDetector ? this.#detector : null;
    const closingDetector =
      detector === null
        ? undefined
        : Promise.resolve()
            .then(() => detector.close())
            .catch(() => {});
    const closingModel = Promise.resolve().then(() => this.#model.close());
    const [, closedModel] = await Promise.allSettled([closingDetector, closingModel, this.#startup.release()]);
    if (closedModel.status === "rejected") throw closedModel.reason;
  }

  /** Runs one frame from its pixels to its answer, under a signal that aborts with the call's or once the engine
   *  closes: the image released unless a result that hands it back was taken, and the call settled, whichever step
   *  fails; a frame the engine's closing stopped fails with close's AbortError. */
  async #run(taken: TakenImage, call: FrameCall<Result>): Promise<void> {
    const since = runtimeAllocationFailureMark();
    const closing = this.#closing.signal;
    const stop = new AbortController();
    const sources = call.signal === undefined ? [closing] : [call.signal, closing];
    const onAbort = (event: Event): void => stop.abort((event.target as AbortSignal).reason);
    for (const source of sources) source.addEventListener("abort", onAbort, { once: true });
    try {
      const result = await this.#work(taken, call.accepted, { signal: stop.signal });
      if (!call.deliver({ ...result, ...taken.handBack() } as Result)) taken.release();
    } catch (error) {
      taken.release();
      call.fail(closing.aborted ? closing.reason : inferenceFailure(error, { signal: call.signal, since }));
    } finally {
      for (const source of sources) source.removeEventListener("abort", onAbort);
    }
  }

  /** Runs the steps of one frame under `options.signal`: its pixels, its heads, their gaze. A frame stopped while its
   *  pixels were read goes no further. The pixels are the engine's own; a detector that may keep them has every head's
   *  patch cut as soon as detection ends, and otherwise the model reads them batch by batch. */
  async #work(taken: TakenImage, accepted: AcceptedCall, options: { signal: AbortSignal }): Promise<GazeResult> {
    const { signal } = options;
    const { camera, boxes, maxHeads } = accepted;
    const { frame, scale } = await taken.pixels({ signal });
    signal.throwIfAborted();
    const heads = await findHeads(this.#detector, frame, boxes, { maxHeads, scale, signal });
    const frameUnchangedUntilSettled = boxes !== null || this.#detectorRetainsNoFrames;
    const predictions = await gazeOfHeads(
      this.#model,
      { frame, camera, heads },
      { scale, frameUnchangedUntilSettled, signal },
    );
    return { predictions, headsFound: heads.headsFound, width: taken.width, height: taken.height };
  }
}

/** Returns a Frame taken by an engine on the caller's thread: copied now (just the bytes its data views), so the caller
 *  may change it as soon as the call returns. Nothing is handed back, and nothing needs releasing. */
export function takeFrame(frame: Frame): TakenImage {
  const copy = copyFrame(frame);
  return {
    width: copy.width,
    height: copy.height,
    pixels: async () => ({ frame: copy, scale: { x: 1, y: 1 } }),
    handBack: () => ({}),
    release: () => {},
  };
}

/** What starting gives the engine. */
interface Started {
  model: FlexGazeModel;
  modelBackend: string;
  modelDevice: DeviceInfo | null;
  detector: HeadDetector | null;
  detectorBackend: string | null;
  detectorDevice: DeviceInfo | null;
  /** Whether the detector was started here from a spec, and is closed here. */
  ownsDetector: boolean;
  /** Whether the detector retains no frame once `detect` settles: a built-in one, or one the caller vouches for with
   *  `detectorRetainsNoFrames`. */
  detectorRetainsNoFrames: boolean;
}

/** What the engine works with besides what was started. */
interface EngineServices<Image> {
  readonly startup: Startup;
  readonly platform: DirectPlatform<Image>;
}

/** What loading works with: the load's Startup, where it puts each part it starts, the load's signal, and how the entry
 *  imports ONNX Runtime when the caller gives none. */
interface Loading {
  readonly startup: Startup;
  readonly held: { close(): Promise<void> }[];
  readonly signal: AbortSignal;
  readonly importRuntime: () => Promise<OrtNamespace>;
}

/** Fetches the files and gets the runtime, then starts the detector from a spec, if any, and then the model, one after
 *  the other, each reading its stored file as it starts and put among what is held once it has. Whether loading was
 *  canceled is asked again after each wait, before the next step. */
async function load(settings: DirectEngineSettings, loading: Loading): Promise<Started> {
  const { startup, held, signal } = loading;
  const { detector } = settings;
  const runtimeChoice = settings.runtime;
  const spec = detector?.kind === "spec" ? detector.spec : null;
  const wasm = runtimeChoice?.kind === "spec" ? runtimeChoice.spec.wasm : null;
  const [modelFile, detectorFile, wasmFile] = await awaitAllOrThrow([
    startup.loadFile("model", settings.model),
    spec?.file ? startup.loadFile("detector", spec.file) : null,
    wasm ? startup.loadFile("runtime", wasm) : null,
  ]);
  const wasmBytes = wasmFile === null ? null : await wasmFile();
  signal.throwIfAborted();
  const runtime =
    runtimeChoice === null
      ? await loading.importRuntime()
      : runtimeChoice.kind === "namespace"
        ? runtimeChoice.ort
        : await importRuntimeModule(runtimeChoice.spec, wasmBytes, { signal });
  signal.throwIfAborted();
  const backends = await startup.usableBackends(settings.backends);
  signal.throwIfAborted();
  const vouched = settings.detectorRetainsNoFrames;
  let started: Omit<Started, "model" | "modelBackend" | "modelDevice">;
  if (spec === null) {
    const startedDetector = detector?.kind === "started" ? detector : null;
    started = {
      detector: startedDetector?.detector ?? null,
      detectorBackend: startedDetector?.backend ?? null,
      detectorDevice: null,
      ownsDetector: false,
      detectorRetainsNoFrames: vouched || isPackageDetector(startedDetector?.detector),
    };
  } else {
    const ownDetector = await startup.startDetector(runtime, { spec, file: detectorFile, backends });
    held.push(ownDetector.started);
    started = {
      detector: ownDetector.started,
      detectorBackend: ownDetector.backend,
      detectorDevice: ownDetector.device,
      ownsDetector: true,
      detectorRetainsNoFrames: vouched || isPackageDetector(ownDetector.started),
    };
  }
  signal.throwIfAborted();
  const model = await startup.startModel(runtime, modelFile, backends);
  held.push(model.started);
  return { ...started, model: model.started, modelBackend: model.backend, modelDevice: model.device };
}
