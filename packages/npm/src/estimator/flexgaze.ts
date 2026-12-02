// FlexGaze in browsers. By default it runs as a two-stage pipeline of module workers: one worker reads each frame's
// pixels and finds its heads while the other cuts the head patches and runs the FlexGaze model, so two frames are
// worked on at once and results come back in order. With `pipeline: false` the same steps run on the caller's thread,
// one frame at a time. Both modes run the same code; on the same backend they give the same results.

/// <reference lib="esnext.disposable" preserve="true" />

import type { Frame } from "../contracts/types.js";
import { defineAsyncDispose } from "../core/closeable.js";
import {
  readCommonSettings,
  readDetectorChoice,
  readFetchChoice,
  readFields,
  readFlag,
  readRuntimeChoice,
  readStoreChoice,
  resolveFile,
  resolveSpecFile,
} from "../core/inputs.js";
import { DirectEngine, takeFrame } from "../engine/direct-engine.js";
import type { DirectEngineSettings, DirectPlatform, GazeEngine } from "../engine/gaze-engine.js";
import { PixelReader, readBrowserImage } from "../engine/pixel-reader.js";
import { PipelineEngine, readPipelineSettings } from "../pipeline/pipeline-engine.js";
import type { PipelineSettings } from "../pipeline/pipeline-engine.js";
import { importWebRuntime } from "../runtime/web-runtime.js";
import { WebGpuDevices } from "../runtime/webgpu-devices.js";
import type { BrowserEstimateOptions, BrowserGazeResult, FlexGazeOptions } from "./browser-options.js";
import type { DeviceInfo } from "./common-options.js";
import { EstimateCoordinator } from "./estimate-coordinator.js";
import type { GazeEstimator } from "./estimator.js";

/** The options `FlexGaze.create` reads, in the order they are read. */
const OPTION_KEYS = [
  "pipeline",
  "backends",
  "model",
  "detector",
  "cache",
  "runtime",
  "detectorRetainsNoFrames",
  "cacheSharesNoBuffers",
  "fetch",
  "verifyBackends",
  "signal",
  "onProgress",
  "onCrash",
] as const;

/** A started FlexGaze in a browser. `estimate` takes an ImageBitmap or a Frame. In both modes an ImageBitmap belongs to
 *  FlexGaze once the call is taken (it is closed when done, or handed back with `returnBitmap` on success), and stays
 *  the caller's when the call is refused before that (closed instance, crashed pipeline, invalid options, aborted
 *  signal, BusyError). A Frame is copied when the call is taken, and so are the call's options (camera, boxes,
 *  maxHeads, returnBitmap): changing them afterward changes nothing. */
export class FlexGaze implements GazeEstimator<ImageBitmap | Frame, BrowserEstimateOptions, BrowserGazeResult> {
  readonly #coordinator: EstimateCoordinator<ImageBitmap | Frame, BrowserEstimateOptions, BrowserGazeResult>;

  declare readonly [Symbol.asyncDispose]: () => Promise<void>;

  static {
    defineAsyncDispose(FlexGaze.prototype);
  }

  private constructor(
    coordinator: EstimateCoordinator<ImageBitmap | Frame, BrowserEstimateOptions, BrowserGazeResult>,
  ) {
    this.#coordinator = coordinator;
  }

  get pipeline(): boolean {
    return this.#coordinator.pipeline;
  }

  get maxInFlight(): number {
    return this.#coordinator.maxInFlight;
  }

  get modelBackend(): string {
    return this.#coordinator.modelBackend;
  }

  get detectorBackend(): string | null {
    return this.#coordinator.detectorBackend;
  }

  get modelDevice(): DeviceInfo | null {
    return this.#coordinator.modelDevice;
  }

  get detectorDevice(): DeviceInfo | null {
    return this.#coordinator.detectorDevice;
  }

  /** Downloads, checks and stores what `options` name, starts the models, and resolves once they run. Rejects with a
   *  FlexGazeError subclass (a ModelLoadError of stage "start" for the runtime when ONNX Runtime cannot be imported), a
   *  TypeError for options that cannot work (such as a runtime module that is not an absolute URL), or the signal's
   *  reason. A load that fails or is canceled rejects only once everything it started is released (in the pipeline,
   *  once its workers are gone), so a page may load again as soon as it rejects. Loading several instances at once on
   *  the same ONNX Runtime is not supported: await one `FlexGaze.create` before calling the next. The options are read
   *  when this is called, before anything starts: the runtime namespace, a FileStore, a fetch function and a started
   *  detector are used as they are, and everything else is copied, so changing the options afterward changes nothing. A
   *  relative `url` in `model`, `runtime.wasm` or a spec's `file` is resolved then, in both modes, against the
   *  document's base URL, or a worker's location where this is called in a worker. */
  static async create(options: FlexGazeOptions): Promise<FlexGaze> {
    const start = readStart(readFields(options, OPTION_KEYS, "FlexGaze.create takes an options object"));
    const engine: GazeEngine<ImageBitmap | Frame, BrowserGazeResult> = start.pipeline
      ? await PipelineEngine.start(start.locks, start.settings)
      : await DirectEngine.start<ImageBitmap | Frame, BrowserGazeResult>(start.settings, browserPlatform());
    const coordinator = EstimateCoordinator.fromStartedEngine<
      ImageBitmap | Frame,
      BrowserEstimateOptions,
      BrowserGazeResult
    >(engine, { signal: start.signal });
    return new FlexGaze(coordinator instanceof EstimateCoordinator ? coordinator : await coordinator);
  }

  estimate(image: ImageBitmap | Frame, options: BrowserEstimateOptions): Promise<BrowserGazeResult> {
    return this.#coordinator.estimate(image, options);
  }

  /** Stops taking calls at once (later calls reject with an InvalidStateError) and then releases everything this
   *  instance started; a call already taken may still complete, or may reject with an AbortError once its work has
   *  stopped. Calling it again returns the same promise. It settles once the model, a detector FlexGaze started, and
   *  the services and WebGPU devices FlexGaze created are closed; in the pipeline, once both workers are gone. */
  close(): Promise<void> {
    return this.#coordinator.close();
  }
}

/** A load as read: the pipeline, with this thread's Web Locks and the settings read for it, or the caller's thread,
 *  with the engine's settings. `signal` is the load's signal. */
type ReadStart =
  | {
      readonly pipeline: true;
      readonly locks: LockManager;
      readonly settings: PipelineSettings;
      readonly signal: AbortSignal | undefined;
    }
  | { readonly pipeline: false; readonly settings: DirectEngineSettings; readonly signal: AbortSignal | undefined };

/** Returns the load of either mode from the options as read, once nothing refuses it before it begins: for the
 *  pipeline, an environment without module workers or Web Locks; in both modes, a signal that has aborted by the time
 *  everything was read. Throws a TypeError for options that cannot work, an UnsupportedEnvironmentError, or the
 *  signal's reason. */
function readStart(fields: Readonly<Record<(typeof OPTION_KEYS)[number], unknown>>): ReadStart {
  const base = callerBase();
  const read = readCommonSettings(fields, { runtime: "browser" });
  const common = { ...read, model: resolveFile(read.model, base) };
  const { pipeline, runtime, detector, cache, fetch } = fields;
  const { backends, model, verifyBackends, signal, onProgress } = common;
  if (pipeline !== false) {
    if (pipeline !== undefined && pipeline !== true) throw new TypeError("pipeline must be true, false or left out");
    const settings = readPipelineSettings(fields, common, { base });
    const locks = PipelineEngine.checkEnvironment();
    if (signal?.aborted) throw signal.reason;
    return { pipeline: true, locks, settings, signal };
  }
  const runtimeChoice = readRuntimeChoice(runtime, base);
  const given = readDetectorChoice(detector);
  const choice = given?.kind === "spec" ? { kind: "spec" as const, spec: resolveSpecFile(given.spec, base) } : given;
  const store = readStoreChoice(cache, { acceptsStore: true });
  const detectorRetainsNoFrames = readFlag(fields.detectorRetainsNoFrames, "detectorRetainsNoFrames");
  const cacheSharesNoBuffers = readFlag(fields.cacheSharesNoBuffers, "cacheSharesNoBuffers");
  const fetcher = readFetchChoice(fetch, { acceptsFunction: true });
  if (signal?.aborted) throw signal.reason;
  const settings: DirectEngineSettings = {
    backends,
    model,
    detector: choice,
    cache: store,
    runtime: runtimeChoice,
    detectorRetainsNoFrames,
    cacheSharesNoBuffers,
    fetch: fetcher,
    verifyBackends,
    signal,
    onProgress,
  };
  return { pipeline: false, settings, signal };
}

/** Returns the browser's platform: ImageBitmaps read through a canvas of this FlexGaze's own and Frames copied when
 *  taken, WebGPU devices made for this load alone, and onnxruntime-web's entry when the caller gives no runtime, as the
 *  adapter probe of those devices tells. */
function browserPlatform(): DirectPlatform<ImageBitmap | Frame> {
  const reader = new PixelReader();
  const webGpu = new WebGpuDevices();
  return {
    webGpu,
    importRuntime: (options) => importWebRuntime(webGpu, options),
    readImage(image) {
      return readBrowserImage(image);
    },
    takeImage(image, { returnBitmap, shrinkIfTooLarge }) {
      if (!PixelReader.isImageBitmap(image)) return takeFrame(image);
      return {
        width: image.width,
        height: image.height,
        pixels: ({ signal }) => reader.read(image, { shrinkIfTooLarge, signal }),
        handBack() {
          if (returnBitmap) return { bitmap: image };
          image.close();
          return {};
        },
        release() {
          image.close();
        },
      };
    },
    release() {
      reader.release();
    },
  };
}

/** Returns the base URL of the place `FlexGaze.create` is called from, which relative file addresses are resolved
 *  against: the document's base URL, or a worker's location; undefined where there is neither. */
function callerBase(): string | undefined {
  const scope = globalThis as { document?: { baseURI?: unknown }; location?: { href?: unknown } };
  const base = scope.document?.baseURI ?? scope.location?.href;
  return typeof base === "string" ? base : undefined;
}
