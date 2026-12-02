// FlexGaze in Node.js: always on the caller's thread, taking RGBA Frames.

/// <reference lib="esnext.disposable" preserve="true" />

import type { Frame } from "../contracts/types.js";
import { defineAsyncDispose } from "../core/closeable.js";
import {
  readCommonSettings,
  readDetectorChoice,
  readFetchChoice,
  readFields,
  readFlag,
  readFrame,
  readRuntimeChoice,
  readStoreChoice,
} from "../core/inputs.js";
import { DirectEngine, takeFrame } from "../engine/direct-engine.js";
import type { DirectEngineSettings, DirectPlatform } from "../engine/gaze-engine.js";
import type { OrtNamespace } from "../runtime/ort.js";
import { checkedRuntime, runtimeImportFailure } from "../runtime/runtime-loader.js";
import type { DeviceInfo, DirectOptions, EstimateOptions, GazeResult } from "./common-options.js";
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
] as const;

/** Node.js's platform: Frames, read when a call is made and copied when it is taken (nothing is kept between frames),
 *  no WebGPU devices, and onnxruntime-node when the caller gives no runtime. */
const NODE_PLATFORM: DirectPlatform<Frame> = Object.freeze({
  webGpu: null,
  importRuntime: importNodeRuntime,
  readImage: (image: unknown): Frame => readFrame(image),
  takeImage: (image: Frame) => takeFrame(image),
  release: (): void => {},
});

/** A started FlexGaze in Node.js. `estimate` takes RGBA Frames, one call at a time (`maxInFlight` is 1). A Frame is
 *  copied when the call is taken (just the bytes its data views), and so are the call's options: changing them
 *  afterward changes nothing. */
export class FlexGaze implements GazeEstimator<Frame, EstimateOptions, GazeResult> {
  readonly #coordinator: EstimateCoordinator<Frame, EstimateOptions, GazeResult>;

  declare readonly [Symbol.asyncDispose]: () => Promise<void>;

  static {
    defineAsyncDispose(FlexGaze.prototype);
  }

  private constructor(coordinator: EstimateCoordinator<Frame, EstimateOptions, GazeResult>) {
    this.#coordinator = coordinator;
  }

  /** Always false in Node.js. */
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
   *  TypeError for options that cannot work, or the signal's reason. A load that fails or is canceled rejects only once
   *  everything it started is released. Loading several instances at once on the same ONNX Runtime is not supported:
   *  await one `FlexGaze.create` before calling the next. The options are read when this is called: the runtime, a
   *  FileStore, a fetch function and a started detector are used as they are, and everything else is copied, so
   *  changing the options afterward changes nothing. */
  static async create(options: DirectOptions): Promise<FlexGaze> {
    const settings = readDirectSettings(readFields(options, OPTION_KEYS, "FlexGaze.create takes an options object"));
    const engine = await DirectEngine.start<Frame, GazeResult>(settings, NODE_PLATFORM);
    const coordinator = EstimateCoordinator.fromStartedEngine<Frame, EstimateOptions, GazeResult>(engine, {
      signal: settings.signal,
    });
    return new FlexGaze(coordinator instanceof EstimateCoordinator ? coordinator : await coordinator);
  }

  estimate(image: Frame, options: EstimateOptions): Promise<GazeResult> {
    return this.#coordinator.estimate(image, options);
  }

  /** Stops taking calls at once (later calls reject with an InvalidStateError) and then releases everything this
   *  instance started; a call already taken may still complete, or may reject with an AbortError once its work has
   *  stopped. Calling it again returns the same promise. It settles once the model, a detector FlexGaze started and the
   *  services FlexGaze created are closed. */
  close(): Promise<void> {
    return this.#coordinator.close();
  }
}

/** Returns onnxruntime-node, which FlexGaze imports when the caller gives no runtime. Rejects with a ModelLoadError for
 *  the runtime when it cannot be imported. */
async function importNodeRuntime(): Promise<OrtNamespace> {
  let loaded: unknown;
  try {
    loaded = await import("onnxruntime-node");
  } catch (error) {
    throw runtimeImportFailure("onnxruntime-node", error);
  }
  return checkedRuntime(loaded, "onnxruntime-node");
}

/** Returns the engine's settings from the options as read. Throws a TypeError for options that cannot work, or the
 *  signal's reason when it has already aborted. */
function readDirectSettings(fields: Readonly<Record<(typeof OPTION_KEYS)[number], unknown>>): DirectEngineSettings {
  const { backends, model, verifyBackends, signal, onProgress } = readCommonSettings(fields, { runtime: "node" });
  const { pipeline, runtime, detector, cache, fetch } = fields;
  if (pipeline !== undefined && pipeline !== false)
    throw new TypeError("Node.js has no pipeline: pipeline must be false or left out");
  const runtimeChoice = readRuntimeChoice(runtime, undefined);
  const choice = readDetectorChoice(detector);
  const store = readStoreChoice(cache, { acceptsStore: true });
  const detectorRetainsNoFrames = readFlag(fields.detectorRetainsNoFrames, "detectorRetainsNoFrames");
  const cacheSharesNoBuffers = readFlag(fields.cacheSharesNoBuffers, "cacheSharesNoBuffers");
  const fetcher = readFetchChoice(fetch, { acceptsFunction: true });
  if (signal?.aborted) throw signal.reason;
  return {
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
}
