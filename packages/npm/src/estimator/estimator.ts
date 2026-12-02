// The shape every started FlexGaze has, whatever the environment and the mode, for code written for both the browser
// and the Node.js entry. Only a type: each entry exports its own `FlexGaze` class, which meets it.

/// <reference lib="esnext.disposable" preserve="true" />

import type { DeviceInfo, EstimateOptions, GazeResult } from "./common-options.js";

/** A started FlexGaze. Calls are accepted in this order of checks: a closed instance rejects with an InvalidStateError,
 *  a crashed pipeline with its WorkerCrashError, options and an image that cannot work with a TypeError or RangeError,
 *  an aborted signal with its reason, and a call beyond `maxInFlight` with a BusyError; the image stays the caller's in
 *  all of these. */
export interface GazeEstimator<
  Image,
  Options extends EstimateOptions,
  Result extends GazeResult,
> extends AsyncDisposable {
  /** Whether it runs as the worker pipeline. */
  readonly pipeline: boolean;
  /** How many `estimate` calls may be in flight at once: 2 in the pipeline, 1 otherwise. A call counts until its work
   *  ends, which is when its promise settles, a canceled call's included. A call beyond that rejects with a BusyError
   *  without taking the image. */
  readonly maxInFlight: number;
  /** The backend the model started on: the execution provider FlexGaze named in its session's options. ONNX Runtime may
   *  still run a node that provider cannot run on another one, such as the CPU. */
  readonly modelBackend: string;
  /** The backend the detector started on; "self" for a detector that chooses its own backend and does not say which;
   *  null without a detector. */
  readonly detectorBackend: string | null;
  /** The device the model started on, as far as FlexGaze can tell: a WebGPU adapter's info in a browser, the `deviceId`
   *  a Node.js backend named, or null where nothing is known. */
  readonly modelDevice: DeviceInfo | null;
  /** The device the detector started on, told the same way; null without a detector, for a detector the caller started
   *  or one that chose its own backend. */
  readonly detectorDevice: DeviceInfo | null;
  /** Estimates the gaze of the heads in one image. */
  estimate(image: Image, options: Options): Promise<Result>;
  /** Stops taking calls at once (later calls reject with an InvalidStateError) and then releases everything FlexGaze
   *  started; a call already taken may still complete, or may reject with an AbortError once its work has stopped.
   *  Settles once everything is released (in the pipeline, once both workers are gone). Calling it again returns the
   *  same promise. */
  close(): Promise<void>;
}
