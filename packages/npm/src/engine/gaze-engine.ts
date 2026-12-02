// The protocol between a FlexGaze and the engine that runs its frames: the worker pipeline or the caller's thread. It
// does not depend on the environment.
//
// The coordinator accepts each `estimate` call (its checks and their order hold for both engines) and hands the engine
// a FrameCall. Two moments follow:
//   - submitted: `submit()` returns normally. From that moment the image belongs to the library; when `submit()`
//     throws, it has not taken the image and the call rejects with what it threw.
//   - ended: once the frame's work has really stopped, the engine calls `deliver()` or `fail()`, which frees the call's
//     place among the calls in flight and settles the caller's promise at once. A call whose signal aborted only asks
//     the engine to cancel; it settles, with the signal's reason, when the engine ends it, unless the engine can no
//     longer run by then, when it settles with the engine's failure.
// The engine calls `deliver` or `fail` once, synchronously, and never before `submit()` returns.

import type { Camera } from "../camera/camera.js";
import type { HeadDetector, HeadDetectorSpec } from "../contracts/detector.js";
import type { FetchFunction, ModuleSpec } from "../contracts/services.js";
import type { Box, FileStore, Frame, PinnedFile } from "../contracts/types.js";
import type { FlexGazeError } from "../errors/errors.js";
import type { BackendSpec, DeviceInfo, LoadProgress } from "../estimator/common-options.js";
import type { OrtNamespace } from "../runtime/ort.js";
import type { ReadRuntimeSpec } from "../runtime/runtime-loader.js";
import type { WebGpuDevices } from "../runtime/webgpu-devices.js";
import type { FrameScale } from "./frame-steps.js";

/** A started engine. The coordinator owns it and closes it once. */
export interface GazeEngine<Image, Result> {
  /** Whether it is the worker pipeline. */
  readonly pipeline: boolean;
  /** The most calls in flight at once: 2 for the pipeline, 1 on the caller's thread. */
  readonly maxInFlight: number;
  /** The backend the model started on. */
  readonly modelBackend: string;
  /** The backend the detector started on: null without a detector, "self" for a detector that chose its own backend and
   *  did not say which. */
  readonly detectorBackend: string | null;
  /** The device the model started on, as far as FlexGaze can tell, or null. */
  readonly modelDevice: DeviceInfo | null;
  /** The device the detector started on, as far as FlexGaze can tell; null without a detector, for a detector the
   *  caller started or one that chose its own backend, and where nothing is known. */
  readonly detectorDevice: DeviceInfo | null;
  /** Whether a detector is there to find heads in calls without boxes. */
  readonly hasDetector: boolean;
  /** The error every call rejects with once the engine can no longer run (the pipeline's WorkerCrashError after a
   *  crash), or null while it can. */
  readonly failure: FlexGazeError | null;
  /** Returns the image as read before any check of the engine's state: an ImageBitmap itself, a Frame as `readFrame`
   *  reads it. Throws a TypeError or RangeError for an image that cannot work, and an InvalidStateError for a closed
   *  ImageBitmap. */
  readImage(image: unknown): Image;
  /** Takes the image of an accepted call, as `readImage` gave it, and starts its frame. Synchronous: a throw means
   *  nothing was taken and the image is still the caller's; a normal return means the engine has it. The returned
   *  `cancel` is called at most once, when the call's signal aborts; the engine then stops the frame's work and ends
   *  the call once it has stopped. */
  submit(image: Image, call: FrameCall<Result>): { cancel(): void };
  /** Cancels the frames in flight (each not ended by then fails with an AbortError once its work has stopped: no
   *  further batch starts, the call under way settles and its image is released), waits for them to end, then releases
   *  everything the engine holds. Called once. */
  close(): Promise<void>;
}

/** One accepted call as the engine sees it, made by the coordinator. */
export interface FrameCall<Result> {
  readonly accepted: AcceptedCall;
  /** The caller's signal for this call, if any. */
  readonly signal: AbortSignal | undefined;
  /** Ends the call once the frame's work has stopped and succeeded: the call's place is freed and its promise resolves
   *  with `result`, unless its signal has aborted, when it rejects with the signal's reason and this returns false; the
   *  engine then closes any image the result would have handed back. */
  deliver(result: Result): boolean;
  /** Ends the call once the frame's work has stopped and failed: the call's place is freed and its promise rejects with
   *  the signal's reason when its signal has aborted, otherwise with `error` (a classified FlexGazeError, or an
   *  AbortError when `close` canceled the call).
   *  @param options.crashed `error` is the engine's failure, after which it can no longer run (the pipeline's
   *    WorkerCrashError): the promise rejects with it whether or not the signal has aborted. */
  fail(error: unknown, options?: { crashed?: boolean }): void;
}

/** The options of one accepted call, read when it was made. Changing the caller's objects afterward changes nothing. */
export interface AcceptedCall {
  /** A Camera of the call's own, built from copies of the caller's matrix and distortion coefficients. */
  readonly camera: Camera;
  /** Copies of the caller's boxes, or null to have the detector find the heads. */
  readonly boxes: Box[] | null;
  /** The most detected heads to keep: a whole number or Infinity. */
  readonly maxHeads: number;
  /** Whether a browser call asked for its ImageBitmap back with the result. */
  readonly returnBitmap: boolean;
  /** Whether a browser call has an ImageBitmap too large for the browser to read shrunk to fit. */
  readonly shrinkIfTooLarge: boolean;
}

/** The options of the caller's-thread engine as the entry read them. */
export interface DirectEngineSettings {
  readonly backends: readonly BackendSpec[];
  readonly model: PinnedFile;
  readonly detector: DetectorChoice;
  readonly cache: ServiceChoice<FileStore>;
  readonly runtime: RuntimeChoice;
  /** Whether the caller vouches that the detector retains no frame once `detect` settles. */
  readonly detectorRetainsNoFrames: boolean;
  /** Whether the caller vouches that the store shares no buffer with FlexGaze. */
  readonly cacheSharesNoBuffers: boolean;
  readonly fetch: ServiceChoice<FetchFunction>;
  /** Whether the backend check runs on each backend before the detector starts on it. */
  readonly verifyBackends: boolean;
  readonly signal: AbortSignal | undefined;
  readonly onProgress: ((progress: LoadProgress) => void) | undefined;
}

/** A replaceable service as an entry read it: one the caller made and lends (used as it is, never closed by FlexGaze),
 *  a copy of a spec FlexGaze creates it from where it is needed (and closes), or none (no store; `globalThis.fetch` for
 *  downloads). */
export type ServiceChoice<Service> =
  | { readonly kind: "borrowed"; readonly service: Service }
  | { readonly kind: "spec"; readonly spec: ModuleSpec }
  | null;

/** The ONNX Runtime of the caller's-thread engine: a namespace the caller gave (used as it is), a spec it imports the
 *  runtime from (`importRuntimeModule`), or none, when the entry imports ONNX Runtime itself
 *  (`DirectPlatform.importRuntime`). */
export type RuntimeChoice =
  | { readonly kind: "namespace"; readonly ort: OrtNamespace }
  | { readonly kind: "spec"; readonly spec: ReadRuntimeSpec }
  | null;

/** The detector of the caller's-thread engine: a spec it starts the detector from and closes, a detector the caller
 *  started (used as it is, never warmed up or closed by the engine) with the backend it reported when it was handed
 *  over, or none. */
export type DetectorChoice =
  | { readonly kind: "spec"; readonly spec: HeadDetectorSpec }
  | { readonly kind: "started"; readonly detector: HeadDetector; readonly backend: string }
  | null;

/** What tells the entries of the caller's-thread engine apart: the images they take, whether they can start WebGPU
 *  devices, and the ONNX Runtime they import when the caller gives none. */
export interface DirectPlatform<Image> {
  /** The WebGPU devices the load may make, made for this load alone, in a browser: a plain "webgpu" is then tried only
   *  where the browser offers an adapter, and a power preference starts a device of FlexGaze's own. Null in Node.js. */
  readonly webGpu: WebGpuDevices | null;
  /** Returns the ONNX Runtime the entry imports itself when the caller gives none: onnxruntime-node in Node.js,
   *  onnxruntime-web's WebGPU entry in a browser thread offered a WebGPU adapter, its WebAssembly entry otherwise.
   *  Rejects with a ModelLoadError for the runtime, or with the signal's reason when it aborted before the import
   *  began. */
  importRuntime(options: { signal: AbortSignal }): Promise<OrtNamespace>;
  /** Returns the image as read (`GazeEngine.readImage`). */
  readImage(image: unknown): Image;
  /** Takes the image of an accepted call, as `readImage` gave it. A Frame is copied here (just the bytes its data
   *  views), so the caller may change it as soon as the call returns; an ImageBitmap is kept to be read later. */
  takeImage(image: Image, accepted: AcceptedCall): TakenImage;
  /** Lets go of what reading images keeps between frames (a browser's canvas). Called once, as the engine is released,
   *  after the frames in flight have ended. */
  release(): void;
}

/** An image the caller's-thread engine has taken. */
export interface TakenImage {
  /** The image's size. */
  readonly width: number;
  readonly height: number;
  /** Returns the image's pixels, and the scale they were read at on each axis (below 1 for an image too large to read,
   *  shrunk as the call asked). Once `options.signal`, the frame's own, has aborted as a shrunk image comes, its pixels
   *  are not read and the promise rejects with the signal's reason. */
  pixels(options: { signal: AbortSignal }): Promise<{ frame: Frame; scale: FrameScale }>;
  /** Returns the fields that carry the image back in a result about to be delivered: `{ bitmap }` when the call asked
   *  for its ImageBitmap back, otherwise none, and the image is released now. */
  handBack(): object;
  /** Releases the image (an ImageBitmap is closed); a released image stays released. Used when the call fails, or when
   *  a result carrying the image is not taken. */
  release(): void;
}
