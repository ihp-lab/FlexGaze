// The messages of the pipeline: between the caller's thread and its two workers, and between the workers over the
// MessageChannel the caller's thread joins them with. Every message survives structuredClone; pixels and ImageBitmaps
// travel transferred.
//
// The order of a worker's life: it says "alive" once its script has run; it is told "hold" and answers "held" or
// "unlocked"; it is told "load" once, with its role and its end of the channel, and answers "progress" while loading,
// then "ready" or an "error" without an id; it takes frames, each answered by exactly one "result", "error" with the
// frame's id, "too-large" (its ImageBitmap is too large for the browser to read) or "cancelled"; "release" is answered
// "closed". "fatal" says the worker can no longer be relied on.

import type { HeadDetectorSpec } from "../contracts/detector.js";
import type { FetchSpec, FileStoreSpec } from "../contracts/services.js";
import type { Box, GazePrediction, PinnedFile } from "../contracts/types.js";
import type { FrameHeads, FrameScale } from "../engine/frame-steps.js";
import type { CanvasReadLimit } from "../engine/pixel-reader.js";
import type { WireError } from "../errors/error-classification.js";
import type { BackendSpec, DeviceInfo, LoadProgress } from "../estimator/common-options.js";
import type { ReadRuntimeSpec } from "../runtime/runtime-loader.js";

/** From the caller's thread to a worker. "release" stops loading, cancels the frames the worker holds, releases what it
 *  started and is answered "closed". */
export type ToWorker = { type: "hold"; name: string } | LoadMessage | StageMessage;

/** What tells a worker its role and what to load. The detect worker's message carries port 1 of the channel, the gaze
 *  worker's port 2. */
export type LoadMessage = DetectLoadMessage | GazeLoadMessage;

/** The detect worker's load: the runtime's binary, which it passes on to the gaze worker, and the detector. */
export interface DetectLoadMessage {
  type: "load";
  role: "detect";
  /** Where each worker imports ONNX Runtime from, or null for each to import onnxruntime-web itself. */
  runtime: ReadRuntimeSpec | null;
  backends: BackendSpec[];
  detector: HeadDetectorSpec | null;
  /** The store each worker creates when it first needs a file, or null for none. */
  cache: FileStoreSpec | null;
  /** Whether the caller vouches that the store shares no buffer with FlexGaze. */
  cacheSharesNoBuffers: boolean;
  /** The fetch each worker creates when a file it needs is first missing, or null for `globalThis.fetch`. */
  fetch: FetchSpec | null;
  /** Whether the caller vouches that the detector retains no frame once `detect` settles. */
  detectorRetainsNoFrames: boolean;
  /** The largest image the browser reads, as the caller's thread works it out (`browserReadLimit`), or null for none
   *  known: the limit the detect worker reads ImageBitmaps by. */
  readLimit: CanvasReadLimit | null;
  /** Whether each backend is checked before the detector starts on it. */
  verifyBackends: boolean;
}

/** The gaze worker's load: the model. */
export interface GazeLoadMessage {
  type: "load";
  role: "gaze";
  runtime: ReadRuntimeSpec | null;
  backends: BackendSpec[];
  model: PinnedFile;
  cache: FileStoreSpec | null;
  cacheSharesNoBuffers: boolean;
  fetch: FetchSpec | null;
}

/** The messages a worker hands to its stage once loaded. */
export type StageMessage = FrameMessage | { type: "cancel"; id: number } | { type: "release" };

/** One accepted call's frame, sent to the detect worker with its image transferred. */
export interface FrameMessage {
  type: "frame";
  id: number;
  image: WireImage;
  camera: WireCamera;
  /** The call's boxes in the image's pixels, or null to have the detector find the heads. */
  boxes: Box[] | null;
  maxHeads: number;
  returnBitmap: boolean;
  shrinkIfTooLarge: boolean;
}

/** From a worker to the caller's thread. "held" says the worker holds the Web Lock it was told to hold until it ends;
 *  "unlocked" that it cannot hold one. */
export type FromWorker =
  | { type: "alive" }
  | { type: "held" }
  | { type: "unlocked" }
  | { type: "progress"; progress: LoadProgress }
  | ReadyMessage
  | ResultMessage
  | { type: "error"; id?: number; error: WireError }
  | { type: "too-large"; id: number; message: string }
  | { type: "cancelled"; id: number }
  | { type: "closed" }
  | { type: "fatal"; message: string };

/** A worker has started what it loads: the gaze worker its model, the detect worker its detector, if any. Each names
 *  the backend it started on and, when FlexGaze can tell, its device. */
export interface ReadyMessage {
  type: "ready";
  backends: { model?: string; detector?: string };
  devices: { model?: DeviceInfo; detector?: DeviceInfo };
}

/** The gaze worker's answer for a frame, with the ImageBitmap transferred back when the call asked for it. */
export interface ResultMessage {
  type: "result";
  id: number;
  predictions: GazePrediction[];
  headsFound: number;
  /** The image's size. */
  width: number;
  height: number;
  bitmap?: ImageBitmap;
}

/** From the detect worker to the gaze worker: the runtime's binary (a copy, transferred), that the detector runs (or
 *  that there is none), so the model may start, each frame handed on, and the cancels of frames the detect worker no
 *  longer holds. */
export type ToGaze =
  | { type: "runtime"; bytes: Uint8Array<ArrayBuffer> | null }
  | { type: "detector-started" }
  | HandedFrame
  | { type: "cancel"; id: number };

/** A frame the detect worker handed on: pixels of the gaze worker's own (transferred) and its heads. */
export interface HandedFrame {
  type: "frame";
  id: number;
  /** The RGBA pixels the heads were found in, at `scale` of the image on each axis. */
  data: Uint8ClampedArray<ArrayBuffer>;
  width: number;
  height: number;
  scale: FrameScale;
  camera: WireCamera;
  heads: FrameHeads;
  /** The image's size, [width, height]. */
  size: [number, number];
  bitmap?: ImageBitmap;
}

/** A camera as it crosses to a worker. */
export interface WireCamera {
  matrix: readonly (readonly number[])[];
  distortion: readonly number[] | null;
}

/** The image of a frame: an ImageBitmap, or a Frame's bytes in a buffer of their own. */
export type WireImage =
  | { kind: "bitmap"; bitmap: ImageBitmap }
  | { kind: "frame"; data: Uint8ClampedArray<ArrayBuffer>; width: number; height: number };
