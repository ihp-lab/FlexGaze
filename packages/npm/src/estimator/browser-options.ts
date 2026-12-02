// Options and results of `FlexGaze.create` and `estimate` in browsers: the pipeline's options, the browser's options
// for running on the caller's thread, and the ImageBitmap an estimate may hand back. Only the browser entry refers to
// these.

import type { HeadDetectorSpec } from "../contracts/detector.js";
import type { FetchSpec, FileStoreSpec } from "../contracts/services.js";
import type { WorkerCrashError } from "../errors/errors.js";
import type { RuntimeSpec } from "../runtime/ort.js";
import type { CommonFlexGazeOptions, DirectOptions, EstimateOptions, GazeResult } from "./common-options.js";

/** The options of `FlexGaze.create` in a browser: the pipeline where `pipeline` is left out or true, the caller's
 *  thread with `pipeline: false`. */
export type FlexGazeOptions = PipelineOptions | BrowserDirectOptions;

/** Options of the pipeline, the mode used where `pipeline` is left out: one worker finds the heads of a frame while the
 *  other estimates the gaze of the frame before. The pipeline needs module workers and Web Locks that both its workers
 *  and the caller's thread can use; without them `FlexGaze.create` rejects with an UnsupportedEnvironmentError. The
 *  workers load from beside the package's own files, and module workers load only from the page's own origin, so
 *  without a bundler the package's `dist` directory is served whole from that origin. */
export interface PipelineOptions extends CommonFlexGazeOptions {
  pipeline?: true;
  /** A detector to start in the detect worker, or null when every `estimate` call gives `boxes`. A started HeadDetector
   *  is refused with a TypeError. */
  detector: HeadDetectorSpec | null;
  /** The store keeping downloads, such as `CacheStorageFileStore.spec(name)` from `flexgaze/browser`, or null for none.
   *  Each worker that needs a file creates a store from it, so two stores of the same storage are in use at once. A
   *  FileStore object is refused with a TypeError. */
  cache: FileStoreSpec | null;
  /** Where each worker imports ONNX Runtime from, or left out for each worker to import onnxruntime-web itself: its
   *  WebGPU entry where the worker is offered a WebGPU adapter, its WebAssembly entry otherwise. The workers import the
   *  runtime themselves, so an ONNX Runtime namespace is refused with a TypeError. */
  runtime?: RuntimeSpec;
  /** The caller vouches that the detector keeps nothing of a frame from the moment `detect` settles. The detect worker
   *  then hands the detected frame to the gaze worker without copying it; a detector that keeps or changes a frame
   *  afterward finds it emptied or gives wrong gaze, with no error. Left out or false, the detect worker hands on a
   *  copy. The built-in `DeimDetector` does not need it. Anything but true, false or undefined is a TypeError. */
  detectorRetainsNoFrames?: boolean;
  /** The caller vouches that the store every worker creates from the spec shares no buffer with FlexGaze: `get`
   *  resolves with memory made for that call alone, which the store never touches again, and `put` only reads the bytes
   *  it is given until its promise settles, keeping no reference to them. FlexGaze then uses the store's bytes without
   *  copying them; a store that breaks this can make FlexGaze start other bytes than the ones it checked. Left out or
   *  false, FlexGaze copies the bytes. The built-in `CacheStorageFileStore` does not need it. Anything but true, false
   *  or undefined is a TypeError. */
  cacheSharesNoBuffers?: boolean;
  /** How files are downloaded when they are not stored: each worker that misses a file creates its fetch from this spec
   *  the first time, and closes it when it is released; left out, `globalThis.fetch`. It serves only the files FlexGaze
   *  downloads itself (`model`, `runtime.wasm` and a detector's `file`), not the modules a worker imports. A
   *  FetchFunction is refused with a TypeError. */
  fetch?: FetchSpec;
  /** Told once when the running pipeline can no longer go on, such as when a worker stops without a word or fails with
   *  an uncaught error. The calls in flight and every later call reject with the same error. */
  onCrash?: (error: WorkerCrashError) => void;
}

/** Options of running on the caller's thread in a browser. `cache` also takes a FileStore, such as `new
 *  CacheStorageFileStore(name)`, and `fetch` a function. */
export interface BrowserDirectOptions extends Omit<DirectOptions, "pipeline"> {
  pipeline: false;
}

/** Options of one `estimate` call in a browser. */
export interface BrowserEstimateOptions extends EstimateOptions {
  /** Whether the ImageBitmap is handed back with the result instead of being closed. */
  returnBitmap?: boolean;
  /** Whether an ImageBitmap too large for the browser to read is read at the largest size most browsers can read (4096
   *  pixels a side and 16,777,216 pixels) instead of being refused with a RangeError whose `name` is
   *  "ImageTooLargeError". The boxes, the camera and the results are mapped between the two sizes, so the results are
   *  in the bitmap's own pixels. */
  shrinkIfTooLarge?: boolean;
}

/** What `estimate` resolves with in a browser. */
export interface BrowserGazeResult extends GazeResult {
  /** The image handed back, with `returnBitmap`; the caller closes it. */
  bitmap?: ImageBitmap;
}
