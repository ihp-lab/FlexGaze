// Options and results of `FlexGaze.create` and `estimate` that hold in every environment. Nothing here depends on
// browser types; the browser entry widens them with options of its own.

import type { HeadDetector, HeadDetectorSpec } from "../contracts/detector.js";
import type { FetchFunction, FetchSpec, FileStoreSpec } from "../contracts/services.js";
import type { Box, ByteProgress, CameraIntrinsics, FileStore, GazePrediction, PinnedFile } from "../contracts/types.js";
import type { LoadItem } from "../errors/errors.js";
import type { OrtNamespace, RuntimeSpec } from "../runtime/ort.js";

/** Options shared by every mode. */
export interface CommonFlexGazeOptions {
  /** Execution providers to try in turn for each model, each a name or a name with the device to run on (BackendSpec),
   *  such as `["webgpu", "wasm"]` in a browser or `["cpu"]` in Node.js; a model runs on the first that starts and runs
   *  it ("webgpu" is skipped where the browser offers no adapter). To make sure two instances run on the same backend,
   *  name one. */
  backends: readonly (string | BackendSpec)[];
  /** The FlexGaze model, chosen by the caller from FLEXGAZE_MODELS or pinned elsewhere. */
  model: PinnedFile;
  /** Whether the backend check runs on each backend before the detector starts on it: a one-node model that multiplies
   *  a matrix by a vector, whose exact result is known, runs on that backend (with its `deviceId`, or on the WebGPU
   *  device FlexGaze started for its `powerPreference`). A backend that gives a wrong result is skipped for the
   *  detector as if the detector had failed to start there; when none is left, loading fails with a ModelLoadError of
   *  stage "start" for the detector. Some execution providers compute such a product wrongly without any error, and the
   *  built-in detector relies on it. The FlexGaze model is never checked, and the check covers that one operation only;
   *  a right result does not show which execution provider computed it. It applies to a detector whose factory lets
   *  FlexGaze try the backends (`backendSelection: "flexgaze"`). Left out or false, nothing is checked. Anything but
   *  true, false or undefined is a TypeError. */
  verifyBackends?: boolean;
  /** Aborts loading: downloads stop, workers end, sessions and detectors are released, and the promise rejects with the
   *  signal's reason once all of that has ended. */
  signal?: AbortSignal;
  /** Follows each file while loading. */
  onProgress?: (progress: LoadProgress) => void;
}

/** One backend to try, with the device it runs on. Plain data: it crosses to a pipeline's workers. It has no fields but
 *  these; any other is a TypeError, as is a field given where it is not taken. */
export interface BackendSpec {
  /** The execution provider, such as "webgpu", "wasm", "cpu", "dml" or "cuda". */
  readonly name: string;
  /** Node.js: which GPU, for execution providers that number them ("cuda", "dml", "tensorrt"); a whole number from 0 to
   *  2147483647 (another number is a RangeError), handed to ONNX Runtime as given. Refused with a TypeError in
   *  browsers, and with an execution provider that does not number its devices. ONNX Runtime does not list devices. */
  readonly deviceId?: number;
  /** Browsers, with "webgpu": the GPU to ask the browser for. FlexGaze requests the adapter and starts the device
   *  itself, one for each preference in a load, shared by the detector and the model (each pipeline worker has its
   *  own), and destroys it once it is no longer used. The browser may give the same GPU for either preference;
   *  `modelDevice` says which it gave. Without an adapter for it, the backend is skipped. Refused in Node.js. */
  readonly powerPreference?: "high-performance" | "low-power";
}

/** Options of running on the caller's thread. */
export interface DirectOptions extends CommonFlexGazeOptions {
  pipeline?: false;
  /** A spec FlexGaze starts a detector from (and closes), a detector the caller started (and closes), or null when
   *  every `estimate` call gives `boxes`. */
  detector: HeadDetectorSpec | HeadDetector | null;
  /** Where downloads are kept: a FileStore of the caller's (such as a `DirectoryFileStore` from `flexgaze/node`, used
   *  as it is and never closed by FlexGaze), a FileStoreSpec FlexGaze creates the store from when it first needs a file
   *  (and closes), or null for nowhere. */
  cache: FileStore | FileStoreSpec | null;
  /** The ONNX Runtime to run on: a namespace the caller imported and configured, used as it is; a RuntimeSpec FlexGaze
   *  imports the runtime from; or left out for FlexGaze to import ONNX Runtime itself (onnxruntime-node in Node.js; in
   *  a browser onnxruntime-web's WebGPU entry where a WebGPU adapter is offered, its WebAssembly entry otherwise). In a
   *  browser without a bundler, the page's import map then maps the names FlexGaze imports, `onnxruntime-web/webgpu`
   *  and `onnxruntime-web/wasm`. */
  runtime?: OrtNamespace | RuntimeSpec;
  /** The caller vouches that the detector keeps nothing of a frame from the moment `detect` settles. FlexGaze then
   *  hands the detected frame to the model as it is; a detector that changes a frame afterward gives wrong gaze with no
   *  error. Left out or false, FlexGaze cuts every head's patch as soon as detection ends. It applies to a started
   *  detector and to a HeadDetectorSpec alike; the built-in `DeimDetector` does not need it. Anything but true, false
   *  or undefined is a TypeError. */
  detectorRetainsNoFrames?: boolean;
  /** The caller vouches that the store shares no buffer with FlexGaze: `get` resolves with memory made for that call
   *  alone, which the store never touches again, and `put` only reads the bytes it is given until its promise settles,
   *  keeping no reference to them. FlexGaze then uses the store's bytes without copying them; a store that breaks this
   *  can make FlexGaze start other bytes than the ones it checked. Left out or false, FlexGaze copies the bytes. It
   *  applies to a FileStore and to a FileStoreSpec alike; the built-in stores do not need it. Anything but true, false
   *  or undefined is a TypeError. */
  cacheSharesNoBuffers?: boolean;
  /** How files are downloaded when they are not stored: a FetchFunction of the caller's, used as it is, or a FetchSpec
   *  FlexGaze creates one from the first time a file is missing (and closes); left out, `globalThis.fetch`. It serves
   *  only the files FlexGaze downloads itself, and in Node.js none whose URL is a `file:` URL, which is read from
   *  disk. */
  fetch?: FetchFunction | FetchSpec;
}

/** What `onProgress` is told: each file's state, and the bytes as they arrive while it downloads (ByteProgress).
 *  "cached" says a stored copy was found; a stored copy that fails its check is downloaded after all, which reports
 *  "downloading" from 0 again. "starting" and "ready" follow for the model and the detector. */
export type LoadProgress =
  | ({ item: LoadItem; state: "downloading" } & ByteProgress)
  | { item: LoadItem; state: "cached" | "starting" | "ready" };

/** The device a model started on, as far as FlexGaze can tell. "adapter": a WebGPU adapter's info in a browser, for a
 *  device FlexGaze started (a backend with `powerPreference`) or the one ONNX Runtime started for "webgpu", each field
 *  as the browser gives it (it may give "" for any of them). "device-id": the `deviceId` a Node.js backend named. Only
 *  what is known is told: anywhere else (wasm, cpu, Node.js's webgpu, a numbered provider named without `deviceId`, a
 *  detector that chose its own backend) the reading is null. */
export type DeviceInfo =
  | {
      readonly kind: "adapter";
      readonly vendor: string;
      readonly architecture: string;
      readonly description: string;
    }
  | { readonly kind: "device-id"; readonly deviceId: number };

/** Options of one `estimate` call. They are read when the call is made: changing them afterward changes nothing. */
export interface EstimateOptions {
  /** The camera that took the image, at the image's size. Its focal lengths fx and fy must be positive; a call given
   *  others rejects with a RangeError. An image with lens distortion is given as taken, and is read through the
   *  camera's distortion coefficients. */
  camera: CameraIntrinsics;
  /** Head boxes in the image's pixels (an empty list is no heads). Leave them out to have the detector find the heads;
   *  that needs a detector. A box holds the whole head, hair included, even for a head seen from behind. An image of
   *  one head alone is the box [0, 0, width, height]; its direction is in `camera`'s coordinates, as for any box. */
  boxes?: readonly Box[];
  /** The most heads to keep of those the detector finds, the highest scoring; a whole number or Infinity. Ignored with
   *  `boxes`. */
  maxHeads?: number;
  /** Aborts this call: the work already started stops, and once it has, the call's place among the calls in flight is
   *  freed and the call rejects with the signal's reason. */
  signal?: AbortSignal;
}

/** What `estimate` resolves with. */
export interface GazeResult {
  /** One per head, in the order of `boxes`, or highest score first when the detector found them; each carries its
   *  `detectionScore` then. */
  predictions: GazePrediction[];
  /** How many heads the detector found before `maxHeads`, or the number of boxes given. */
  headsFound: number;
  /** The image's size. */
  width: number;
  height: number;
}
