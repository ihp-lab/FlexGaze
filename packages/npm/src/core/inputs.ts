// Reading what callers hand the package, where it comes in. Each reader checks what it reads and gives back a copy of
// its own for plain data (options, descriptors, cameras, boxes, backends, the heads a detector found) or the caller's
// object itself for what has an identity (an ONNX Runtime namespace, a FileStore, a started detector, a signal, a
// callback), so changing the caller's objects afterward changes nothing. A Frame's pixels are not copied here. A hole
// in an array is refused like any other value that is not allowed. What cannot work is refused with a TypeError or a
// RangeError. Descriptors and detectors are checked by their shape, since they cross worker boundaries as clones.

import { Camera, checkedDistortionLength } from "../camera/camera.js";
import type { DetectedHead, HeadDetector, HeadDetectorSpec } from "../contracts/detector.js";
import type { FetchFunction, ModuleSpec } from "../contracts/services.js";
import type { ArchivedFile, Box, ByteProgress, FileStore, Frame, PinnedFile } from "../contracts/types.js";
import type { AcceptedCall, DetectorChoice, RuntimeChoice, ServiceChoice } from "../engine/gaze-engine.js";
import { ShapeError, describeValue } from "../errors/error-classification.js";
import type { BackendSpec, LoadProgress } from "../estimator/common-options.js";
import { isPackageModule } from "../loading/builtin-modules.js";
import type { DownloadOptions, FileDownloaderOptions } from "../loading/file-downloader.js";
import type { OrtEnvSettings, OrtNamespace, OrtSessionOptions } from "../runtime/ort.js";
import type { ReadRuntimeSpec } from "../runtime/runtime-loader.js";
import { toCreateOptions } from "../runtime/sessions.js";
import type { PowerPreference } from "../runtime/webgpu-devices.js";

/** The options every mode of `FlexGaze.create` shares, as read. */
export interface CommonSettings {
  readonly backends: BackendSpec[];
  readonly model: PinnedFile;
  /** Whether the backend check runs on each backend before the detector starts on it (`verifyBackends`). */
  readonly verifyBackends: boolean;
  readonly signal: AbortSignal | undefined;
  readonly onProgress: ((progress: LoadProgress) => void) | undefined;
}

/** One `estimate` call's options as read. */
export interface ReadEstimate {
  readonly accepted: AcceptedCall;
  readonly signal: AbortSignal | undefined;
}

const DIGEST = /^[0-9a-f]{64}$/;

/** The fields a backend given as an object may have. */
const BACKEND_FIELDS: ReadonlySet<PropertyKey> = new Set(["name", "deviceId", "powerPreference"]);

/** The execution providers that have no device numbers, as ONNX Runtime's typings describe their options. A name not
 *  listed here is handed to ONNX Runtime with its `deviceId` as given. */
const UNNUMBERED_PROVIDERS: ReadonlySet<string> = new Set([
  "coreml",
  "cpu",
  "nnapi",
  "wasm",
  "webgl",
  "webgpu",
  "webnn",
  "xnnpack",
]);

/** The largest `deviceId` ONNX Runtime can take: it reads the number as a signed 32-bit integer. */
const MAX_DEVICE_ID = 2 ** 31 - 1;

/** The name a typed array was made with, such as "Uint8Array", read by the getter behind its `Symbol.toStringTag`,
 *  which also answers for typed arrays of other realms; undefined for anything that is not a typed array. */
const TYPED_ARRAY_NAME = Object.getOwnPropertyDescriptor(
  Object.getPrototypeOf(Uint8Array.prototype),
  Symbol.toStringTag,
)!.get as (this: unknown) => string | undefined;

/** Whether an AbortSignal has aborted, read by the getter behind its `aborted`, which throws for anything that is not
 *  an AbortSignal (and answers for AbortSignals of other realms). */
const SIGNAL_ABORTED = Object.getOwnPropertyDescriptor(AbortSignal.prototype, "aborted")!.get as (
  this: unknown,
) => boolean;

/** Returns the fields `keys` of `options`. Throws a TypeError with `message` when `options` is not an object. */
export function readFields<Key extends string>(
  options: unknown,
  keys: readonly Key[],
  message: string,
): Record<Key, unknown> {
  if (!isObject(options)) throw new TypeError(message);
  const fields = {} as Record<Key, unknown>;
  for (const key of keys) fields[key] = options[key];
  return fields;
}

/** Returns the options every mode shares, from fields already read: the model, the backends, whether they are verified,
 *  the signal and the progress callback, checked in that order.
 *  @param options.runtime where FlexGaze runs, which decides the device fields the backends take (`readBackends`). */
export function readCommonSettings(
  fields: Readonly<Record<"backends" | "model" | "verifyBackends" | "signal" | "onProgress", unknown>>,
  options: { runtime: "browser" | "node" },
): CommonSettings {
  const model = readPinnedFile(fields.model, "model");
  const backends = readBackends(fields.backends, options);
  const verifyBackends = readFlag(fields.verifyBackends, "verifyBackends");
  const signal = readSignal(fields.signal, "signal");
  const onProgress = readCallback<(progress: LoadProgress) => void>(fields.onProgress, "onProgress");
  return { backends, model, verifyBackends, signal, onProgress };
}

/** Returns a copy of a pinned file descriptor of kind "file", or a TypeError. */
export function readPinnedFile(value: unknown, what: string): PinnedFile {
  return readDescriptor(value, what, "file") as PinnedFile;
}

/** Returns a copy of a descriptor of either kind, "file" or "archive-member", or a TypeError. */
export function readFileDescriptor(value: unknown, what: string): PinnedFile | ArchivedFile {
  return readDescriptor(value, what, "either");
}

/** Returns a copy of ONNX Runtime session options, undefined when they are left out or null, or a TypeError unless they
 *  are an object. Plain objects and arrays are copied to any depth and everything else (a GPU device, a typed array, a
 *  function) is kept as it is; fields stay where they were given, so ONNX Runtime's own `extra` keeps its level. The
 *  package reads every output on the CPU, so options that would leave outputs elsewhere are a TypeError: a
 *  `preferredOutputLocation` other than "cpu" or "cpu-pinned" (for all outputs or for any one of them) and
 *  `enableGraphCapture`, at the top level or in `other`. */
export function readSessionOptions(value: unknown, what: string): OrtSessionOptions | undefined {
  if (value === undefined || value === null) return undefined;
  if (!isObject(value)) throw new TypeError(`${what} must be an object of ONNX Runtime session options`);
  const copy = copyPlainData(value, new Map()) as OrtSessionOptions;
  checkCpuOutputs(toCreateOptions(copy), what);
  return copy;
}

/** Returns a copy of `file` whose `url` is resolved against `base`, the URL of the place the file is named in; `file`
 *  itself when there is no base or the address cannot be resolved, which the download then refuses. */
export function resolveFile<File extends PinnedFile | ArchivedFile>(file: File, base: string | undefined): File {
  if (base === undefined) return file;
  let url: string;
  try {
    url = new URL(file.url, base).href;
  } catch {
    return file;
  }
  return { ...file, url };
}

/** Returns a copy of a spec whose file's `url` is resolved against `base` (`resolveFile`). Its `moduleUrl` is an
 *  absolute URL already. */
export function resolveSpecFile(spec: HeadDetectorSpec, base: string | undefined): HeadDetectorSpec {
  return { ...spec, file: spec.file === null ? null : resolveFile(spec.file, base) };
}

/** Returns a copy of a head detector spec: an absolute module URL, options that survive structuredClone (copied with
 *  it) and a file of a known kind or null. Throws a TypeError, saying `refusal` when the value is no spec at all. */
export function readDetectorSpec(
  value: unknown,
  refusal = "detector must be a HeadDetectorSpec or null",
): HeadDetectorSpec {
  if (!isModuleSpecLike(value)) throw new TypeError(refusal);
  const { moduleUrl, options } = readModuleSpec(value, "detector");
  const given = value.file;
  const file = given === null ? null : readDescriptor(given, "detector.file", "either");
  return { moduleUrl, options, file };
}

/** Returns the `fetch` option as read: null when left out (`globalThis.fetch` at each download), a function kept as it
 *  is when `acceptsFunction` allows one, or a copy of a FetchSpec; otherwise a TypeError, saying `functionRefusal` for
 *  a function where none is taken. */
export function readFetchChoice(
  value: unknown,
  options: { acceptsFunction: boolean; functionRefusal?: string },
): ServiceChoice<FetchFunction> {
  if (value === undefined) return null;
  if (typeof value === "function") {
    if (!options.acceptsFunction) throw new TypeError(options.functionRefusal ?? "fetch must be a FetchSpec");
    return { kind: "borrowed", service: value as FetchFunction };
  }
  if (!isModuleSpecLike(value)) {
    throw new TypeError(
      options.acceptsFunction
        ? "fetch must be a function, a FetchSpec { moduleUrl, options }, or left out"
        : "fetch must be a FetchSpec { moduleUrl, options } or left out",
    );
  }
  return { kind: "spec", spec: readModuleSpec(value, "fetch") };
}

/** Returns the `cache` option as read: null for none, a FileStore kept as it is when `acceptsStore` allows one, or a
 *  copy of a FileStoreSpec; otherwise a TypeError, saying `storeRefusal` for a FileStore where none is taken. */
export function readStoreChoice(
  value: unknown,
  options: { acceptsStore: boolean; storeRefusal?: string },
): ServiceChoice<FileStore> {
  if (value === undefined) throw new TypeError("cache is missing");
  if (value === null) return null;
  if (isFileStore(value)) {
    if (!options.acceptsStore) throw new TypeError(options.storeRefusal ?? "cache must be a FileStoreSpec or null");
    return { kind: "borrowed", service: value };
  }
  if (!isModuleSpecLike(value)) {
    throw new TypeError(
      options.acceptsStore
        ? "cache must be a FileStore, a FileStoreSpec { moduleUrl, options }, or null"
        : "cache must be a FileStoreSpec { moduleUrl, options } or null",
    );
  }
  return { kind: "spec", spec: readModuleSpec(value, "cache") };
}

/** Returns the detector of a run on the caller's thread: null, a started detector (any object or function of its shape,
 *  `isHeadDetector`) kept as it is with the backend it reports, or a copy of a spec; otherwise a TypeError. */
export function readDetectorChoice(value: unknown): DetectorChoice {
  if (value === undefined)
    throw new TypeError("detector must be given: a HeadDetectorSpec, a started HeadDetector, or null");
  if (value === null) return null;
  if (isHeadDetector(value)) return { kind: "started", detector: value, backend: reportedBackend(value) };
  return {
    kind: "spec",
    spec: readDetectorSpec(
      value,
      "detector must be a HeadDetectorSpec, a started HeadDetector { detect, close, warmUp? }, or null",
    ),
  };
}

/** Returns the runtime of a run on the caller's thread: null when it is left out (the entry imports ONNX Runtime
 *  itself), an ONNX Runtime namespace kept as it is, or a copy of a RuntimeSpec whose `wasm` address is resolved
 *  against `base` (`readRuntimeSpec`); otherwise a TypeError. */
export function readRuntimeChoice(value: unknown, base: string | undefined): RuntimeChoice {
  if (value === undefined) return null;
  if (isOrtNamespace(value)) return { kind: "namespace", ort: value as OrtNamespace };
  const refusal = "runtime must be an ONNX Runtime namespace, a RuntimeSpec { moduleUrl, wasm?, env? }, or left out";
  return { kind: "spec", spec: readRuntimeSpec(value, base, refusal) };
}

/** Returns a copy of a RuntimeSpec: an absolute module URL, a pinned file of kind "file" whose address is resolved
 *  against `base` (`resolveFile`) or null, and settings copied with structuredClone; otherwise a TypeError, saying
 *  `refusal` when the value is no RuntimeSpec at all. */
export function readRuntimeSpec(value: unknown, base: string | undefined, refusal: string): ReadRuntimeSpec {
  if (!isObject(value) || !("moduleUrl" in value)) throw new TypeError(refusal);
  const { moduleUrl, wasm, env } = value;
  checkAbsoluteUrl(moduleUrl, "runtime.moduleUrl");
  const file = wasm === undefined || wasm === null ? null : resolveFile(readPinnedFile(wasm, "runtime.wasm"), base);
  if (env !== undefined && !isObject(env)) throw new TypeError("runtime.env must be an object of settings");
  let settings: OrtEnvSettings;
  try {
    settings = structuredClone(env ?? {}) as OrtEnvSettings;
  } catch (error) {
    throw new TypeError("runtime.env cannot be copied with structuredClone", { cause: error });
  }
  return { moduleUrl, wasm: file, env: settings };
}

/** Returns the signal itself when it is an AbortSignal, or undefined; otherwise a TypeError. */
export function readSignal(value: unknown, what: string): AbortSignal | undefined {
  if (value === undefined) return undefined;
  try {
    SIGNAL_ABORTED.call(value);
  } catch {
    throw new TypeError(`${what} must be an AbortSignal`);
  }
  return value as AbortSignal;
}

/** Returns a yes-or-no option as read: false when it is left out, the boolean itself when it is one; otherwise a
 *  TypeError naming `what`. */
export function readFlag(value: unknown, what: string): boolean {
  if (value === undefined) return false;
  if (typeof value !== "boolean") throw new TypeError(`${what} must be true, false or left out`);
  return value;
}

/** Returns the callback, when it is a function or undefined; otherwise a TypeError. */
export function readCallback<F extends (...args: never[]) => unknown>(value: unknown, what: string): F | undefined {
  if (value !== undefined && typeof value !== "function") throw new TypeError(`${what} must be a function`);
  return value as F | undefined;
}

/** Returns the options of a FileDownloader: its fetch function. */
export function readFileDownloaderOptions(options: unknown): FileDownloaderOptions {
  if (options === undefined) return {};
  const { fetch } = readFields(options, ["fetch"], "a FileDownloader takes an options object or none");
  return { fetch: readCallback<FetchFunction>(fetch, "fetch") };
}

/** Returns the options of a download: its signal and progress callback. */
export function readDownloadOptions(options: unknown): DownloadOptions {
  if (options === undefined) return {};
  const { signal, onProgress } = readFields(
    options,
    ["signal", "onProgress"],
    "a download takes an options object or none",
  );
  return {
    signal: readSignal(signal, "signal"),
    onProgress: readCallback<(progress: ByteProgress) => void>(onProgress, "onProgress"),
  };
}

/** Returns whether a `deviceId` is taken with the execution provider `name`: false for those known to have no device
 *  numbers (UNNUMBERED_PROVIDERS), true for any other name. */
export function takesDeviceId(name: string): boolean {
  return !UNNUMBERED_PROVIDERS.has(name);
}

/** Returns whether `value` looks like a FileStore: an object whose `has`, `get`, `put` and `delete` are functions. */
export function isFileStore(value: unknown): value is FileStore {
  return isObject(value) && ["has", "get", "put", "delete"].every((name) => typeof value[name] === "function");
}

/** Returns whether `value` looks like an ONNX Runtime namespace. */
export function isOrtNamespace(value: unknown): boolean {
  if (!isObject(value)) return false;
  const session = value.InferenceSession as { create?: unknown } | null | undefined;
  return (
    (typeof session === "function" || isObject(session)) &&
    typeof session.create === "function" &&
    typeof value.Tensor === "function"
  );
}

/** Returns whether `value` has the shape of a started head detector: an object or a function with functions `detect`
 *  and `close`, and `warmUp` a function when present. The same check serves a detector a factory gives and one the
 *  caller hands over. */
export function isHeadDetector(value: unknown): value is HeadDetector {
  if (!isObjectOrFunction(value)) return false;
  const warmUp = value.warmUp;
  return (
    typeof value.detect === "function" &&
    typeof value.close === "function" &&
    (warmUp === undefined || typeof warmUp === "function")
  );
}

/** Returns whether `value` is a Uint8Array. */
export function isUint8Array(value: unknown): value is Uint8Array {
  return TYPED_ARRAY_NAME.call(value) === "Uint8Array";
}

/** Returns the backend a started detector reports: its `backend`, or "self" when it gives none. A `backend` that is
 *  neither a string nor left out is a TypeError. */
export function reportedBackend(detector: HeadDetector): string {
  const backend: unknown = detector.backend;
  if (backend === undefined || backend === null) return "self";
  if (typeof backend !== "string")
    throw new ShapeError(`a head detector's backend, when given, is a string, got ${describeValue(backend)}`);
  return backend;
}

/** Reads the options of one `estimate` call as it is made: the camera and boxes are copies, so changing the caller's
 *  objects afterward changes nothing. Without boxes a detector is needed. `returnBitmap` and `shrinkIfTooLarge` are
 *  true, false or left out. Throws a TypeError or RangeError for options that cannot work.
 *  @param settings.hasDetector whether a detector is there to find the heads of a call without boxes. */
export function readEstimateOptions(options: unknown, settings: { hasDetector: boolean }): ReadEstimate {
  const { hasDetector } = settings;
  const fields = readFields(
    options,
    ["camera", "boxes", "maxHeads", "returnBitmap", "shrinkIfTooLarge", "signal"],
    "estimate takes an options object with the camera",
  );
  const camera = readCamera(fields.camera);
  const boxes = readBoxes(fields.boxes);
  const maxHeads = readMaxHeads(fields.maxHeads);
  const returnBitmap = readFlag(fields.returnBitmap, "returnBitmap");
  const shrinkIfTooLarge = readFlag(fields.shrinkIfTooLarge, "shrinkIfTooLarge");
  const signal = readSignal(fields.signal, "signal");
  if (boxes === null && !hasDetector) throw new TypeError("without a detector, every estimate call must give boxes");
  return { accepted: { camera, boxes, maxHeads, returnBitmap, shrinkIfTooLarge }, signal };
}

/** Returns an RGBA Frame as read: a Frame of its own holding the caller's `data` view (not a copy of its bytes) and the
 *  size, or a TypeError or RangeError unless it holds exactly width x height x 4 bytes. `data` is a Uint8Array or a
 *  Uint8ClampedArray. */
export function readFrame(frame: unknown): Frame {
  if (!isObject(frame))
    throw new TypeError("an image must be a Frame { data: Uint8Array | Uint8ClampedArray, width, height }");
  const data = frame.data,
    width = frame.width,
    height = frame.height;
  if (!isByteArray(data)) {
    throw new TypeError("an image must be a Frame { data: Uint8Array | Uint8ClampedArray, width, height }");
  }
  if (!(isWholeNumber(width) && width > 0 && isWholeNumber(height) && height > 0)) {
    throw new RangeError(
      `a frame's width and height must be positive whole numbers, got ${describeValue(width)} x ${describeValue(height)}`,
    );
  }
  const length = data.length;
  if (length !== width * height * 4) {
    throw new RangeError(`a ${width} x ${height} RGBA frame holds ${width * height * 4} bytes, got ${length}`);
  }
  return { data, width, height };
}

/** Returns a camera as a Camera of its own, built from copies of the matrix and distortion coefficients read now, or a
 *  TypeError or RangeError (a RangeError for a focal length fx or fy that is not positive, for a number of distortion
 *  coefficients OpenCV does not use, and for a coefficient that is not a finite number). Changing the caller's camera
 *  later changes nothing. */
export function readCamera(camera: unknown): Camera {
  if (!isObject(camera)) throw new TypeError("camera is missing");
  const rows = camera.matrix,
    distortion = camera.distortion;
  const matrix: number[][] = [];
  if (Array.isArray(rows) && rows.length === 3) {
    for (let n = 0; n < 3; n++) {
      const row = readNumbers(rows[n], 3);
      if (row === null || !row.every(Number.isFinite)) break;
      matrix.push(row);
    }
  }
  if (matrix.length !== 3) throw new TypeError("camera.matrix must be a 3 x 3 array of finite numbers");
  const [[fx], [, fy]] = matrix;
  if (!(fx > 0 && fy > 0)) {
    throw new RangeError(
      `camera.matrix's focal lengths fx (matrix[0][0]) and fy (matrix[1][1]) must be positive, got ${fx} and ${fy}`,
    );
  }
  if (distortion === null || distortion === undefined) return new Camera(matrix, null);
  const length = isObject(distortion) ? distortion.length : undefined;
  if (typeof length !== "number") throw new TypeError("camera.distortion must be a list of lens coefficients or null");
  checkedDistortionLength(length);
  const coefficients: unknown[] = [];
  for (let n = 0; n < length; n++) coefficients.push((distortion as ArrayLike<unknown>)[n]);
  return new Camera(matrix, coefficients as number[]);
}

/** Returns head boxes as copies read now (null when left out), or a TypeError or RangeError. */
export function readBoxes(boxes: unknown): Box[] | null {
  if (boxes === undefined) return null;
  if (!Array.isArray(boxes)) throw new TypeError("boxes must be a list of [x0, y0, x1, y1] boxes");
  const checked: Box[] = [];
  const length = boxes.length;
  for (let n = 0; n < length; n++) {
    const given: unknown = boxes[n];
    const box = readNumbers(given, 4) as Box | null;
    if (box === null) throw new TypeError(`a head box is [x0, y0, x1, y1], got ${describeValue(given)}`);
    const [x0, y0, x1, y1] = box;
    if (!(box.every(Number.isFinite) && x1 > x0 && y1 > y0)) {
      throw new RangeError(`a head box needs finite corners and positive width and height, got ${describeValue(box)}`);
    }
    checked.push(box);
  }
  return checked;
}

/** Returns a copy of a head a detector found, holding plain numbers only: its `box`, a list of four numbers, and its
 *  `score`, a number other than NaN, which heads are ranked by; otherwise a TypeError. Nothing else the detector's
 *  objects carry is copied, so the copy survives `structuredClone`. */
export function readDetectedHead(head: unknown): DetectedHead {
  const box: unknown = isObjectOrFunction(head) ? head.box : undefined;
  const score: unknown = isObjectOrFunction(head) ? head.score : undefined;
  const corners = readNumbers(box, 4) as Box | null;
  if (corners === null || typeof score !== "number" || Number.isNaN(score)) {
    throw new TypeError(
      `a detected head is { box: [x0, y0, x1, y1], score }, all numbers and the score not NaN, got box ${describeValue(box)} and score ${describeValue(score)}`,
    );
  }
  return { box: corners, score };
}

function isObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

/** Returns a copy of a list of execution providers to try, each a name or a BackendSpec, as plain data that survives
 *  structuredClone: a name given alone becomes `{ name }`, and an object keeps the fields it gave. A name is a string
 *  of one or more characters. An object's own keys must be among `name`, `deviceId` and `powerPreference`. `deviceId`
 *  is a whole number from 0 to 2147483647 (the largest ONNX Runtime can take), taken in Node.js only and with an
 *  execution provider that numbers its devices only (`takesDeviceId`); `powerPreference` is "high-performance" or
 *  "low-power", taken in browsers only and with "webgpu" only. What breaks this is a TypeError, except a `deviceId`
 *  that is a number outside that range or not a whole one, which is a RangeError.
 *  @param options.runtime where FlexGaze runs. */
function readBackends(value: unknown, options: { runtime: "browser" | "node" }): BackendSpec[] {
  const length = Array.isArray(value) ? value.length : 0;
  if (length === 0) throw new TypeError("backends must be a list of one or more execution providers");
  const backends: BackendSpec[] = [];
  for (let n = 0; n < length; n++) backends.push(readBackend((value as unknown[])[n], `backends[${n}]`, options));
  return backends;
}

/** Returns a copy of a file descriptor of the kind asked for ("either" takes both), or a TypeError. */
function readDescriptor(value: unknown, what: string, kind: "file" | "either"): PinnedFile | ArchivedFile {
  const given = isObject(value) ? value.kind : undefined;
  const archived = given === "archive-member" && kind === "either";
  if (!(archived || given === "file")) {
    if (kind === "either")
      throw new TypeError(`${what} must be a pinned file descriptor of kind "file" or "archive-member"`);
    throw new TypeError(
      `${what} must be a pinned file descriptor of kind "file"${given === "archive-member" ? ", not an archive member" : ""}`,
    );
  }
  const { url, member, sha256, size, downloadSize } = value as Record<string, unknown>;
  if (archived) {
    if (
      typeof url !== "string" ||
      typeof member !== "string" ||
      typeof sha256 !== "string" ||
      !DIGEST.test(sha256) ||
      !isWholeNumber(size) ||
      !(typeof downloadSize === "number" && Number.isFinite(downloadSize) && downloadSize > 0)
    ) {
      throw new TypeError(
        `${what} must name a url, a member, a lowercase hex sha256, a size in bytes and a downloadSize`,
      );
    }
    return { kind: "archive-member", url, member, sha256, size, downloadSize };
  }
  if (typeof url !== "string" || typeof sha256 !== "string" || !DIGEST.test(sha256) || !isWholeNumber(size)) {
    throw new TypeError(`${what} must name a url, a lowercase hex sha256 and a size in bytes`);
  }
  if (downloadSize === undefined) return { kind: "file", url, sha256, size };
  if (!(typeof downloadSize === "number" && Number.isFinite(downloadSize) && downloadSize > 0)) {
    throw new TypeError(`${what}'s downloadSize, when given, must be a positive number of bytes`);
  }
  return { kind: "file", url, sha256, size, downloadSize };
}

/** Returns `value` with every plain object and array in it copied, to any depth; anything else as it is. A structure
 *  met twice (or within itself) is copied once, so the copy has the same shape. */
function copyPlainData(value: unknown, copies: Map<object, unknown>): unknown {
  if (!isObject(value) || !(Array.isArray(value) || isPlainObject(value))) return value;
  const known = copies.get(value);
  if (known !== undefined) return known;
  if (Array.isArray(value)) {
    const copy: unknown[] = [];
    copies.set(value, copy);
    const length = value.length;
    for (let n = 0; n < length; n++) copy.push(copyPlainData(value[n], copies));
    return copy;
  }
  const copy: Record<string, unknown> = {};
  copies.set(value, copy);
  for (const key of Object.keys(value)) {
    Object.defineProperty(copy, key, {
      value: copyPlainData(value[key], copies),
      enumerable: true,
      writable: true,
      configurable: true,
    });
  }
  return copy;
}

/** Throws a TypeError when the options handed to `InferenceSession.create` would leave outputs where the CPU cannot
 *  read them: a `preferredOutputLocation` other than "cpu" or "cpu-pinned" (pinned host memory, which the CPU reads),
 *  as one location or for any output by name, or a graph capture, which ONNX Runtime runs only with outputs on the GPU
 *  (and on the GPU by default). */
function checkCpuOutputs(options: Record<string, unknown>, what: string): void {
  const capture = options.enableGraphCapture;
  if (capture !== undefined && capture !== false) {
    throw new TypeError(
      `${what}: enableGraphCapture keeps outputs on the GPU, and FlexGaze reads every output on the CPU`,
    );
  }
  const location = options.preferredOutputLocation;
  if (location === undefined || isCpuLocation(location)) return;
  const named: [string, unknown][] | null =
    isObject(location) && !Array.isArray(location) ? Object.entries(location) : null;
  const elsewhere =
    named === null ? [["", location] as [string, unknown]] : named.filter(([, place]) => !isCpuLocation(place));
  if (elsewhere.length === 0) return;
  const [name, place] = elsewhere[0];
  throw new TypeError(
    `${what}: preferredOutputLocation ${name ? `of ${name} ` : ""}is ${describeValue(place)}; FlexGaze reads every output on the CPU and supports only "cpu" and "cpu-pinned"`,
  );
}

/** Returns whether `value` is an object with a `moduleUrl`, as every module spec is. */
function isModuleSpecLike(value: unknown): value is Record<string, unknown> {
  return isObject(value) && "moduleUrl" in value;
}

/** Returns a copy of a module spec named `what`: an absolute module URL and options that survive structuredClone,
 *  copied with it, or a TypeError. */
function readModuleSpec(value: unknown, what: string): ModuleSpec {
  if (!isModuleSpecLike(value)) throw new TypeError(`${what} must be a module spec { moduleUrl, options }`);
  const moduleUrl = value.moduleUrl;
  if (!isPackageModule(moduleUrl)) checkAbsoluteUrl(moduleUrl, `${what}.moduleUrl`);
  if (!("options" in value)) throw new TypeError(`${what}.options is missing`);
  let copy: unknown;
  try {
    copy = structuredClone(value.options);
  } catch (error) {
    throw new TypeError(`${what}.options cannot be copied with structuredClone`, { cause: error });
  }
  return { moduleUrl, options: copy };
}

/** Throws a TypeError unless `value` is an absolute URL. */
function checkAbsoluteUrl(value: unknown, what: string): asserts value is string {
  let absolute = false;
  if (typeof value === "string") {
    try {
      new URL(value);
      absolute = true;
    } catch {
      absolute = false;
    }
  }
  if (!absolute) throw new TypeError(`${what} must be an absolute URL, got ${describeValue(value)}`);
}

/** Returns whether `value` is an object or a function, whose properties can be read. */
function isObjectOrFunction(value: unknown): value is Record<string, unknown> {
  return (typeof value === "object" && value !== null) || typeof value === "function";
}

/** Returns a `maxHeads` (Infinity when left out), or a TypeError or RangeError. */
function readMaxHeads(maxHeads: unknown): number {
  if (maxHeads === undefined) return Infinity;
  if (typeof maxHeads !== "number") throw new TypeError("maxHeads must be a number");
  if (!(maxHeads === Infinity || isWholeNumber(maxHeads)))
    throw new RangeError(`maxHeads must be a whole number of zero or more, or Infinity, got ${maxHeads}`);
  return maxHeads;
}

/** Returns whether `value` is a Uint8Array or a Uint8ClampedArray. */
function isByteArray(value: unknown): value is Uint8Array | Uint8ClampedArray {
  const name = TYPED_ARRAY_NAME.call(value);
  return name === "Uint8Array" || name === "Uint8ClampedArray";
}

function isWholeNumber(value: unknown): value is number {
  return typeof value === "number" && Number.isSafeInteger(value) && value >= 0;
}

/** Returns the numbers of an array of `length` numbers, read index by index (a hole is not a number), or null when it
 *  is not one. */
function readNumbers(value: unknown, length: number): number[] | null {
  if (!Array.isArray(value) || value.length !== length) return null;
  const read: number[] = [];
  for (let n = 0; n < length; n++) {
    const v: unknown = value[n];
    if (typeof v !== "number") return null;
    read.push(v);
  }
  return read;
}

/** Returns one backend of the list as read (`readBackends`): `{ name }` for a name, or a copy of the fields an object
 *  gave; `what` names it in a refusal. */
function readBackend(value: unknown, what: string, options: { runtime: "browser" | "node" }): BackendSpec {
  const { runtime } = options;
  if (typeof value === "string") {
    if (value === "") throw new TypeError(`${what} is an empty execution provider name`);
    return { name: value };
  }
  if (!isObject(value) || Array.isArray(value))
    throw new TypeError(
      `${what} must be an execution provider name or { name, deviceId?, powerPreference? }, got ${describeValue(value)}`,
    );
  const unknownKeys = Reflect.ownKeys(value).filter((key) => !BACKEND_FIELDS.has(key));
  if (unknownKeys.length > 0)
    throw new TypeError(
      `${what} has ${unknownKeys.map((key) => (typeof key === "symbol" ? String(key) : JSON.stringify(key))).join(", ")}; a backend takes only name, deviceId and powerPreference`,
    );
  const { name, deviceId, powerPreference } = value;
  if (typeof name !== "string" || name === "")
    throw new TypeError(`${what}.name must be an execution provider name, got ${describeValue(name)}`);
  const backend: { name: string; deviceId?: number; powerPreference?: PowerPreference } = { name };
  if (deviceId !== undefined) {
    if (runtime === "browser") throw new TypeError(`${what}.deviceId is not supported in a browser`);
    if (!takesDeviceId(name))
      throw new TypeError(
        `${what}.deviceId is not supported with ${JSON.stringify(name)}, which has no device numbers`,
      );
    if (typeof deviceId !== "number")
      throw new TypeError(`${what}.deviceId must be a number, got ${describeValue(deviceId)}`);
    if (!(isWholeNumber(deviceId) && deviceId <= MAX_DEVICE_ID))
      throw new RangeError(`${what}.deviceId must be a whole number from 0 to ${MAX_DEVICE_ID}, got ${deviceId}`);
    backend.deviceId = deviceId + 0;
  }
  if (powerPreference !== undefined) {
    if (runtime === "node") throw new TypeError(`${what}.powerPreference is not supported in Node.js`);
    if (powerPreference !== "high-performance" && powerPreference !== "low-power")
      throw new TypeError(
        `${what}.powerPreference must be "high-performance" or "low-power", got ${describeValue(powerPreference)}`,
      );
    if (name !== "webgpu") throw new TypeError(`${what}.powerPreference is not supported with ${JSON.stringify(name)}`);
    backend.powerPreference = powerPreference;
  }
  return backend;
}

/** Returns whether an object is a plain one, made by a literal or with a null prototype rather than by a class. Another
 *  realm's Object.prototype is told by having no prototype and an own `constructor` named "Object" whose `prototype` it
 *  is. */
function isPlainObject(value: object): boolean {
  const prototype: object | null = Object.getPrototypeOf(value);
  if (prototype === null || prototype === Object.prototype) return true;
  if (Object.getPrototypeOf(prototype) !== null) return false;
  const constructor: unknown = Object.getOwnPropertyDescriptor(prototype, "constructor")?.value;
  return typeof constructor === "function" && constructor.name === "Object" && constructor.prototype === prototype;
}

/** Returns whether an output location is memory the CPU reads: "cpu" or "cpu-pinned". */
function isCpuLocation(place: unknown): boolean {
  return place === "cpu" || place === "cpu-pinned";
}
