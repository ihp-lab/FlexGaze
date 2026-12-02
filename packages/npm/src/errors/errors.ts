// The errors FlexGaze rejects with. A canceled call rejects with its signal's reason instead (an AbortError
// DOMException unless the signal says otherwise, such as a TimeoutError); a call on a closed instance rejects with a
// DOMException named "InvalidStateError"; options or inputs that cannot work reject with a TypeError or a RangeError.
// Errors from a pipeline worker are rebuilt on the caller's side from their `code`, so `instanceof` holds for them too.
//
// Each class names its code in a static `code`; the base constructor reads it from `new.target` and takes the error's
// `name` from an explicit table, so names survive minification.

/** What was being done: downloading a file, starting a model, running a frame, a pipeline worker stopping without a
 *  word, or this environment being unable to run the pipeline. */
export type ErrorStage = "download" | "start" | "inference" | "crash" | "environment";

/** The file or model concerned. */
export type LoadItem = "runtime" | "detector" | "model";

/** Stable codes, one per error class. */
export type ErrorCode =
  "failed" | "model-load" | "out-of-memory" | "gpu-lost" | "worker-crash" | "unsupported-environment" | "busy";

/** Options of a FlexGaze error. */
export interface FlexGazeErrorOptions {
  stage: ErrorStage;
  item?: LoadItem | null;
  cause?: unknown;
}

/** The `name` of each code's class. */
const NAMES = {
  failed: "FlexGazeError",
  "model-load": "ModelLoadError",
  "out-of-memory": "OutOfMemoryError",
  "gpu-lost": "GpuLostError",
  "worker-crash": "WorkerCrashError",
  "unsupported-environment": "UnsupportedEnvironmentError",
  busy: "BusyError",
} as const satisfies Record<ErrorCode, string>;

/** A FlexGaze failure of no more specific kind (code "failed"); the base class of the others. `cause` holds the
 *  underlying error, as an Error with its name and message when it came from a worker: what a service, a detector or
 *  the runtime threw, also when that is a FlexGazeError of its own. */
export class FlexGazeError extends Error {
  /** The code of this class's errors. */
  static readonly code: ErrorCode = "failed";

  readonly code: ErrorCode;
  readonly stage: ErrorStage;
  /** The file or model concerned, or null. */
  readonly item: LoadItem | null;

  constructor(message: string, options: FlexGazeErrorOptions) {
    super(message, options.cause === undefined ? undefined : { cause: options.cause });
    this.code = new.target.code;
    this.name = NAMES[this.code];
    this.stage = options.stage;
    this.item = options.item ?? null;
  }
}

/** A file could not be downloaded or checked, or a model could not be started on any backend (code "model-load"). */
export class ModelLoadError extends FlexGazeError {
  static override readonly code = "model-load";
}

/** Memory ran out (WebAssembly or ONNX Runtime allocation, or WebGPU out of memory), at any stage (code
 *  "out-of-memory"). */
export class OutOfMemoryError extends FlexGazeError {
  static override readonly code = "out-of-memory";
}

/** The GPU device was lost (driver reset, GPU switch, sleep) for a reason other than memory (code "gpu-lost"). */
export class GpuLostError extends FlexGazeError {
  static override readonly code = "gpu-lost";
}

/** A pipeline worker stopped without a word, as when the browser ends it for want of memory, or the running pipeline
 *  cannot go on after a worker's uncaught error or a message that could not be read (code "worker-crash"). `item` is
 *  what was starting in the worker, or null when it was running frames. Once running, every call in flight rejects with
 *  it, `onCrash` is told once, and every later call rejects with it. */
export class WorkerCrashError extends FlexGazeError {
  static override readonly code = "worker-crash";
}

/** This environment cannot run the pipeline: no module workers, no Web Locks, or a worker failed before its script ran
 *  (code "unsupported-environment"); `pipeline: false` runs on the caller's thread instead. */
export class UnsupportedEnvironmentError extends FlexGazeError {
  static override readonly code = "unsupported-environment";
}

/** `estimate` was called while as many calls as `maxInFlight` were in flight; the image was not taken (code "busy"). */
export class BusyError extends FlexGazeError {
  static override readonly code = "busy";
}

/** Each code's class, built from the classes' own static codes. */
const CLASSES: ReadonlyMap<ErrorCode, typeof FlexGazeError> = new Map(
  [
    FlexGazeError,
    ModelLoadError,
    OutOfMemoryError,
    GpuLostError,
    WorkerCrashError,
    UnsupportedEnvironmentError,
    BusyError,
  ].map((Class): [ErrorCode, typeof FlexGazeError] => [Class.code, Class]),
);

/** Returns the class of a code, or FlexGazeError for a code it does not know. */
export function errorClassOf(code: unknown): typeof FlexGazeError {
  return CLASSES.get(code as ErrorCode) ?? FlexGazeError;
}
