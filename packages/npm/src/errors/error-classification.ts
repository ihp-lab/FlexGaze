// Turning what went wrong into the FlexGaze error classes, and carrying them across a worker boundary. Both modes
// classify with these same functions, whatever value was thrown. A worker sends `{ code, stage, item, message, cause }`
// with an error-like cause reduced to its name and message; the caller's thread rebuilds the class of the code and a
// cause with the original name and message.
//
// A failure is classified by the step that was under way: `failure` builds a new error for that step from whatever it
// is given (a FlexGazeError a service, a detector or a runtime threw included, which becomes the cause), and
// `packageFailure` passes on as it is an error the package built for an earlier step of its own. The package's refusals
// of what a module, a factory or a download gave (ShapeError, DownloadError, DownloadShapeError) are load failures
// whatever their messages say.
//
// Running out of memory is told by the shape of the error alone, never by the words of a message: the package's own
// AllocationError, WebGPU's GPUOutOfMemoryError, a JavaScript engine's RangeError for a buffer it cannot allocate or a
// WebAssembly memory that cannot grow, and ONNX Runtime's error for an allocation that failed. ONNX Runtime's error
// counts only when the package's own call into ONNX Runtime threw it (`callRuntime`, `callRuntimeSync`) after the mark
// the classification is given (`runtimeAllocationFailureMark`), so the same words from a detector of another module, or
// an error caught earlier and thrown again, do not count.

import { FlexGazeError, GpuLostError, ModelLoadError, OutOfMemoryError, errorClassOf } from "./errors.js";
import type { ErrorCode, ErrorStage, LoadItem } from "./errors.js";

/** A FlexGaze error as it crosses a worker boundary. */
export interface WireError {
  code: ErrorCode;
  stage: ErrorStage;
  item: LoadItem | null;
  message: string;
  /** The error's cause, or null when it has none. */
  cause: WireCause | null;
}

/** A cause as it crosses a worker boundary: any value as its name and message, or a cause that is null itself. */
type WireCause = { kind: "error"; name: string; message: string } | { kind: "null" };

/** The messages of the RangeError a JavaScript engine throws when an ArrayBuffer cannot be allocated or a
 *  WebAssembly.Memory cannot grow, matched whole. */
const ENGINE_ALLOCATION_FAILURES: ReadonlySet<string> = new Set([
  "Array buffer allocation failed",
  "WebAssembly.Memory.grow(): Unable to grow instance memory",
  "WebAssembly.Memory.grow(): Maximum memory size exceeded",
  "Out of memory",
  "WebAssembly.Memory.grow would exceed the memory's declared maximum size",
  "WebAssembly.Memory.grow expects the grown size to be a valid page count",
  "failed to grow memory",
]);

/** The statuses ONNX Runtime gives for an allocation that failed, matched whole: the C++ allocation failure, and its
 *  memory arena's failure, which leads with the source location it was raised at. */
const RUNTIME_ALLOCATION_STATUSES: readonly RegExp[] = [
  /^std::bad_alloc$/,
  /^bad allocation$/,
  /^[^\n]*:\d+ onnxruntime::BFCArena::AllocateRawInternal Failed to allocate memory for requested buffer of size \d+$/,
];

/** The WebAssembly build's refusal to allocate the buffer a model's bytes are copied into, matched whole. */
const RUNTIME_MODEL_BUFFER = /^Can't create a session\. failed to allocate a buffer of size \d+\.$/;

/** For each error noted where ONNX Runtime was called that is one of its allocation failures, the number of its latest
 *  note. */
const RUNTIME_ALLOCATION_FAILURES = new WeakMap<object, number>();

/** How many allocation failures of ONNX Runtime the package has noted on this thread; each note's number is the count
 *  once it is made, as the error is caught. */
let runtimeAllocationFailuresNoted = 0;

/** How ONNX Runtime's bindings wrap a status in an Error's message, outermost first, each capturing the status it
 *  wraps. */
const RUNTIME_STATUS_WRAPPERS: readonly RegExp[] = [
  /^[^\n]*? ERROR_CODE: -?\d+, ERROR_MESSAGE: ([\s\S]*)$/,
  /^Non-zero status code returned while running \S+ node\. Name:'[^\n]*?' Status Message: ([\s\S]*)$/,
  /^Exception during initialization: ([\s\S]*)$/,
];

/** What the package refuses, by its shape, in what a module, a factory or a model's run gave it: a default export, a
 *  service or a detector without the members it needs, or outputs not of the type and dimensions the package reads. A
 *  TypeError, and never taken to say that memory ran out, whatever its message holds (such as a module URL). */
export class ShapeError extends TypeError {}

/** What the package refuses in a download it checked: an HTTP status that is not OK, a response without a body, a body
 *  longer or shorter than the file, a digest that differs, an archive that is damaged or lacks the member. Never taken
 *  to say that memory ran out, whatever its message holds (such as the file's URL). */
export class DownloadError extends Error {}

/** What the package refuses, by its shape, in what a fetch answered: a response or a body chunk without the shape it
 *  reads. A TypeError, and never taken to say that memory ran out, whatever its message holds (such as the file's
 *  URL). */
export class DownloadShapeError extends TypeError {}

/** An allocation the package makes itself that failed: always taken to say that memory ran out, whatever the engine's
 *  own error said (an engine may word a buffer it cannot allocate as an invalid length). A RangeError, with the
 *  engine's error as its cause. */
export class AllocationError extends RangeError {}

/** An image the browser cannot read, larger than it can read: a RangeError named "ImageTooLargeError" whose message
 *  names its size. A call fails with it as it is, in every mode; the pipeline rebuilds it on the caller's thread with
 *  the same name and message. */
export class ImageTooLargeError extends RangeError {
  constructor(message: string) {
    super(message);
    this.name = "ImageTooLargeError";
  }
}

/** Returns a new FlexGaze error for a failure while downloading, starting or running, with `cause` as its cause: out of
 *  memory at any stage, a lost GPU while running, otherwise a load failure or a plain failure. `cause` may be a
 *  FlexGazeError of another step (one a service threw): it is wrapped like any other value.
 *  @param options.memory whether memory ran out, when the caller knows better than `cause` says (one of several
 *    backends tried ran out); otherwise `cause` decides, as `isAllocationFailure` does.
 *  @param options.since the mark taken before the failed call started (`runtimeAllocationFailureMark`), when the call
 *    ran ONNX Runtime; as for `isAllocationFailure`. */
export function failure(
  stage: ErrorStage,
  item: LoadItem | null,
  cause: unknown,
  options: { memory?: boolean; since?: number } = {},
): FlexGazeError {
  const { memory, since } = options;
  const errorOptions = { stage, item, cause };
  const message = messageOf(cause);
  if (memory ?? isAllocationFailure(cause, { since })) return new OutOfMemoryError(message, errorOptions);
  if (stage === "download" || stage === "start") return new ModelLoadError(message, errorOptions);
  if (stage === "inference" && deviceLost(cause)) return new GpuLostError(message, errorOptions);
  return new FlexGazeError(message, errorOptions);
}

/** Returns `error` itself when it is a FlexGazeError, otherwise `failure(stage, item, error)`. For errors that come out
 *  of the package's own steps, each of which has already classified what a service, a detector or a runtime threw. */
export function packageFailure(stage: ErrorStage, item: LoadItem | null, error: unknown): FlexGazeError {
  return error instanceof FlexGazeError ? error : failure(stage, item, error);
}

/** Returns whether an error is the shape of an allocation that failed: an AllocationError, a GPUOutOfMemoryError, an
 *  engine's RangeError for an ArrayBuffer it cannot allocate or a WebAssembly.Memory that cannot grow, with exactly the
 *  engine's message, or ONNX Runtime's error for an allocation status noted where ONNX Runtime was called
 *  (`callRuntime`, `callRuntimeSync`) after `options.since`. No other wording of a message counts, whatever it holds.
 *  @param options.since the mark taken before the classified call started (`runtimeAllocationFailureMark`); without it,
 *    no error noted where ONNX Runtime was called counts. */
export function isAllocationFailure(error: unknown, options: { since?: number } = {}): boolean {
  const { since } = options;
  if (error instanceof AllocationError) return true;
  const outOfMemoryClass = gpuOutOfMemory();
  if (outOfMemoryClass !== undefined && error instanceof outOfMemoryClass) return true;
  if (!isErrorObject(error)) return false;
  const noted = RUNTIME_ALLOCATION_FAILURES.get(error);
  if (noted !== undefined && since !== undefined && noted > since) return true;
  const message = property(error, "message");
  return typeof message === "string" && nameOf(error) === "RangeError" && ENGINE_ALLOCATION_FAILURES.has(message);
}

/** Returns the mark of the allocation failures of ONNX Runtime noted so far on this thread, taken before a package call
 *  starts and handed to its classification as `since`: an error noted where ONNX Runtime was called counts as an
 *  allocation failure only when it was noted after the mark, that is, caught from ONNX Runtime while the classified
 *  call was under way. */
export function runtimeAllocationFailureMark(): number {
  return runtimeAllocationFailuresNoted;
}

/** Returns what `call` gives, or what it throws or rejects with, which is noted as an allocation failure of ONNX
 *  Runtime, numbered as it is caught, when it is the error ONNX Runtime's bindings build from an allocation status. For
 *  the package's own calls into ONNX Runtime only; nothing else is called in it. */
export async function callRuntime<T>(call: () => T | PromiseLike<T>): Promise<T> {
  try {
    return await call();
  } catch (error) {
    noteRuntimeFailure(error);
    throw error;
  }
}

/** Does what `callRuntime` does for a synchronous call into ONNX Runtime, such as constructing a Tensor: returns what
 *  `call` returns, or rethrows what it throws, noted the same way. */
export function callRuntimeSync<T>(call: () => T): T {
  try {
    return call();
  } catch (error) {
    noteRuntimeFailure(error);
    throw error;
  }
}

/** Returns a new Uint8Array of `length` bytes; an AllocationError naming `what` when it cannot be allocated.
 *  @param what what the bytes are for, such as a file's URL. */
export function allocateBytes(length: number, what: string): Uint8Array {
  try {
    return new Uint8Array(length);
  } catch (error) {
    if (nameOf(error) !== "RangeError") throw error;
    throw new AllocationError(`could not allocate ${length} bytes for ${what}`, { cause: error });
  }
}

/** Returns the message of any thrown value: its `message` when it has one, otherwise the value as a string. */
export function messageOf(error: unknown): string {
  const message = property(error, "message");
  return describeValue(message ?? error);
}

/** Returns the name of any thrown value: an error's name, or the `name` string of a plain object (the empty string
 *  included), otherwise "Error". */
export function nameOf(error: unknown): string {
  const name = property(error, "name");
  return typeof name === "string" ? name : "Error";
}

/** Returns `value` as a string, never throwing: a value whose conversion throws (an object without a prototype, a
 *  throwing toString or Symbol.toPrimitive) is described by its type instead. */
export function describeValue(value: unknown): string {
  try {
    return String(value);
  } catch {
    try {
      return Object.prototype.toString.call(value);
    } catch {
      return `[${typeof value}]`;
    }
  }
}

/** Returns the structured-cloneable form of a FlexGaze error: a field that is not of its kind crosses as the fallback
 *  (code "failed", `options.stage`, item null, the message `describeValue` gives).
 *  @param options.stage the stage of the step that failed, for an error without a stage of its own. */
export function toWire(error: FlexGazeError, options: { stage: ErrorStage }): WireError {
  const { code, stage, item, message, cause } = error as unknown as Record<string, unknown>;
  return {
    code: typeof code === "string" ? (code as ErrorCode) : "failed",
    stage: typeof stage === "string" ? (stage as ErrorStage) : options.stage,
    item: item === "runtime" || item === "detector" || item === "model" ? item : null,
    message: typeof message === "string" ? message : describeValue(error),
    cause: wireCause(cause),
  };
}

/** Returns the FlexGaze error a worker sent, rebuilt as the class of its code with its cause. */
export function fromWire(wire: WireError): FlexGazeError {
  const Class = errorClassOf(wire.code);
  const options = { stage: wire.stage, item: wire.item };
  const cause = wire.cause;
  if (cause === null) return new Class(wire.message, options);
  if (cause.kind === "null") return new Class(wire.message, { ...options, cause: null });
  return new Class(wire.message, { ...options, cause: Object.assign(new Error(cause.message), { name: cause.name }) });
}

/** Returns the rejection of a call on a closed object: a DOMException named "InvalidStateError". */
export function closedError(what: string): DOMException {
  return new DOMException(`This ${what} is closed.`, "InvalidStateError");
}

/** Returns the rejection of a call `close` cleared away or stopped: a DOMException named "AbortError". */
export function clearedError(what: string): DOMException {
  return new DOMException(`The ${what} was closed before this call finished.`, "AbortError");
}

/** Returns whether an error says that the GPU device was lost, for a reason other than memory. */
function deviceLost(error: unknown): boolean {
  return !isAllocationFailure(error) && /device (was |is )?(lost|destroyed)|lost device/i.test(nameAndMessage(error));
}

/** Returns the `GPUOutOfMemoryError` constructor where WebGPU exists. */
function gpuOutOfMemory(): (abstract new (...args: never[]) => unknown) | undefined {
  const value: unknown = (globalThis as { GPUOutOfMemoryError?: unknown }).GPUOutOfMemoryError;
  return typeof value === "function" ? (value as abstract new (...args: never[]) => unknown) : undefined;
}

/** Returns whether `value` is an Error object: what `Error.isError` tells where the engine has it, and elsewhere an
 *  object without a `Symbol.toStringTag` that `Object.prototype.toString` gives as "[object Error]", which holds for
 *  Errors made in other realms too. An object that only has an error's name and message is none. */
function isErrorObject(value: unknown): value is Error {
  const isError: unknown = (Error as { isError?: unknown }).isError;
  if (typeof isError === "function") return (isError as (value: unknown) => boolean)(value);
  return (
    typeof value === "object" &&
    value !== null &&
    !(Symbol.toStringTag in value) &&
    Object.prototype.toString.call(value) === "[object Error]"
  );
}

/** Returns the property `key` of `value` when it is an object, or undefined. */
function property(value: unknown, key: "name" | "message"): unknown {
  if ((typeof value !== "object" && typeof value !== "function") || value === null) return undefined;
  return (value as Record<string, unknown>)[key];
}

/** Notes what a call into ONNX Runtime threw, as it is caught: as an allocation failure numbered now when it is ONNX
 *  Runtime's error for one, otherwise as none. */
function noteRuntimeFailure(error: unknown): void {
  if (!isErrorObject(error)) return;
  const message = property(error, "message");
  if (typeof message === "string" && runtimeAllocationFailed(message))
    RUNTIME_ALLOCATION_FAILURES.set(error, ++runtimeAllocationFailuresNoted);
  else RUNTIME_ALLOCATION_FAILURES.delete(error);
}

/** Returns an error's cause as it crosses a worker boundary, or null when it has none. */
function wireCause(cause: unknown): WireCause | null {
  if (cause === undefined) return null;
  return cause === null ? { kind: "null" } : { kind: "error", name: nameOf(cause), message: messageOf(cause) };
}

/** Returns an error's name and message in one string, for matching. */
function nameAndMessage(error: unknown): string {
  return `${describeValue(property(error, "name"))} ${messageOf(error)}`;
}

/** Returns whether `message` is ONNX Runtime's error for an allocation that failed: the WebAssembly build's refusal of
 *  a model's buffer, or a status, unwrapped from each of the bindings' wrappers it is in, that is an allocation
 *  status. */
function runtimeAllocationFailed(message: string): boolean {
  if (RUNTIME_MODEL_BUFFER.test(message)) return true;
  let status = message;
  for (const wrapper of RUNTIME_STATUS_WRAPPERS) {
    const wrapped = wrapper.exec(status);
    if (wrapped !== null) status = wrapped[1];
  }
  status = status.trimEnd();
  return RUNTIME_ALLOCATION_STATUSES.some((form) => form.test(status));
}
