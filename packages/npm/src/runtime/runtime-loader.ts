// The ONNX Runtime FlexGaze imports itself, in every mode: from the module a RuntimeSpec names, or the runtime an entry
// imports when the caller gives none (an onnxruntime-web entry in browsers, onnxruntime-node in Node.js). A module
// address is imported as it is, which bundlers leave to the browser; a runtime that cannot be imported, or a module
// that is not an ONNX Runtime, fails loading with a ModelLoadError for the runtime.

import type { PinnedFile } from "../contracts/types.js";
import { isOrtNamespace } from "../core/inputs.js";
import { ShapeError, failure } from "../errors/error-classification.js";
import { ModelLoadError } from "../errors/errors.js";
import type { OrtEnvSettings, OrtNamespace } from "./ort.js";

/** A RuntimeSpec as FlexGaze read it: the module's absolute URL, the binary to hand it (its address resolved) or null,
 *  and a copy of the settings. */
export interface ReadRuntimeSpec {
  readonly moduleUrl: string;
  readonly wasm: PinnedFile | null;
  readonly env: OrtEnvSettings;
}

/** Returns the runtime at `spec.moduleUrl`, with the settings `spec.env` merged into its `env` and then the checked
 *  WebAssembly binary `wasm` set as `env.wasm.wasmBinary` (or none, and the runtime fetches its own): the checked
 *  binary is set last, so a `wasmBinary` in `spec.env` never replaces it. Rejects with a ModelLoadError for the
 *  runtime, or with the signal's reason when it aborted while the module was imported, before anything is merged or
 *  set: the runtime's `env` is then left as it is.
 *  @param options.signal the load's signal. */
export async function importRuntimeModule(
  spec: ReadRuntimeSpec,
  wasm: Uint8Array | null,
  options: { signal: AbortSignal },
): Promise<OrtNamespace> {
  let loaded: unknown;
  try {
    loaded = await import(/* webpackIgnore: true */ spec.moduleUrl);
  } catch (error) {
    throw runtimeImportFailure(spec.moduleUrl, error);
  }
  options.signal.throwIfAborted();
  const ort = checkedRuntime(loaded, spec.moduleUrl);
  try {
    mergeSettings(ort.env, spec.env);
    if (wasm !== null) {
      if (!isObject(ort.env.wasm)) ort.env.wasm = {};
      (ort.env.wasm as Record<string, unknown>).wasmBinary = exactBuffer(wasm);
    }
  } catch (error) {
    throw failure("start", "runtime", error);
  }
  return ort;
}

/** Returns the failure of a load whose ONNX Runtime could not be imported from `from`, a package name or a module's
 *  URL. */
export function runtimeImportFailure(from: string, error: unknown): ModelLoadError {
  return new ModelLoadError(`ONNX Runtime could not be imported from "${from}"`, {
    stage: "start",
    item: "runtime",
    cause: error,
  });
}

/** Returns the namespace of a module imported from `from`, when it is an ONNX Runtime; otherwise a ModelLoadError for
 *  the runtime. */
export function checkedRuntime(loaded: unknown, from: string): OrtNamespace & { env: Record<string, unknown> } {
  if (!(isOrtNamespace(loaded) && isObject(loaded) && isObject(loaded.env))) {
    throw failure("start", "runtime", new ShapeError(`${from} is not an ONNX Runtime module`));
  }
  return loaded as unknown as OrtNamespace & { env: Record<string, unknown> };
}

/** Merges `from` into `into` key by key: a plain object merges into an object held in a data property of `into`'s own,
 *  anything else is assigned (through a setter the runtime defines, where it has one). A key that names no own data
 *  property of `into` is never merged into what it reads (an inherited object, such as `__proto__`'s, or what a getter
 *  gives), and `__proto__` becomes an own field. */
function mergeSettings(into: Record<string, unknown>, from: OrtEnvSettings): void {
  for (const [key, value] of Object.entries(from)) {
    const descriptor = Object.getOwnPropertyDescriptor(into, key);
    const present: unknown = descriptor !== undefined && "value" in descriptor ? descriptor.value : undefined;
    if (isSameRealmPlainObject(value) && isObject(present)) mergeSettings(present, value);
    else if (key === "__proto__")
      Object.defineProperty(into, key, { value, enumerable: true, writable: true, configurable: true });
    else into[key] = value;
  }
}

function isObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

/** Returns an ArrayBuffer holding exactly the bytes of `bytes`: its own buffer when the view covers all of it,
 *  otherwise a buffer of its own holding a copy of just the bytes it views (a Node.js Buffer's `slice` views the same
 *  memory, so the copy is made without it). */
function exactBuffer(bytes: Uint8Array): ArrayBuffer {
  const buffer = bytes.buffer;
  if (buffer instanceof ArrayBuffer && bytes.byteOffset === 0 && bytes.byteLength === buffer.byteLength) return buffer;
  return new Uint8Array(bytes).buffer;
}

function isSameRealmPlainObject(value: unknown): value is Record<string, unknown> {
  if (!isObject(value)) return false;
  const prototype: unknown = Object.getPrototypeOf(value);
  return prototype === Object.prototype || prototype === null;
}
