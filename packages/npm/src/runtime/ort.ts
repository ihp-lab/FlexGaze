// The parts of ONNX Runtime that the package uses, described by shape, and where FlexGaze gets the runtime it runs on.
// Left out, FlexGaze imports ONNX Runtime itself: onnxruntime-node in Node.js, and in a browser onnxruntime-web's
// WebGPU entry where the browser offers a WebGPU adapter, its WebAssembly entry otherwise. A RuntimeSpec names the
// module FlexGaze imports instead, with settings for it. A namespace the caller imported is used as it is, and its
// `env` is never written to.

import type { PinnedFile } from "../contracts/types.js";

/** An ONNX Runtime namespace, such as `import * as ort from "onnxruntime-node"`. */
export interface OrtNamespace {
  InferenceSession: {
    create(model: Uint8Array, options?: object): Promise<OrtSession>;
  };
  Tensor: {
    new (type: "float32", data: Float32Array, dims: readonly number[]): OrtTensor;
    new (type: "uint8", data: Uint8Array, dims: readonly number[]): OrtTensor;
  };
}

/** An inference session as the package uses it. */
export interface OrtSession {
  readonly inputNames: readonly string[];
  readonly outputNames: readonly string[];
  run(feeds: Record<string, OrtTensor>): Promise<Record<string, OrtTensor>>;
  release(): Promise<void>;
}

/** A tensor as the package reads it: an output's `data` is read on the CPU, and every output is disposed once read,
 *  when it has `dispose`. */
export interface OrtTensor {
  /** The element type, such as "float32". */
  readonly type: string;
  readonly dims: readonly number[];
  readonly data: unknown;
  dispose?(): void;
}

/** Common ONNX Runtime session options. ONNX Runtime's own `SessionOptions` objects fit and pass through whole; in an
 *  object literal, options not listed here go in `other`. The package reads every output on the CPU, so
 *  `preferredOutputLocation` must be "cpu", "cpu-pinned" or left out (for each output, when it names them one by one),
 *  and `enableGraphCapture` must not be set; other values are refused with a TypeError when the session is created. */
export interface OrtSessionOptions {
  /** Execution providers in order of preference, such as `["webgpu", "wasm"]` or `["cpu"]`, each a name or an object
   *  naming it, handed to ONNX Runtime as given: with the `deviceId` of the GPU to run on in Node.js (`{ name: "cuda",
   *  deviceId: 1 }`), or with a WebGPU `device` the caller started in a browser (`{ name: "webgpu", device }`). */
  executionProviders?: readonly (
    string | { readonly name: string; readonly deviceId?: number; readonly device?: unknown }
  )[];
  /** 0 verbose to 4 fatal. */
  logSeverityLevel?: 0 | 1 | 2 | 3 | 4;
  graphOptimizationLevel?: "disabled" | "basic" | "extended" | "layout" | "all";
  /** Any other session options, passed to `InferenceSession.create` as given, under the ones above: their fields become
   *  fields of the options object itself, such as `other: { intraOpNumThreads: 2, extra: { session: {
   *  disable_prepacking: "1" } } }`, which hands ONNX Runtime its own `intraOpNumThreads` and `extra`. */
  other?: object;
}

/** The session options FlexGaze starts a session with while it tries one of the caller's backends: the provider's name
 *  alone, or an object naming it with the device to run on, a `deviceId` the caller gave (Node.js) or the WebGPU
 *  `device` FlexGaze started for a `powerPreference` (browsers). */
export interface BackendSessionOptions {
  readonly executionProviders: readonly [
    string | { readonly name: string; readonly deviceId?: number; readonly device?: unknown },
  ];
  readonly logSeverityLevel: 3;
}

/** An ONNX Runtime ES module for FlexGaze to import itself, in every mode, with settings for it. */
export interface RuntimeSpec {
  /** Absolute URL of the ONNX Runtime ES module, such as `import.meta.resolve("onnxruntime-web/webgpu")` on a page that
   *  maps it (a pipeline worker does not see the page's import map), or the `file:` URL of onnxruntime-node in
   *  Node.js. */
  readonly moduleUrl: string;
  /** The WebAssembly binary to download, check, store and hand to the runtime, or null to let the runtime fetch its
   *  own. It must come from the same ONNX Runtime build as `moduleUrl`, and be of kind "file". Its checked bytes take
   *  precedence over `env.wasm.wasmBinary`: they are set as `ort.env.wasm.wasmBinary` after `env` is merged. */
  readonly wasm?: PinnedFile | null;
  /** Merged into the imported runtime's `ort.env` before any session starts. When `wasm` names a binary, its checked
   *  bytes then replace any `wasm.wasmBinary` given here; `wasm.wasmPaths` points ONNX Runtime at its own files
   *  elsewhere. The `ort.env` it goes into is shared by the realm (the window or the worker) the module is imported in:
   *  importing the same `moduleUrl` there again gives the same `ort.env`. */
  readonly env?: OrtEnvSettings;
}

/** Settings merged key by key (nested objects merged, not replaced) into `ort.env` of a runtime that FlexGaze imports
 *  from a RuntimeSpec, such as `{ wasm: { numThreads: 1 }, logLevel: "error" }`. */
export type OrtEnvSettings = Readonly<Record<string, unknown>>;
