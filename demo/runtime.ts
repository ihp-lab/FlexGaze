// The onnxruntime-web runtime of the demo. Its JavaScript (version 1.31.1, MIT License) ships with the page in vendor/,
// beside its license and third-party notices, and the page's import map names it; FlexGaze's workers do not see the
// import map, so they are given its resolved address. Its WebAssembly binary, which holds both the WebGPU and the CPU
// execution providers, is a pinned download handed to the runtime, so the runtime fetches nothing itself. The page is
// not cross-origin isolated, so WebAssembly runs on one thread.

import type { OrtEnvSettings, PinnedFile } from "flexgaze";

/** The address of the runtime's JavaScript module. */
export const RUNTIME_MODULE_URL = import.meta.resolve("onnxruntime-web/webgpu");

/** The runtime's WebAssembly binary; `downloadSize` is about what the compressed transfer weighs. */
export const RUNTIME_WASM: PinnedFile = {
  kind: "file",
  url: "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort-wasm-simd-threaded.asyncify.wasm",
  sha256: "ca319e9539cd0f1e291cf56074760121eaf39650f5dbf84b6e52c07f4b2944ec",
  size: 28747738,
  downloadSize: 6000000,
};

/** The runtime's settings: one WebAssembly thread, and only errors logged. The backends, not the runtime, choose which
 *  GPU runs. */
export const RUNTIME_ENV: OrtEnvSettings = {
  wasm: { numThreads: 1 },
  logLevel: "error",
};
