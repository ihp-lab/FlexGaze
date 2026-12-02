// The ONNX Runtime a browser thread imports itself when the caller gives none: onnxruntime-web's WebGPU entry where the
// thread is offered a WebGPU adapter, its WebAssembly entry otherwise. Each pipeline worker decides for itself. The
// answer is the load's adapter probe (`WebGpuDevices.offersAdapter`), which also decides whether a plain "webgpu" is
// tried, so a load asks for that adapter once. The adapter is only asked for, never used: FlexGaze's sessions get their
// devices as the backends say. Both entries are imported with fixed specifiers inside one try block, so a bundler
// resolves them when onnxruntime-web is installed, and still builds an application that does not install it
// (onnxruntime-web is an optional peer dependency, imported only when used).

import type { OrtNamespace } from "./ort.js";
import { checkedRuntime, runtimeImportFailure } from "./runtime-loader.js";
import type { WebGpuDevices } from "./webgpu-devices.js";

/** Returns onnxruntime-web's entry for this thread, as the load's adapter probe tells. Rejects with a ModelLoadError
 *  for the runtime when it cannot be imported, or with the signal's reason when it aborted while the adapter was asked
 *  for, before anything is imported.
 *  @param webGpu the load's WebGPU devices, whose adapter probe decides the entry.
 *  @param options.signal the load's signal. */
export async function importWebRuntime(webGpu: WebGpuDevices, options: { signal: AbortSignal }): Promise<OrtNamespace> {
  const offered = await webGpu.offersAdapter();
  options.signal.throwIfAborted();
  const specifier = offered ? "onnxruntime-web/webgpu" : "onnxruntime-web/wasm";
  let loaded: unknown;
  try {
    loaded = offered ? await import("onnxruntime-web/webgpu") : await import("onnxruntime-web/wasm");
  } catch (error) {
    throw runtimeImportFailure(specifier, error);
  }
  return checkedRuntime(loaded, specifier);
}
