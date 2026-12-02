// The WebGPU devices a load in a browser starts for the backends that name a power preference, and what it can tell of
// the device ONNX Runtime starts for itself for a plain "webgpu". One Startup holds one of these, so one load (one
// thread: the caller's, or one pipeline worker) holds at most one device at a time for each preference, which its
// detector and its model share.
//
// A device is requested on the adapter the browser gives for the preference, with the features and limits ONNX Runtime
// asks for when it starts a device of its own (FEATURES, LIMITS); a browser with no adapter for the preference fails
// the acquire with an Error. A device is destroyed once the last acquire of it is released or the load destroys all of
// its devices. A start that is no longer wanted (its last acquire released, all devices destroyed, or the load's signal
// aborted) stops at its next step and destroys a device that comes after that. The browser has no list of GPUs, and it
// may give the same GPU for either preference.
//
// Only the browser entry and the pipeline's workers import this module, so the Node.js entry never reaches it. The
// WebGPU objects are described here by the parts this module uses, so it depends on no WebGPU declarations.

import type { DeviceInfo } from "../estimator/common-options.js";

/** A power preference a backend names. */
export type PowerPreference = "high-performance" | "low-power";

/** A device started for a preference: the device, handed to ONNX Runtime in the execution provider's options, and its
 *  adapter's info. */
export interface StartedDevice {
  readonly device: object;
  readonly info: DeviceInfo;
}

/** The features ONNX Runtime asks for when the adapter has them. */
const FEATURES = ["shader-f16", "subgroup-size-control", "subgroups", "timestamp-query"] as const;

/** The limits ONNX Runtime asks for at the adapter's own values. */
const LIMITS = [
  "maxBindGroups",
  "maxBufferSize",
  "maxComputeInvocationsPerWorkgroup",
  "maxComputeWorkgroupSizeX",
  "maxComputeWorkgroupSizeY",
  "maxComputeWorkgroupSizeZ",
  "maxComputeWorkgroupStorageSize",
  "maxComputeWorkgroupsPerDimension",
  "maxStorageBufferBindingSize",
  "maxStorageBuffersPerShaderStage",
] as const;

/** The WebGPU devices one load starts, at most one at a time for each power preference. */
export class WebGpuDevices {
  /** Each preference's device while it is held: how many acquires hold it, its start, and what aborts once it is no
   *  longer wanted. */
  readonly #held = new Map<PowerPreference, HeldDevice>();
  /** The answer of the adapter probe once it is asked for. */
  #offered: Promise<boolean> | null = null;

  /** Returns whether this thread offers a WebGPU adapter when no preference is asked for: what a plain "webgpu" is
   *  tried on, and which onnxruntime-web entry the load imports when the caller gives no runtime. The adapter is asked
   *  for once, at the first call, and every later call gives the same answer. A request that fails counts as none. */
  offersAdapter(): Promise<boolean> {
    this.#offered ??= probeAdapter();
    return this.#offered;
  }

  /** Returns the device for `preference`: started at the first acquire, and shared by every acquire until the last is
   *  released. Every acquire is released once (`release`), whether it fulfills or rejects, unless the load destroys all
   *  of its devices instead. Rejects with an Error when the browser has no adapter for the preference, with what
   *  requesting the device failed with, or with the signal's reason when the start stops because the signal aborted.
   *  @param options.signal the load's signal: a start begun with it stops once it aborts. */
  acquire(preference: PowerPreference, options: { signal: AbortSignal }): Promise<StartedDevice> {
    let held = this.#held.get(preference);
    if (held === undefined) {
      const wanted = new AbortController();
      const started = startDevice(preference, { signals: [options.signal, wanted.signal] });
      started.catch(() => {});
      held = { acquires: 0, started, wanted };
      this.#held.set(preference, held);
    }
    held.acquires += 1;
    return held.started;
  }

  /** Returns the adapter of the device ONNX Runtime started for itself on this thread, as its runtime's
   *  `env.webgpu.device` gives it once a "webgpu" session has started; null when it gives none or no adapter's info, or
   *  when reading it fails. */
  async runtimeDeviceInfo(ort: unknown): Promise<DeviceInfo | null> {
    try {
      const env = isObjectOrFunction(ort) ? ort.env : undefined;
      const settings = isObjectOrFunction(env) ? env.webgpu : undefined;
      const device: unknown = await (isObjectOrFunction(settings) ? settings.device : undefined);
      return adapterInfo(isObjectOrFunction(device) ? device.adapterInfo : undefined);
    } catch {
      return null;
    }
  }

  /** Releases one acquire of `preference`'s device; the last destroys it, its start stopping at its next step. Settles
   *  once that start has settled and its device, if any, is destroyed. */
  async release(preference: PowerPreference): Promise<void> {
    const held = this.#held.get(preference);
    if (held === undefined) return;
    held.acquires -= 1;
    if (held.acquires > 0) return;
    this.#held.delete(preference);
    await dropDevice(held);
  }

  /** Destroys every device still held, each start stopping at its next step; settles once every start has settled and
   *  every device is destroyed. Later acquires start new ones. */
  async destroyAll(): Promise<void> {
    const held = [...this.#held.values()];
    this.#held.clear();
    await Promise.all(held.map(dropDevice));
  }
}

/** A preference's device while it is held: how many acquires hold it, its start, and what aborts once it is no longer
 *  wanted. */
interface HeldDevice {
  acquires: number;
  readonly started: Promise<StartedDevice>;
  readonly wanted: AbortController;
}

/** A WebGPU adapter as this module uses it. */
interface Adapter {
  readonly info?: unknown;
  readonly features: { has(feature: string): boolean };
  readonly limits: Record<string, unknown>;
  requestDevice(descriptor: object): Promise<object>;
}

/** Returns whether this thread offers a WebGPU adapter when no preference is asked for; a request that fails counts as
 *  none. */
async function probeAdapter(): Promise<boolean> {
  const gpu = webGpu();
  if (gpu === null) return false;
  try {
    return !!(await gpu.requestAdapter({}));
  } catch {
    return false;
  }
}

/** Returns the browser's WebGPU entry point on this thread, or null where it has none. */
function webGpu(): { requestAdapter(options: object): Promise<unknown> } | null {
  const scope = globalThis as { navigator?: { gpu?: { requestAdapter(options: object): Promise<unknown> } } };
  return scope.navigator?.gpu ?? null;
}

/** Asks for an adapter with `preference` and starts a device on it as ONNX Runtime starts its own, stopping at each
 *  step once one of `options.signals` has aborted, with its reason: before asking for the adapter, once the adapter
 *  comes (no device is requested), and once the device comes (it is destroyed). */
async function startDevice(
  preference: PowerPreference,
  options: { signals: readonly AbortSignal[] },
): Promise<StartedDevice> {
  const { signals } = options;
  const stopIfUnwanted = (): void => {
    for (const signal of signals) signal.throwIfAborted();
  };
  stopIfUnwanted();
  const gpu = webGpu();
  const adapter = (gpu === null ? null : await gpu.requestAdapter({ powerPreference: preference })) as Adapter | null;
  stopIfUnwanted();
  if (adapter === null || adapter === undefined) throw new Error("no WebGPU adapter");
  const requiredFeatures = FEATURES.filter((feature) => adapter.features.has(feature));
  const requiredLimits: Record<string, unknown> = {};
  for (const limit of LIMITS) {
    const value = adapter.limits[limit];
    if (value !== undefined) requiredLimits[limit] = value;
  }
  const device = await adapter.requestDevice({ requiredFeatures, requiredLimits });
  try {
    stopIfUnwanted();
  } catch (error) {
    destroyDevice(device);
    throw error;
  }
  return {
    device,
    info:
      adapterInfo(adapter.info) ?? Object.freeze({ kind: "adapter", vendor: "", architecture: "", description: "" }),
  };
}

/** Returns whether `value` is an object or a function, whose properties can be read. */
function isObjectOrFunction(value: unknown): value is Record<string, unknown> {
  return (typeof value === "object" && value !== null) || typeof value === "function";
}

/** Returns a frozen DeviceInfo of a GPUAdapterInfo's vendor, architecture and description (each "" when it is not a
 *  string), or null when `info` is not an object. */
function adapterInfo(info: unknown): DeviceInfo | null {
  if (!isObjectOrFunction(info)) return null;
  const text = (value: unknown): string => (typeof value === "string" ? value : "");
  return Object.freeze({
    kind: "adapter",
    vendor: text(info.vendor),
    architecture: text(info.architecture),
    description: text(info.description),
  });
}

/** Drops a device that is no longer wanted: its start stops at its next step, and the device is destroyed once it has
 *  started (a start that stops destroys a device that comes late itself). Settles once the start has settled and the
 *  device, if any, is destroyed. */
async function dropDevice(held: HeldDevice): Promise<void> {
  held.wanted.abort(new DOMException("The WebGPU device is no longer wanted.", "AbortError"));
  try {
    destroyDevice((await held.started).device);
  } catch {
    // A start that failed holds nothing.
  }
}

/** Destroys a device, whatever it does. */
function destroyDevice(device: object): void {
  try {
    (device as { destroy?: () => void }).destroy?.();
  } catch {
    // A device that fails to be destroyed holds nothing more FlexGaze can release.
  }
}
