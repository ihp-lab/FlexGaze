// Checks the built declarations the way projects that install the package compile them; run by `prepack` after
// check-dist.mjs:
//
//   node scripts/check-consumer-types.mjs
//
// The package is installed as npm would install it (package.json and the "files" it publishes) into a project made for
// the run in the system's temporary directory, which is removed afterward. Two configurations then compile code that
// imports every entry point, with `tsc --noEmit` and `skipLibCheck: false`, so every declaration file the entries reach
// is checked:
//
// - A browser project: `lib: ["es2024", "dom", "dom.iterable"]`, without `esnext.disposable` and without Node.js types,
//   resolved as a bundler does. The declarations of the classes that close and dispose bring in the disposal types
//   themselves, so a project that only calls `close()` and `dispose()` compiles. The browser's `fetch` must be
//   assignable to FetchFunction.
// - A Node.js project: `lib: ["es2024"]` (no DOM) and `types: ["node"]`, resolved as Node.js does, so the Node.js entry
//   and `flexgaze/node` are the ones checked. Node.js's own `fetch` and Undici's `fetch` must be assignable to
//   FetchFunction.
//
// Both projects name backends with their devices (a power preference in the browser, a `deviceId` in Node.js) and read
// `modelDevice`, and hand the low-level `FlexGazeModel.create` execution providers with theirs (a WebGPU `device` in
// the browser, a `deviceId` in Node.js). Both download a pinned file and an archive member with one `FileDownloader`
// made with their `fetch`, each download with options of its own. Lines marked `@ts-expect-error` must fail to compile,
// which fails the check when they compile: a backend with a misspelled field, a power preference WebGPU has no name
// for, a `verifyBackends` that is not a boolean, and a `fetch` among one download's options. The Node.js project also
// sets `verifyBackends`.
//
// The checks use the package's own devDependencies: typescript, @types/node and undici.

import { spawnSync } from "node:child_process";
import { cpSync, existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const manifest = JSON.parse(readFileSync(join(root, "package.json"), "utf8"));
const tsc = join(root, "node_modules", "typescript", "bin", "tsc");
/** The packages the consumer projects use besides this one, as installed for this package. */
const BORROWED = ["@types/node", "undici", "undici-types"];

const BROWSER_SOURCE = `
import { CacheStorageFileStore } from "flexgaze/browser";
import { DeimDetector } from "flexgaze/detection";
import { Overlay } from "flexgaze/drawing";
import * as tracking from "flexgaze/tracking";
import { FileDownloader, FlexGaze, FlexGazeModel } from "flexgaze";
import type { ArchivedFile, BackendSpec, CommonFlexGazeOptions, DeviceInfo, DownloadOptions, FetchFactory, FetchFunction, FileDownloaderOptions, FileStoreFactory, FileStoreSpec, GazeEstimator, ModuleSpec, OrtNamespace, PinnedFile, ServiceFactoryContext } from "flexgaze";

export const browserFetch: FetchFunction = fetch;
export const wrapped: FetchFunction = (url, init) => fetch(url, { ...init, headers: { authorization: "Bearer token" } });
export const fetchFactory: FetchFactory<{ token: string }> = {
  async create(context: ServiceFactoryContext, options) {
    context.signal.throwIfAborted();
    return Object.assign((url: string, init: Parameters<FetchFunction>[1]) => fetch(url, { ...init, headers: { authorization: options.token } }),
      { close: async () => {} });
  },
};
export const storeFactory: FileStoreFactory<{ name: string }> = {
  async create(_context, options) {
    return new CacheStorageFileStore(options.name);
  },
};
export const cache: FileStoreSpec = CacheStorageFileStore.spec("app-files");
export const anySpec: ModuleSpec<{ token: string }> = { moduleUrl: "https://example.com/fetch.js", options: { token: "t" } };
export type Tracking = typeof tracking;

export const downloaderOptions: FileDownloaderOptions = { fetch };
export const downloadOptions: DownloadOptions = { signal: new AbortController().signal, onProgress: (p) => console.log(p.loaded, p.total, p.estimated) };
// @ts-expect-error fetch belongs to the downloader, not to one download
export const misplacedFetch: DownloadOptions = { fetch };
export function downloadBoth(model: PinnedFile, detector: ArchivedFile): Promise<Uint8Array[]> {
  const downloader = new FileDownloader(downloaderOptions);
  return Promise.all([downloader.download(model, downloadOptions), downloader.download(detector)]);
}

export const preferred: CommonFlexGazeOptions["backends"] = [{ name: "webgpu", powerPreference: "high-performance" }, "wasm"];
export const verified: CommonFlexGazeOptions["verifyBackends"] = true;
// @ts-expect-error verifyBackends is true, false or left out
export const notAFlag: CommonFlexGazeOptions["verifyBackends"] = "yes";
// @ts-expect-error a misspelled field is no field of a BackendSpec
export const misspelled: CommonFlexGazeOptions["backends"] = [{ name: "webgpu", powerPrefrence: "low-power" }];
// @ts-expect-error a power preference is one of the two WebGPU names
export const unknownPreference: BackendSpec = { name: "webgpu", powerPreference: "fast" };
export function onOwnDevice(ort: OrtNamespace, bytes: Uint8Array, device: object): Promise<FlexGazeModel> {
  return FlexGazeModel.create(ort, bytes, { sessionOptions: { executionProviders: [{ name: "webgpu", device }, "wasm"] } });
}
export function deviceName(fg: FlexGaze): string {
  const device: DeviceInfo | null = fg.modelDevice ?? fg.detectorDevice;
  return device?.kind === "adapter" ? (device.description || \`\${device.vendor} \${device.architecture}\`) : "";
}

export async function closeEverything(fg: FlexGaze, model: FlexGazeModel, detector: DeimDetector, overlay: Overlay,
  estimator: GazeEstimator<ImageBitmap, Parameters<FlexGaze["estimate"]>[1], Awaited<ReturnType<FlexGaze["estimate"]>>>): Promise<void> {
  await fg.close();
  await estimator.close();
  await model.close();
  await detector.close();
  overlay.dispose();
}
`;

const NODE_SOURCE = `
import { fetch as undiciFetch } from "undici";
import { DeimDetector } from "flexgaze/detection";
import { DirectoryFileStore } from "flexgaze/node";
import * as tracking from "flexgaze/tracking";
import { FileDownloader, FlexGaze, FlexGazeModel } from "flexgaze";
import type { DeviceInfo, FetchFunction, FileStoreFactory, OrtNamespace } from "flexgaze";

export const nodeFetch: FetchFunction = fetch;
export const viaUndici: FetchFunction = undiciFetch;
export const storeFactory: FileStoreFactory<{ directory: string }> = {
  async create(_context, options) {
    return new DirectoryFileStore(options.directory);
  },
};
export type Tracking = typeof tracking;

export async function start(ort: OrtNamespace): Promise<void> {
  const fg = await FlexGaze.create({
    backends: [{ name: "cuda", deviceId: 1 }, "cpu"],
    model: { kind: "file", url: "file:///models/flexgaze.onnx", sha256: "0".repeat(64), size: 1 },
    detector: null,
    cache: { moduleUrl: new URL("./store.js", import.meta.url).href, options: { directory: "./files" } },
    runtime: ort,
    fetch: viaUndici,
    verifyBackends: true,
  });
  const device: DeviceInfo | null = fg.modelDevice;
  if (device?.kind === "device-id") console.log(device.deviceId, fg.detectorDevice);
  await fg.close();
  const model = await FlexGazeModel.create(ort, new Uint8Array(1), { sessionOptions: { executionProviders: [{ name: "dml", deviceId: 1 }, "cpu"] } });
  await model.close();
  const downloader = new FileDownloader({ fetch: viaUndici });
  const bytes: Uint8Array = await downloader.download({ kind: "file", url: "file:///models/flexgaze.onnx", sha256: "0".repeat(64), size: 1 }, { onProgress: (p) => console.log(p.loaded) });
  const member: Uint8Array = await downloader.download(DeimDetector.spec({ size: "n", scoreThreshold: 0.35, iouThreshold: 0.6 }).file!, { signal: AbortSignal.timeout(1000) });
  console.log(bytes.length, member.length);
  await FlexGaze.create({
    // @ts-expect-error a misspelled field is no field of a BackendSpec
    backends: [{ name: "cuda", deviceID: 1 }],
    model: { kind: "file", url: "file:///models/flexgaze.onnx", sha256: "0".repeat(64), size: 1 },
    detector: null,
    cache: null,
    runtime: ort,
  });
}

export async function closeEverything(fg: FlexGaze, model: FlexGazeModel, detector: DeimDetector): Promise<void> {
  await fg.close();
  await model.close();
  await detector.close();
}
`;

const CONFIGS = {
  browser: {
    source: BROWSER_SOURCE,
    compilerOptions: {
      strict: true,
      target: "es2024",
      lib: ["es2024", "dom", "dom.iterable"],
      types: [],
      module: "esnext",
      moduleResolution: "bundler",
      skipLibCheck: false,
      noEmit: true,
    },
  },
  node: {
    source: NODE_SOURCE,
    compilerOptions: {
      strict: true,
      target: "es2024",
      lib: ["es2024"],
      types: ["node"],
      module: "nodenext",
      moduleResolution: "nodenext",
      skipLibCheck: false,
      noEmit: true,
    },
  },
};

const project = mkdtempSync(join(tmpdir(), "flexgaze-consumers-"));
const failures = [];
try {
  install(project);
  for (const [name, { source, compilerOptions }] of Object.entries(CONFIGS)) {
    const directory = join(project, name);
    mkdirSync(directory);
    writeFileSync(
      join(directory, "package.json"),
      JSON.stringify({ name: `consumer-${name}`, private: true, type: "module" }),
    );
    writeFileSync(join(directory, "consumer.ts"), source);
    writeFileSync(
      join(directory, "tsconfig.json"),
      JSON.stringify({ compilerOptions, files: ["consumer.ts"] }, null, 1),
    );
    const run = spawnSync(process.execPath, [tsc, "-p", directory], { encoding: "utf8", windowsHide: true });
    if (run.status !== 0) failures.push(`${name}:\n${(run.stdout + run.stderr).trim()}`);
  }
} finally {
  rmSync(project, { recursive: true, force: true });
}

if (failures.length) {
  console.error(`declarations fail to compile in a consumer project:\n${failures.join("\n\n")}`);
  process.exit(1);
}
console.log(`consumers: ${Object.keys(CONFIGS).join(" and ")} projects compile against the installed declarations`);

/** Installs this package into `directory/node_modules/flexgaze` as npm would (package.json and its "files"), and copies
 *  beside it the other packages the consumers use, from this package's own node_modules. */
function install(directory) {
  const installed = join(directory, "node_modules", "flexgaze");
  mkdirSync(installed, { recursive: true });
  cpSync(join(root, "package.json"), join(installed, "package.json"));
  for (const name of manifest.files ?? []) cpSync(join(root, name), join(installed, name), { recursive: true });
  for (const name of BORROWED) {
    const source = join(root, "node_modules", ...name.split("/"));
    if (!existsSync(join(source, "package.json"))) throw new Error(`${name} is not installed; run npm install`);
    cpSync(source, join(directory, "node_modules", ...name.split("/")), { recursive: true });
  }
}
