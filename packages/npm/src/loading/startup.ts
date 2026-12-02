// Loading FlexGaze, shared by both engines and both pipeline stages, so that they all download, check, store and start
// the same way. One Startup serves one load on one thread: it holds the load's store and fetch, the WebGPU devices it
// starts, the load's signal, and where progress and failures go. Every promise it gives settles only once the work it
// stands for has ended and what that work made is released.
//
// Services: the store and the fetch are each borrowed (used as they are, never closed), created here from a spec on
// first use (the store when the first file is asked for, the fetch when the first file is not stored, so a load that
// finds every file stored never imports the fetch module), or none. A service that cannot be created fails the load
// with a ModelLoadError of stage "start" and item null, told to `failed` at once. What a factory gives that has `close`
// is kept until `release()`.
//
// Files: a stored file is read and checked only when its bytes are asked for, as its session is about to start, and
// downloaded after all when it fails its check; a missing file is downloaded, checked and stored. A store that fails
// counts as not having the file. Unless the store shares no buffer with FlexGaze (a built-in store, or one vouched for
// with `cacheSharesNoBuffers`), the bytes it gives are copied before they are checked, and `put` is given a copy of its
// own. A failed download is a ModelLoadError of stage "download" for its file, or an OutOfMemoryError when memory ran
// out, told to `failed` at once.
//
// Starts: the detector and then the model each start on the first backend on which they start, pass their check and
// warm up. A backend that names a power preference gets the WebGPU device the load starts for it, shared by the
// detector and the model. What started on a backend that then failed is released, and then its device, before the next
// backend is tried. A session refused because another is being created on the same ONNX Runtime fails the load at once.
// With `verifyBackends`, the backend check runs on each backend before the detector starts on it, and a backend that
// fails it is skipped as if the detector had failed to start there; the model is never checked.
//
// Canceling: the signal is asked again after every wait, so nothing new begins once it has aborted. What a stopped load
// leaves (a start that could go no further, a session or detector that came after the abort, a release under way) is
// released by `release()` side by side with everything else the load holds.

import { Camera } from "../camera/camera.js";
import type {
  HeadDetector,
  HeadDetectorFactory,
  HeadDetectorFactoryContext,
  HeadDetectorSpec,
} from "../contracts/detector.js";
import type { FetchFunction, ModuleSpec, ServiceFactoryContext } from "../contracts/services.js";
import type { ArchivedFile, ByteProgress, FileStore, Frame, PinnedFile } from "../contracts/types.js";
import { isFileStore, isHeadDetector, reportedBackend, takesDeviceId } from "../core/inputs.js";
import type { ServiceChoice } from "../engine/gaze-engine.js";
import {
  ShapeError,
  allocateBytes,
  failure,
  isAllocationFailure,
  runtimeAllocationFailureMark,
} from "../errors/error-classification.js";
import { ModelLoadError } from "../errors/errors.js";
import type { LoadItem } from "../errors/errors.js";
import type { BackendSpec, DeviceInfo, LoadProgress } from "../estimator/common-options.js";
import { FlexGazeModel } from "../model/flexgaze-model.js";
import { checkBackend, selfCheckFailure } from "../runtime/backend-check.js";
import type { BackendSessionOptions, OrtNamespace } from "../runtime/ort.js";
import { awaitReleaseUnlessAborted, collectReleasesAfterAbort, isConcurrentCreation } from "../runtime/sessions.js";
import type { StartedDevice, WebGpuDevices } from "../runtime/webgpu-devices.js";
import { isPackageStore } from "./builtin-instances.js";
import { importModule, isPackageModule } from "./builtin-modules.js";
import { FileDownloader, verifyDigest } from "./file-downloader.js";

/** What a Startup works with. */
export interface StartupOptions {
  /** Where files are kept: a store borrowed, one to create from a spec, or null for nowhere. */
  cache: ServiceChoice<FileStore>;
  /** Whether the caller vouches that the store shares no buffer with FlexGaze: `get` gives memory made for that call
   *  alone, and `put` only reads what it is given until its promise settles. */
  cacheSharesNoBuffers: boolean;
  /** How files are downloaded: a function borrowed, one to create from a spec, or null for `globalThis.fetch`. */
  fetch: ServiceChoice<FetchFunction>;
  /** The WebGPU devices the load may start, in a browser; null in Node.js, where a plain "webgpu" is not probed and no
   *  backend names a power preference. */
  webGpu: WebGpuDevices | null;
  /** Whether the backend check runs on each backend before the detector starts on it. */
  verifyBackends: boolean;
  /** The load's signal: downloads, session starts, service and detector factories take it. */
  signal: AbortSignal;
  /** Told each step of loading. */
  report: (progress: LoadProgress) => void;
  /** Told at once a failure the load cannot go on after (a store's or a fetch's that cannot be created, a download's,
   *  or a start's that no backend is left for; the signal's reason when it aborted), before the work it leaves is
   *  released, so that the load's other work can be stopped. */
  failed: (error: unknown) => void;
}

/** What a detector is started from: its spec, the bytes of the spec's file as `Startup.loadFile` gives them (null when
 *  it names none) and the backends to try. */
export interface DetectorInput {
  readonly spec: HeadDetectorSpec;
  readonly file: ReadFileBytes | null;
  readonly backends: readonly BackendSpec[];
}

/** One file's checked bytes, read or handed over when called; called once. */
export type ReadFileBytes = () => Promise<Uint8Array>;

/** What a model or a detector started on: what was started, the name of the backend it reports, and its device as far
 *  as FlexGaze can tell. */
export interface StartedOn<T> {
  readonly started: T;
  readonly backend: string;
  readonly device: DeviceInfo | null;
}

/** One load's services, files, backends and starts. */
export class Startup {
  readonly #cache: ServiceChoice<FileStore>;
  readonly #cacheSharesNoBuffers: boolean;
  readonly #fetchChoice: ServiceChoice<FetchFunction>;
  readonly #webGpu: WebGpuDevices | null;
  readonly #verifyBackends: boolean;
  readonly #signal: AbortSignal;
  readonly #report: (progress: LoadProgress) => void;
  readonly #failed: (error: unknown) => void;
  /** The store, once first asked for. */
  #store: Promise<FileStore | null> | null = null;
  /** The fetch, once first needed: undefined for `globalThis.fetch`. */
  #fetch: Promise<FetchFunction | undefined> | null = null;
  /** The closes of what is kept for `release()`: the services created here, what a start that could go no further
   *  started, the package's sessions and detectors left once the signal aborted, and the releases under way when it
   *  aborted. */
  readonly #closers: (() => Promise<void>)[] = [];

  constructor(options: StartupOptions) {
    this.#cache = options.cache;
    this.#cacheSharesNoBuffers = options.cacheSharesNoBuffers;
    this.#fetchChoice = options.fetch;
    this.#webGpu = options.webGpu;
    this.#verifyBackends = options.verifyBackends;
    this.#signal = options.signal;
    this.#report = options.report;
    this.#failed = options.failed;
    // A session or detector left once the signal has aborted, or a release under way as it aborts, is released or
    // waited for by `release()` with the rest.
    collectReleasesAfterAbort((release) => this.#closers.push(release), { signal: options.signal });
  }

  /** Returns one file's checked bytes, as a ReadFileBytes. A stored file is reported "cached" and read when its bytes
   *  are asked for (and downloaded after all when it fails its check); a missing one is downloaded, checked and stored
   *  before this resolves, and its bytes are handed over once. A failed download rejects with a ModelLoadError for
   *  `item`, and a store or a fetch that cannot be created with a ModelLoadError of stage "start" and item null; once
   *  the signal has aborted, nothing more is read or downloaded and the ReadFileBytes rejects with the signal's
   *  reason. */
  async loadFile(item: LoadItem, file: PinnedFile | ArchivedFile): Promise<ReadFileBytes> {
    const signal = this.#signal;
    const store = await this.#openStore();
    let stored = false;
    if (store !== null) {
      try {
        stored = (await this.#useStore(() => store.has(file.sha256))) === true;
      } catch {
        stored = false;
      }
    }
    signal.throwIfAborted();
    const sharesNoBuffers = this.#cacheSharesNoBuffers || isPackageStore(store);
    if (store !== null && stored) {
      this.#report({ item, state: "cached" });
      return async () => {
        try {
          const given = await this.#useStore(() => store.get(file.sha256));
          signal.throwIfAborted();
          return await verifyDigest(file, storedBytes(given, { copy: !sharesNoBuffers }));
        } catch {
          signal.throwIfAborted();
          await quietly(() => this.#useStore(() => store.delete(file.sha256)));
        }
        signal.throwIfAborted();
        return this.#download(item, file, { store, sharesNoBuffers });
      };
    }
    let downloaded: Uint8Array | null = await this.#download(item, file, { store, sharesNoBuffers });
    return async () => {
      const bytes = downloaded as Uint8Array;
      downloaded = null;
      return bytes;
    };
  }

  /** Returns the backends to try in turn: the ones requested, where the load can start WebGPU devices (a browser) with
   *  a plain "webgpu" kept only where the browser offers an adapter when no preference is asked for. A "webgpu" that
   *  names a preference asks for its own adapter when it is tried. */
  async usableBackends(requested: readonly BackendSpec[]): Promise<BackendSpec[]> {
    const webGpu = this.#webGpu;
    if (webGpu === null || !requested.some(isPlainWebGpu)) return [...requested];
    const offered = await webGpu.offersAdapter();
    return requested.filter((backend) => offered || !isPlainWebGpu(backend));
  }

  /** Starts the FlexGaze model on the first backend that runs it, from the bytes `file` gives, asked for now. It is
   *  warmed up with one head of a black frame, whose patch is all zeros: one run of a 1 x 3 x 224 x 224 zero tensor. */
  async startModel(
    ort: OrtNamespace,
    file: ReadFileBytes,
    backends: readonly BackendSpec[],
  ): Promise<StartedOn<FlexGazeModel>> {
    const signal = this.#signal;
    const bytes = await file();
    const camera = Camera.fromFocalLength(64, 48, 64);
    const bytesOfTry = bytesForEachTry(bytes, backends.length, () => transfersModelBytes(ort));
    return this.#tryBackends<FlexGazeModel>(ort, "model", backends, {
      create: (sessionOptions) =>
        FlexGazeModel.create(ort, bytesOfTry(), { sessionOptions: sessionOptions ?? undefined, signal }),
      releaser: (made) => () => (made as FlexGazeModel).close(),
      check: (made) => made as FlexGazeModel,
      warm: async (model) => {
        await model.predict(warmUpFrame(), camera, [[0, 0, 64, 48]], { signal });
      },
      backendOf: (model, backend) => backend ?? "",
    });
  }

  /** Starts a detector from its spec: imports its module, checks the factory it exports by default, asks for the bytes
   *  of the spec's file, and creates the detector, on each backend in turn for `backendSelection: "flexgaze"`, or once
   *  with no session options for "detector", whose backend is the detector's own `backend` or "self". What a factory
   *  gives is held for closing as soon as it can be closed, then checked, warmed up when it can be, and its backend
   *  read, all under the same guard: a failure of any of these, or a signal that aborted meanwhile, closes it. */
  async startDetector(ort: OrtNamespace, input: DetectorInput): Promise<StartedOn<HeadDetector>> {
    const { spec, file, backends } = input;
    const signal = this.#signal;
    let imported: { factory: HeadDetectorFactory; backendSelection: HeadDetectorFactory["backendSelection"] };
    try {
      imported = await importFactory(spec.moduleUrl);
    } catch (error) {
      throw signal.aborted ? signal.reason : failure("start", "detector", error);
    }
    signal.throwIfAborted();
    const fileBytes = file === null ? null : await file();
    const { factory, backendSelection } = imported;
    const tries = backendSelection === "detector" ? [null] : backends;
    // A factory of a module other than the built-in one may take the buffer of the bytes it is given.
    const transfers = isPackageModule(spec.moduleUrl) ? () => transfersModelBytes(ort) : () => true;
    const bytesOfTry = fileBytes === null ? () => null : bytesForEachTry(fileBytes, tries.length, transfers);
    return this.#tryBackends<HeadDetector>(ort, "detector", tries, {
      create: (sessionOptions) =>
        factory.create(
          { ort, fileBytes: bytesOfTry(), sessionOptions, signal } satisfies HeadDetectorFactoryContext,
          spec.options,
        ),
      releaser: closerOf,
      check: (made) => {
        if (!isHeadDetector(made))
          throw new ShapeError("a head detector factory's create resolved with no detector { detect, close, warmUp? }");
        return made;
      },
      warm: async (detector) => {
        await detector.warmUp?.({ signal });
      },
      backendOf: (detector, backend) => backend ?? reportedBackend(detector),
    });
  }

  /** Closes what is kept here (the services created here, and what a start that could go no further started) and
   *  destroys the WebGPU devices the load started, side by side, each failure swallowed; resolves once all have
   *  settled. Called once the load's work has ended and nothing uses them anymore. */
  async release(): Promise<void> {
    const closes = this.#closers.splice(0).map((close) =>
      Promise.resolve()
        .then(close)
        .catch(() => {}),
    );
    await Promise.all([...closes, this.#webGpu?.destroyAll()]);
  }

  /** Returns the store, created on the first call when the load names a spec. */
  #openStore(): Promise<FileStore | null> {
    this.#store ??= this.#service<FileStore | null>(this.#cache, null, (made) => {
      if (!isFileStore(made))
        throw new ShapeError("a file store factory's create resolved with no FileStore { has, get, put, delete }");
      return made;
    });
    return this.#store;
  }

  /** Runs one store operation; once the signal has aborted, it is not run and the promise rejects with the signal's
   *  reason. */
  async #useStore<T>(operation: () => Promise<T>): Promise<T> {
    this.#signal.throwIfAborted();
    return operation();
  }

  /** Returns a service as `choice` names it: borrowed as it is, `none` without a choice, or created from the spec,
   *  where FlexGaze runs, as `#create` does with `check`. */
  async #service<S>(choice: ServiceChoice<S>, none: S, check: (made: unknown) => S): Promise<S> {
    if (choice === null) return none;
    if (choice.kind === "borrowed") return choice.service;
    return this.#create(choice.spec, check);
  }

  /** Imports a service module, checks its factory, creates the service and checks it. What the factory gives is kept
   *  for `release()`, also when it comes after the signal aborted or fails its check. Whatever fails, a FlexGazeError
   *  the module threw included, rejects with a new ModelLoadError of stage "start" and item null, or with the signal's
   *  reason, told to `failed` at once. */
  async #create<S>(spec: ModuleSpec, check: (made: unknown) => S): Promise<S> {
    const signal = this.#signal;
    try {
      signal.throwIfAborted();
      const factory = await importServiceFactory(spec.moduleUrl);
      signal.throwIfAborted();
      const context: ServiceFactoryContext = { signal };
      const made = await factory.create(context, spec.options);
      const close = closerOf(made);
      if (close !== null) this.#closers.push(close);
      const service = check(made);
      signal.throwIfAborted();
      return service;
    } catch (error) {
      const refused = signal.aborted ? signal.reason : failure("start", null, error);
      this.#failed(refused);
      throw refused;
    }
  }

  /** Downloads `file` into `into.store`, reports its progress as the download counts it (from 0 against the size the
   *  file names, and nothing more once it has its bytes), checks it and stores it: the store is handed the bytes that
   *  are started when it shares no buffer with FlexGaze (`into.sharesNoBuffers`), and otherwise a copy of them, made as
   *  part of storing them: a copy that cannot be allocated, like a failing `put`, leaves the file unstored and the load
   *  going on. The fetch's own failure to be created rejects as it is (stage "start", told to `failed` as it is
   *  created); the download's failure rejects with a new ModelLoadError of stage "download" for `item`, told to
   *  `failed` at once. */
  async #download(
    item: LoadItem,
    file: PinnedFile | ArchivedFile,
    into: { store: FileStore | null; sharesNoBuffers: boolean },
  ): Promise<Uint8Array> {
    const { store, sharesNoBuffers } = into;
    const signal = this.#signal,
      report = this.#report;
    // Until the download says otherwise, the transfer is taken to weigh `downloadSize` when the file names it; the
    // download's own counts are reported as they come, and the last stands once it ends.
    report({
      item,
      state: "downloading",
      loaded: 0,
      total: file.downloadSize ?? file.size,
      estimated: file.downloadSize !== undefined,
    });
    const onProgress = (progress: ByteProgress): void => {
      report({
        item,
        state: "downloading",
        loaded: progress.loaded,
        total: progress.total,
        estimated: progress.estimated,
      });
    };
    const fetch = await this.#openFetch();
    let bytes: Uint8Array;
    try {
      bytes = await new FileDownloader({ fetch }).download(file, { signal, onProgress });
    } catch (cause) {
      const refused = signal.aborted ? signal.reason : failure("download", item, cause);
      this.#failed(refused);
      throw refused;
    }
    if (store !== null)
      await quietly(() => this.#useStore(() => store.put(file.sha256, sharesNoBuffers ? bytes : bytes.slice())));
    return bytes;
  }

  /** Returns the fetch, created on the first call when the load names a spec; undefined when it names none, so that
   *  FileDownloader calls `globalThis.fetch` as it is at each request. */
  #openFetch(): Promise<FetchFunction | undefined> {
    this.#fetch ??= this.#service<FetchFunction | undefined>(this.#fetchChoice, undefined, (made) => {
      if (typeof made !== "function")
        throw new ShapeError(
          "a fetch factory's create resolved with no function (url, init) => Promise<FetchResponse>",
        );
      return made as FetchFunction;
    });
    return this.#fetch;
  }

  /** Starts something on the first backend on which it starts, passes its check and warms up; a null backend lets it
   *  choose where it runs. Each backend is prepared first (`#prepareBackend`), which starts the WebGPU device a power
   *  preference asks for, and, for the detector with `verifyBackends`, checked (`checkBackend`) on that device before
   *  `create` is called; the signal is asked after every wait. What a failed backend started is released, and then its
   *  device, before the next backend is tried. When the start can go no further, what it started is kept for
   *  `release()`. The failure of the last backend is the error, marked as out of memory when any backend ran out. */
  async #tryBackends<T>(
    ort: OrtNamespace,
    item: LoadItem,
    backends: readonly (BackendSpec | null)[],
    steps: StartSteps<T>,
  ): Promise<StartedOn<T>> {
    const { create, releaser, check, warm, backendOf } = steps;
    const signal = this.#signal;
    this.#report({ item, state: "starting" });
    let ranOutOfMemory = false,
      lastError: unknown = null;
    for (const [index, backend] of backends.entries()) {
      signal.throwIfAborted();
      const since = runtimeAllocationFailureMark();
      let release: (() => Promise<void>) | null = null,
        placed: Placement | null = null;
      try {
        placed = backend === null ? null : await this.#prepareBackend(backend);
        signal.throwIfAborted();
        if (item === "detector" && placed !== null && this.#verifyBackends) {
          await checkBackend(ort, { executionProviders: [placed.provider], logSeverityLevel: 3 }, { signal });
          signal.throwIfAborted();
        }
        const made = await create(
          placed === null ? null : { executionProviders: [placed.provider], logSeverityLevel: 3 },
        );
        release = releaser(made);
        signal.throwIfAborted();
        const started = check(made);
        await warm(started);
        signal.throwIfAborted();
        let device = placed?.device ?? null;
        if (placed?.runtimeDevice) device = (await this.#webGpu?.runtimeDeviceInfo(ort)) ?? null;
        signal.throwIfAborted();
        const reported = backendOf(started, backend?.name ?? null);
        this.#report({ item, state: "ready" });
        return { started, backend: reported, device };
      } catch (error) {
        const selfCheck = selfCheckFailure(error);
        ranOutOfMemory ||=
          isAllocationFailure(error, { since }) ||
          (selfCheck !== null && isAllocationFailure(selfCheck.cause, { since }));
        lastError = error;
        // A start that cannot go on (canceled, refused for a concurrent creation, or on its last backend) is told to
        // `failed` at once, and what it started is left to `release()`, which closes it side by side with everything
        // else the load holds.
        const concurrent = isConcurrentCreation(error) || (selfCheck !== null && isConcurrentCreation(selfCheck.cause));
        if (signal.aborted || concurrent || index === backends.length - 1) {
          const refused = signal.aborted
            ? signal.reason
            : concurrent
              ? new ModelLoadError("A session is already being created on the same ONNX Runtime.", {
                  stage: "start",
                  item,
                  cause: error,
                })
              : failure("start", item, error, { memory: ranOutOfMemory });
          this.#failed(refused);
          if (release !== null) this.#closers.push(release);
          throw signal.aborted ? signal.reason : refused;
        }
        // The next backend waits for this one's release; a cancel meanwhile leaves the release under way to
        // `release()`, which waits for it side by side with everything else the load holds.
        const releasing = (async () => {
          if (release !== null) await quietly(release);
          await placed?.release();
        })();
        await awaitReleaseUnlessAborted(releasing, { signal });
      }
    }
    throw failure("start", item, lastError ?? new Error("no execution provider to try"), { memory: ranOutOfMemory });
  }

  /** Returns how a backend is handed to ONNX Runtime: its name alone; `{ name, deviceId }` with the device it names,
   *  reported as that device only for an execution provider that numbers its devices (`takesDeviceId`); or `{ name:
   *  "webgpu", device }` with the device the load's WebGpuDevices starts (or shares) for its power preference, whose
   *  acquire is released here when it fails, so a browser with no adapter for it fails this backend. */
  async #prepareBackend(backend: BackendSpec): Promise<Placement> {
    const { name, deviceId, powerPreference } = backend;
    if (deviceId !== undefined)
      return {
        provider: { name, deviceId },
        device: takesDeviceId(name) ? Object.freeze({ kind: "device-id", deviceId }) : null,
        runtimeDevice: false,
        release: async () => {},
      };
    const webGpu = this.#webGpu;
    if (powerPreference === undefined)
      return {
        provider: name,
        device: null,
        runtimeDevice: webGpu !== null && name === "webgpu",
        release: async () => {},
      };
    if (webGpu === null) throw new Error("no WebGPU devices are started here");
    let started: StartedDevice;
    try {
      started = await webGpu.acquire(powerPreference, { signal: this.#signal });
    } catch (error) {
      await webGpu.release(powerPreference);
      throw error;
    }
    return {
      provider: { name, device: started.device },
      device: started.info,
      runtimeDevice: false,
      release: () => webGpu.release(powerPreference),
    };
  }
}

/** Returns the values of `promises` once every one has settled, in order; when any rejects, the first rejection in
 *  order, thrown once all have settled. A null stands for a step not taken and gives null. */
export async function awaitAllOrThrow<T extends readonly unknown[]>(
  promises: T,
): Promise<{ -readonly [K in keyof T]: Awaited<T[K]> }> {
  const settled = await Promise.allSettled(promises);
  const values: unknown[] = [];
  for (const outcome of settled) {
    if (outcome.status === "rejected") throw outcome.reason;
    values.push(outcome.value);
  }
  return values as { -readonly [K in keyof T]: Awaited<T[K]> };
}

/** How one thing is started on a backend, checked, warmed up and, when it is not kept, released. */
interface StartSteps<T> {
  /** Starts it with one backend's session options, or with null where it chooses its own backend. */
  create: (sessionOptions: BackendSessionOptions | null) => Promise<unknown>;
  /** How to release what `create` gave, or null when it cannot be released; asked before anything else, so that what
   *  fails its check is still released. */
  releaser: (made: unknown) => (() => Promise<void>) | null;
  /** What `create` gave, checked; throws a TypeError when it cannot be used. */
  check: (made: unknown) => T;
  /** Warms up what started. */
  warm: (started: T) => Promise<void>;
  /** The backend to report for what started on `backend` (null when it chose its own). */
  backendOf: (started: T, backend: string | null) => string;
}

/** How one backend is handed to ONNX Runtime, and what is known of the device it runs on. */
interface Placement {
  /** The execution provider as the session's options name it. */
  readonly provider: BackendSessionOptions["executionProviders"][0];
  /** The device, when it is known before the session starts. */
  readonly device: DeviceInfo | null;
  /** Whether the device is the one ONNX Runtime starts for itself, read once the session has started. */
  readonly runtimeDevice: boolean;
  /** Releases the WebGPU device started for the backend; does nothing for any other. */
  readonly release: () => Promise<void>;
}

/** Returns the bytes a store gave, as checked and started: a copy over memory of its own when `options.copy`, so that
 *  what is checked is what is started whatever the store does with its own afterward, and otherwise the store's own
 *  bytes, for a store that gives memory made for the call alone; a TypeError when it gave no Uint8Array. */
function storedBytes(given: unknown, options: { copy: boolean }): Uint8Array {
  if (!(ArrayBuffer.isView(given) && Object.prototype.toString.call(given) === "[object Uint8Array]"))
    throw new TypeError("the store gave no bytes");
  if (!options.copy) return given as Uint8Array;
  const copy = new Uint8Array(given.byteLength);
  copy.set(new Uint8Array(given.buffer, given.byteOffset, given.byteLength));
  return copy;
}

/** Runs a store's method, whatever it does: a store that throws, synchronously or not, counts as not being there. */
async function quietly(action: () => Promise<unknown>): Promise<void> {
  try {
    await action();
  } catch {
    // A failing store never stops loading.
  }
}

/** Returns whether a backend is "webgpu" with no power preference, which runs on the device ONNX Runtime starts for
 *  itself. */
function isPlainWebGpu(backend: BackendSpec): boolean {
  return backend.name === "webgpu" && backend.powerPreference === undefined;
}

/** Returns the bytes to hand each of `tries` backends in turn: where what they are handed to may take their buffer
 *  (`transfers()`, asked as each call is made), every call but the last gives a copy of its own, so each backend gets
 *  the whole file; otherwise every call gives `bytes`. A copy that cannot be allocated fails its backend with an
 *  AllocationError. */
function bytesForEachTry(bytes: Uint8Array, tries: number, transfers: () => boolean): () => Uint8Array {
  let given = 0;
  return () => {
    given += 1;
    if (given >= tries || !transfers()) return bytes;
    const copy = allocateBytes(bytes.byteLength, "a copy of a model's bytes");
    copy.set(bytes);
    return copy;
  };
}

/** Returns whether ONNX Runtime's WebAssembly proxy is enabled on `ort` (`env.wasm.proxy`), which takes the buffer of
 *  the bytes a session is created from. */
function transfersModelBytes(ort: OrtNamespace): boolean {
  const env: unknown = (ort as { env?: unknown }).env;
  const wasm = isObjectOrFunction(env) ? env.wasm : undefined;
  return isObjectOrFunction(wasm) && !!wasm.proxy;
}

/** Returns a black 64 x 48 frame, what the model is warmed up with. */
function warmUpFrame(): Frame {
  return { data: new Uint8ClampedArray(4 * 64 * 48), width: 64, height: 48 };
}

/** Returns the factory a detector module exports by default, checked by its shape, with its `backendSelection`. */
async function importFactory(
  moduleUrl: string,
): Promise<{ factory: HeadDetectorFactory; backendSelection: HeadDetectorFactory["backendSelection"] }> {
  const factory = await importDefault(moduleUrl);
  const backendSelection = isObjectOrFunction(factory) ? factory.backendSelection : undefined;
  if (!(
    isObjectOrFunction(factory) &&
    typeof factory.create === "function" &&
    (backendSelection === "flexgaze" || backendSelection === "detector")
  )) {
    throw new ShapeError(
      `${moduleUrl} has no default export that is a head detector factory { backendSelection: "flexgaze" | "detector", create }`,
    );
  }
  return { factory: factory as unknown as HeadDetectorFactory, backendSelection };
}

/** Returns how to close what a factory gave, when it has a function `close`, called on it; otherwise null. */
function closerOf(made: unknown): (() => Promise<void>) | null {
  if (!isObjectOrFunction(made) || typeof made.close !== "function") return null;
  return () => (made as unknown as { close(): Promise<void> }).close();
}

/** Returns the factory a service module exports by default, checked by its shape: an object or a function (a class)
 *  with a function `create`. */
async function importServiceFactory(
  moduleUrl: string,
): Promise<{ create(context: ServiceFactoryContext, options: unknown): Promise<unknown> }> {
  const factory = await importDefault(moduleUrl);
  if (!(isObjectOrFunction(factory) && typeof factory.create === "function")) {
    throw new ShapeError(`${moduleUrl} has no default export that is a service factory { create }`);
  }
  return factory as unknown as { create(context: ServiceFactoryContext, options: unknown): Promise<unknown> };
}

/** Returns whether `value` is an object or a function, whose properties can be read. */
function isObjectOrFunction(value: unknown): value is Record<string, unknown> {
  return (typeof value === "object" && value !== null) || typeof value === "function";
}

/** Returns the default export of the module `moduleUrl` names (`importModule`). */
async function importDefault(moduleUrl: string): Promise<unknown> {
  const loaded: unknown = await importModule(moduleUrl);
  return isObject(loaded) ? loaded.default : undefined;
}

function isObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}
