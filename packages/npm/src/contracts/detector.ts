// The head detector contract. A detector that meets it is used exactly as the built-in one (`flexgaze/detection`) is:
// started from a module a spec names, where FlexGaze runs (the caller's thread or a pipeline worker), or handed over
// already started on the caller's thread. The pipeline starts its detector in a worker, so a started detector is
// refused there with a TypeError.
//
// A detector module's default export is a factory: an object or a class whose static side has `backendSelection` and
// `create`. FlexGaze checks it by its shape alone and always calls `factory.create(context, options)` on the factory
// itself, so a class's static `create` keeps its `this`. A module that only imports types from this package loads on
// its own in a worker.

import type { BackendSessionOptions, OrtNamespace } from "../runtime/ort.js";
import type { ModuleSpec, ServiceFactoryContext } from "./services.js";
import type { ArchivedFile, Box, Frame, PinnedFile } from "./types.js";

/** A started head detector. A detector of your own implements this interface (and is started by a HeadDetectorFactory);
 *  extending DeimDetector is not a supported way to customize one. */
export interface HeadDetector {
  /** Where it runs, such as "webgpu", for reporting; set by detectors that choose for themselves. */
  readonly backend?: string;
  /** Finds the heads in an RGBA frame, in any order. A synchronous detector is written as an async function. `detect`
   *  reads the frame and never writes to it or transfers its buffer. */
  detect(frame: Frame, options?: DetectOptions): Promise<DetectedHead[]>;
  /** Runs once after starting, before the first frame, so that a backend that cannot run the detector fails while
   *  starting rather than on the first frame. Optional. */
  warmUp?(options?: DetectOptions): Promise<void>;
  /** Releases what the detector holds. */
  close(): Promise<void>;
}

/** Options of a detector call. */
export interface DetectOptions {
  /** Aborts the call; it then rejects with the signal's reason once its work has stopped. */
  signal?: AbortSignal;
}

/** One head a detector found. */
export interface DetectedHead {
  /** The head box in the frame's pixels; it should hold the whole head, hair and back included. */
  box: Box;
  /** How sure the detector is; larger is surer. Heads are ranked by it, so it is never NaN: a head scored NaN fails the
   *  frame. */
  score: number;
}

/** The default export of a detector module: an object, or a class whose static side has these two members. A class is
 *  checked at compile time with `export default MyDetector satisfies HeadDetectorFactory<MyOptions>`. */
export interface HeadDetectorFactory<Options = unknown> {
  /** "flexgaze": FlexGaze calls `create` for each of the caller's backends in turn, with that backend's session
   *  options, until a detector starts and its `warmUp` succeeds, and reports that backend. "detector": `create` is
   *  called once with no session options and the detector chooses where it runs. */
  readonly backendSelection: "flexgaze" | "detector";
  /** Starts a detector. FlexGaze calls it as `factory.create(context, options)` and waits for it to settle; a detector
   *  it gives once `context.signal` has aborted is closed by FlexGaze. */
  readonly create: (context: HeadDetectorFactoryContext, options: Options) => Promise<HeadDetector>;
}

/** What a factory is given to start a detector: what every service factory is given, and more. */
export interface HeadDetectorFactoryContext extends ServiceFactoryContext {
  /** The ONNX Runtime namespace FlexGaze runs on, as it was given or as FlexGaze imported it; a detector may use it or
   *  not. */
  readonly ort: OrtNamespace;
  /** The checked bytes of the spec's `file`, or null when it names none. */
  readonly fileBytes: Uint8Array | null;
  /** With `backendSelection: "flexgaze"`, the session options of the backend being tried; null with "detector". */
  readonly sessionOptions: BackendSessionOptions | null;
  /** Aborted when FlexGaze stops loading; FlexGaze waits for `create` to settle, and a detector started anyway is
   *  closed by FlexGaze. */
  readonly signal: AbortSignal;
}

/** A detector for `FlexGaze.create` to start: a module whose default export is a HeadDetectorFactory, and the file it
 *  needs. Every field must survive `structuredClone`, since a pipeline hands it to a worker. A detector FlexGaze starts
 *  from a spec is closed by FlexGaze. */
export interface HeadDetectorSpec<Options = unknown> extends ModuleSpec<Options> {
  /** The model file the detector needs, downloaded, checked and stored by FlexGaze, or null. */
  readonly file: PinnedFile | ArchivedFile | null;
}
