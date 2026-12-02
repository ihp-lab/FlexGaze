// The lifecycle shared by head detectors that run one ONNX Runtime session: starting the session under a signal,
// counting the runs in flight, refusing calls once closing, and releasing the session only after every run in flight
// has ended. A subclass writes how a frame becomes the session's feeds and how the session's outputs become heads. A
// detect call refuses a closing detector with an InvalidStateError and a frame or signal that cannot work, and rejects
// with the signal's reason when its signal aborts before or during the run, once the run has ended, whatever the run
// itself did. A call counts among the runs in flight from before its feeds are built until its heads are read. The
// session's outputs are read on the CPU and disposed once `heads` has read them, however that ends.

import type { DetectOptions, DetectedHead, HeadDetector } from "../contracts/detector.js";
import type { Frame } from "../contracts/types.js";
import { Closeable } from "../core/closeable.js";
import { readFrame, readSignal } from "../core/inputs.js";
import { callRuntime, closedError } from "../errors/error-classification.js";
import type { OrtNamespace, OrtSession, OrtSessionOptions, OrtTensor } from "../runtime/ort.js";
import { disposeOutputs, releaseAfterAbort, releaseSession, startSession } from "../runtime/sessions.js";

/** Options of `OrtHeadDetector.start`. */
export interface OrtHeadDetectorStartOptions {
  /** Session options, such as the execution providers to run on. */
  sessionOptions?: OrtSessionOptions;
  /** Aborts starting: once ONNX Runtime has answered, a session it gave is released and the promise rejects with the
   *  signal's reason. */
  signal?: AbortSignal;
}

/** A head detector running one ONNX Runtime session. */
export abstract class OrtHeadDetector extends Closeable implements HeadDetector {
  /** The ONNX Runtime namespace the session runs on. */
  protected readonly ort: OrtNamespace;
  /** The session; released by `close()` once no run is in flight. */
  protected readonly session: OrtSession;
  /** What the detector is called in error messages, such as "DEIM detector". */
  protected abstract readonly label: string;
  readonly #runsInFlight = new Set<Promise<void>>();

  protected constructor(ort: OrtNamespace, session: OrtSession) {
    super();
    this.ort = ort;
    this.session = session;
  }

  /** Starts a session from the bytes of an .onnx file and builds a detector on it with `make`. When the signal aborts,
   *  the promise rejects with its reason once ONNX Runtime has answered and a session it gave is released. The promise
   *  resolves with the detector, never the session. */
  protected static async start<T extends OrtHeadDetector>(
    ort: OrtNamespace,
    bytes: Uint8Array,
    make: (session: OrtSession) => T,
    options: OrtHeadDetectorStartOptions = {},
  ): Promise<T> {
    const { sessionOptions, signal } = options;
    const session = await startSession(ort, bytes, { sessionOptions, signal });
    // A cancel that arrives while the session is handed over is not swallowed.
    if (signal?.aborted) {
      await releaseAfterAbort(() => releaseSession(session), { signal });
      throw signal.reason;
    }
    try {
      return make(session);
    } catch (error) {
      await releaseSession(session);
      throw error;
    }
  }

  /** Finds the heads in an RGBA frame. A detector that is closing rejects the call with an InvalidStateError.
   *  @param options.signal aborts the call; it then rejects with the signal's reason, even when the run was under way
   *    and failed. */
  async detect(frame: Frame, options: DetectOptions = {}): Promise<DetectedHead[]> {
    let read: { frame: Frame; signal: AbortSignal | undefined } | null = null,
      invalid: unknown = null;
    try {
      read = { frame: readFrame(frame), signal: readSignal(options?.signal, "signal") };
    } catch (error) {
      invalid = error;
    }
    if (this.closing) throw closedError(this.label);
    if (read === null) throw invalid;
    read.signal?.throwIfAborted();
    return this.#detect(read.frame, { signal: read.signal });
  }

  /** Returns the session's feeds for a checked frame. */
  protected abstract feeds(frame: Frame): Record<string, OrtTensor>;

  /** Returns the heads in the session's outputs for `frame`. */
  protected abstract heads(outputs: Record<string, OrtTensor>, frame: Frame): DetectedHead[];

  /** Waits for every run in flight to end, then releases the session; a failure to release rejects `close()`. Calls
   *  made after `close()` are refused before they run, so no run starts meanwhile. */
  protected override async release(): Promise<void> {
    await Promise.all([...this.#runsInFlight]);
    await this.session.release();
  }

  /** Runs one detection of a frame as read, counted among the runs in flight from before its feeds are built until its
   *  heads are read. Feeds or a run that throw synchronously reject like a run that fails. */
  async #detect(frame: Frame, options: { signal?: AbortSignal }): Promise<DetectedHead[]> {
    const { signal } = options;
    const { promise: counted, resolve: settled } = Promise.withResolvers<void>();
    this.#runsInFlight.add(counted);
    void counted.then(() => this.#runsInFlight.delete(counted));
    try {
      let outputs: Record<string, OrtTensor>;
      try {
        const feeds = this.feeds(frame);
        outputs = await callRuntime(() => this.session.run(feeds));
      } catch (error) {
        // A call canceled while it ran rejects with the signal's reason, whatever the run failed with.
        if (signal?.aborted) throw signal.reason;
        throw error;
      }
      try {
        signal?.throwIfAborted();
        return this.heads(outputs, frame);
      } finally {
        disposeOutputs(outputs);
      }
    } finally {
      settled();
    }
  }
}
