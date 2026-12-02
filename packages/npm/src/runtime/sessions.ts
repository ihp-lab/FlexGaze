// Starting ONNX Runtime sessions under a signal, and releasing the outputs of a session's runs.
//
// What is left once the signal a session or a detector starts under has aborted (a session ONNX Runtime gives after the
// cancel, a detector, or a release under way) goes to the load that collects releases for that signal
// (`collectReleasesAfterAbort`), which releases it side by side with everything else it holds. Under any other signal,
// such as one a caller gives `FlexGazeModel.create` or `DeimDetector.create`, it is released here before the start
// rejects.

import { callRuntime } from "../errors/error-classification.js";
import type { OrtNamespace, OrtSession, OrtSessionOptions, OrtTensor } from "./ort.js";

/** For each signal whose load collects releases, where it takes the releases of what comes after the signal aborted. */
const RELEASES_AFTER_ABORT = new WeakMap<AbortSignal, (release: () => Promise<void>) => void>();

/** Makes what comes after `options.signal` aborted go to `collect` instead of being released at once
 *  (`releaseAfterAbort`): `collect` keeps each release for the load's own release of everything it holds. */
export function collectReleasesAfterAbort(
  collect: (release: () => Promise<void>) => void,
  options: { signal: AbortSignal },
): void {
  RELEASES_AFTER_ABORT.set(options.signal, collect);
}

/** Releases what came after `options.signal` aborted: hands `release` to the load that collects them for its signal, or
 *  else runs it and waits for it. `release` never rejects. */
export async function releaseAfterAbort(release: () => Promise<void>, options: { signal: AbortSignal }): Promise<void> {
  const collect = RELEASES_AFTER_ABORT.get(options.signal);
  if (collect === undefined) await release();
  else collect(release);
}

/** Waits for `releasing`, a release under way, until it settles or `options.signal` aborts, whichever comes first. Once
 *  the signal has aborted, what is left of it goes to the load that collects releases for that signal; under a signal
 *  no load collects for, it is waited for here to the end. `releasing` never rejects. */
export async function awaitReleaseUnlessAborted(
  releasing: Promise<void>,
  options: { signal: AbortSignal },
): Promise<void> {
  const { signal } = options;
  const collect = RELEASES_AFTER_ABORT.get(signal);
  if (collect === undefined) return releasing;
  const aborted = await new Promise<boolean>((resolve) => {
    if (signal.aborted) {
      resolve(true);
      return;
    }
    const onAbort = (): void => resolve(true);
    signal.addEventListener("abort", onAbort, { once: true });
    void releasing.then(() => {
      signal.removeEventListener("abort", onAbort);
      resolve(false);
    });
  });
  if (aborted) collect(() => releasing);
}

/** Returns the options object handed to `InferenceSession.create`: the fields of `other` first, then every other field
 *  as given (`other` itself left out), so that an ONNX Runtime SessionOptions object passes through whole, its own
 *  `extra` included at the level where it was given. `options` is the package's own copy (`readSessionOptions`), so
 *  nested objects are handed on as they are. */
export function toCreateOptions(options: OrtSessionOptions | undefined): Record<string, unknown> {
  if (options === undefined || options === null) return {};
  const { other, ...rest } = options;
  const listed = Object.fromEntries(Object.entries(rest).filter(([, value]) => value !== undefined));
  return { ...(other ?? {}), ...listed };
}

/** Starts a session from the bytes of an .onnx file. ONNX Runtime cannot stop a session it is creating, so the promise
 *  settles once it has answered: when the signal has aborted by then, a session it gave is released
 *  (`releaseAfterAbort`) and the promise rejects with the signal's reason, whatever ONNX Runtime answered.
 *  @param options.sessionOptions the package's session options, handed to ONNX Runtime as `toCreateOptions` makes
 *    them. */
export async function startSession(
  ort: OrtNamespace,
  bytes: Uint8Array,
  options: { sessionOptions?: OrtSessionOptions; signal?: AbortSignal } = {},
): Promise<OrtSession> {
  const { sessionOptions, signal } = options;
  signal?.throwIfAborted();
  let session: OrtSession;
  try {
    session = await callRuntime(() => ort.InferenceSession.create(bytes, toCreateOptions(sessionOptions)));
  } catch (error) {
    throw signal?.aborted ? signal.reason : error;
  }
  if (signal?.aborted) {
    await releaseAfterAbort(() => releaseSession(session), { signal });
    throw signal.reason;
  }
  return session;
}

/** Returns whether `error` is ONNX Runtime's refusal to create a session while another is being created on the same
 *  runtime, which onnxruntime-web gives for its WebGPU execution provider. */
export function isConcurrentCreation(error: unknown): boolean {
  return error instanceof Error && /another WebGPU EP inference session is being created/.test(error.message);
}

/** Releases a session, its failure swallowed: a session that fails to release holds nothing more the package can
 *  release. */
export async function releaseSession(session: OrtSession): Promise<void> {
  try {
    await session.release();
  } catch {
    // Nothing more to release.
  }
}

/** Disposes every output of a run that has `dispose`, each failure swallowed: called in a `finally` once the outputs
 *  are read, or once reading them failed. */
export function disposeOutputs(outputs: Record<string, OrtTensor>): void {
  for (const output of Object.values(outputs)) {
    try {
      if (typeof output?.dispose === "function") output.dispose();
    } catch {
      // A tensor that fails to dispose holds nothing more the package can release.
    }
  }
}
