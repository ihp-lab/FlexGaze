// The FlexGaze model itself, one inference at a time on the caller's thread. Directions are unit vectors in the
// camera's coordinates (x right, y down, z forward) from the head toward what it looks at; kappa is the concentration
// of the predicted von Mises-Fisher distribution around them.
//
// A call is in the model from the moment it is taken until it leaves: dropped while waiting its turn, cleared away by
// `close`, or its run ended. Its promise settles as it leaves, so a canceled call rejects only once ONNX Runtime has
// stopped working on it: a call waiting its turn leaves at once, and a running one stops between batches. The running
// call is recorded before its run starts, so a `close` made while it runs waits for the batch under way. Every refusal
// rejects the returned promise; nothing is thrown.
//
// Unless the call says the frame stays unchanged until it settles, every head patch is cut when the call is taken, so
// the caller may change the frame as soon as `predict` returns; otherwise each batch's head patches are cut as its turn
// comes, the frame's length checked first. Every head's patch camera is made when the call is taken, so a box the
// camera gives none refuses the call there.
//
// Every run's outputs are read on the CPU and disposed once read. They are checked before a prediction is made of them,
// against the dimensions the published model gives (`gaze_direction` float32 [heads, 3], `kappa` float32 [heads]),
// finite kappas of at least zero and finite directions not all zero; otherwise the call fails with a ShapeError, and no
// prediction of that call is given.

import type { Box, CameraIntrinsics, Frame, GazePrediction, PinnedFile } from "../contracts/types.js";
import { Closeable } from "../core/closeable.js";
import { readBoxes, readCamera, readFlag, readFrame, readSessionOptions, readSignal } from "../core/inputs.js";
import {
  ShapeError,
  allocateBytes,
  callRuntime,
  callRuntimeSync,
  clearedError,
  closedError,
  describeValue,
} from "../errors/error-classification.js";
import type { OrtNamespace, OrtSession, OrtSessionOptions, OrtTensor } from "../runtime/ort.js";
import { disposeOutputs, releaseAfterAbort, releaseSession, startSession } from "../runtime/sessions.js";
import { HeadPatch, sampleIntoUnchecked } from "./head-patch.js";

/** Options of `FlexGazeModel.create`. */
export interface FlexGazeModelOptions {
  /** Session options, such as the execution providers to run on. */
  sessionOptions?: OrtSessionOptions;
  /** Aborts starting: once ONNX Runtime has answered, a session it gave is released and the promise rejects with the
   *  signal's reason. */
  signal?: AbortSignal;
}

const RELEASE_BASE_URL =
  "https://huggingface.co/ZongjianLi/FlexGaze/resolve/67a9c8527e42c2de32be3f051953035d05df193d/onnx/";

/** The released models: FlexGaze-S (`small`) and FlexGaze-B (`base`), each from three training runs (seeds 0, 1, 2).
 *  Addresses are pinned to one commit of the model repository. The catalog and its entries are frozen. */
export const FLEXGAZE_MODELS: {
  readonly small: readonly [PinnedFile, PinnedFile, PinnedFile];
  readonly base: readonly [PinnedFile, PinnedFile, PinnedFile];
} = Object.freeze({
  small: releasedModels("small", 89870822, [
    "19bc97097c3d1a6798aaf530f15022d539e8702ae41f430f7445057a2e5b3afe",
    "ebf40234b56764415da92d3bc9c8aaba87bc3f3513e09d962e7a080a8fa22d2e",
    "1f43bfed2e34730e7d199f2887ef868a9a81ef30da828fa58d4de9ee6c0a7412",
  ]),
  base: releasedModels("base", 346877464, [
    "b9296fe93d02c41e2b0e3b33337515d8812e21c2a4bd79b0d8a693f0592103ba",
    "716fa00443ae147a447eb50e5198457ad86331780bfbab2644005f326aef92f6",
    "246736f3503bd26ab4005f33913bc80eea61bcd66423816713d4c78f3e6b347c",
  ]),
});

/** Heads per model run; more are run in several batches. Batches of 7 and 8 heads run on a markedly slower path on
 *  WebGPU. */
const MAX_BATCH = 6;

const PATCH_BYTES = 3 * HeadPatch.SIDE * HeadPatch.SIDE;

/** A session of the FlexGaze model. Calls to `predict` run one at a time, in the order they are made. */
export class FlexGazeModel extends Closeable {
  readonly #ort: OrtNamespace;
  readonly #session: OrtSession;
  readonly #waiting: Call[] = [];
  /** Settles once the running call has left; recorded before its run starts. */
  #running: Promise<void> | null = null;

  private constructor(ort: OrtNamespace, session: OrtSession) {
    super();
    this.#ort = ort;
    this.#session = session;
  }

  /** Starts a session from the bytes of a FlexGaze .onnx file, checked by the caller, as `FileDownloader` gives them.
   *  The session options are copied when this is called. When the signal aborts, the promise rejects with its reason
   *  once ONNX Runtime has answered and a session it gave is released. `bytes` are handed to ONNX Runtime as they are,
   *  and ONNX Runtime may detach their buffer.
   *  @param ort the ONNX Runtime namespace to run on, configured by the caller. */
  static async create(
    ort: OrtNamespace,
    bytes: Uint8Array,
    options: FlexGazeModelOptions = {},
  ): Promise<FlexGazeModel> {
    const sessionOptions = readSessionOptions(options?.sessionOptions, "sessionOptions");
    const signal = readSignal(options?.signal, "signal");
    const session = await startSession(ort, bytes, { sessionOptions, signal });
    // A cancel that came as the session was handed over is not swallowed.
    if (signal?.aborted) {
      await releaseAfterAbort(() => releaseSession(session), { signal });
      throw signal.reason;
    }
    return new FlexGazeModel(ort, session);
  }

  /** Returns the gaze of every head box in `frame`, in the order of `boxes`. Unless
   *  `options.frameUnchangedUntilSettled` is set, every head patch is cut before this returns, so the frame may change
   *  as soon as it has; the camera and boxes are read when the call is made. The camera's focal lengths fx and fy must
   *  be positive, and a box the camera's lens model gives no patch camera (see HeadPatch) is refused with a RangeError.
   *  `boxes` left out is a TypeError; an empty list gives no predictions. A call `close` stops rejects with an
   *  AbortError.
   *  @param options.frameUnchangedUntilSettled the caller keeps the frame's bytes unchanged and its buffer attached
   *    until the returned promise settles, so FlexGaze cuts each batch's head patches only as the batch runs; a frame
   *    changed before then gives wrong predictions. Left out or false, every head patch is cut before `predict`
   *    returns. Anything but true, false or undefined is a TypeError.
   *  @param options.signal aborts the call: a call waiting its turn leaves at once, and a running one stops between
   *    batches. The promise rejects with the signal's reason once the call has left. */
  predict(
    frame: Frame,
    camera: CameraIntrinsics,
    boxes: readonly Box[],
    options: { frameUnchangedUntilSettled?: boolean; signal?: AbortSignal } = {},
  ): Promise<GazePrediction[]> {
    let taken: { frame: Frame; batches: Batch[]; unchanged: boolean; signal: AbortSignal | undefined } | null = null,
      invalid: unknown = null;
    try {
      const ownFrame = readFrame(frame),
        ownCamera = readCamera(camera);
      if (boxes === undefined) throw new TypeError("boxes is missing");
      const checked = readBoxes(boxes) ?? [];
      const unchanged = readFlag(options?.frameUnchangedUntilSettled, "frameUnchangedUntilSettled");
      const signal = readSignal(options?.signal, "signal");
      taken = { frame: ownFrame, batches: batchesOf(ownCamera, checked), unchanged, signal };
    } catch (error) {
      invalid = error;
    }
    if (this.closing) return Promise.reject(closedError("FlexGazeModel"));
    if (taken === null) return Promise.reject(invalid);
    const { batches, unchanged, signal } = taken;
    if (signal?.aborted) return Promise.reject(signal.reason);
    try {
      if (!unchanged) for (const batch of batches) batch.pixels = cutPatches(taken.frame, batch);
    } catch (error) {
      return Promise.reject(error);
    }
    const source = unchanged ? { frame: taken.frame, length: taken.frame.data.length } : null;
    return new Promise<GazePrediction[]>((resolve, reject) => {
      const call: Call = {
        run: () => this.#run(batches, { source, signal }),
        leave: (outcome) => {
          if (signal !== undefined) signal.removeEventListener("abort", onAbort);
          if (signal?.aborted) reject(signal.reason);
          else if ("error" in outcome) reject(outcome.error);
          else resolve(outcome.predictions);
        },
      };
      const onAbort = (): void => {
        const at = this.#waiting.indexOf(call);
        if (at < 0) return;
        this.#waiting.splice(at, 1);
        call.leave({ error: signal?.reason });
      };
      signal?.addEventListener("abort", onAbort, { once: true });
      this.#waiting.push(call);
      this.#next();
    });
  }

  /** Rejects the calls waiting their turn with an AbortError, stops the running call before its next batch, then
   *  releases the session once the running call has left; a failure to release rejects `close()`. */
  protected override async release(): Promise<void> {
    for (const call of this.#waiting.splice(0)) call.leave({ error: clearedError("FlexGazeModel") });
    await this.#running;
    await this.#session.release();
  }

  /** Starts the next waiting call when none is running. */
  #next(): void {
    if (this.#running !== null) return;
    const call = this.#waiting.shift();
    if (call === undefined) return;
    // Recorded before the run starts, so a close made while ONNX Runtime runs it waits for the run.
    const running = Promise.withResolvers<void>();
    this.#running = running.promise;
    void call
      .run()
      .then(
        (predictions) => this.#finishRun(call, { predictions }),
        (error: unknown) => this.#finishRun(call, { error }),
      )
      .finally(running.resolve);
  }

  /** Returns one prediction per box, in the order given, one run per batch: on the patches cut when the call was taken,
   *  or, from `options.source`, on patches cut from the frame as each batch's turn comes, once its length is found
   *  unchanged. No batch starts once the signal has aborted or the model is closing (an AbortError), and a run's
   *  outputs are not read once the signal has aborted.
   *  @param options.source the frame and the length its data had when the call was taken, when the frame stays
   *    unchanged until the call settles; null when every batch's patches are cut. */
  async #run(
    batches: readonly Batch[],
    options: { source: { frame: Frame; length: number } | null; signal?: AbortSignal },
  ): Promise<GazePrediction[]> {
    const { source, signal } = options;
    const predictions: GazePrediction[] = [];
    for (const batch of batches) {
      signal?.throwIfAborted();
      if (this.closing) throw clearedError("FlexGazeModel");
      const { boxes, patches } = batch;
      let pixels = batch.pixels;
      batch.pixels = null;
      if (pixels === null) {
        if (source === null) throw new Error("a batch's patches were not cut");
        checkLength(source.frame, { length: source.length, when: "predict ran" });
        pixels = cutPatches(source.frame, batch);
      }
      const image = callRuntimeSync(
        () => new this.#ort.Tensor("uint8", pixels, [boxes.length, 3, HeadPatch.SIDE, HeadPatch.SIDE]),
      );
      const outputs = await callRuntime(() => this.#session.run({ image }));
      try {
        signal?.throwIfAborted();
        const { directions, kappas } = readOutputs(outputs, boxes.length);
        boxes.forEach((box, n) => {
          // Three finite numbers, not all zero, which toCameraFrame turns into a unit vector whatever their length;
          // what it gives is still checked to be finite.
          const d: unknown[] = [directions[3 * n], directions[3 * n + 1], directions[3 * n + 2]];
          if (!d.every((v) => typeof v === "number" && Number.isFinite(v)) || d.every((v) => v === 0))
            throw new ShapeError(
              `the model's run gave a direction that cannot be normalized: [${d.map(describeComponent).join(", ")}]`,
            );
          const direction = patches[n].toCameraFrame(d as number[]);
          if (!direction.every(Number.isFinite))
            throw new ShapeError(
              `the model's run gave a direction of [${d.join(", ")}], which turned into [${direction.join(", ")}] in the camera's coordinates`,
            );
          const kappa = kappas[n];
          if (!(Number.isFinite(kappa) && kappa >= 0)) throw new ShapeError(`the model's run gave a kappa of ${kappa}`);
          predictions.push({ box: [...box], direction, kappa });
        });
      } finally {
        disposeOutputs(outputs);
      }
    }
    return predictions;
  }

  /** Settles the running call, which has left, and starts the next. */
  #finishRun(call: Call, outcome: { predictions: GazePrediction[] } | { error: unknown }): void {
    this.#running = null;
    call.leave(outcome);
    this.#next();
  }
}

/** Up to MAX_BATCH heads run together: their boxes, their patch cameras, and their patches once cut (null before they
 *  are, and again once handed to the run). */
interface Batch {
  readonly boxes: readonly Box[];
  readonly patches: readonly HeadPatch[];
  pixels: Uint8Array | null;
}

/** A call waiting its turn or running. */
interface Call {
  run(): Promise<GazePrediction[]>;
  /** Ends the call as it leaves the model: it stops listening to its signal and settles, with the signal's reason when
   *  the signal has aborted. */
  leave(outcome: { predictions: GazePrediction[] } | { error: unknown }): void;
}

/** The three seeds of one size. In the file names, v1 is the model version and 8set stands for eight gaze datasets. */
function releasedModels(
  size: "small" | "base",
  bytes: number,
  digests: readonly [string, string, string],
): readonly [PinnedFile, PinnedFile, PinnedFile] {
  const file = (seed: 0 | 1 | 2): PinnedFile =>
    Object.freeze({
      kind: "file",
      url: `${RELEASE_BASE_URL}flexgaze-v1-${size}-8set-seed${seed}.onnx`,
      sha256: digests[seed],
      size: bytes,
    });
  return Object.freeze([file(0), file(1), file(2)] as const);
}

/** Returns the boxes in batches of at most MAX_BATCH, in order, each box with its patch camera; no patch cut. */
function batchesOf(camera: CameraIntrinsics, boxes: readonly Box[]): Batch[] {
  const batches: Batch[] = [];
  for (let first = 0; first < boxes.length; first += MAX_BATCH) {
    const batch = boxes.slice(first, first + MAX_BATCH);
    batches.push({ boxes: batch, patches: batch.map((box) => new HeadPatch(camera, box)), pixels: null });
  }
  return batches;
}

/** Returns a batch's patches cut from `frame` into a buffer of their own, 3 x SIDE x SIDE bytes a head; an
 *  AllocationError when the buffer cannot be allocated. */
function cutPatches(frame: Frame, batch: Batch): Uint8Array {
  const pixels = allocateBytes(batch.patches.length * PATCH_BYTES, "the head patches of a batch");
  batch.patches.forEach((patch, n) => sampleIntoUnchecked(patch, frame, pixels, n * PATCH_BYTES));
  return pixels;
}

/** Throws a TypeError unless the frame's data still holds `options.length` elements: its buffer was detached or resized
 *  `options.when`. */
function checkLength(frame: Frame, options: { length: number; when: string }): void {
  const { length, when } = options;
  if (frame.data.length !== length) throw new TypeError(`the frame's buffer was detached or resized while ${when}`);
}

/** Returns the data of a run's two outputs for a batch of `heads` heads, each output read once, laid out as the
 *  published model gives them: `gaze_direction` float32 of dimensions [heads, 3] and `kappa` float32 of dimensions
 *  [heads], each holding as many elements as its dimensions give; a ShapeError when an output is missing or has another
 *  type, other dimensions, or no data of that length. */
function readOutputs(
  outputs: Record<string, OrtTensor>,
  heads: number,
): { directions: ArrayLike<number>; kappas: ArrayLike<number> } {
  const { gaze_direction: directions, kappa } = outputs;
  return {
    directions: outputData(directions, { name: "gaze_direction", dims: [heads, 3] }),
    kappas: outputData(kappa, { name: "kappa", dims: [heads] }),
  };
}

/** Returns a component of a model's output as an error message shows it: a string quoted, so that it is not taken for
 *  the number it spells. */
function describeComponent(value: unknown): string {
  return typeof value === "string" ? JSON.stringify(value) : describeValue(value);
}

/** Returns the data of one output, read once, when it is a float32 tensor of exactly `options.dims` whose data holds as
 *  many elements as those dimensions give; otherwise a ShapeError naming the output. */
function outputData(
  output: OrtTensor | undefined,
  options: { name: string; dims: readonly number[] },
): ArrayLike<number> {
  const { name, dims: expected } = options;
  const type: unknown = output?.type,
    dims: unknown = output?.dims,
    data: unknown = output?.data;
  const shape =
    Array.isArray(dims) && dims.every((dim) => Number.isInteger(dim) && dim >= 0) ? (dims as number[]) : null;
  const length =
    (typeof data === "object" || typeof data === "function") && data !== null
      ? (data as { length?: unknown }).length
      : undefined;
  if (
    type !== "float32" ||
    shape === null ||
    shape.length !== expected.length ||
    !shape.every((dim, n) => dim === expected[n]) ||
    length !== expected.reduce((product, dim) => product * dim, 1)
  ) {
    const dimensions = shape === null ? describeValue(dims) : `[${shape.join(", ")}]`;
    throw new ShapeError(
      `the model's run gave ${name} of type ${describeValue(type)}, dimensions ${dimensions} and ${typeof length === "number" ? length : "no"} elements, expected float32 of dimensions [${expected.join(", ")}]`,
    );
  }
  return data as ArrayLike<number>;
}
