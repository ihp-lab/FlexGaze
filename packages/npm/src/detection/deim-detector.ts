// The built-in head detector, DEIM-Wholebody28 by Katsuya Hyodo (PINTO_model_zoo 465, Apache-2.0), a 28-class
// person-part detector of which the head class is used. The module's default export is the DeimDetector class (also
// exported by name), whose static side is the module's head detector factory: FlexGaze imports the module a DEIM spec
// names and checks and calls it exactly as it does a detector module written outside the package. Its ONNX files come
// from the author's own release archives and are checked against pinned SHA-256 digests.
//
// The graph stretches its input to a square, so the frame is padded with gray 114 at the right or bottom first, as BGR
// planes. The graph's first node resizes the input to 640 x 640 by nearest neighbor (asymmetric, floor); the frame is
// sampled here by the same rule, so the tensor is 640 x 640 whatever the frame size and the result equals feeding the
// full padded square. Boxes come back in the frame's own continuous pixel coordinates, highest score first.
//
// The graph's output must be a float32 tensor of rows of six values (class, x0, y0, x1, y1, score), its last dimension
// 6 and its data holding every element its dimensions give. Any other output, a row whose class is not an integer, or a
// head row whose box or score is not finite fails the call, a warm-up's included, with a ShapeError (a TypeError). An
// output in which no head scores at the threshold finds no heads.

import type {
  DetectOptions,
  DetectedHead,
  HeadDetectorFactory,
  HeadDetectorFactoryContext,
  HeadDetectorSpec,
} from "../contracts/detector.js";
import type { ArchivedFile, Box, Frame } from "../contracts/types.js";
import { iou } from "../core/boxes.js";
import { readFrame, readSessionOptions, readSignal } from "../core/inputs.js";
import { ShapeError, callRuntimeSync, describeValue } from "../errors/error-classification.js";
import { markPackageDetector } from "../loading/builtin-instances.js";
import { PACKAGE_MODULES } from "../loading/builtin-modules.js";
import type { OrtNamespace, OrtSession, OrtSessionOptions, OrtTensor } from "../runtime/ort.js";
import { releaseAfterAbort } from "../runtime/sessions.js";
import { OrtHeadDetector } from "./ort-head-detector.js";

/** What `DeimDetector.create` is given when called directly. */
export interface DeimStartContext {
  /** The ONNX Runtime namespace to run on, configured by the caller. */
  readonly ort: OrtNamespace;
  /** The bytes of a DEIM-Wholebody28 .onnx file, checked by the caller, as `FileDownloader` gives them. */
  readonly fileBytes: Uint8Array;
  /** Session options, such as the execution providers to run on. */
  readonly sessionOptions?: OrtSessionOptions | null;
  /** Aborts starting: once ONNX Runtime has answered, a session it gave is released and the promise rejects with the
   *  signal's reason. */
  readonly signal?: AbortSignal;
}

/** Thresholds of the DEIM detector. */
export interface DeimThresholds {
  /** Heads scoring below this are dropped. */
  scoreThreshold: number;
  /** A box overlapping a better-scoring one by more than this intersection over union is dropped. */
  iouThreshold: number;
}

/** Options of `DeimDetector.spec`. */
export interface DeimSpecOptions extends DeimThresholds {
  /** Which DEIM_MODELS entry: "n" is smaller and faster, "s" finds more heads. */
  size: "n" | "s";
}

const ARCHIVE_BASE_URL = "https://s3.ap-northeast-2.wasabisys.com/pinto-model-zoo/465_DEIM-Wholebody28/";

/** The two sizes of DEIM-Wholebody28, from the author's release archives, pinned by SHA-256. The catalog and its
 *  entries are frozen. */
export const DEIM_MODELS: { readonly n: Readonly<ArchivedFile>; readonly s: Readonly<ArchivedFile> } = Object.freeze({
  n: Object.freeze({
    kind: "archive-member",
    url: ARCHIVE_BASE_URL + "resources_n.tar.gz",
    member: "deim_hgnetv2_n_wholebody28_1250query.onnx",
    sha256: "86e002a179349fb0a60747ffd378c0f026ee5ec4677d66edd63fc0d4eb2ca40f",
    size: 15394107,
    downloadSize: 13960000,
  }),
  s: Object.freeze({
    kind: "archive-member",
    url: ARCHIVE_BASE_URL + "resources_s.tar.gz",
    member: "deim_hgnetv2_s_wholebody28_ft_1250query.onnx",
    sha256: "8fb5633f433f10728d831158dee19fbcae3b654b231371b59f2e7a405d4642a0",
    size: 41602191,
    downloadSize: 75740979,
  }),
});

/** The side of the graph's square input. */
const SIDE = 640;
/** The gray level the frame is padded with. */
const PAD_LEVEL = 114;

/** The DEIM head detector. High level: `detector: DeimDetector.spec({ size, scoreThreshold, iouThreshold })` in
 *  `FlexGaze.create`. Low level: `await DeimDetector.create({ ort, fileBytes }, thresholds)` on the caller's thread.
 *  Heads scoring below `scoreThreshold` are dropped, and so is a box overlapping a better-scoring one by more than
 *  `iouThreshold` intersection over union. `close()` stops taking calls at once (later ones reject with an
 *  InvalidStateError) and releases the session once the runs in flight end; calling it again returns the same promise.
 *  A detector of your own implements `HeadDetector` rather than extending this class: FlexGaze treats a subclass as a
 *  DeimDetector. */
export class DeimDetector extends OrtHeadDetector {
  /** FlexGaze starts the detector on each of the caller's backends in turn. */
  static readonly backendSelection = "flexgaze";
  /** The head class of DEIM-Wholebody28. */
  static readonly HEAD_CLASS = 7;

  protected override readonly label = "DEIM detector";
  /** The score threshold in float32, as the graph's scores are compared. */
  readonly #scoreThreshold: number;
  readonly #iouThreshold: number;

  private constructor(ort: OrtNamespace, session: OrtSession, thresholds: DeimThresholds) {
    super(ort, session);
    this.#scoreThreshold = Math.fround(thresholds.scoreThreshold);
    this.#iouThreshold = thresholds.iouThreshold;
    // Every DeimDetector is a built-in detector and retains no frame once `detect` settles: `feeds` copies the frame
    // into a tensor of its own before `detect` awaits anything, `heads` reads only the frame's width and height, and
    // nothing keeps the frame or its pixels or writes to them.
    markPackageDetector(this);
  }

  /** Starts a DEIM detector from the bytes of a DEIM-Wholebody28 .onnx file
   *  (`new FileDownloader().download(DEIM_MODELS.n)`, with FileDownloader from `flexgaze`). The context's session
   *  options are copied when this is called. When the signal aborts, the promise rejects with its reason once ONNX
   *  Runtime has answered and what it gave is released. The context's `fileBytes` are handed to ONNX Runtime as they
   *  are, and ONNX Runtime may detach their buffer. FlexGaze calls it the same way, as the module's factory, with the
   *  bytes of the spec's file and the session options of the backend being tried. */
  static create(context: DeimStartContext, thresholds: DeimThresholds): Promise<DeimDetector>;
  static create(context: HeadDetectorFactoryContext, thresholds: DeimThresholds): Promise<DeimDetector>;
  static async create(
    context: DeimStartContext | HeadDetectorFactoryContext,
    thresholds: DeimThresholds,
  ): Promise<DeimDetector> {
    const { ort, fileBytes, sessionOptions: givenOptions, signal: givenSignal } = context;
    if (fileBytes === null) throw new TypeError("the DEIM detector has no .onnx file");
    const checkedThresholds = readThresholds(thresholds);
    const sessionOptions = readSessionOptions(givenOptions, "sessionOptions");
    const signal = readSignal(givenSignal, "signal");
    const detector = await OrtHeadDetector.start(
      ort,
      fileBytes,
      (session) => new DeimDetector(ort, session, checkedThresholds),
      {
        sessionOptions,
        signal,
      },
    );
    // A cancel that arrives while the started detector is handed over is not swallowed.
    if (signal?.aborted) {
      await releaseAfterAbort(() => detector.close().catch(() => {}), { signal });
      throw signal.reason;
    }
    return detector;
  }

  /** Returns the spec of a DEIM detector for `FlexGaze.create`. */
  static spec(options: DeimSpecOptions): HeadDetectorSpec<DeimThresholds> {
    const { scoreThreshold, iouThreshold, size } = (options ?? {}) as Partial<DeimSpecOptions>;
    const thresholds = readThresholds({ scoreThreshold, iouThreshold });
    if (size !== "n" && size !== "s") throw new TypeError(`a DEIM detector's size is "n" or "s", got ${String(size)}`);
    return { moduleUrl: PACKAGE_MODULES.detection, options: thresholds, file: DEIM_MODELS[size] };
  }

  /** Returns the detector's input tensor data for a frame: padded to a square with gray 114, BGR planes, sampled to 640
   *  x 640 as the graph's own nearest-neighbor resize does. */
  static preprocess(frame: Frame): Float32Array {
    return inputData(readFrame(frame));
  }

  /** Runs one detection on a blank 64 x 48 frame. */
  async warmUp(options: DetectOptions = {}): Promise<void> {
    await this.detect({ data: new Uint8ClampedArray(4 * 64 * 48), width: 64, height: 48 }, options);
  }

  protected override feeds(frame: Frame): Record<string, OrtTensor> {
    const data = inputData(frame);
    const input = callRuntimeSync(() => new this.ort.Tensor("float32", data, [1, 3, SIDE, SIDE]));
    return { [this.session.inputNames[0]]: input };
  }

  protected override heads(outputs: Record<string, OrtTensor>, frame: Frame): DetectedHead[] {
    const name = this.session.outputNames[0];
    const rows = outputRows(outputs[name], name);
    const { width, height } = frame;
    const side = Math.max(width, height);
    const clip = (v: number): number => Math.min(1, Math.max(0, v)) * side;
    const found: DetectedHead[] = [];
    for (let n = 0; n + 5 < rows.length; n += 6) {
      if (!Number.isInteger(rows[n]))
        throw new ShapeError(`the DEIM detector's run gave ${name} a row of class ${rows[n]}, expected an integer`);
      if (rows[n] !== DeimDetector.HEAD_CLASS) continue;
      const values = [rows[n + 1], rows[n + 2], rows[n + 3], rows[n + 4], rows[n + 5]];
      if (!values.every(Number.isFinite))
        throw new ShapeError(
          `the DEIM detector's run gave ${name} a head row of box [${values.slice(0, 4).join(", ")}] and score ${values[4]}, expected finite numbers`,
        );
      if (!(rows[n + 5] >= this.#scoreThreshold)) continue;
      const box: Box = [
        Math.min(clip(rows[n + 1]), width),
        Math.min(clip(rows[n + 2]), height),
        Math.min(clip(rows[n + 3]), width),
        Math.min(clip(rows[n + 4]), height),
      ];
      if (box[2] > box[0] && box[3] > box[1]) found.push({ box, score: rows[n + 5] });
    }
    found.sort((a, b) => b.score - a.score);
    const kept: DetectedHead[] = [];
    for (const head of found) {
      if (kept.every((k) => iou(head.box, k.box) <= this.#iouThreshold)) kept.push(head);
    }
    return kept;
  }
}

/** The module's head detector factory: the DeimDetector class itself, checked against the contract. */
export default DeimDetector satisfies HeadDetectorFactory<DeimThresholds>;

/** Returns a copy of the thresholds; throws a TypeError unless both are finite numbers. */
function readThresholds(thresholds: unknown): DeimThresholds {
  const { scoreThreshold, iouThreshold } = (thresholds ?? {}) as Partial<Record<keyof DeimThresholds, unknown>>;
  if (!(
    typeof scoreThreshold === "number" &&
    Number.isFinite(scoreThreshold) &&
    typeof iouThreshold === "number" &&
    Number.isFinite(iouThreshold)
  )) {
    throw new TypeError("the DEIM detector takes a scoreThreshold and an iouThreshold, finite numbers");
  }
  return { scoreThreshold, iouThreshold };
}

/** Returns the detector's input tensor data for a frame `readFrame` has read, as `DeimDetector.preprocess` gives it. */
function inputData(frame: Frame): Float32Array {
  const { data, width, height } = frame;
  const side = Math.max(width, height),
    plane = SIDE * SIDE;
  const scale = Math.fround(SIDE / side);
  const source = new Int32Array(SIDE);
  for (let d = 0; d < SIDE; d++) source[d] = Math.min(side - 1, Math.floor(Math.fround(d / scale)));
  const out = new Float32Array(3 * plane);
  for (let y = 0; y < SIDE; y++) {
    const sy = source[y];
    for (let x = 0; x < SIDE; x++) {
      const sx = source[x],
        o = y * SIDE + x;
      if (sx < width && sy < height) {
        const p = (sy * width + sx) * 4;
        out[o] = data[p + 2];
        out[o + plane] = data[p + 1];
        out[o + 2 * plane] = data[p];
      } else out[o] = out[o + plane] = out[o + 2 * plane] = PAD_LEVEL;
    }
  }
  return out;
}

/** Returns the data of the graph's output when it is laid out as the decoder reads it: a float32 tensor of at least two
 *  dimensions, the last of them 6, whose data holds as many elements as its dimensions give, so that it is whole rows
 *  of six values (class, x0, y0, x1, y1, score), or none. Otherwise throws a ShapeError naming the output. */
function outputRows(output: OrtTensor | undefined, name: string): ArrayLike<number> {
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
    shape.length < 2 ||
    shape[shape.length - 1] !== 6 ||
    length !== shape.reduce((product, dim) => product * dim, 1)
  ) {
    const dimensions = shape === null ? describeValue(dims) : `[${shape.join(", ")}]`;
    throw new ShapeError(
      `the DEIM detector's run gave ${name} of type ${describeValue(type)}, dimensions ${dimensions} and ${typeof length === "number" ? length : "no"} elements, expected float32 rows of 6 values`,
    );
  }
  return data as ArrayLike<number>;
}
