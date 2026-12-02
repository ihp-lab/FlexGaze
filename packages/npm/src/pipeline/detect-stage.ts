// The pipeline's first stage, in the "detect" worker: it reads each frame's pixels and finds its heads, hands the
// pixels (transferred) and the heads to the gaze stage, and goes on to the next frame while the gaze stage works on
// that one.
//
// Loading: it downloads and stores the runtime's WebAssembly binary and the detector's file, passes a copy of the
// binary to the gaze stage, and starts the detector, if any, reading a stored detector file only as it starts. Whether
// the load was canceled is asked again once the files are there, once the runtime is imported and once the backends are
// known, before the next step begins. Only once the detector runs (or at once, without one) does it tell the gaze
// stage, which then starts the model, so the two workers never create their sessions at the same time.
//
// Frames: a detector may keep the frame it is given, so when it ran, the gaze stage gets a copy of the pixels and the
// detector's frame is never transferred away, unless the detector retains no frame (a built-in one, or one the caller
// vouches for), whose frame's buffer is transferred. A cancel for a frame this stage no longer holds goes on to the
// gaze stage, behind the frame on the same channel. A frame canceled while its pixels are read goes no further, and one
// canceled while the detector runs is answered "cancelled" once the detector has settled.

import type { HeadDetector } from "../contracts/detector.js";
import type { Frame } from "../contracts/types.js";
import { findHeads, inferenceFailure } from "../engine/frame-steps.js";
import type { FrameScale } from "../engine/frame-steps.js";
import { PixelReader } from "../engine/pixel-reader.js";
import { ImageTooLargeError, runtimeAllocationFailureMark } from "../errors/error-classification.js";
import type { DeviceInfo } from "../estimator/common-options.js";
import { isPackageDetector } from "../loading/builtin-instances.js";
import { awaitAllOrThrow } from "../loading/startup.js";
import { importRuntimeModule } from "../runtime/runtime-loader.js";
import { importWebRuntime } from "../runtime/web-runtime.js";
import { PipelineStage } from "./pipeline-stage.js";
import type { StageLink } from "./pipeline-stage.js";
import type { DetectLoadMessage, FrameMessage, HandedFrame, ToGaze } from "./protocol.js";

/** The detect worker's stage. */
export class DetectStage extends PipelineStage<FrameMessage> {
  readonly #loadMessage: DetectLoadMessage;
  readonly #reader: PixelReader;
  #detector: HeadDetector | null = null;
  /** Whether the detector retains no frame once `detect` settles: a built-in one, or one the caller vouches for. */
  #detectorRetainsNoFrames = false;

  constructor(link: StageLink, load: DetectLoadMessage) {
    super(link, load);
    this.#loadMessage = load;
    this.#reader = new PixelReader(load.readLimit);
  }

  protected override async load(): Promise<void> {
    const { runtime, backends: requested, detector: spec } = this.#loadMessage;
    const startup = this.startup;
    const signal = this.loadController.signal;
    const [wasmFile, detectorFile] = await awaitAllOrThrow([
      runtime?.wasm ? startup.loadFile("runtime", runtime.wasm) : null,
      spec?.file ? startup.loadFile("detector", spec.file) : null,
    ]);
    const wasm = wasmFile === null ? null : await wasmFile();
    signal.throwIfAborted();
    const copy = wasm ? new Uint8Array(wasm) : null;
    this.#postToGaze({ type: "runtime", bytes: copy }, copy ? [copy.buffer] : []);
    const backends: { detector?: string } = {},
      devices: { detector?: DeviceInfo } = {};
    if (spec) {
      const ort =
        runtime === null
          ? await importWebRuntime(this.webGpu, { signal })
          : await importRuntimeModule(runtime, wasm, { signal });
      signal.throwIfAborted();
      const backendOrder = await startup.usableBackends(requested);
      signal.throwIfAborted();
      const started = await startup.startDetector(ort, { spec, file: detectorFile, backends: backendOrder });
      this.#detector = started.started;
      this.#detectorRetainsNoFrames = this.#loadMessage.detectorRetainsNoFrames || isPackageDetector(started.started);
      backends.detector = started.backend;
      if (started.device !== null) devices.detector = started.device;
    }
    this.#postToGaze({ type: "detector-started" });
    this.link.post({ type: "ready", backends, devices });
  }

  /** Reads one frame's pixels and heads and hands them on to the gaze stage. */
  protected override async work(id: number): Promise<void> {
    const taken = this.take(id);
    if (taken === null) return;
    const {
      message: { image, camera, boxes, maxHeads, returnBitmap, shrinkIfTooLarge },
      signal,
    } = taken;
    const bitmap = image.kind === "bitmap" ? image.bitmap : undefined;
    const since = runtimeAllocationFailureMark();
    try {
      signal.throwIfAborted();
      const size: [number, number] =
        image.kind === "bitmap" ? [image.bitmap.width, image.bitmap.height] : [image.width, image.height];
      const { frame, scale }: { frame: Frame; scale: FrameScale } =
        image.kind === "bitmap"
          ? await this.#reader.read(image.bitmap, { shrinkIfTooLarge, signal })
          : { frame: { data: image.data, width: image.width, height: image.height }, scale: { x: 1, y: 1 } };
      signal.throwIfAborted();
      const heads = await findHeads(this.#detector, frame, boxes, { maxHeads, scale, signal });
      signal.throwIfAborted();
      // A detector that ran may keep its frame, unless it retains none: the gaze stage gets pixels of its own, a copy
      // or the frame's own buffer transferred.
      const data =
        boxes === null && !this.#detectorRetainsNoFrames
          ? new Uint8ClampedArray(frame.data)
          : transferableBytes(frame.data);
      const handed: HandedFrame = {
        type: "frame",
        id,
        data,
        width: frame.width,
        height: frame.height,
        scale,
        camera,
        heads,
        size,
      };
      this.forget(id);
      if (returnBitmap && bitmap) {
        this.#postToGaze({ ...handed, bitmap }, [data.buffer, bitmap]);
      } else {
        bitmap?.close();
        this.#postToGaze(handed, [data.buffer]);
      }
    } catch (error) {
      this.forget(id);
      bitmap?.close();
      if (signal.aborted) this.link.post({ type: "cancelled", id });
      else if (error instanceof ImageTooLargeError) this.link.post({ type: "too-large", id, message: error.message });
      else this.postError(inferenceFailure(error, { since }), id);
    }
  }

  protected override owned(): readonly { close(): Promise<void> }[] {
    return this.#detector === null ? [] : [this.#detector];
  }

  protected override receiveFrame(message: FrameMessage): void {
    this.queue(message, message.image.kind === "bitmap" ? message.image.bitmap : undefined);
  }

  protected override passCancelOn(id: number): void {
    this.#postToGaze({ type: "cancel", id });
  }

  #postToGaze(message: ToGaze, transfer: Transferable[] = []): void {
    this.link.port.postMessage(message, transfer);
  }
}

/** Returns RGBA bytes as a Uint8ClampedArray over a buffer of their own, ready to transfer: a view of the same buffer
 *  when the bytes already cover all of it, otherwise a copy. */
function transferableBytes(data: Uint8Array | Uint8ClampedArray): Uint8ClampedArray<ArrayBuffer> {
  const buffer = data.buffer;
  if (
    data instanceof Uint8ClampedArray &&
    buffer instanceof ArrayBuffer &&
    data.byteOffset === 0 &&
    data.byteLength === buffer.byteLength
  ) {
    return new Uint8ClampedArray(buffer);
  }
  return new Uint8ClampedArray(data);
}
