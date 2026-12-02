// The pipeline's second stage, in the "gaze" worker: it cuts the head patches of each frame the detect stage hands on
// and runs the FlexGaze model, working through the frames in the order they came, and answers the caller's thread, so
// results come back in order. Two sessions in one worker cannot run at the same time, which is why the stages are two
// workers.
//
// Loading: it downloads and stores the model, waits for the runtime's binary the detect stage passes on and loads the
// runtime, then waits for the detect stage to say its detector runs before it starts the model, reading a stored model
// file only then, and answers "ready". Whether the load was canceled is asked again once the files are there, once the
// runtime is imported and once the backends are known, before the next step begins.
//
// A frame canceled while the model runs it is answered "cancelled" only once the model has left its run, so the
// caller's thread counts it in flight until then.

import { gazeOfHeads, inferenceFailure } from "../engine/frame-steps.js";
import { runtimeAllocationFailureMark } from "../errors/error-classification.js";
import { awaitAllOrThrow } from "../loading/startup.js";
import type { FlexGazeModel } from "../model/flexgaze-model.js";
import { importRuntimeModule } from "../runtime/runtime-loader.js";
import { importWebRuntime } from "../runtime/web-runtime.js";
import { PipelineStage } from "./pipeline-stage.js";
import type { StageLink } from "./pipeline-stage.js";
import type { FrameMessage, GazeLoadMessage, HandedFrame, ResultMessage, ToGaze } from "./protocol.js";

/** The gaze worker's stage. */
export class GazeStage extends PipelineStage<HandedFrame> {
  readonly #loadMessage: GazeLoadMessage;
  /** Resolved with the runtime's binary the detect stage passes on, or null for none. */
  readonly #runtimeBytes = Promise.withResolvers<Uint8Array | null>();
  /** Resolved once the detect stage says its detector runs, or that it has none. */
  readonly #detectorStarted = Promise.withResolvers<void>();
  #model: FlexGazeModel | null = null;

  constructor(link: StageLink, load: GazeLoadMessage) {
    super(link, load);
    this.#loadMessage = load;
    link.port.onmessage = ({ data }: MessageEvent<ToGaze>) => {
      if (data.type === "runtime") this.#runtimeBytes.resolve(data.bytes);
      else if (data.type === "detector-started") this.#detectorStarted.resolve();
      else if (data.type === "frame") this.queue(data, data.bitmap);
      else this.cancel(data.id);
    };
  }

  protected override async load(): Promise<void> {
    const { runtime, backends: requested, model } = this.#loadMessage;
    const startup = this.startup;
    const signal = this.loadController.signal;
    const [modelFile, wasm] = await awaitAllOrThrow([
      startup.loadFile("model", model),
      this.untilAborted(this.#runtimeBytes.promise),
    ]);
    signal.throwIfAborted();
    const ort =
      runtime === null
        ? await importWebRuntime(this.webGpu, { signal })
        : await importRuntimeModule(runtime, wasm, { signal });
    signal.throwIfAborted();
    this.report({ item: "runtime", state: "ready" });
    const backendOrder = await startup.usableBackends(requested);
    signal.throwIfAborted();
    await this.untilAborted(this.#detectorStarted.promise);
    const started = await startup.startModel(ort, modelFile, backendOrder);
    this.#model = started.started;
    this.link.post({
      type: "ready",
      backends: { model: started.backend },
      devices: started.device === null ? {} : { model: started.device },
    });
  }

  /** Runs the FlexGaze model on a frame the detect stage handed on and answers the caller's thread. */
  protected override async work(id: number): Promise<void> {
    const taken = this.take(id);
    if (taken === null) return;
    const {
      message: { data, width, height, scale, camera, heads, size, bitmap },
      signal,
    } = taken;
    const since = runtimeAllocationFailureMark();
    try {
      signal.throwIfAborted();
      if (this.#model === null) throw new Error("the model is not running");
      // The pixels were transferred to this worker, and nothing else holds them.
      const predictions = await gazeOfHeads(
        this.#model,
        { frame: { data, width, height }, camera, heads },
        { scale, frameUnchangedUntilSettled: true, signal },
      );
      const result: ResultMessage = {
        type: "result",
        id,
        predictions,
        headsFound: heads.headsFound,
        width: size[0],
        height: size[1],
      };
      this.forget(id);
      if (bitmap) this.link.post({ ...result, bitmap }, [bitmap]);
      else this.link.post(result);
    } catch (error) {
      this.forget(id);
      bitmap?.close();
      if (signal.aborted) this.link.post({ type: "cancelled", id });
      else this.postError(inferenceFailure(error, { since }), id);
    }
  }

  protected override owned(): readonly { close(): Promise<void> }[] {
    return this.#model === null ? [] : [this.#model];
  }

  /** The caller's thread sends frames to the detect stage only. */
  protected override receiveFrame(message: FrameMessage): void {
    if (message.image.kind === "bitmap") message.image.bitmap.close();
    this.postFatal(new Error("the gaze stage takes frames only from the detect stage"));
  }
}
