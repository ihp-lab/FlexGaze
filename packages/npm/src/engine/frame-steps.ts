// The two steps of one frame, shared by both engines and both pipeline stages, so that they all compute the same way:
// find the heads (the given boxes, or the detector's), then the gaze of each head. A frame may be read below the
// image's size (an image too large to read whole), at a scale of its own on each axis; boxes and the camera are scaled
// into the frame's pixels for the work, each axis by its own scale, and boxes come back in the image's pixels the same
// way.
//
// An ONNX Runtime allocation failure counts as memory running out only when the package's own call into ONNX Runtime
// threw it while this frame was worked on; anything else a frame fails with is classified by its shape alone.
//
// What a detector gives is copied into heads of plain numbers before anything else reads it, so nothing else its
// objects carry crosses to the gaze worker or changes the ranking; a NaN score, which cannot be ranked, fails the
// frame.
//
// A detector may keep the frame it was given and change it later. The model reads a frame batch by batch only where
// nothing but the package holds it: boxes the caller gave, a detector that retains no frame (a built-in one, or one the
// caller vouches for), or the gaze worker's own pixels; otherwise every head patch is cut right after detection.

import { Camera, scaleCamera } from "../camera/camera.js";
import type { DetectedHead, HeadDetector } from "../contracts/detector.js";
import type { Box, CameraIntrinsics, Frame, GazePrediction } from "../contracts/types.js";
import { readDetectedHead } from "../core/inputs.js";
import { ImageTooLargeError, failure, isAllocationFailure } from "../errors/error-classification.js";
import type { FlexGazeModel } from "../model/flexgaze-model.js";

/** The heads of one frame. Plain data: the pipeline hands it from one worker to the other. */
export interface FrameHeads {
  /** The boxes to run, in the frame's pixels. */
  boxes: Box[];
  /** The detection score of each head, or null when the boxes were given. */
  scores: number[] | null;
  /** How many heads the detector found before `maxHeads`, or the number of boxes given. */
  headsFound: number;
}

/** How a frame's pixels map to the image's: the frame's width over the image's (`x`) and its height over the image's
 *  (`y`); both 1 for an image read whole. */
export interface FrameScale {
  readonly x: number;
  readonly y: number;
}

/** The scale of an image read whole. */
const WHOLE: FrameScale = Object.freeze({ x: 1, y: 1 });

/** Returns the heads to run in a frame: the given boxes scaled to the frame, or copies of the detector's heads
 *  (`readDetectedHead`), highest score first (ties in the detector's order), at most `maxHeads`.
 *  @param boxes the call's boxes in the image's pixels, or null to have the detector find the heads.
 *  @param options.maxHeads the most detected heads to keep; Infinity when left out.
 *  @param options.scale the frame's scale of the image; 1 on both axes when left out.
 *  @param options.signal the call's signal, handed to the detector and checked after it. */
export async function findHeads(
  detector: HeadDetector | null,
  frame: Frame,
  boxes: readonly Box[] | null,
  options: { maxHeads?: number; scale?: FrameScale; signal?: AbortSignal } = {},
): Promise<FrameHeads> {
  const { maxHeads = Infinity, scale = WHOLE, signal } = options;
  if (boxes !== null) {
    const scaled = boxes.map(([x0, y0, x1, y1]): Box => [x0 * scale.x, y0 * scale.y, x1 * scale.x, y1 * scale.y]);
    return { boxes: scaled, scores: null, headsFound: scaled.length };
  }
  if (detector === null) throw new TypeError("without a detector, every estimate call gives boxes");
  const found = await detector.detect(frame, { signal });
  signal?.throwIfAborted();
  const detected: DetectedHead[] = [];
  for (const head of found) detected.push(readDetectedHead(head));
  detected.sort((a, b) => b.score - a.score);
  const kept = detected.slice(0, maxHeads);
  return { boxes: kept.map((head) => head.box), scores: kept.map((head) => head.score), headsFound: detected.length };
}

/** Returns the predictions for the heads of a frame, with boxes back in the image's pixels and each detection score
 *  attached as `detectionScore`. It settles only once the model has really stopped working on the frame, so a canceled
 *  frame rejects with the signal's reason only then.
 *  @param options.scale the frame's scale of the image; 1 on both axes when left out.
 *  @param options.frameUnchangedUntilSettled whether only the package holds the frame, so that the model may read it
 *    batch by batch; otherwise every head patch is cut at once.
 *  @param options.signal the call's signal. */
export async function gazeOfHeads(
  model: FlexGazeModel,
  input: GazeInput,
  options: { scale?: FrameScale; frameUnchangedUntilSettled?: boolean; signal?: AbortSignal } = {},
): Promise<GazePrediction[]> {
  const { scale = WHOLE, frameUnchangedUntilSettled = false, signal } = options;
  const {
    frame,
    camera,
    heads: { boxes, scores },
  } = input;
  const imageCamera = new Camera(camera.matrix, camera.distortion);
  const frameCamera = scale.x === 1 && scale.y === 1 ? imageCamera : scaleCamera(imageCamera, scale);
  const predictions = await model.predict(frame, frameCamera, boxes, { frameUnchangedUntilSettled, signal });
  return predictions.map((p, n) => ({
    ...p,
    box: [p.box[0] / scale.x, p.box[1] / scale.y, p.box[2] / scale.x, p.box[3] / scale.y],
    ...(scores ? { detectionScore: scores[n] } : {}),
  }));
}

/** Returns the failure of running one frame, or the signal's reason when the call was canceled; an image too large to
 *  read fails it as its ImageTooLargeError. An ONNX Runtime allocation failure counts as memory running out only when
 *  the package's own call into ONNX Runtime threw it after `options.since`.
 *  @param options.signal the call's signal, if any.
 *  @param options.since the mark taken as the frame's work started (`runtimeAllocationFailureMark`). */
export function inferenceFailure(error: unknown, options: { signal?: AbortSignal; since: number }): unknown {
  const { signal, since } = options;
  if (signal?.aborted) return signal.reason;
  if (error instanceof ImageTooLargeError) return error;
  return failure("inference", null, error, { since });
}

/** Returns a copy of a frame holding just its own bytes, not the rest of a buffer its data may view; the copy shares
 *  nothing with the caller's frame. A copy that cannot be allocated (`isAllocationFailure`) is an OutOfMemoryError of
 *  stage "inference"; anything else that fails it is thrown as it is. */
export function copyFrame(frame: Frame): { data: Uint8ClampedArray<ArrayBuffer>; width: number; height: number } {
  try {
    return { data: new Uint8ClampedArray(frame.data), width: frame.width, height: frame.height };
  } catch (error) {
    if (!isAllocationFailure(error)) throw error;
    throw failure("inference", null, error);
  }
}

/** What the gaze of a frame's heads is computed from. */
interface GazeInput {
  /** The frame's pixels, at the scale given with them. */
  readonly frame: Frame;
  /** The camera at the image's size. */
  readonly camera: CameraIntrinsics;
  readonly heads: FrameHeads;
}
