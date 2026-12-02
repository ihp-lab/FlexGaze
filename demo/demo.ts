// The live demo on the project page, built inside #demo-root. Three screens: setup (on the left the input and the
// picture chosen, on the right the head source, the model, where they run and the camera intrinsics), loading (one
// progress bar per download) and run (the picture with its predictions drawn over it, the color ramp, every head's yaw
// and pitch, and the view settings). Nothing is downloaded before the visitor starts. Going back to setup keeps the
// loaded models; they are replaced only when another model or another place to run them is chosen, or after they fail
// on a frame. Choosing Camera turns the camera on, choosing another input turns it off; it is also off while the page
// is hidden.

import {
  Camera,
  FLEXGAZE_MODELS,
  FlexGaze,
  FlexGazeError,
  GpuLostError,
  KAPPA_SCALE,
  ModelLoadError,
  OutOfMemoryError,
  UnsupportedEnvironmentError,
  WorkerCrashError,
  pitchDegrees,
  vmfHalfAngle,
  yawDegrees,
} from "flexgaze";
import type {
  ArchivedFile,
  BackendSpec,
  Box,
  BrowserGazeResult,
  DeviceInfo,
  Direction,
  GazePrediction,
  LoadItem,
  PinnedFile,
} from "flexgaze";
import { CacheStorageFileStore } from "flexgaze/browser";
import { DEIM_MODELS, DeimDetector } from "flexgaze/detection";
import { ArrowLengthEstimator, Overlay, arrowColor, awayAngleFraction, hexColor } from "flexgaze/drawing";
import { GaussianGazeSmoother, GreedyHeadTracker, HeadNumbering } from "flexgaze/tracking";
import type { GazeSmoother, HeadTracker } from "flexgaze/tracking";
import { CameraFeed } from "./camera-feed.js";
import { INTAKE_TEMPLATE, Intake } from "./intake.js";
import type { InputKind, LinkedFile, LoadInputFile, Origin, ShownError } from "./intake.js";
import { IntrinsicsForm, renderIntrinsicsForm } from "./intrinsics.js";
import type { ChoiceOptions } from "./intrinsics.js";
import { GazeColorRamp, RAMP_TEMPLATE, READOUT_TEMPLATE, Readout, kappaText, signedDegrees } from "./readout.js";
import type { Row } from "./readout.js";
import { RUNTIME_ENV, RUNTIME_MODULE_URL, RUNTIME_WASM } from "./runtime.js";
import { CameraSource, FpsMeter, ImageSource, canvas, formatRate, frameGivenUp, openVideo } from "./sources.js";
import type { CameraDevice } from "./sources.js";
import type { Lens, VideoFrameStamp, WebCodecsVideoSource } from "./webcodecs-video-source.js";

const FILES: Readonly<Record<FileId, PinnedFile | ArchivedFile>> = {
  runtime: RUNTIME_WASM,
  n: DEIM_MODELS.n,
  s: DEIM_MODELS.s,
  small: FLEXGAZE_MODELS.small[0],
  base: FLEXGAZE_MODELS.base[0],
};
const NAMES: Readonly<Record<FileId, string>> = {
  runtime: "Runtime",
  n: "DEIM n",
  s: "DEIM s",
  small: "FlexGaze-S",
  base: "FlexGaze-B",
};
const BACKENDS: Readonly<Record<string, [string, string]>> = {
  webgpu: ["GPU", "the GPU (WebGPU)"],
  wasm: ["CPU", "the CPU (WebAssembly)"],
};
// The Run on choices, each with the backends FlexGaze tries in turn for the detector and the model alike. "gpu" is the
// one GPU choice when the browser gives the same GPU for either power preference, or a GPU for only one of them.
const RUN_ON: Readonly<Record<RunOn, readonly (string | BackendSpec)[]>> = {
  gpu: [{ name: "webgpu", powerPreference: "high-performance" }, "wasm"],
  fast: [{ name: "webgpu", powerPreference: "high-performance" }, "wasm"],
  "low-power": [{ name: "webgpu", powerPreference: "low-power" }, "wasm"],
  cpu: ["wasm"],
};
const ONE_GPU_NOTE = "The browser chooses the graphics card.";
// Downloads are kept in this Cache Storage cache, and counted and removed there.
const CACHE_NAME = "flexgaze-demo-files";
// DEIM drops heads whose detection score is below HEAD_SCORE_THRESHOLD, and boxes overlapping a better-scoring one by
// more than HEAD_IOU_THRESHOLD intersection over union.
const HEAD_SCORE_THRESHOLD = 0.35;
const HEAD_IOU_THRESHOLD = 0.6;
const MESSAGES = {
  download: "The download failed.",
  load: "FlexGaze could not load. Check your connection and reload the page.",
  start: "This model could not be started on this device.",
  inference: "Processing stopped after an error.",
  video: "The video stopped responding.",
  file: "The file could not be opened.",
  camera: "The camera could not be opened.",
  cameraEnded: "The camera stopped.",
  videoOff: "This browser cannot play videos in the demo.",
  browser: "This browser cannot run the demo.",
  memoryRun: "Processing stopped: out of memory.",
  lostRun: "Processing stopped: the GPU was lost.",
  crashRun: "Processing crashed, likely out of memory.",
};
const CRASH_LOADING = "Loading crashed, likely out of memory.";
const CRASH_RUNNING = "The last run crashed, likely out of memory.";
// Kept in sessionStorage while models load (the models loading) and while a run is on the run screen ({ stage:
// "running" }), so that a tab that crashes meanwhile is noticed when the page opens again; leaving the run, or the
// page, clears it.
const MARK_KEY = "flexgaze-demo-starting";
const markStore = {
  get: (): Mark | null => {
    try {
      return JSON.parse(sessionStorage.getItem(MARK_KEY) as string);
    } catch {
      return null;
    }
  },
  set: (value: Mark) => {
    try {
      sessionStorage.setItem(MARK_KEY, JSON.stringify(value));
    } catch {}
  },
  clear: () => {
    try {
      sessionStorage.removeItem(MARK_KEY);
    } catch {}
  },
};
// The view settings, which only change the drawing. A cone holds this coverage of the gaze directions the FlexGaze
// model finds likely, a von Mises-Fisher distribution whose concentration is KAPPA_SCALE times the predicted one.
// Smoothing averages each head over its recent frames with a Gaussian of this many frames. Arrow size scales the
// arrows' standard length; arrow opacity is that of the arrows, their glow and their cones.
const VIEW_START: Readonly<View> = { size: 100, opacity: 100, coverage: 50, smoothing: 0 };
// The sliders of the view settings, in the order shown: each one's range and how its reading reads.
const VIEW_SLIDERS: Readonly<Record<keyof View, ViewSlider>> = {
  size: { name: "arrow-size", label: "Arrow size", min: 50, max: 200, step: 10, text: percent },
  opacity: { name: "arrow-opacity", label: "Arrow opacity", min: 0, max: 100, step: 5, text: percent },
  coverage: { name: "cone", label: "Cone coverage", min: 10, max: 95, step: 5, text: percent },
  smoothing: { name: "smoothing", label: "Smoothing", min: 0, max: 5, step: 0.5, text: smoothingText },
};
// A camera finds at most this many heads, those the detector is surest of, so it keeps up.
const CAMERA_HEADS = 6;
const CAMERA_HEADS_NOTE = `Only the ${CAMERA_HEADS} surest heads are shown.`;
const DESCRIBE_DELAY_MS = 500;
const TOO_LARGE = "The image is too large.";
// Media times closer than this are the same frame.
const SAME_TIME = 1e-6;
const START_HINTS: Readonly<Record<string, string>> = {
  image: "Choose an image to start.",
  video: "Choose a video to start.",
};
const WELL_PROMPTS: Readonly<Record<string, string>> = {
  image: "Drop or paste an image here",
  video: "Drop a video here",
};
// The preview in the well is drawn at most this many pixels on its longer side.
const PREVIEW_SIDE = 1280;

const RESET_ICON =
  '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M8 3a5 5 0 1 1-4.6 3H1.8A6.5 6.5 0 1 0 8 1.5V0L5 2.5 8 5z" fill="currentColor"/></svg>';
const PLAY_ICON =
  '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M4.5 2.5v11l9-5.5z" fill="currentColor"/></svg>';
const PAUSE_ICON =
  '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M4 2.5h3v11H4zM9 2.5h3v11H9z" fill="currentColor"/></svg>';
const PREVIOUS_ICON =
  '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M3 3h2v10H3zM13 3v10L6 8z" fill="currentColor"/></svg>';
const NEXT_ICON =
  '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M11 3h2v10h-2zM3 3v10l7-5z" fill="currentColor"/></svg>';

const TEMPLATE = `
<form class="demo-setup" data-setup novalidate>
  <div class="demo-column" data-source-column>
    <fieldset class="demo-field">
      <legend>Input</legend>
      <div class="demo-segments">${choice("input", "image", "Image", { checked: true })}${choice("input", "video", "Video")}${choice("input", "camera", "Camera")}</div>
      <p class="demo-note" data-video-off hidden>${MESSAGES.videoOff}</p>
    </fieldset>
    <div class="demo-figure">
      <div class="demo-well" data-well tabindex="-1">
        <div class="demo-well-prompt" data-well-prompt>
          <strong data-well-text></strong>
          <p class="demo-note" data-well-detail hidden></p>
          <button type="button" class="demo-button" data-camera-retry hidden>Try again</button>
        </div>
        <div class="demo-well-view" data-well-view aria-hidden="true" hidden></div>
        <div class="demo-well-view" data-photo-view aria-hidden="true" hidden></div>
        <p class="demo-drop-prompt" data-drop-prompt aria-hidden="true">Drop the file to open it.</p>
      </div>
      <p class="demo-note demo-facts" data-facts aria-hidden="true" hidden><span data-facts-name></span><span data-facts-size></span></p>
    </div>
    ${INTAKE_TEMPLATE}
    <select class="demo-select" data-camera-list aria-label="Camera" hidden></select>
    <p class="demo-note demo-alert" data-source-alert aria-hidden="true" hidden></p>
    <p class="sr-only" role="status" id="demo-source-note" data-source-note></p>
  </div>
  <div class="demo-column" data-screen="setup">
    <fieldset class="demo-field">
      <legend>Heads</legend>
      <div class="demo-segments">${choice("heads", "draw", "Draw boxes")}${choice("heads", "n", "DEIM n", { size: "n" })}${choice("heads", "s", "DEIM s", { size: "s", checked: true })}</div>
    </fieldset>
    <fieldset class="demo-field">
      <legend>Model</legend>
      <div class="demo-segments">${choice("model", "small", "FlexGaze-S", { size: "small" })}${choice("model", "base", "FlexGaze-B", { size: "base", checked: true })}</div>
      <p class="demo-note" data-stored hidden><span data-stored-size></span> stored in this browser. <button type="button" class="demo-link" data-remove>Remove stored files</button></p>
    </fieldset>
    <fieldset class="demo-field" data-run-on aria-describedby="demo-run-on-note">
      <legend>Run on</legend>
      <div class="demo-segments" data-run-on-choices>${choice("run-on", "cpu", "CPU")}${choice("run-on", "gpu", "GPU", { checked: true })}</div>
      <p class="demo-note demo-run-on-note" id="demo-run-on-note" data-run-on-note>${ONE_GPU_NOTE}</p>
    </fieldset>
    ${renderIntrinsicsForm(choice)}
    <div class="demo-start">
      <p class="demo-note demo-notice" data-last-attempt hidden></p>
      <p class="demo-note" id="demo-start-hint" data-start-hint hidden></p>
      <button type="submit" class="demo-button demo-primary demo-wide" data-start disabled>Start</button>
    </div>
  </div>
  <div class="demo-column" data-screen="loading" hidden>
    <h3 class="demo-heading">Loading</h3>
    <div class="demo-progress" data-progress></div>
    <div class="demo-start"><div class="demo-row">
      <button type="button" class="demo-button" data-cancel>Cancel</button>
      <button type="button" class="demo-button demo-primary" data-retry hidden>Retry</button>
      <button type="button" class="demo-button" data-back hidden>Back</button>
    </div></div>
  </div>
</form>
<div class="demo-run" data-screen="run" hidden>
  <div class="demo-stage"><div class="demo-picture" data-picture></div></div>
  <div class="demo-bar demo-bar-video" data-video-bar hidden>
    <button type="button" class="demo-button demo-icon" data-step="-1" aria-label="Previous frame" title="Previous frame">${PREVIOUS_ICON}</button>
    <button type="button" class="demo-button demo-icon" data-play aria-label="Play" title="Play">${PLAY_ICON}</button>
    <button type="button" class="demo-button demo-icon" data-step="1" aria-label="Next frame" title="Next frame">${NEXT_ICON}</button>
    <input type="range" class="demo-range" data-seek min="0" max="1" step="any" value="0" aria-label="Position">
    <span class="demo-time" data-time></span>
    <button type="button" class="demo-button demo-loop" data-loop aria-pressed="true">Loop</button>
    <button type="button" class="demo-button demo-fast" data-fast aria-pressed="false">As fast as computed</button>
  </div>
  <div class="demo-bar" data-camera-bar hidden>
    <button type="button" class="demo-button demo-icon" data-freeze aria-label="Freeze" title="Freeze (Space)" aria-keyshortcuts="Space">${PAUSE_ICON}</button>
    <select class="demo-select" data-camera-switch aria-label="Camera"></select>
    <button type="button" class="demo-button" data-mirror aria-pressed="true">Mirror</button>
  </div>
  <div class="demo-bar demo-bar-draw" data-draw-bar hidden>
    <button type="button" class="demo-button" data-draw aria-pressed="true">Draw</button>
    <button type="button" class="demo-button" data-undo>Undo</button>
    <button type="button" class="demo-button" data-clear>Clear</button>
    <button type="button" class="demo-button" data-whole>Whole image</button>
    <p class="demo-note">Drag on the picture to mark a head.</p>
  </div>
  <div class="demo-console">
    <section class="demo-block demo-legend" data-legend aria-labelledby="demo-legend-title">
      <div class="demo-block-head"><h3 class="demo-heading" id="demo-legend-title">Gaze direction</h3></div>
      ${RAMP_TEMPLATE}
    </section>
    <section class="demo-block demo-heads" data-heads aria-labelledby="demo-heads-title">
      <div class="demo-block-head"><h3 class="demo-heading" id="demo-heads-title">Heads</h3></div>
      ${READOUT_TEMPLATE}
      <p class="demo-note demo-heads-cap" data-head-cap hidden>${CAMERA_HEADS_NOTE}</p>
    </section>
    <section class="demo-block demo-view" aria-labelledby="demo-view-title">
      <div class="demo-block-head"><h3 class="demo-heading" id="demo-view-title">View</h3><button type="button" class="demo-button demo-icon" data-view-reset aria-label="Reset view settings" title="Reset view settings">${RESET_ICON}</button></div>
      <div class="demo-sliders">
        ${Object.values(VIEW_SLIDERS).map(slider).join("")}
      </div>
    </section>
  </div>
  <div class="demo-status">
    <div class="demo-status-text" data-status></div>
    <button type="button" class="demo-button" data-reset>Reset</button>
  </div>
</div>
<footer class="demo-colophon">
  <div class="demo-colophon-row">
    <p>Everything runs in this browser and nothing is uploaded.</p>
    <p>Built with the <a href="https://www.npmjs.com/package/flexgaze">flexgaze npm package</a>.</p>
  </div>
  <p>Head detection by <a href="https://github.com/PINTO0309/PINTO_model_zoo/tree/main/465_DEIM-Wholebody28">DEIM-Wholebody28</a> (Katsuya Hyodo, <a href="https://www.apache.org/licenses/LICENSE-2.0">Apache 2.0</a>). The paper used a different detector.</p>
</footer>
<p class="sr-only" aria-live="polite" data-announce></p>
<div class="sr-only" aria-live="polite" data-results></div>`;

/** Feeds frames from a source to FlexGaze and draws each result. `cameraFor(width, height)` is the camera for a frame
 *  of that size; `view()` the view settings; `maxHeads` the most heads found in a frame. Boxes are drawn by hand only
 *  on images. On videos and cameras the heads are linked into tracks across frames, numbered and smoothed along them; a
 *  frozen camera keeps the frame shown and draws it again when a view setting changes. `onDrawn(rows)` follows every
 *  drawing with one row per head, in the order of their numbers. A camera's frames are taken only while its `feed` is
 *  ready. Every frame is stamped when it is taken with the run's epoch (which freezing, going on and switching the
 *  camera raise) and with a camera's feed generation; a frame whose stamps are no longer current, or taken by a run
 *  stopped since, is neither shown nor has its failure reported. A camera that stops by itself and a worker that ends
 *  stop the run at once, whatever is in flight. */
class InferenceRun {
  alive = true;
  failed = false;
  frozen = false;
  // Whether the detector found more heads than were kept, in any frame of this run.
  capped = false;
  outputRate = new FpsMeter();
  headCount: number | null = null;
  // The media time of a video's frame whose results are shown, null before the first.
  shownTime: number | null = null;
  // How many results were drawn with the frame they were made for.
  framesShown = 0;
  readonly #flexGaze: FlexGaze;
  readonly #source: Picture;
  readonly #overlay: Overlay;
  #boxes: Box[] | null = null;
  readonly #onFail: InferenceRunOptions["onFail"];
  readonly #cameraFor: InferenceRunOptions["cameraFor"];
  readonly #view: InferenceRunOptions["view"];
  readonly #flight: Flight;
  // The camera's feed, null for an image or a video.
  readonly #feed: CameraFeed | null;
  readonly #maxHeads: number;
  readonly #onUpdate: InferenceRunOptions["onUpdate"];
  readonly #onDrawn: InferenceRunOptions["onDrawn"];
  readonly #onSettled: InferenceRunOptions["onSettled"];
  readonly #tracking: Tracking | null;
  readonly #arrowLengthEstimator: ArrowLengthEstimator | null;
  readonly #numbering: HeadNumbering | null;
  // Boxes drawn by hand keep the number they were drawn with: a new box takes the smallest number free, and no box is
  // renumbered when others come or go.
  readonly #boxNumbering: HeadNumbering<Box> | null;
  // The size the overlay was last given, that of the frames shown.
  #width = 0;
  #height = 0;
  #camera: Camera | null = null;
  // Frames being taken or processed, and the turn of the last one sent: results are shown in order.
  #taking = false;
  #turn: Promise<void> = Promise.resolve();
  #dirty = false;
  #predictions: GazePrediction[] = [];
  // The number of each prediction.
  #numbers: number[] = [];
  // The track of each prediction, while the frame is tracked.
  #trackIds: number[] = [];
  // Each drawn box with the prediction last made for it. A box is known by itself (its array), not by its corners.
  #drawn: [Box, GazePrediction][] = [];
  // Raised by every seek and step: a frame taken before it starts no track.
  #trackEpoch = 0;
  // The track epoch of the frame whose results are shown, and the time of the first frame taken in a track epoch: the
  // position a seek or a step sent the video to.
  #shownTrackEpoch: number | null = null;
  #soughtTaken: { epoch: number; time: number } | null = null;
  // Raised by every freeze, every going on and every switch of the camera: a frame taken before it is neither shown nor
  // has its failure reported.
  #runEpoch = 0;
  #frameIndex = 0;
  // Whether FlexGaze is asked to shrink an image too large for the browser to read.
  #shrink = false;
  #position: number | null = null;
  #tracked = false;

  constructor({
    flexGaze,
    source,
    overlay,
    cameraFor,
    view,
    boxes,
    flight,
    feed = null,
    maxHeads = Infinity,
    onUpdate,
    onDrawn,
    onFail,
    onSettled,
  }: InferenceRunOptions) {
    this.#flexGaze = flexGaze;
    this.#source = source;
    this.#overlay = overlay;
    this.#cameraFor = cameraFor;
    this.#view = view;
    this.#boxes = boxes;
    this.#flight = flight;
    this.#feed = feed;
    this.#maxHeads = maxHeads;
    this.#onUpdate = onUpdate;
    this.#onDrawn = onDrawn;
    this.#onFail = onFail;
    this.#onSettled = onSettled;
    this.#width = source.width;
    this.#height = source.height;
    const moving = source.kind !== "image";
    this.#tracking = moving ? defaultTracking() : null;
    this.#arrowLengthEstimator = moving ? new ArrowLengthEstimator() : null;
    this.#numbering = moving ? new HeadNumbering() : null;
    this.#boxNumbering = boxes ? new HeadNumbering() : null;
  }

  get flexGaze(): FlexGaze {
    return this.#flexGaze;
  }

  get source(): Picture {
    return this.#source;
  }

  get overlay(): Overlay {
    return this.#overlay;
  }

  /** The boxes drawn by hand, as setBoxes() last set them; null when the detector finds the heads. */
  get boxes(): Box[] | null {
    return this.#boxes;
  }

  get onFail(): InferenceRunOptions["onFail"] {
    return this.#onFail;
  }

  /** Processes a frame when one is ready: at once while fewer than FlexGaze's maxInFlight are in flight, none is being
   *  taken and a camera's feed is ready, or else as soon as one comes back or the camera is handed over. */
  request(): void {
    if (!this.alive || this.frozen) return;
    if (this.#taking || this.#flight.count >= this.flexGaze.maxInFlight || !this.#feedReady()) this.#dirty = true;
    else this.step();
  }

  /** Takes the next frame and sends it; the frame after it is taken while this one is processed. Results are shown in
   *  the order their frames were taken. */
  async step(): Promise<void> {
    this.#taking = true;
    this.#flight.count++;
    const trackEpoch = this.#trackEpoch,
      runEpoch = this.#runEpoch;
    // The feed's generation when the frame is taken; `current()` is the one test of whether the frame is shown and
    // whether its failure is reported.
    const feed = this.#feed,
      generation = feed?.generation;
    const current = () => this.alive && runEpoch === this.#runEpoch && (!feed || feed.generation === generation);
    let job: Promise<BrowserGazeResult>, time: number | null, boxes: Box[] | null, camera: Camera;
    // The frame taken, the run's to close until FlexGaze takes it, and a video frame's stamp.
    let held: ImageBitmap | null = null,
      videoStamp: VideoFrameStamp | undefined;
    // Whether Loop turned off let the video's frame go after it was taken, as present() tests too: such a frame is
    // neither drawn nor has its failure reported.
    const isVideoFrameDiscarded = () =>
      this.source.kind === "video" && !!videoStamp && this.source.isFrameDiscarded(videoStamp);
    try {
      // The frame's place is given back once the capture has ended, and the frame closed when it is no longer current.
      const { bitmap, returnBitmap, stamp: taken } = await this.source.capture();
      held = bitmap;
      videoStamp = taken;
      if (!current()) {
        // A frame no longer current is not sent.
        bitmap.close();
        this.#taking = false;
        this.#flight.count--;
        this.#onSettled();
        return;
      }
      // A video frame's own time, from its stamp: the position may already have moved on to a frame sought.
      time = this.source.kind === "video" ? (taken?.time ?? null) : null;
      if (time !== null && trackEpoch === this.#trackEpoch && this.#soughtTaken?.epoch !== trackEpoch)
        this.#soughtTaken = { epoch: trackEpoch, time };
      // The boxes drawn when the frame is taken, each the box itself; FlexGaze is sent their corners.
      boxes = this.boxes && [...this.boxes];
      camera = this.#cameraFor(bitmap.width, bitmap.height);
      job = this.flexGaze.estimate(bitmap, {
        camera: { matrix: camera.matrix, distortion: camera.distortion },
        boxes: boxes?.map((box): Box => [...box]),
        maxHeads: this.#maxHeads,
        returnBitmap,
        shrinkIfTooLarge: this.#shrink,
      });
    } catch (error) {
      // The frame could not be taken, the camera could not be prepared, or estimate threw before taking the frame. A
      // frame no longer current fails for no one.
      held?.close();
      this.#taking = false;
      this.#flight.count--;
      if (current()) this.failWith(error);
      this.#onSettled();
      return;
    }
    this.#taking = false;
    const turn = this.#turn;
    let done!: () => void;
    this.#turn = new Promise((resolve) => (done = resolve));
    this.next();
    try {
      // Every rejection closes the frame once: a call refused before FlexGaze takes the frame leaves it the run's, and
      // closing a frame FlexGaze already took does nothing.
      const result = await job.catch((error: unknown) => {
        held?.close();
        throw error;
      });
      try {
        await turn;
        // A frame no longer current is not shown, nor is a video's frame that Loop turned off let go.
        if (!current()) return;
        if (result.bitmap && this.source.kind === "video") {
          if (!this.source.present(result.bitmap, videoStamp)) return;
        } else if (result.bitmap) this.source.present!(result.bitmap);
      } finally {
        // Closed whether it was drawn, left out, or drawing it failed.
        result.bitmap?.close();
      }
      this.resize(result.width, result.height);
      this.#camera = camera;
      if (this.boxes) {
        // Boxes removed while this frame was processed are not drawn again.
        this.#drawn = boxes!.flatMap((box, n): [Box, GazePrediction][] =>
          this.boxes!.includes(box) ? [[box, result.predictions[n]]] : [],
        );
        this.#predictions = this.#drawn.map(([, prediction]) => prediction);
      } else {
        this.#predictions = result.predictions;
        if (result.headsFound > result.predictions.length) this.capped = true;
      }
      this.track(trackEpoch, time);
      this.shownTime = time;
      this.#shownTrackEpoch = trackEpoch;
      this.framesShown++;
      this.draw({ fresh: true });
      this.headCount = this.#predictions.length;
      this.outputRate.tick();
      this.#onUpdate();
    } catch (error) {
      await turn;
      // A frame no longer current, or a video's frame Loop turned off let go, fails for no one.
      if (current() && !isVideoFrameDiscarded()) this.failWith(error);
    } finally {
      done();
      this.#flight.count--;
      this.#onSettled();
    }
  }

  /** Takes the frame that waited, if there is room for it and a camera's feed is ready. */
  next(): void {
    if (
      !this.#dirty ||
      this.#taking ||
      this.#flight.count >= this.flexGaze.maxInFlight ||
      !this.alive ||
      this.frozen ||
      !this.#feedReady()
    )
      return;
    this.#dirty = false;
    this.step();
  }

  /** Draws the last results; `fresh` when their frame was just shown. */
  draw({ fresh = false }: { fresh?: boolean } = {}): void {
    if (!this.#camera) return;
    const { heads, boxes, boxNumbers, missing } = this.labeled();
    const { size, opacity } = this.#view();
    const length = { pictureSide: Math.max(this.#width, this.#height), factor: size / 100 };
    const standard = this.#arrowLengthEstimator
      ? this.#arrowLengthEstimator.standard(length)
      : ArrowLengthEstimator.forBoxes(
          this.#predictions.map((p) => p.box),
          length,
        );
    this.overlay.show(boxes, {
      heads,
      camera: this.#camera,
      standard,
      newFrame: fresh,
      numbers: boxNumbers,
      opacity: opacity / 100,
      still: this.still(),
    });
    const rows: Row[] = [
      ...heads.map((h, n) => ({
        number: h.number,
        color: hexColor(arrowColor(awayAngleFraction(h.direction))),
        yaw: yawDegrees(h.direction),
        pitch: pitchDegrees(h.direction),
        angle: awayAngleFraction(h.direction) * 180,
        kappa: this.#predictions[n]?.kappa,
      })),
      ...missing.map((number) => ({ number })),
    ].sort((a, b) => a.number - b.number);
    this.#onDrawn(rows);
  }

  /** Returns the heads to draw, as the predictions: { box, direction, halfAngle }, smoothed along their tracks when
   *  asked. */
  shown(): ShownHead[] {
    const coverage = this.#view().coverage / 100;
    const cone = (p: GazePrediction) => vmfHalfAngle(p.kappa * KAPPA_SCALE, coverage);
    const raw = (p: GazePrediction): ShownHead => ({ box: p.box, direction: p.direction, halfAngle: cone(p) });
    const smoother = this.#tracked ? this.#tracking!.smoother(this.#view().smoothing) : null;
    if (!smoother) return this.#predictions.map(raw);
    const { tracks } = this.#tracking!.tracker;
    return this.#trackIds.map(
      (id, n) =>
        smoother.smooth(tracks.get(id)!.readings, this.#frameIndex, (reading) => cone(reading.head)) ??
        raw(this.#predictions[n]),
    );
  }

  /** Returns the heads to draw, each with its number, and the numbers of the boxes and of the heads followed but not
   *  found: { heads, boxes, boxNumbers, missing }. */
  labeled(): { heads: NumberedHead[]; boxes: Box[]; boxNumbers: number[]; missing: number[] } {
    const heads = this.shown();
    if (this.boxes) {
      const boxNumbers = this.numberBoxes(this.boxes);
      const numberOf = (box: Box) => boxNumbers[this.boxes!.indexOf(box)];
      const numbered = heads.map((h, n) => ({ ...h, number: numberOf(this.#drawn[n][0]) }));
      const found = new Set(numbered.map((h) => h.number));
      return { heads: numbered, boxes: this.boxes, boxNumbers, missing: boxNumbers.filter((n) => !found.has(n)) };
    }
    const numbered = heads.map((h, n) => ({ ...h, number: this.#numbers[n] }));
    const found = new Set(this.#numbers);
    const missing = this.#tracked ? this.#numbering!.activeNumbers().filter((n) => !found.has(n)) : [];
    return { heads: numbered, boxes: numbered.map((h) => h.box), boxNumbers: numbered.map((h) => h.number), missing };
  }

  /** Returns the numbers of the boxes drawn by hand, each box known by itself (its array). */
  numberBoxes(boxes: Box[]): number[] {
    return this.#boxNumbering!.update(boxes, boxes, new Set(boxes));
  }

  /** Whether the picture holds still. */
  still(): boolean {
    return this.source.kind === "image" || (this.source.kind === "video" && !this.source.playing) || this.frozen;
  }

  /** Adds the frame's heads to their tracks and numbers them. An image's heads are numbered by detection score; a frame
   *  taken before a seek or a step is drawn as read, numbered from left to right; a frame earlier than the one before
   *  it (Loop, or playing again from the start) starts new tracks. */
  track(epoch: number, position: number | null): void {
    this.#tracked = false;
    const boxes = this.#predictions.map((p) => p.box);
    // A single picture numbers its heads by detection score, highest first.
    if (!this.#tracking && this.#predictions.every((p) => Number.isFinite(p.detectionScore))) {
      this.#numbers = HeadNumbering.byScore(
        boxes,
        this.#predictions.map((p) => p.detectionScore!),
      );
      return;
    }
    if (!this.#tracking || epoch !== this.#trackEpoch) {
      this.#numbers = HeadNumbering.leftToRight(boxes);
      return;
    }
    const { tracker } = this.#tracking;
    if (position !== null && this.#position !== null && !(position >= this.#position)) {
      tracker.reset();
      this.#numbering!.reset();
    }
    this.#position = position;
    const rate = this.source.kind === "video" ? this.source.frameRate() : null;
    if (rate) this.#tracking.frameRateChanged(rate);
    this.#trackIds = tracker.update(this.#predictions, ++this.#frameIndex);
    this.#numbers = this.#numbering!.update(this.#trackIds, boxes, new Set(tracker.tracks.keys()));
    this.#arrowLengthEstimator!.add(boxes);
    this.#tracked = true;
  }

  /** Stops for good on an error other than a frame the source gave up itself. */
  failWith(error: unknown): void {
    if (this.alive && !frameGivenUp(error)) {
      this.stop();
      this.failed = true;
      this.onFail(error);
    }
  }

  /** Starts the tracks afresh, as after a seek or a step. */
  resetTracks(): void {
    this.#trackEpoch++;
    this.#tracking?.tracker.reset();
    this.#numbering?.reset();
    this.#position = null;
    this.#tracked = false;
  }

  /** Follows the frame size, which a camera can change while it runs. An image keeps its own size; a camera or a video
   *  takes the size of its frames. */
  resize(width: number, height: number): void {
    if (width === this.#width && height === this.#height) return;
    this.#width = width;
    this.#height = height;
    this.overlay.setSize(width, height);
    if (this.source.kind !== "image") {
      this.source.width = width;
      this.source.height = height;
    }
  }

  /** Draws changed boxes at once, with the predictions of the boxes kept, and tells of the heads left as a processed
   *  frame does; the other boxes' predictions follow. */
  setBoxes(boxes: Box[]): void {
    this.#boxes = boxes;
    this.#drawn = this.#drawn.filter(([box]) => boxes.includes(box));
    this.#predictions = this.#drawn.map(([, prediction]) => prediction);
    if (this.#camera) {
      this.draw();
      this.headCount = this.#predictions.length;
      this.#onUpdate();
    } else
      this.overlay.show(boxes, {
        heads: [],
        camera: null,
        newFrame: false,
        numbers: this.numberBoxes(boxes),
      });
    this.request();
  }

  /** Holds the camera's picture and its results, or goes on. Only a camera freezes. Either way the frames in flight are
   *  no longer current. */
  setFrozen({ frozen }: { frozen: boolean }): void {
    if (frozen === this.frozen) return;
    this.frozen = frozen;
    this.invalidatePendingFrames();
    if (frozen) {
      this.#dirty = false;
      (this.source as CameraPicture).stop();
      this.draw();
    } else {
      this.resetTracks();
      this.outputRate = new FpsMeter();
      // A camera not ready yet is watched again once it is handed over (cameraOpened()).
      if (this.#feedReady()) (this.source as CameraPicture).start();
    }
  }

  /** Takes over the camera its feed opened, switched or reopened: unless the picture is frozen, the tracks start afresh
   *  with its first frame and its frames are watched again. */
  cameraOpened(): void {
    if (!this.alive || this.frozen) return;
    this.resetTracks();
    this.outputRate = new FpsMeter();
    if (this.#feedReady()) (this.source as CameraPicture).start();
  }

  /** Makes the frames being taken or processed no longer current, as when the camera is switched: they settle and make
   *  room for the next, but are neither shown nor have their failures reported. */
  invalidatePendingFrames(): void {
    this.#runEpoch++;
  }

  /** Goes on after FlexGaze refused the image as too large to read, asking it to shrink the image. */
  retryShrunk(): void {
    this.#shrink = true;
    this.alive = true;
    this.failed = false;
    this.request();
  }

  /** Whether `error`, the failure of a frame, is FlexGaze refusing an image too large for the browser to read (an Error
   *  named "ImageTooLargeError"), not already asked to shrink it. */
  tooLarge(error: unknown): boolean {
    return (
      this.source.kind === "image" && !this.#shrink && error instanceof Error && error.name === "ImageTooLargeError"
    );
  }

  /** Returns the position a video's bar shows: the time of the frame on screen, or, from a seek or a step until a frame
   *  taken after it is shown, the position the video was sent to. */
  barPosition(): number {
    if (this.shownTime !== null && this.#shownTrackEpoch === this.#trackEpoch) return this.shownTime;
    if (this.#soughtTaken?.epoch === this.#trackEpoch) return this.#soughtTaken.time;
    return (this.source as VideoPicture).position;
  }

  stop(): void {
    this.alive = false;
  }

  /** Whether frames may be taken: always for an image or a video, and for a camera while its feed is ready. */
  #feedReady(): boolean {
    return this.#feed?.ready ?? true;
  }
}

function mount(root: HTMLElement): void {
  if (!supported()) {
    root.innerHTML = `<p class="demo-message">${MESSAGES.browser}</p>`;
    return;
  }
  root.innerHTML = TEMPLATE;
  const $ = <E extends Element = HTMLElement>(selector: string) => root.querySelector<E>(selector)!;
  // Videos are read frame by frame through VideoFrame; without it, images and cameras still work.
  if (!("VideoFrame" in window)) {
    root.querySelector<HTMLInputElement>('input[name="input"][value="video"]')!.disabled = true;
    $("[data-video-off]").hidden = false;
  }
  const form = $<HTMLFormElement>("[data-setup]"),
    sourceColumn = $("[data-source-column]");
  const fileInput = $<HTMLInputElement>("[data-file]"),
    sourceNote = $("[data-source-note]"),
    sourceAlert = $("[data-source-alert]");
  const well = $("[data-well]"),
    wellView = $("[data-well-view]"),
    wellText = $("[data-well-text]"),
    wellDetail = $("[data-well-detail]"),
    photoView = $("[data-photo-view]");
  const facts = $("[data-facts]"),
    factsName = $("[data-facts-name]"),
    factsSize = $("[data-facts-size]");
  const cameraList = $<HTMLSelectElement>("[data-camera-list]"),
    cameraSwitch = $<HTMLSelectElement>("[data-camera-switch]"),
    cameraRetry = $("[data-camera-retry]");
  const startButton = $<HTMLButtonElement>("[data-start]"),
    startHint = $("[data-start-hint]"),
    removeButton = $("[data-remove]"),
    storedNote = $("[data-stored]");
  const statusText = $("[data-status]"),
    resetButton = $("[data-reset]"),
    picture = $("[data-picture]");
  const playButton = $("[data-play]"),
    seek = $<HTMLInputElement>("[data-seek]"),
    time = $("[data-time]");
  const stepButtons = root.querySelectorAll<HTMLButtonElement>("[data-step]");
  const loopButton = $("[data-loop]"),
    fastButton = $("[data-fast]"),
    mirrorButton = $("[data-mirror]"),
    drawButton = $("[data-draw]"),
    freezeButton = $("[data-freeze]");
  const sliders: Record<keyof View, HTMLInputElement> = {
    size: $("[data-arrow-size]"),
    opacity: $("[data-arrow-opacity]"),
    coverage: $("[data-cone]"),
    smoothing: $("[data-smoothing]"),
  };
  const readings: Record<keyof View, HTMLElement> = {
    size: $("[data-arrow-size-value]"),
    opacity: $("[data-arrow-opacity-value]"),
    coverage: $("[data-cone-value]"),
    smoothing: $("[data-smoothing-value]"),
  };
  const results = $("[data-results]"),
    headCap = $("[data-head-cap]");
  const drawChoice = $<HTMLInputElement>('input[name="heads"][value="draw"]');
  const readout = new Readout($("[data-heads]"));
  const ramp = new GazeColorRamp($("[data-legend]"));
  const store = new CacheStorageFileStore(CACHE_NAME);

  let flexGaze: FlexGaze | null = null;
  let source: Picture | null = null;
  let run: InferenceRun | null = null;
  let stored = new Map<string, number>();
  let statusTimer = 0;
  let describeTimer = 0;
  // The video frame read out last: its run and the run's count of results shown then.
  let described: { run: InferenceRun; frame: number } | null = null;
  let seeking = false;
  let opening: AbortController | null = null;
  let wasPlaying = false;
  // The models the loaded FlexGaze runs, null once it stops serving them; and the load in progress, aborted to give it
  // up.
  let served: Served | null = null;
  let loading: AbortController | null = null;
  // The calls in flight on the loaded FlexGaze, over all the runs on it.
  let flight: Flight = { count: 0 };
  // Settles once every FlexGaze let go of has closed and every load given up or failed has released what it took; a
  // load waits for it, so that models are never held twice at once.
  let releasing: Promise<void> = Promise.resolve();
  // Raised by every file being opened and every change of input; a file that is no longer the latest when it opens is
  // closed.
  let openRequest = 0;
  // The camera input's camera: every way it is turned on, switched, reopened or turned off goes through it, and it
  // alone says whether the camera is opening, open (ready to start on) or failed.
  const cameraFeed = new CameraFeed({
    onOpen: (opened, change) => showCamera(opened, change),
    onEnded: () => cameraFailed(MESSAGES.cameraEnded),
  });
  // The well's prompt while there is no picture: what is being opened and how much of it is read, or why the camera is
  // off.
  let wellState: WellState = { text: null, detail: null };
  // The view settings, kept for the page's life.
  const view: View = { ...VIEW_START };
  // The rows last drawn, for screen readers.
  let drawnRows: Row[] = [];
  // The status line, the video's controls, the readings and the ramp are written once an animation frame, however many
  // results come in between.
  let paintRequest = 0;
  const intrinsics = new IntrinsicsForm($<HTMLFieldSetElement>("[data-intrinsics]"), { onChange: () => refresh() });
  // The backends of the "gpu" choice, the one GPU choice; see findGpus().
  let singleGpuBackends = RUN_ON.gpu;
  // The browser's answer about its GPUs while it is awaited, null once it has come: a start on a GPU waits for it (see
  // begin()).
  let gpuProbe: Promise<void> | null = null;
  // Raised by every start, and by every way back to setup: a start that waited is given up once it is no longer the
  // latest.
  let startRequest = 0;
  // Raised by every count of the stored files: a count that comes after a later one is dropped.
  let storedRequest = 0;

  // ---- setup ----

  const intake = new Intake(root, {
    inputKind: () => value("input") as InputKind,
    choose: (kind) => {
      const choice = form.querySelector<HTMLInputElement>(`input[name="input"][value="${kind}"]`)!;
      if (choice.disabled) {
        // The note under the inputs says so already; screen readers hear it.
        sourceSays(kind === "video" ? MESSAGES.videoOff : "");
        return false;
      }
      choice.checked = true;
      setInput(kind);
      return true;
    },
    open: openFile,
    // Gives up the picture being opened, if one is; a picture that has opened stays.
    cancel: () => {
      if (!opening) return;
      cancelOpening();
      sourceSays("");
      refresh();
    },
    onSetupScreen: onSetup,
    onPhoto: () => refreshWell(),
    // A photo camera that cannot be opened or stops says so in the well, with Try again; its list stays.
    onPhotoError: (message) => {
      wellState = { text: message || null, detail: null };
      if (message) sourceSays(message);
      refreshWell();
    },
    // A dropped file that is not opened says why under the ways in, as a file that cannot be opened does.
    onDropError: (message) => sourceSays(message, message),
  });

  form.addEventListener("change", (event) => {
    const target = event.target as HTMLInputElement;
    if (target.name === "input") setInput(target.value as InputKind);
    else if (target === fileInput && fileInput.files![0]) {
      const file = fileInput.files![0];
      // Emptied once the file is taken, so that choosing the same file again opens it again.
      fileInput.value = "";
      openFile(value("input") as InputKind, async () => file);
    } else if (target === (cameraList as Element)) openCamera(cameraList.value);
    else refresh();
  });
  // Try again makes the request that failed again, as it asked: that of the camera taking photos while it is shown,
  // else the camera input's. Try again hides as the camera opens again; the focus it had goes to the list of cameras
  // when it shows, else to the photo camera's Cancel or to the input chosen.
  cameraRetry.addEventListener("click", () => {
    const focused = document.activeElement === cameraRetry;
    const photo = !$("[data-photo]").hidden;
    if (photo) intake.openPhoto(intake.cameraFeed.requestedDeviceId);
    else openCamera(cameraFeed.requestedDeviceId);
    if (!focused || !cameraRetry.hidden) return;
    const list = photo ? intake.cameraList : cameraList;
    if (!list.hidden) list.focus({ preventScroll: true });
    else (photo ? $("[data-photo-cancel]") : inputChosen()).focus({ preventScroll: true });
  });
  removeButton.addEventListener("click", async () => {
    // A load given up stores nothing more once it has released what it took.
    await waitForRelease();
    await store.clear();
    await refreshStored();
  });
  form.addEventListener("submit", (event) => {
    event.preventDefault();
    if (!startButton.disabled && onSetup()) begin();
  });
  // A load or a run that did not finish last time, as when the tab crashed meanwhile.
  const last = markStore.get();
  const lastNote = last?.stage === "running" ? CRASH_RUNNING : last?.model ? lastAttempt(NAMES[last.model]) : null;
  if (lastNote) {
    const note = $("[data-last-attempt]");
    note.textContent = lastNote;
    note.hidden = false;
    markStore.clear();
  }

  // ---- loading ----

  $("[data-cancel]").addEventListener("click", () => {
    markStore.clear();
    loading?.abort();
    loading = null;
    dropFlexGaze();
    // The files stored are counted once the load given up has released what it took.
    waitForRelease().then(refreshStored);
    backToSetup();
  });
  $("[data-retry]").addEventListener("click", () => begin());
  $("[data-back]").addEventListener("click", () => backToSetup());

  // ---- run ----

  resetButton.addEventListener("click", () => {
    stopRun();
    // A camera that stopped with an error is turned on again; one opening or open stays as it is.
    if (value("input") === "camera" && (cameraFeed.state === "off" || cameraFeed.state === "failed"))
      setInput("camera");
    backToSetup();
  });
  // The video's controls show only on a video.
  playButton.addEventListener("click", () => {
    const video = run!.source as VideoPicture;
    if (!video.playing) run!.outputRate = new FpsMeter();
    video.setPlaying({ playing: !video.playing });
  });
  for (const button of stepButtons) button.addEventListener("click", () => stepFrame(Number(button.dataset.step)));
  // With focus on the video controls, "," steps back a frame and "." on, as in common players.
  $("[data-video-bar]").addEventListener("keydown", (event) => {
    const direction = ({ ",": -1, ".": 1 } as Record<string, number | undefined>)[event.key];
    if (!direction || event.ctrlKey || event.metaKey || event.altKey) return;
    event.preventDefault();
    stepFrame(direction);
  });
  // The time shows the position sought as the bar is dragged and once it is let go; while it is dragged the bar stays
  // where the visitor holds it.
  seek.addEventListener("input", () => {
    seeking = true;
    run!.resetTracks();
    (run!.source as VideoPicture).seek(Number(seek.value));
    videoTime();
  });
  seek.addEventListener("change", () => {
    seeking = false;
    videoTime();
  });
  loopButton.addEventListener("click", () => {
    const on = loopButton.getAttribute("aria-pressed") !== "true";
    loopButton.setAttribute("aria-pressed", String(on));
    (run!.source as VideoPicture).setLoop({ loop: on });
  });
  fastButton.addEventListener("click", () => {
    const on = fastButton.getAttribute("aria-pressed") !== "true";
    fastButton.setAttribute("aria-pressed", String(on));
    (run!.source as VideoPicture).setFast({ fast: on });
  });
  mirrorButton.addEventListener("click", () => {
    const on = mirrorButton.getAttribute("aria-pressed") !== "true";
    mirrorButton.setAttribute("aria-pressed", String(on));
    picture.classList.toggle("demo-mirrored", on);
  });
  // A mirrored picture keeps its head numbers readable: whenever the overlay draws its badges or the picture is
  // mirrored or not, each number is turned back, before it is painted.
  new MutationObserver(() => unmirrorBadgeNumbers(picture, picture.classList.contains("demo-mirrored"))).observe(
    picture,
    { childList: true, subtree: true, attributes: true, attributeFilter: ["class"] },
  );
  freezeButton.addEventListener("click", () => setFrozen({ frozen: !run!.frozen }));
  // Space freezes a camera or lets it go on while the demo is in view, wherever the focus is, except on a control that
  // takes Space itself.
  document.addEventListener("keydown", (event) => {
    if (event.key !== " " || event.ctrlKey || event.metaKey || event.altKey || event.repeat) return;
    if (run?.source.kind !== "camera" || run.failed || $("[data-screen=run]").hidden) return;
    if (
      (event.target as Element).closest?.(
        "button, input, select, textarea, a[href], [contenteditable]:not([contenteditable=false]), [role=slider]",
      )
    )
      return;
    const shown = root.getBoundingClientRect();
    if (shown.bottom <= 0 || shown.top >= innerHeight) return;
    event.preventDefault();
    setFrozen({ frozen: !run.frozen });
  });
  cameraSwitch.addEventListener("change", async () => {
    // Another camera is shown live, from its own first frame on, once its feed hands it over.
    setFrozen({ frozen: false });
    run!.invalidatePendingFrames();
    run!.outputRate = new FpsMeter();
    try {
      await cameraFeed.open(cameraSwitch.value);
    } catch {
      cameraFailed(MESSAGES.camera);
    }
  });
  drawButton.addEventListener("click", () => {
    const on = drawButton.getAttribute("aria-pressed") !== "true";
    setDrawing({ on });
    run!.overlay.onBoxDrawn = on ? (box) => setBoxes([...run!.boxes!, box]) : null;
  });
  // The view settings change only the drawing; nothing is processed again.
  for (const [name, slider] of Object.entries(sliders) as [keyof View, HTMLInputElement][]) {
    slider.addEventListener("input", () => {
      view[name] = Number(slider.value);
      showView();
      run?.draw();
    });
  }
  $("[data-view-reset]").addEventListener("click", () => {
    Object.assign(view, VIEW_START);
    showView();
    run?.draw();
  });
  $("[data-undo]").addEventListener("click", () => setBoxes(run!.boxes!.slice(0, -1)));
  $("[data-clear]").addEventListener("click", () => setBoxes([]));
  $("[data-whole]").addEventListener("click", () => setBoxes([[0, 0, run!.source.width, run!.source.height]]));

  document.addEventListener("visibilitychange", () => {
    if (document.hidden) {
      if (run?.source.kind === "video") run.source.setPlaying({ playing: false });
      cameraFeed.suspend();
      // A camera off while the page is hidden cannot be started on.
      refresh();
    } else if (cameraFeed.suspended) resumeCamera();
    intake.visibility({ hidden: document.hidden });
  });
  window.addEventListener("pagehide", () => {
    markStore.clear();
    startRequest++;
    stopRun();
    setInput(value("input") as InputKind, { turnOn: false });
    loading?.abort();
    loading = null;
    dropFlexGaze();
    show("setup");
    refresh();
  });
  // A page brought back from the browser's cache turns its camera on again.
  window.addEventListener("pageshow", (event) => {
    if (event.persisted && value("input") === "camera" && cameraFeed.state === "off") openCamera();
  });

  show("setup");
  setInput("image");
  showView();
  refreshStored();
  gpuProbe = findGpus()
    .catch(() => {})
    .then(() => {
      gpuProbe = null;
    });

  /** Asks the browser for a GPU of each power preference, which downloads nothing, and offers the choices they give,
   *  from the least capable to the most: CPU, Low-power GPU and Fast GPU when they are two different GPUs, CPU and GPU
   *  when they are one (or only one preference gives a GPU), and CPU alone without any. The most capable GPU is
   *  selected, or CPU when it was chosen meanwhile. Until the browser answers, CPU and GPU are offered as the page drew
   *  them. Every set of choices fills the same row, so that nothing moves; keyboard focus on a choice moves to the one
   *  standing for it. */
  async function findGpus() {
    if (!("gpu" in navigator)) return offerCpuOnly();
    const ask = (powerPreference: GPUPowerPreference) =>
      Promise.resolve()
        .then(() => navigator.gpu.requestAdapter({ powerPreference }))
        .then(
          (adapter) =>
            adapter && { vendor: adapter.info?.vendor ?? "", architecture: adapter.info?.architecture ?? "" },
          () => null,
        );
    const [fast, lowPower] = await Promise.all([ask("high-performance"), ask("low-power")]);
    if (!fast && !lowPower) return offerCpuOnly();
    if (fast && lowPower && (fast.vendor !== lowPower.vendor || fast.architecture !== lowPower.architecture)) {
      const cpu = value("run-on") === "cpu";
      offerRunOn(
        choice("run-on", "cpu", "CPU", { checked: cpu }) +
          choice("run-on", "low-power", "Low-power GPU") +
          choice("run-on", "fast", "Fast GPU", { checked: !cpu }),
        { gpu: "fast" },
      );
      for (const [value, gpu] of [
        ["fast", fast],
        ["low-power", lowPower],
      ] as const) {
        const name = `${gpu.vendor} ${gpu.architecture}`.trim();
        if (name) $(`input[name="run-on"][value="${value}"]`).closest<HTMLElement>("[data-segment]")!.title = name;
      }
      // The note keeps its line, empty, so that nothing below it moves.
      $("[data-run-on-note]").textContent = "";
    } else if (!fast) singleGpuBackends = RUN_ON["low-power"];
    refresh();
  }

  /** Offers CPU as the one choice, selected, with the note empty: the browser gives no GPU. */
  function offerCpuOnly() {
    offerRunOn(choice("run-on", "cpu", "CPU", { checked: true }), { gpu: "cpu" });
    $("[data-run-on-note]").textContent = "";
    refresh();
  }

  /** Puts `choices` in the Run on row. Keyboard focus on a choice there moves to the one standing for it:
   *  `standsFor[value]`, else the choice of the same value. */
  function offerRunOn(choices: string, standsFor: Readonly<Record<string, string>>) {
    const row = $("[data-run-on-choices]"),
      active = document.activeElement;
    const focused = active && row.contains(active) ? (active as HTMLInputElement).value : null;
    row.innerHTML = choices;
    if (focused !== null)
      row
        .querySelector<HTMLInputElement>(`input[value="${standsFor[focused] ?? focused}"]`)
        ?.focus({ preventScroll: true });
  }

  function refresh() {
    const chosen = config();
    for (const node of root.querySelectorAll<HTMLElement>("[data-size]")) {
      const file = FILES[node.dataset.size as FileId];
      node.textContent = stored.has(file.sha256) ? "stored" : megabytes(file.downloadSize ?? file.size);
    }
    const missing = needed(chosen)
      .map((id) => FILES[id])
      .filter((file) => !stored.has(file.sha256));
    const total = missing.reduce((sum, file) => sum + (file.downloadSize ?? file.size), 0);
    startButton.textContent = serves(chosen) || !total ? "Start" : `Download ${megabytes(total)} and start`;
    const ready = sourceReady(chosen.input);
    const startFocused = document.activeElement === startButton;
    startButton.disabled = !ready || !intrinsics.valid;
    const hint = ready || opening ? "" : (START_HINTS[chosen.input] ?? "");
    startHint.hidden = !hint;
    startHint.textContent = hint;
    // A camera that is opening or could not be opened says so in the well.
    const describedBy = hint ? startHint.id : !ready && chosen.input === "camera" ? sourceNote.id : null;
    if (describedBy) startButton.setAttribute("aria-describedby", describedBy);
    else startButton.removeAttribute("aria-describedby");
    const all = [...stored.values()].reduce((sum, size) => sum + size, 0);
    storedNote.hidden = removeButton.hidden = !all;
    $("[data-stored-size]").textContent = megabytes(all);
    refreshWell();
    // Start turned off with the focus on it gives the focus to setup's fallback.
    if (startFocused && startButton.disabled) setupFallback().focus({ preventScroll: true });
  }

  /** Whether the picture of `kind` is there to start on: open, and for a camera, its feed ready (not opening, off while
   *  the page is hidden, or failed). */
  function sourceReady(kind: string) {
    if (kind === "camera") return cameraFeed.ready && !!source && source === cameraFeed.source;
    return !!source && source.kind === kind && !source.closed;
  }

  function value(name: string) {
    return (form.elements.namedItem(name) as RadioNodeList).value;
  }

  /** Says where the input stands: `note` for screen readers (what is opening, the picture's name and size, or what went
   *  wrong), `alert` shown under the ways in. */
  function sourceSays(note: string, alert = "") {
    sourceNote.textContent = note;
    sourceAlert.textContent = alert;
    sourceAlert.hidden = !alert;
  }

  /** Switches the setup to an input. Camera turns the camera on unless `turnOn` is false. */
  function setInput(kind: InputKind, { turnOn = true }: { turnOn?: boolean } = {}) {
    const listFocused = document.activeElement === cameraList;
    cameraFeed.close();
    cancelOpening();
    dropSource();
    sourceSays("");
    fileInput.value = "";
    fileInput.accept = kind === "video" ? "video/*" : "image/*";
    intake.setInput(kind);
    cameraList.hidden = true;
    // Boxes are drawn by hand only on images.
    drawChoice.closest<HTMLElement>("[data-segment]")!.hidden = kind !== "image";
    if (kind !== "image" && drawChoice.checked)
      form.querySelector<HTMLInputElement>('input[name="heads"][value="s"]')!.checked = true;
    refresh();
    // The list of cameras hides; the focus it had goes to setup's fallback.
    if (listFocused) setupFallback().focus({ preventScroll: true });
    if (kind === "camera" && turnOn) openCamera();
  }

  /** Opens a picture: `load({ signal, onProgress })` resolves to its File. Its name and size are shown with it, and its
   *  camera is read from the file where it says. `origin` is "file", "link" or "camera" (a photo taken here). */
  async function openFile(kind: InputKind, load: LoadInputFile, origin: Origin = "file") {
    cancelOpening();
    dropSource();
    // A picture coming in any way turns the photo camera off, which gives up a photo still being taken.
    intake.closePhoto();
    const request = ++openRequest,
      controller = (opening = new AbortController());
    intake.opened(origin);
    if (origin === "link") intake.reading({ busy: true });
    sourceSays("Opening…");
    wellState = { text: "Opening…", detail: null };
    refresh();
    const progress = (received: number, total: number | null) => {
      if (request !== openRequest) return;
      wellState = {
        ...wellState,
        detail: total ? `${amount(received)} of ${amount(total)} MB` : `${amount(received)} MB`,
      };
      refreshWell();
    };
    let failed = false;
    // The source opened, closed on the way out unless it became `source`.
    let opened: OpenedFile | null = null;
    try {
      const file: LinkedFile = await load({ signal: controller.signal, onProgress: progress });
      // A file that is no longer the latest by the time it is read is not decoded.
      if (request !== openRequest) return;
      opened = await (
        (kind === "video"
          ? openVideo(file, { signal: controller.signal })
          : ImageSource.open(file, { signal: controller.signal })) as Promise<OpenedFile>
      ).catch((error) => {
        throw file.linkFailed ? Object.assign(new Error(file.linkFailed), { shown: file.linkFailed }) : error;
      });
      if (request !== openRequest || value("input") !== kind) return;
      const lens =
        kind === "image" && origin !== "camera"
          ? lensOf(
              Camera.focalLength35mmFromExif(new Uint8Array(await file.arrayBuffer()), opened.width, opened.height),
            )
          : (opened.lens ?? null);
      if (request !== openRequest) return;
      opened.preview =
        kind === "video"
          ? opened.poster
            ? preview(opened.poster, opened.poster.width, opened.poster.height)
            : null
          : preview(opened.element, opened.width, opened.height);
      // The kind chosen is the kind opened.
      source = Object.assign(opened, { kind, name: file.name }) as Picture;
      opened = null;
      wellState = { text: null, detail: null };
      sourceSays(`${file.name}, ${source.width} × ${source.height}`);
      intrinsics.setPicture({
        width: source.width,
        height: source.height,
        kind: origin === "camera" ? "camera" : kind === "video" ? "video" : "photo",
        lens,
      });
    } catch (error) {
      if (request === openRequest && value("input") === kind) {
        wellState = { text: null, detail: null };
        const message = controller.signal.aborted ? "" : ((error as ShownError).shown ?? MESSAGES.file);
        sourceSays(message, message);
        failed = origin === "link" && !!message;
      }
    } finally {
      await opened?.close();
      if (request === openRequest) {
        opening = null;
        intake.reading({ busy: false, failed });
        refresh();
      }
    }
  }

  /** Stops opening a file: the one being opened is dropped when it arrives. */
  function cancelOpening() {
    openRequest++;
    opening?.abort();
    opening = null;
    intake.reading({ busy: false });
    wellState = { text: null, detail: null };
  }

  function onSetup() {
    return !form.hidden && !$('[data-screen="setup"]').hidden;
  }

  /** Shows the picture chosen in the well, with its name and size, or what the well is waiting for. */
  function refreshWell() {
    const kind = value("input");
    // While the photo camera's controls show, the well is the camera's: its picture, or why not.
    const photo = !photoView.hidden,
      photoPanel = !$("[data-photo]").hidden;
    const ready = sourceReady(kind) && !photoPanel;
    let shown: Node | null = null,
      size: string | null = null,
      name = "";
    if (photo) {
      const camera = intake.cameraFeed.source;
      if (camera?.width) size = `${camera.width} × ${camera.height}`;
    } else if (ready && source) {
      if (source.kind === "camera") {
        if (!run || run.source !== source) shown = source.video;
        wellView.classList.toggle("demo-mirrored", mirrorButton.getAttribute("aria-pressed") === "true");
      } else {
        shown = source.preview ?? null;
        wellView.classList.remove("demo-mirrored");
        name = source.name ?? "";
      }
      size = `${source.width} × ${source.height}`;
    }
    if (shown && wellView.firstChild !== shown) wellView.replaceChildren(shown);
    else if (!shown && !photo && !(source?.kind === "camera" && run)) wellView.replaceChildren();
    wellView.hidden = photo || !ready;
    well.classList.toggle("demo-well-filled", photo || ready);
    const prompt = $("[data-well-prompt]");
    prompt.hidden = photo || ready;
    wellText.textContent =
      wellState.text ?? (kind === "camera" || photoPanel ? "Opening…" : (WELL_PROMPTS[kind] ?? ""));
    wellDetail.textContent = wellState.detail ?? "";
    wellDetail.hidden = !wellState.detail;
    // Try again is offered while the camera of the well, the photo camera or the camera input, has failed.
    const feed = photoPanel ? intake.cameraFeed : kind === "camera" ? cameraFeed : null;
    cameraRetry.hidden = feed?.state !== "failed";
    facts.hidden = !size;
    factsName.textContent = name;
    factsName.hidden = !name;
    factsSize.textContent = size ?? "";
  }

  /** Turns the camera on, or switches it to another device. Until it opens, the camera is opening and cannot be started
   *  on. */
  async function openCamera(deviceId: string | null = null) {
    const opening = cameraFeed.open(deviceId);
    sourceSays("Opening…");
    wellState = { text: "Opening…", detail: null };
    refresh();
    try {
      await opening;
    } catch {
      cameraFailed(MESSAGES.camera);
    }
  }

  /** Takes the camera input's camera once it has opened, however it was asked for: it becomes the picture, and setup
   *  shows its size and the list of cameras with it chosen (the run's list too). The intrinsics are filled afresh for
   *  it, unless it is the same device reopened once the page is shown. Then a run on it, not frozen, watches its frames
   *  again. */
  function showCamera(camera: CameraSource, { keepCalibration }: { keepCalibration: boolean }) {
    source = Object.assign(camera, { kind: "camera" as const });
    wellState = { text: null, detail: null };
    sourceSays(`${camera.width} × ${camera.height}`);
    if (!keepCalibration) intrinsics.setPicture({ width: camera.width, height: camera.height, kind: "camera" });
    refresh();
    if (run?.source === camera) run.cameraOpened();
    const generation = cameraFeed.generation;
    listCameras().then((cameras) => {
      if (generation !== cameraFeed.generation) return;
      showCameras(cameraList, cameras, camera.deviceId);
      setCameraListShown({ shown: cameras.length > 0 });
      if (run?.source === camera) showCameras(cameraSwitch, cameras, camera.deviceId);
    });
  }

  async function refreshStored() {
    const count = ++storedRequest;
    const sizes = await store.sizes();
    if (count !== storedRequest) return;
    stored = sizes;
    refresh();
  }

  async function begin() {
    const request = ++startRequest;
    // A GPU chosen before the browser said which GPUs it has waits for its answer; the start then goes on with the
    // setup as it stands, unless another start, a way back to setup or the page being left came meanwhile, or there is
    // nothing left to start on. CPU starts at once.
    if (gpuProbe && value("run-on") !== "cpu") {
      await gpuProbe;
      if (request !== startRequest || startButton.disabled) return;
    }
    // A photo camera left open is turned off before the run starts.
    intake.closePhoto();
    const chosen = config();
    if (!serves(chosen)) {
      // The models loaded before, and any load given up, are released before new ones load.
      loading?.abort();
      dropFlexGaze();
      const controller = (loading = new AbortController());
      let created: FlexGaze | null = null;
      const rows = progressRows(chosen);
      // The row of the item the load failed on; progress leaves it as it is.
      let failedRow: HTMLElement | null = null;
      // The items that began to start on a backend ("starting").
      const begun = new Set<LoadItem>();
      for (const name of ["cancel", "retry", "back"]) $(`[data-${name}]`).hidden = name !== "cancel";
      show("loading");
      $("[data-cancel]").focus({ preventScroll: true });
      announce("Loading");
      markStore.set({ detector: chosen.detector, model: chosen.model });
      try {
        await waitForRelease();
        // Given up while the models before were released.
        if (loading !== controller) return;
        // Only the built-in detector and store are used here. The backends are those of the Run on choice, for the
        // detector and the model alike.
        const starting = FlexGaze.create({
          backends: chosen.backends,
          model: FLEXGAZE_MODELS[chosen.model][0],
          detector: chosen.detector
            ? DeimDetector.spec({
                size: chosen.detector,
                scoreThreshold: HEAD_SCORE_THRESHOLD,
                iouThreshold: HEAD_IOU_THRESHOLD,
              })
            : null,
          cache: CacheStorageFileStore.spec(CACHE_NAME),
          runtime: { moduleUrl: RUNTIME_MODULE_URL, wasm: RUNTIME_WASM, env: RUNTIME_ENV },
          signal: controller.signal,
          onProgress: (progress) => {
            const { item, state } = progress;
            if (state === "starting") begun.add(item);
            const row = rows.get(item);
            if (!row || row === failedRow) return;
            // The bar shows how much of the file is at hand: the bytes counted while it downloads, and all of it once
            // it is stored, starting or ready.
            const fraction = progress.state === "downloading" ? Math.min(1, progress.loaded / progress.total) : 1;
            row.querySelector("progress")!.value = fraction;
            // A copy found in the cache reads "stored", as the setup screen calls kept files.
            row.querySelector("[data-progress-state]")!.textContent =
              state === "downloading" ? `${Math.floor(fraction * 100)}%` : state === "cached" ? "stored" : state;
          },
          onCrash: (error) => onFlexGazeCrash(created, error),
        });
        // A load given up or failed rejects once all it took is released; the next load waits for it.
        trackRelease(starting);
        created = await starting;
      } catch (error) {
        if (controller.signal.aborted || loading !== controller) return;
        loading = null;
        markStore.clear();
        const { stage, item } = error instanceof FlexGazeError ? error : { stage: undefined, item: undefined };
        const crashed = error instanceof WorkerCrashError,
          memory = error instanceof OutOfMemoryError;
        const row = rows.get(item) ?? [...rows.values()].at(-1)!;
        const name = item === "runtime" ? "the runtime" : NAMES[item === "detector" ? chosen.detector! : chosen.model];
        // Short of memory, trying again is no help; back at setup another model can be chosen.
        const short = memory || crashed;
        // A start that fails before its item began to start on a backend failed on loading what it starts from (the
        // runtime's module, or a detector's): the device is not to blame.
        const unloaded = error instanceof ModelLoadError && stage === "start" && !(item && begun.has(item));
        const text = crashed
          ? item
            ? crashStart(name)
            : CRASH_LOADING
          : memory
            ? memoryStart(name)
            : stage === "download"
              ? MESSAGES.download
              : error instanceof UnsupportedEnvironmentError
                ? MESSAGES.browser
                : unloaded
                  ? MESSAGES.load
                  : MESSAGES.start;
        failedRow = row;
        row.classList.add("demo-failed");
        row.querySelector("[data-progress-state]")!.textContent = "failed";
        const why = row.querySelector<HTMLElement>("[data-progress-error]")!;
        why.textContent = text;
        why.hidden = false;
        for (const button of ["cancel", "retry", "back"])
          $(`[data-${button}]`).hidden = button === "cancel" || (short && button === "retry");
        $(short ? "[data-back]" : "[data-retry]").focus({ preventScroll: true });
        announce(text);
        refreshStored();
        return;
      }
      if (loading !== controller) {
        // Given up just as it loaded.
        trackRelease(created.close());
        return;
      }
      loading = null;
      flexGaze = created;
      served = { detector: chosen.detector, model: chosen.model, backends: chosen.backends };
      flight = { count: 0 };
      markStore.clear();
      refreshStored();
    }
    // A run starts only while the page is shown, on a picture still there to start on: the camera can stop while the
    // models load. Models that load while the page is hidden stay loaded at setup for the next Start.
    if (document.hidden || !sourceReady(chosen.input)) return backToSetup({ asked: false });
    startRun(chosen);
  }

  /** Lets go of the loaded FlexGaze. */
  function dropFlexGaze() {
    trackRelease(flexGaze ? flexGaze.close() : null);
    flexGaze = null;
    served = null;
  }

  /** Shows setup with the focus on Start, or, while there is nothing to start on, on setup's fallback. `asked` is true
   *  when the visitor asked for setup (Back, Cancel, Reset), and the page then scrolls to Start. */
  function backToSetup({ asked = true }: { asked?: boolean } = {}) {
    startRequest++;
    show("setup");
    refresh();
    if (startButton.disabled) setupFallback().focus({ preventScroll: true });
    else startButton.focus({ preventScroll: !asked });
  }

  /** Where setup puts keyboard focus that a control hiding or turning off had: Try again when it is offered, else the
   *  input chosen. Focus moved this way never scrolls the page. */
  function setupFallback(): HTMLElement {
    return !cameraRetry.hidden ? cameraRetry : inputChosen();
  }

  function inputChosen(): HTMLElement {
    return form.querySelector<HTMLElement>('input[name="input"]:checked')!;
  }

  /** Leaves the run. A camera stays on for the next start. */
  function stopRun() {
    if (!run) return;
    markStore.clear();
    run.stop();
    run.source.stop?.();
    run.source.onFrame = null;
    run.overlay.dispose();
    clearInterval(statusTimer);
    clearTimeout(describeTimer);
    cancelAnimationFrame(paintRequest);
    paintRequest = 0;
    picture.replaceChildren();
    results.replaceChildren();
    readout.clear();
    ramp.clear();
    run = null;
  }

  /** Changes the boxes drawn by hand; the status tells of the heads left at once. */
  function setBoxes(boxes: Box[]) {
    run!.setBoxes(boxes);
    status();
  }

  /** Pauses and shows the neighboring frame. */
  function stepFrame(direction: number) {
    if (run?.source.kind !== "video" || run.failed) return;
    run.resetTracks();
    run.source.step(direction);
  }

  /** Freezes the camera's picture or lets it go on. */
  function setFrozen({ frozen }: { frozen: boolean }) {
    if (run?.source.kind !== "camera" || run.failed) return;
    run.setFrozen({ frozen });
    freezeButton.innerHTML = frozen ? PLAY_ICON : PAUSE_ICON;
    freezeButton.setAttribute("aria-label", frozen ? "Continue" : "Freeze");
    freezeButton.title = frozen ? "Continue (Space)" : "Freeze (Space)";
    status();
    if (frozen) describe();
    else {
      clearTimeout(describeTimer);
      results.replaceChildren();
    }
  }

  /** Handles a failure of the camera input's camera: it could not be opened (MESSAGES.camera) or stopped by itself
   *  after it opened (MESSAGES.cameraEnded). A run on it is left, and setup says `message`, with a way to try again. */
  function cameraFailed(message: string) {
    const running = !!run;
    stopRun();
    if (source?.kind === "camera") source = null;
    wellView.replaceChildren();
    clearIntrinsics();
    cameraOff(message);
    if (running) backToSetup({ asked: false });
  }

  function setDrawing({ on }: { on: boolean }) {
    drawButton.setAttribute("aria-pressed", String(on));
    picture.classList.toggle("demo-drawing", on);
  }

  /** Shows the view settings on their sliders. */
  function showView() {
    for (const [name, slider] of Object.entries(sliders) as [keyof View, HTMLInputElement][]) {
      const text = VIEW_SLIDERS[name].text(view[name]);
      slider.value = String(view[name]);
      readings[name].textContent = text;
      // The cone's reading is its coverage alone; screen readers hear what the coverage is of.
      slider.setAttribute("aria-valuetext", name === "coverage" ? coverageText(view.coverage) : text);
    }
  }

  /** Opens the camera again once the page is shown. Until it opens, the camera is opening and cannot be started on;
   *  once it opens, showCamera() takes it. */
  async function resumeCamera() {
    const resuming = cameraFeed.resume();
    sourceSays("Opening…");
    refresh();
    try {
      await resuming;
    } catch {
      if (run?.source.kind === "camera") haltRun(MESSAGES.camera);
      else cameraFailed(MESSAGES.camera);
    }
  }

  function show(screen: string) {
    for (const node of root.querySelectorAll<HTMLElement>("[data-screen]"))
      node.hidden = node.dataset.screen !== screen;
    form.hidden = screen === "run";
    sourceColumn.inert = screen === "loading";
    sourceColumn.classList.toggle("demo-held", screen === "loading");
  }

  // Boxes are drawn by hand only on images; other inputs find heads with DEIM s when Draw boxes was left chosen.
  function config(): Config {
    const heads = value("heads") as DetectorSize | "draw",
      input = value("input") as InputKind;
    const runOn = value("run-on") as RunOn;
    return {
      input,
      detector: heads !== "draw" ? heads : input === "image" ? null : "s",
      model: value("model") as ModelSize,
      backends: runOn === "gpu" ? singleGpuBackends : RUN_ON[runOn],
    };
  }

  function needed({ detector, model }: Config): FileId[] {
    return ["runtime", ...(detector ? [detector] : []), model];
  }

  // Whether the loaded FlexGaze serves `chosen`: the same model on the same backends, and the same detector or none.
  function serves(chosen: Config) {
    return (
      !!flexGaze &&
      !!served &&
      chosen.model === served.model &&
      JSON.stringify(chosen.backends) === JSON.stringify(served.backends) &&
      (!chosen.detector || chosen.detector === served.detector)
    );
  }

  /** Lets go of the picture chosen. A camera is the feed's to turn off. */
  function dropSource() {
    if (source && source.kind !== "camera" && source !== run?.source) source.close?.();
    source = null;
    wellView.replaceChildren();
    clearIntrinsics();
  }

  /** Empties the camera intrinsics, which turns them off until a picture comes; the focus they have goes to the input
   *  chosen. */
  function clearIntrinsics() {
    const fieldset = $("[data-intrinsics]"),
      active = document.activeElement;
    const focused = !!active && fieldset.contains(active);
    intrinsics.clear();
    if (focused) inputChosen().focus({ preventScroll: true });
  }

  /** Resolves to the cameras the browser lists, none when it cannot list them. A list is shown only by the request that
   *  asked for it, while that request is still the latest. */
  function listCameras(): Promise<CameraDevice[]> {
    return CameraSource.devices().catch(() => []);
  }

  /** Shows `cameras` in `select`, `chosen` selected. */
  function showCameras(select: HTMLSelectElement, cameras: CameraDevice[], chosen: string | null) {
    select.replaceChildren(
      ...cameras.map(({ deviceId, label }) => new Option(label, deviceId, false, deviceId === chosen)),
    );
  }

  /** Lists the cameras in the run's switch, the camera in use selected, unless the run has ended or the camera's feed
   *  was asked anything by the time they are listed. */
  async function fillCameraSwitch(current: InferenceRun) {
    const generation = cameraFeed.generation;
    const cameras = await listCameras();
    if (run !== current || generation !== cameraFeed.generation) return;
    showCameras(cameraSwitch, cameras, (current.source as CameraPicture).deviceId);
  }

  /** Says at setup that the camera is off, with a way to try again; the list of cameras stays, the one that failed
   *  selected, so that another can be chosen. */
  async function cameraOff(message: string) {
    const generation = cameraFeed.generation;
    sourceSays(message);
    wellState = { text: message, detail: null };
    refresh();
    const cameras = await listCameras();
    if (generation !== cameraFeed.generation || value("input") !== "camera") return;
    showCameras(cameraList, cameras, cameraFeed.deviceId);
    setCameraListShown({ shown: cameras.length > 0 });
  }

  /** Shows or hides the camera input's list of cameras; the focus it has as it hides goes to setup's fallback. */
  function setCameraListShown({ shown }: { shown: boolean }) {
    const focused = document.activeElement === cameraList;
    cameraList.hidden = !shown;
    if (focused && !shown) setupFallback().focus({ preventScroll: true });
  }

  function progressRows(chosen: Config): ReadonlyMap<LoadItem | null | undefined, HTMLDivElement> {
    const rows = needed(chosen).map((id): [LoadItem, HTMLDivElement] => {
      const row = document.createElement("div");
      row.className = "demo-progress-row";
      row.innerHTML = `<span class="demo-progress-name" id="demo-progress-${id}">${NAMES[id]}</span><span class="demo-progress-state" data-progress-state></span>
        <progress max="1" value="0" aria-labelledby="demo-progress-${id}"></progress><p class="demo-note demo-alert" data-progress-error hidden></p>`;
      return [id === chosen.detector ? "detector" : id === chosen.model ? "model" : "runtime", row];
    });
    $("[data-progress]").replaceChildren(...rows.map(([, row]) => row));
    return new Map(rows);
  }

  function announce(text: string) {
    $("[data-announce]").textContent = text;
  }

  /** Waits until all that was let go of has ended, including what was let go of meanwhile. */
  async function waitForRelease() {
    for (let pending = releasing; ; pending = releasing) {
      await pending;
      if (pending === releasing) return;
    }
  }

  /** Makes the next load wait for `ending` to end: a FlexGaze closing, or a load releasing what it took. */
  function trackRelease(ending: Promise<unknown> | null) {
    if (ending) releasing = Promise.all([releasing, ending.catch(() => {})]).then(() => {});
  }

  /** Handles a worker of the loaded FlexGaze that is gone: a run stops and says so at once, even with no frame in
   *  flight; at setup the next start loads the models afresh. A load in progress reports it itself. */
  function onFlexGazeCrash(crashed: FlexGaze | null, error: WorkerCrashError) {
    if (!crashed || crashed !== flexGaze) return;
    if (run?.alive && run.flexGaze === crashed) {
      run.stop();
      run.failed = true;
      run.onFail(error);
    } else if (!run) {
      dropFlexGaze();
      refresh();
    } else served = null;
  }

  function startRun(chosen: Config) {
    const shown = source!;
    const overlay = new Overlay(shown.element);
    overlay.setSize(shown.width, shown.height);
    // For page automation, `demoMarks` on the marks canvas (there with WebGL 2) gives the arrows the overlay last drew.
    if (overlay.elements.length > 1)
      Object.defineProperty(overlay.elements[0], "demoMarks", { get: () => overlay.arrows });
    const draw = !chosen.detector;
    run = new InferenceRun({
      flexGaze: flexGaze!,
      source: shown,
      overlay,
      cameraFor: (width, height) => intrinsics.camera(width, height),
      view: () => view,
      boxes: draw ? [] : null,
      flight,
      feed: shown.kind === "camera" ? cameraFeed : null,
      maxHeads: shown.kind === "camera" ? CAMERA_HEADS : Infinity,
      onUpdate: () => {
        paint();
        describe();
      },
      onDrawn: (rows) => {
        drawnRows = rows;
        paint();
      },
      onFail: (error) => {
        if (run!.tooLarge(error)) return askToShrink();
        const { stage } = error as { stage?: unknown };
        haltRun(
          stage === "video"
            ? MESSAGES.video
            : error instanceof WorkerCrashError
              ? MESSAGES.crashRun
              : error instanceof OutOfMemoryError
                ? MESSAGES.memoryRun
                : error instanceof GpuLostError
                  ? MESSAGES.lostRun
                  : MESSAGES.inference,
        );
        // Models that failed on a frame, or whose worker is gone, are loaded afresh next time.
        if (error instanceof FlexGazeError && (error.stage === "inference" || error.stage === "crash")) dropFlexGaze();
        console.error(error);
      },
      // A call that ends, of this run or of one left before it, makes room for the run's next frame.
      onSettled: () => run?.next(),
    });
    picture.replaceChildren(shown.element, ...overlay.elements, ...(shown.video ? [shown.video] : []));
    picture.classList.toggle(
      "demo-mirrored",
      shown.kind === "camera" && mirrorButton.getAttribute("aria-pressed") === "true",
    );
    $("[data-video-bar]").hidden = shown.kind !== "video";
    $("[data-camera-bar]").hidden = shown.kind !== "camera";
    $("[data-draw-bar]").hidden = !draw;
    $("[data-smoothing-row]").hidden = shown.kind === "image";
    headCap.hidden = true;
    drawnRows = [];
    readout.clear();
    ramp.clear();
    setControls({ on: true });
    showView();
    freezeButton.innerHTML = PAUSE_ICON;
    freezeButton.setAttribute("aria-label", "Freeze");
    freezeButton.title = "Freeze (Space)";
    setDrawing({ on: draw });
    if (draw) overlay.onBoxDrawn = (box) => setBoxes([...run!.boxes!, box]);
    statusText.replaceChildren();
    results.replaceChildren();
    wasPlaying = false;
    show("run");
    markStore.set({ stage: "running" });
    if (shown.kind === "image") run.request();
    else {
      shown.onFrame = () => run!.request();
      if (shown.kind === "video") {
        shown.onChange = videoTime;
        shown.setLoop({ loop: loopButton.getAttribute("aria-pressed") === "true" });
        shown.setFast({ fast: fastButton.getAttribute("aria-pressed") === "true" });
        // A video plays as the run begins, from where it stood (from the start once at its end); a page hidden
        // meanwhile pauses it as usual.
        if (!document.hidden) shown.setPlaying({ playing: true });
      } else fillCameraSwitch(run);
      // A run starts only on a camera whose feed is ready (sourceReady()).
      shown.start();
    }
    videoTime();
    statusTimer = setInterval(status, 500);
    status();
    // On a camera, Space freezes the picture from the start.
    (shown.kind === "camera" ? freezeButton : resetButton).focus({ preventScroll: true });
    announce("Ready");
  }

  /** Writes the status line: the input and output rates, the heads and where FlexGaze runs, each item its own, the
   *  numbers stressed. */
  function status() {
    if (!run || run.failed) return;
    const items: HTMLLIElement[] = [];
    const item = (number: string, words = "", { after = true }: { after?: boolean } = {}) => {
      const li = document.createElement("li");
      const b = Object.assign(document.createElement("b"), { textContent: number });
      if (!words) li.append(b);
      else if (after) li.append(b, ` ${words}`);
      else li.append(`${words} `, b);
      items.push(li);
      return li;
    };
    const rate = (r: number | null) => (r ? formatRate(r) : "–");
    if (run.frozen) item("Frozen");
    else {
      if (run.source.kind === "video") item(rate(run.source.frameRate()), "Input", { after: false }).append(" fps");
      else if (run.source.kind === "camera")
        item(rate(run.source.inputRate.rate()), "Input", { after: false }).append(" fps");
      if (run.source.kind !== "image")
        item(rate(run.source.kind === "camera" || run.source.playing ? run.outputRate.rate() : null), "Output", {
          after: false,
        }).append(" fps");
    }
    if (run.headCount !== null) {
      if (run.headCount === 0 && !run.boxes) item("No heads found");
      else item(String(run.headCount), run.headCount === 1 ? "head" : "heads");
    }
    const backends = [
      ...new Set(flexGaze ? [flexGaze.modelBackend, flexGaze.detectorBackend].filter((b) => b !== null) : []),
    ];
    // The GPU is named as the browser names the model's.
    const gpu = flexGaze?.modelBackend === "webgpu" ? gpuName(flexGaze.modelDevice) : "";
    const where = document.createElement("li");
    where.title = `Running on ${backends.map((b) => (b === "webgpu" && gpu ? `${BACKENDS[b][1]}, ${gpu}` : BACKENDS[b][1])).join(" and ")}`;
    where.append(
      Object.assign(document.createElement("b"), { textContent: backends.map((b) => BACKENDS[b][0]).join(" and ") }),
      Object.assign(document.createElement("span"), { className: "sr-only", textContent: where.title }),
    );
    (where.firstChild as Element).setAttribute("aria-hidden", "true");
    items.push(where);
    const list = Object.assign(document.createElement("ul"), { className: "demo-stats" });
    list.append(...items);
    statusText.replaceChildren(list);
    headCap.hidden = !run.capped;
  }

  /** Writes one line per head for screen readers, on pictures that hold still: images, frozen cameras, and paused
   *  videos once no new frame has come for half a second (so that a seek is read out where it stops). A video's results
   *  are read out only for the frame at the video's position, and once for each result shown. The angles are those
   *  drawn. */
  function describe() {
    clearTimeout(describeTimer);
    const shown = run!;
    const { kind } = shown.source;
    const still = () =>
      shown.source.kind !== "video" ||
      (!shown.source.playing &&
        shown.shownTime !== null &&
        Math.abs(shown.shownTime - shown.source.position) < SAME_TIME);
    if ((kind === "camera" && !shown.frozen) || !still()) return;
    const lines = drawnRows
      .filter((row) => row.yaw !== undefined)
      .map(
        (row) =>
          `Head ${row.number}, yaw ${signedDegrees(row.yaw!)}, pitch ${signedDegrees(row.pitch!)}, kappa ${kappaText(row.kappa!)}`,
      );
    if (!lines.length && !shown.boxes) lines.push("No heads found");
    const frame = shown.framesShown;
    const write = () => {
      if (run !== shown || !still()) return;
      if (kind === "video") {
        if (described?.run === shown && described.frame === frame) return;
        described = { run: shown, frame };
      }
      results.replaceChildren(
        ...lines.map((line) => Object.assign(document.createElement("p"), { textContent: line })),
      );
    };
    if (kind === "image") write();
    else describeTimer = setTimeout(write, DESCRIBE_DELAY_MS);
  }

  /** Asks in the status line whether to shrink an image FlexGaze refused as too large for the browser to read; Shrink
   *  it runs the same image again, shrunk, on the same FlexGaze. */
  function askToShrink() {
    const shown = run!;
    const shrink = Object.assign(document.createElement("button"), {
      type: "button",
      className: "demo-button",
      textContent: "Shrink it",
    });
    shrink.addEventListener("click", () => {
      if (run !== shown) return;
      const focused = document.activeElement === shrink;
      statusText.replaceChildren();
      shown.retryShrunk();
      status();
      if (focused) resetButton.focus({ preventScroll: true });
    });
    const ask = Object.assign(document.createElement("p"), { className: "demo-note demo-notice" });
    ask.append(`${TOO_LARGE} `, shrink);
    statusText.replaceChildren(ask);
    announce(TOO_LARGE);
    shrink.focus({ preventScroll: true });
  }

  /** Stops processing for good, keeping the last picture and saying why. A camera is turned off. */
  function haltRun(message: string) {
    markStore.clear();
    clearInterval(statusTimer);
    run!.stop();
    run!.failed = true;
    if (run!.source.kind === "camera") cameraFeed.fail();
    else run!.source.stop?.();
    setControls({ on: false });
    statusText.replaceChildren(
      Object.assign(document.createElement("p"), { className: "demo-note demo-notice", textContent: message }),
    );
    announce(message);
    resetButton.focus({ preventScroll: true });
  }

  function paint() {
    if (paintRequest) return;
    paintRequest = requestAnimationFrame(() => {
      paintRequest = 0;
      if (!run) return;
      status();
      videoTime();
      readout.show(drawnRows, { none: !run.boxes });
      ramp.show(drawnRows);
    });
  }

  /** Enables or disables the bar under the picture. */
  function setControls({ on }: { on: boolean }) {
    for (const control of root.querySelectorAll<HTMLButtonElement | HTMLInputElement | HTMLSelectElement>(
      ":is([data-video-bar], [data-camera-bar], [data-draw-bar]) :is(button, input, select)",
    ))
      control.disabled = !on;
  }

  function videoTime() {
    if (run?.source.kind !== "video" || run.failed) return;
    const { duration } = run.source;
    const at = run.barPosition();
    seek.max = String(duration);
    if (!seeking) seek.value = String(at);
    time.textContent = `${clock(at)} / ${clock(duration)}`;
    seek.setAttribute("aria-valuetext", `${clock(at)} of ${clock(duration)}`);
    const playing = run.source.playing;
    playButton.innerHTML = playing ? PAUSE_ICON : PLAY_ICON;
    playButton.setAttribute("aria-label", playing ? "Pause" : "Play");
    playButton.title = playing ? "Pause" : "Play";
    // A step button that can step no further gives its focus to Play, so that the bar's keys still work.
    for (const button of stepButtons) {
      const off = !run.source.canStep(Number(button.dataset.step));
      if (off && document.activeElement === button) playButton.focus({ preventScroll: true });
      button.disabled = off;
    }
    // A video that stops is drawn again as a still picture, and its frame on screen is read out.
    if (wasPlaying && !playing) {
      run.draw();
      describe();
    }
    wasPlaying = playing;
  }
}

const root = document.getElementById("demo-root");
if (root) mount(root);

type ModelSize = "small" | "base";
type DetectorSize = "n" | "s";
type FileId = "runtime" | DetectorSize | ModelSize;

/** A Run on choice. */
type RunOn = "gpu" | "fast" | "low-power" | "cpu";

/** What the setup asks for: the input, the detector (null to draw boxes by hand), the model and the backends both run
 *  on. */
interface Config {
  input: InputKind;
  detector: DetectorSize | null;
  model: ModelSize;
  backends: readonly (string | BackendSpec)[];
}

/** The models a loaded FlexGaze runs, and the backends it was given. */
interface Served {
  detector: DetectorSize | null;
  model: ModelSize;
  backends: readonly (string | BackendSpec)[];
}

/** What sessionStorage keeps while models load, or while a run is on the run screen. */
type Mark = (Omit<Served, "backends"> & { stage?: undefined }) | { stage: "running"; model?: undefined };

// The pictures the demo reads, each tagged with its input. Members a kind of source lacks read as undefined; the demo
// reads some of them off any source.
interface FileTags<K extends "image" | "video"> {
  kind: K;
  name: string;
  preview: HTMLCanvasElement | null;
}
interface NotCamera {
  closed?: undefined;
  deviceId?: undefined;
}
interface NotVideo extends NotCamera {
  video?: undefined;
  poster?: undefined;
  lens?: undefined;
  playing?: undefined;
  stop?: undefined;
  present?: undefined;
  onFrame?: (() => void) | null;
}
/** A file as it is opened, before it is tagged. */
type OpenedFile =
  | (ImageSource & NotVideo & { preview?: HTMLCanvasElement | null })
  | (WebCodecsVideoSource & NotCamera & { preview?: HTMLCanvasElement | null });
type ImagePicture = ImageSource & NotVideo & FileTags<"image">;
type VideoPicture = WebCodecsVideoSource & NotCamera & FileTags<"video">;
type CameraPicture = CameraSource & { kind: "camera"; playing?: undefined };
type Picture = ImagePicture | VideoPicture | CameraPicture;

/** What the well says while there is no picture. */
interface WellState {
  text: string | null;
  detail: string | null;
}

/** The view settings, in percent, and smoothing in frames. */
interface View {
  size: number;
  opacity: number;
  coverage: number;
  smoothing: number;
}

/** A view setting's slider: the name of its control, its label, its range and the text of its reading. */
interface ViewSlider {
  name: string;
  label: string;
  min: number;
  max: number;
  step: number;
  text: (value: number) => string;
}

/** A head to draw: its box, its gaze, and its cone's half-angle. */
interface ShownHead {
  box: Box;
  direction: Direction;
  halfAngle: number;
}

/** The calls in flight on one FlexGaze, counted over every run on it: a run left still has its last frames in flight,
 *  and FlexGaze takes no more calls at once than its maxInFlight. */
interface Flight {
  count: number;
}

/** A head drawn with its number. */
type NumberedHead = ShownHead & { number: number };

/** How a run of a video or a camera links its heads across frames and smooths them along their tracks: `tracker` links
 *  them, `smoother(sigma)` is the smoother for `sigma` frames (the same one for the same sigma, and null for none), and
 *  `frameRateChanged(rate)` hears the video's frame rate as it is learned. */
interface Tracking {
  tracker: HeadTracker<GazePrediction>;
  smoother(sigma: number): GazeSmoother<GazePrediction> | null;
  frameRateChanged(rate: number): void;
}

/** What an InferenceRun is given; see InferenceRun. */
interface InferenceRunOptions {
  flexGaze: FlexGaze;
  source: Picture;
  overlay: Overlay;
  cameraFor: (width: number, height: number) => Camera;
  view: () => View;
  boxes: Box[] | null;
  flight: Flight;
  feed?: CameraFeed | null;
  maxHeads?: number;
  onUpdate: () => void;
  onDrawn: (rows: Row[]) => void;
  onFail: (error: unknown) => void;
  onSettled: () => void;
}

function choice(group: string, value: string, text: string, { size = "", checked = false }: ChoiceOptions = {}) {
  return `<label class="demo-segment" data-segment><input type="radio" name="${group}" value="${value}"${checked ? " checked" : ""}><span>${text}${size ? ` <span class="demo-size" data-size="${size}"></span>` : ""}</span></label>`;
}

function slider(spec: ViewSlider) {
  const { name, label, min, max, step } = spec;
  return `
  <div class="demo-slider" data-${name}-row><label for="demo-${name}">${label}</label><input type="range" class="demo-range" id="demo-${name}" data-${name} min="${min}" max="${max}" step="${step}"><output for="demo-${name}" data-${name}-value aria-hidden="true"></output><div class="demo-slider-widest" aria-hidden="true">${everyReading(spec)}</div></div>`;
}

/** Returns every reading `slider` can show, each once and on a line of its own: unseen under its reading, they hold
 *  the readings' column as wide as the widest of them, whichever reading is shown. */
function everyReading({ min, max, step, text }: ViewSlider) {
  const texts = new Set<string>();
  for (let k = 0; k <= Math.floor((max - min) / step); k++) texts.add(text(min + k * step));
  return [...texts].map((reading) => `<span>${reading}</span>`).join("");
}

/** Returns the demo's tracking: greedy linking that keeps a head's track while it goes unseen for up to half a second
 *  of video (the tracker's own gap until the rate is known), and Gaussian smoothing over the frames up to the one
 *  drawn. */
function defaultTracking(): Tracking {
  const tracker = new GreedyHeadTracker<GazePrediction>();
  let kept: GaussianGazeSmoother | null = null;
  return {
    tracker,
    smoother(sigma) {
      if (!(sigma > 0)) return null;
      if (kept?.sigma !== sigma) kept = new GaussianGazeSmoother({ sigma });
      return kept;
    },
    frameRateChanged(rate) {
      // Half a second of frames, at least one; a rate that gives no usable gap leaves the gap as it is.
      const gap = Math.max(1, Math.floor(0.5 * rate));
      if (rate > 0 && Number.isSafeInteger(gap)) tracker.maxGap = gap;
    },
  };
}

function supported(): boolean {
  return (
    "Worker" in window &&
    "OffscreenCanvas" in window &&
    "DecompressionStream" in window &&
    "WebAssembly" in window &&
    "createImageBitmap" in window &&
    !!crypto?.subtle &&
    "requestVideoFrameCallback" in HTMLVideoElement.prototype
  );
}

/** Returns what is said when the last load of `name` did not finish, as when the tab crashed meanwhile. */
function lastAttempt(name: string) {
  return `The last start of ${name} crashed, likely out of memory.`;
}

function megabytes(bytes: number) {
  return `${Math.max(1, Math.round(bytes / 1e6))} MB`;
}

/** Returns megabytes read so far as text: one decimal below 10. */
function amount(bytes: number) {
  return bytes < 10e6 ? (bytes / 1e6).toFixed(1) : String(Math.round(bytes / 1e6));
}

/** Returns the lens a 35 mm equivalent focal length states, or null without one. */
function lensOf(focalLength35mm: number | null): Lens | null {
  return focalLength35mm === null ? null : { focalLength35mm };
}

/** Turns each head number of the overlays in `picture` back to read the right way round while `mirrored` (the
 *  picture flipped left to right), mirroring it about the center of its own badge's circle, in the badge's own
 *  coordinates; otherwise leaves it as drawn. It relies on the overlay drawing each badge as a group of one circle and
 *  one text under ".flexgaze-badges". */
function unmirrorBadgeNumbers(picture: HTMLElement, mirrored: boolean) {
  for (const badge of picture.querySelectorAll(".flexgaze-badges > g")) {
    const circle = badge.querySelector("circle"),
      text = badge.querySelector("text");
    if (!circle || !text) continue;
    if (!mirrored) {
      text.removeAttribute("transform");
      continue;
    }
    const cx = circle.cx.baseVal.value;
    text.setAttribute("transform", `matrix(-1 0 0 1 ${2 * cx} 0)`);
  }
}

/** Returns a copy of `picture` small enough for the well. */
function preview(picture: CanvasImageSource, width: number, height: number): HTMLCanvasElement {
  const scale = Math.min(1, PREVIEW_SIDE / Math.max(width, height, 1));
  const copy = canvas(Math.max(1, Math.round(width * scale)), Math.max(1, Math.round(height * scale)));
  copy.getContext("2d")!.drawImage(picture, 0, 0, copy.width, copy.height);
  return copy;
}

/** Returns what is said when the worker starting `name` is gone without a word. */
function crashStart(name: string) {
  return `Starting ${name} crashed, likely out of memory.`;
}

/** Returns what is said when starting `name` fails for want of memory. */
function memoryStart(name: string) {
  return `There was not enough memory to start ${name}.`;
}

function percent(value: number) {
  return `${value}%`;
}

function smoothingText(frames: number) {
  return frames > 0 ? `${frames} ${frames === 1 ? "frame" : "frames"}` : "Off";
}

function coverageText(value: number) {
  return `${value}% of the prediction`;
}

/** Returns the name of a GPU as the browser gives it: its description, else its vendor and architecture; empty when the
 *  browser names neither, or for a device that is not a GPU adapter. */
function gpuName(device: DeviceInfo | null): string {
  if (device?.kind !== "adapter") return "";
  return device.description.trim() || `${device.vendor} ${device.architecture}`.trim();
}

function clock(seconds: number) {
  const s = Math.max(0, Math.floor(seconds || 0));
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
}
