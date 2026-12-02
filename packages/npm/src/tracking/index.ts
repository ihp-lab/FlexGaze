// flexgaze/tracking: heads followed across the frames of a video or a camera, smoothed over time, and numbered so that
// the numbers stay with the heads. Tracking and smoothing are contracts (`HeadTracker`, `GazeSmoother`) with built-in
// implementations (`GreedyHeadTracker`, `GaussianGazeSmoother`); implementations of your own can take their place.

export type { HeadReading, HeadTrack, HeadTracker, TrackedHead } from "./head-tracker.js";
export { GreedyHeadTracker } from "./greedy-head-tracker.js";
export type { GazeSmoother, SmoothedGaze } from "./gaze-smoother.js";
export { GaussianGazeSmoother } from "./gaussian-gaze-smoother.js";
export type { GaussianGazeSmootherOptions } from "./gaussian-gaze-smoother.js";
export { HeadNumbering } from "./head-numbering.js";
export { iou } from "../core/boxes.js";
