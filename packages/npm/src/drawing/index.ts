// flexgaze/drawing: FlexGaze predictions drawn over the picture as glass arrows ray-traced per pixel and cones of light
// holding a chosen coverage (WebGL 2, with a flat SVG fallback), with head boxes and their numbers. Every arrow of a
// picture has one length in 3D, and perspective draws nearer heads' arrows longer. The arrows' geometry, length and
// colors are usable without the overlay.

export { Overlay } from "./overlay.js";
export type { DrawnArrow, HeadDrawing, OverlayShowOptions } from "./overlay.js";
export { GazeArrow } from "./gaze-arrow.js";
export type { CameraLike } from "./gaze-arrow.js";
export { ArrowLengthEstimator } from "./arrow-length-estimator.js";
export type { ArrowLengthOptions, ArrowStandard } from "./arrow-length-estimator.js";
export { ARROW_COLOR_STOPS, arrowColor, awayAngleFraction, hexColor } from "./arrow-colors.js";
