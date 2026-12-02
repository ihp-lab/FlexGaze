// flexgaze: 3D gaze estimation with the FlexGaze model on ONNX Runtime. Give an image, its camera and head boxes (or a
// head detector); get each head's gaze direction and the concentration kappa of the von Mises-Fisher distribution
// around it.
//
// `FlexGaze.create` is the usual way in; in a browser it runs as a worker pipeline unless given `pipeline: false`.
// `FlexGazeModel` runs the model one call at a time for callers who schedule inference themselves, and `FileDownloader`
// downloads and checks the files such callers start the model and a detector from. The built-in head detector is in
// `flexgaze/detection`, drawing in `flexgaze/drawing`, tracking in `flexgaze/tracking`, and the built-in file stores in
// `flexgaze/browser` (browsers) and `flexgaze/node` (Node.js). Node.js resolves this entry to a build without the
// pipeline and without browser types.

export { FlexGaze } from "./estimator/flexgaze.js";
export type {
  BrowserDirectOptions,
  BrowserEstimateOptions,
  BrowserGazeResult,
  FlexGazeOptions,
  PipelineOptions,
} from "./estimator/browser-options.js";
export type { GazeEstimator } from "./estimator/estimator.js";
export type {
  BackendSpec,
  CommonFlexGazeOptions,
  DeviceInfo,
  DirectOptions,
  EstimateOptions,
  GazeResult,
  LoadProgress,
} from "./estimator/common-options.js";
export { Camera } from "./camera/camera.js";
export type { ParsedCalibration } from "./camera/camera.js";
export { HeadPatch } from "./model/head-patch.js";
export type { Rotation } from "./model/head-patch.js";
export { FileDownloader } from "./loading/file-downloader.js";
export type { DownloadOptions, FileDownloaderOptions } from "./loading/file-downloader.js";
export { FLEXGAZE_MODELS, FlexGazeModel } from "./model/flexgaze-model.js";
export type { FlexGazeModelOptions } from "./model/flexgaze-model.js";
export { pitchDegrees, yawDegrees } from "./core/direction.js";
export { KAPPA_SCALE, vmfCoverage, vmfHalfAngle } from "./model/vmf.js";
export type {
  DetectOptions,
  DetectedHead,
  HeadDetector,
  HeadDetectorFactory,
  HeadDetectorFactoryContext,
  HeadDetectorSpec,
} from "./contracts/detector.js";
export type {
  FetchFactory,
  FetchFunction,
  FetchInit,
  FetchResponse,
  FetchSpec,
  FileStoreFactory,
  FileStoreSpec,
  ModuleSpec,
  ServiceFactoryContext,
} from "./contracts/services.js";
export {
  BusyError,
  FlexGazeError,
  GpuLostError,
  ModelLoadError,
  OutOfMemoryError,
  UnsupportedEnvironmentError,
  WorkerCrashError,
} from "./errors/errors.js";
export type { ErrorCode, ErrorStage, FlexGazeErrorOptions, LoadItem } from "./errors/errors.js";
export type {
  BackendSessionOptions,
  OrtEnvSettings,
  OrtNamespace,
  OrtSession,
  OrtSessionOptions,
  OrtTensor,
  RuntimeSpec,
} from "./runtime/ort.js";
export type {
  ArchivedFile,
  Box,
  ByteProgress,
  CameraIntrinsics,
  Direction,
  FileStore,
  Frame,
  GazePrediction,
  PinnedFile,
} from "./contracts/types.js";
