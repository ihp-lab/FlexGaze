// flexgaze for Node.js: the same entry as in browsers, without the worker pipeline and without browser types.
// `FlexGaze.create` runs on the caller's thread and `estimate` takes RGBA Frames.

export { FlexGaze } from "./estimator/flexgaze.node.js";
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
