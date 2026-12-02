// flexgaze/detection: the built-in head detector, DEIM-Wholebody28, as the DeimDetector class. It meets the head
// detector contract of `flexgaze` exactly as a detector written outside the package would: `DeimDetector.spec` gives
// the spec `FlexGaze.create` takes, and `DeimDetector.create` a started detector on the caller's thread.

export { DEIM_MODELS, DeimDetector } from "./deim-detector.js";
export type { DeimSpecOptions, DeimStartContext, DeimThresholds } from "./deim-detector.js";
