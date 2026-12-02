// The built-in head detectors and file stores, each recorded under its role by its class's constructor: every
// DeimDetector as a detector, every CacheStorageFileStore and DirectoryFileStore as a store. Each keeps more than its
// contract asks, as its own module describes: the detector retains no frame once `detect` settles, and the stores share
// no buffer with FlexGaze. FlexGaze relies on that for these objects only, each in the role it was recorded in, and
// copies nothing for them that it copies for any other detector or store. This module is not part of the public API.

const DETECTORS = new WeakSet<object>();
const STORES = new WeakSet<object>();

/** Records `detector`, made by a built-in detector class. */
export function markPackageDetector(detector: object): void {
  DETECTORS.add(detector);
}

/** Returns whether `value` was made by a built-in detector class. */
export function isPackageDetector(value: unknown): boolean {
  return isObjectOrFunction(value) && DETECTORS.has(value);
}

/** Records `store`, made by a built-in file store class. */
export function markPackageStore(store: object): void {
  STORES.add(store);
}

/** Returns whether `value` was made by a built-in file store class. */
export function isPackageStore(value: unknown): boolean {
  return isObjectOrFunction(value) && STORES.has(value);
}

function isObjectOrFunction(value: unknown): value is object {
  return (typeof value === "object" || typeof value === "function") && value !== null;
}
