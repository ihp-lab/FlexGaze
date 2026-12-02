// How FlexGaze imports the module a spec names. The built-in modules are named by package name rather than by URL:
// "flexgaze/detection" for the module of `DeimDetector`, "flexgaze/browser" for that of `CacheStorageFileStore`, as
// their `spec` methods give them. FlexGaze imports these with fixed specifiers, which bundlers follow into the
// application's build (the pipeline's workers included), so the built-in specs work with or without a bundler. Any
// other module is imported from its URL as it is, which bundlers leave to the browser.

/** The names of the built-in modules a spec can give instead of a URL. */
export const PACKAGE_MODULES = { detection: "flexgaze/detection", browser: "flexgaze/browser" } as const;

/** Returns whether `moduleUrl` names a built-in module. */
export function isPackageModule(moduleUrl: unknown): moduleUrl is string {
  return moduleUrl === PACKAGE_MODULES.detection || moduleUrl === PACKAGE_MODULES.browser;
}

/** Returns the module `moduleUrl` names: a built-in one, or the one at that URL. */
export function importModule(moduleUrl: string): Promise<unknown> {
  if (moduleUrl === PACKAGE_MODULES.detection) return import("../detection/deim-detector.js");
  if (moduleUrl === PACKAGE_MODULES.browser) return import("../browser/cache-storage-file-store.js");
  return import(/* webpackIgnore: true */ moduleUrl);
}
