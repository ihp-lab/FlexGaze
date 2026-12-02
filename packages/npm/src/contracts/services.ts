// The services FlexGaze calls that a caller may replace: how a file is downloaded, and where downloaded files are kept.
// A service is either handed over made (a function or an object FlexGaze borrows and never closes), where FlexGaze runs
// on the caller's thread, or named as a module by URL, which FlexGaze imports where the service is needed (the caller's
// thread or a pipeline worker) and asks the factory it exports by default to create the service. A module service is
// created only when first needed, once per thread, and closed by FlexGaze when it has `close`. Nothing here depends on
// browser types.

import type { FileStore } from "./types.js";

/** A module FlexGaze loads by URL where it runs, and the options it hands the factory the module exports by default.
 *  Every field must survive `structuredClone`, since a pipeline hands it to a worker; the options are copied when
 *  `FlexGaze.create` is called. */
export interface ModuleSpec<Options = unknown> {
  /** Absolute URL of an ES module. A worker does not see the page's import map, so the module and its imports must load
   *  on their own from this URL; in Node.js it is a `file:` URL or another URL Node.js imports. The built-in specs give
   *  a package module name instead ("flexgaze/detection", "flexgaze/browser"), which FlexGaze imports itself, with or
   *  without a bundler. */
  readonly moduleUrl: string;
  /** Handed to the factory's `create`. */
  readonly options: Options;
}

/** What a service factory is given to create a service, on the thread the service runs on. */
export interface ServiceFactoryContext {
  /** Aborted when FlexGaze stops loading. FlexGaze waits for `create` to settle; a service created anyway is closed by
   *  FlexGaze when it has `close`. */
  readonly signal: AbortSignal;
}

/** How FlexGaze makes one request for a file it downloads. `fetch` itself fits, in browsers and in Node.js, and so does
 *  Undici's `fetch` or a function that wraps either (adding headers, rewriting the address, retrying). Whatever it
 *  returns, the bytes are checked against the file's size and SHA-256. */
export type FetchFunction = (url: string, init: FetchInit) => Promise<FetchResponse>;

/** What FlexGaze hands a FetchFunction with each request. */
export interface FetchInit {
  /** Aborts the request; the promise the FetchFunction returned settles once it aborts, as `fetch`'s does. */
  readonly signal?: AbortSignal;
  /** Always "no-store": FlexGaze checks the bytes itself and keeps them in its FileStore. */
  readonly cache?: "no-store";
}

/** The parts of a response FlexGaze reads. A `Response` fits. */
export interface FetchResponse {
  readonly ok: boolean;
  readonly status: number;
  /** Read for "Content-Length". */
  readonly headers: { get(name: string): string | null };
  /** The body as a stream of byte chunks (Uint8Array), read to its end or canceled; a pending `read()` settles when its
   *  reader is canceled, as a ReadableStream's does. */
  readonly body: {
    getReader(): {
      read(): Promise<{ readonly done: boolean; readonly value?: Uint8Array }>;
      cancel(reason?: unknown): Promise<void>;
    };
    cancel(reason?: unknown): Promise<void>;
  } | null;
}

/** The default export of a download module: an object, or a class whose static side has `create`. */
export interface FetchFactory<Options = unknown> {
  /** Creates the FetchFunction this thread downloads with. FlexGaze calls it as `factory.create(context, options)` the
   *  first time a file this thread needs is not stored, at most once per thread. A `close` on what it gives is called
   *  once the requests made with it have ended and FlexGaze releases what it holds (loading fails or is canceled, or
   *  the instance is closed); the rejection of the load and the instance's `close()` wait for it. A module that cannot
   *  be imported or a `create` that fails fails loading with a ModelLoadError of stage "start", and a failed request
   *  fails it with a ModelLoadError of stage "download" for the file. */
  readonly create: (
    context: ServiceFactoryContext,
    options: Options,
  ) => Promise<FetchFunction & { close?(): Promise<void> }>;
}

/** A download module for the `fetch` option. */
export type FetchSpec<Options = unknown> = ModuleSpec<Options>;

/** The default export of a file store module: an object, or a class whose static side has `create`. */
export interface FileStoreFactory<Options = unknown> {
  /** Creates the FileStore this thread keeps files in. FlexGaze calls it as `factory.create(context, options)` the
   *  first time this thread needs a file, at most once per thread; a `close` on what it gives is called once every call
   *  made to the store has settled and FlexGaze releases what it holds. A pipeline creates a store in each worker that
   *  needs files, so two stores of the same storage may be in use at once. */
  readonly create: (
    context: ServiceFactoryContext,
    options: Options,
  ) => Promise<FileStore & { close?(): Promise<void> }>;
}

/** A file store module for the `cache` option, such as `CacheStorageFileStore.spec(name)`. */
export type FileStoreSpec<Options = unknown> = ModuleSpec<Options>;
