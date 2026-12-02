// Downloaded files kept in the browser's Cache Storage, in a window or a worker. Every operation treats an unavailable
// or failing Cache Storage as empty, so a store never stops a download. This module's default export is the
// CacheStorageFileStore class (also exported by name), whose static side is the module's file store factory:
// `CacheStorageFileStore.spec(name)` names this module, and FlexGaze imports it where the store is needed (the caller's
// thread or each pipeline worker) and uses it exactly as it does a file store module of your own. Stores of one name in
// several threads share the same cache, which Cache Storage keeps whole under concurrent use.

import type { FileStoreFactory, FileStoreSpec, ServiceFactoryContext } from "../contracts/services.js";
import type { FileStore } from "../contracts/types.js";
import { markPackageStore } from "../loading/builtin-instances.js";
import { PACKAGE_MODULES } from "../loading/builtin-modules.js";

/** A FileStore in the browser's Cache Storage, in one cache named by the caller. Only that cache is counted or removed,
 *  so an origin shared with other projects is safe. Its keys are
 *  `${origin}/${encodeURIComponent(name)}/${encodeURIComponent(sha256)}`: both are whole path segments, so no name puts
 *  a digest into a key's query or fragment, and every digest has a key of its own. `new CacheStorageFileStore(name)` is
 *  a store to hand over as it is (on the caller's thread); `CacheStorageFileStore.spec(name)` is the spec FlexGaze
 *  creates one from wherever it runs, the pipeline's workers included. Both keep the same keys for the same name. A
 *  store of your own implements `FileStore`; extending this class is not a supported way to customize it: a subclass
 *  keeps every contract of CacheStorageFileStore, and FlexGaze treats it as a CacheStorageFileStore. */
export class CacheStorageFileStore implements FileStore {
  readonly #name: string;

  /** @param name the name of the cache, not empty. */
  constructor(name: string) {
    if (typeof name !== "string" || !name) throw new TypeError("CacheStorageFileStore takes the name of a cache");
    this.#name = name;
    // Every CacheStorageFileStore is a built-in store and shares no buffer with FlexGaze: `get` gives a view of the new
    // memory `Response.arrayBuffer()` resolves with, which nothing else holds, and `put` hands its bytes to `new
    // Response(...)`, which copies them as it is constructed.
    markPackageStore(this);
  }

  /** Creates a store for `options.name`: the module's file store factory, which FlexGaze calls as
   *  `CacheStorageFileStore.create(context, options)` where it runs. */
  static async create(
    context: ServiceFactoryContext,
    options: { readonly name: string },
  ): Promise<CacheStorageFileStore> {
    return new CacheStorageFileStore(options?.name);
  }

  /** Returns the spec of a store in the cache `name` (not empty), for the `cache` option of `FlexGaze.create`. */
  static spec(name: string): FileStoreSpec<{ readonly name: string }> {
    if (typeof name !== "string" || !name)
      throw new TypeError("CacheStorageFileStore.spec takes the name of a cache, not empty");
    return { moduleUrl: PACKAGE_MODULES.browser, options: { name } };
  }

  async has(sha256: string): Promise<boolean> {
    try {
      return !!(await (await this.#open())?.match(this.#keyOf(sha256)));
    } catch {
      return false;
    }
  }

  async get(sha256: string): Promise<Uint8Array | null> {
    try {
      const response = await (await this.#open())?.match(this.#keyOf(sha256));
      return response ? new Uint8Array(await response.arrayBuffer()) : null;
    } catch {
      return null;
    }
  }

  async put(sha256: string, bytes: Uint8Array): Promise<void> {
    try {
      const headers = { "Content-Type": "application/octet-stream", "Content-Length": String(bytes.length) };
      const body =
        bytes.buffer instanceof ArrayBuffer
          ? new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength)
          : bytes.slice();
      await (await this.#open({ create: true }))?.put(this.#keyOf(sha256), new Response(body, { headers }));
    } catch {
      // Nothing is kept; the next time downloads again.
    }
  }

  async delete(sha256: string): Promise<void> {
    try {
      await (await this.#open())?.delete(this.#keyOf(sha256));
    } catch {
      // Already gone or unavailable.
    }
  }

  /** Resolves with the stored files, as a map from SHA-256 to size in bytes. A file whose response is gone once listed
   *  (another store of the same cache removed it meanwhile), or cannot be read, is left out, and the others are still
   *  counted. */
  async sizes(): Promise<Map<string, number>> {
    const files = new Map<string, number>();
    let opened: Cache | null, requests: readonly Request[], prefix: string;
    try {
      opened = await this.#open();
      requests = (await opened?.keys()) ?? [];
      prefix = this.#prefix();
    } catch {
      return files;
    }
    for (const request of requests) {
      try {
        if (!request.url.startsWith(prefix)) continue;
        const response = await opened?.match(request);
        if (response === undefined) continue;
        files.set(
          decodeURIComponent(request.url.slice(prefix.length)),
          Number(response.headers.get("Content-Length")) || 0,
        );
      } catch {
        // Gone since it was listed, or unreadable.
      }
    }
    return files;
  }

  /** Deletes the whole cache of this store's name. */
  async clear(): Promise<void> {
    try {
      await caches.delete(this.#name);
    } catch {
      // Unavailable.
    }
  }

  /** Returns the cache, or null where Cache Storage is unavailable or, unless `options.create`, the cache does not
   *  exist yet.
   *  @param options.create whether a cache that does not exist yet is created. */
  async #open(options: { create?: boolean } = {}): Promise<Cache | null> {
    const { create = false } = options;
    if (!("caches" in globalThis) || !(create || (await caches.has(this.#name)))) return null;
    return caches.open(this.#name);
  }

  /** Returns the key of a digest in this cache. */
  #keyOf(sha256: string): string {
    return this.#prefix() + encodeURIComponent(sha256);
  }

  /** Returns what every key of this cache starts with: the origin and the cache's name as one path segment. */
  #prefix(): string {
    return new URL(`/${encodeURIComponent(this.#name)}/`, globalThis.location.origin).href;
  }
}

/** The module's file store factory: the CacheStorageFileStore class itself, checked against the contract. */
export default CacheStorageFileStore satisfies FileStoreFactory<{ readonly name: string }>;
