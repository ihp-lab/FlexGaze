// The closing machinery shared by every class that holds something to release. `close()` locks the object into closing
// before anything else runs, calls the subclass's `release()` once, and returns the same promise on every call.
// `[Symbol.asyncDispose]` is defined only where the runtime has that symbol, so `await using` works where it can and
// nothing is defined where it cannot. The declarations name the disposal types, so they bring in the
// `esnext.disposable` library for whoever compiles against them.

/// <reference lib="esnext.disposable" preserve="true" />

/** A class with an asynchronous, idempotent `close()`. A subclass writes only `release()`, and starts each public
 *  operation by refusing new calls once `closing` is true. */
export abstract class Closeable implements AsyncDisposable {
  #closing: Promise<void> | null = null;

  declare readonly [Symbol.asyncDispose]: () => Promise<void>;

  static {
    defineAsyncDispose(Closeable.prototype);
  }

  /** Whether `close()` has been called. It is already true while the synchronous part of `release()` runs. */
  protected get closing(): boolean {
    return this.#closing !== null;
  }

  /** Stops taking calls and releases what this object holds. The first call locks the object into closing, then calls
   *  `release()`; this and every later call return the same promise, which settles as `release()` does (rejecting with
   *  what it throws or rejects with). */
  close(): Promise<void> {
    if (this.#closing === null) {
      const { promise, resolve } = Promise.withResolvers<void>();
      this.#closing = promise;
      resolve(this.#callRelease());
    }
    return this.#closing;
  }

  /** Does all of a subclass's closing work: clears away the calls not yet started (synchronously), stops or waits for
   *  the calls in flight until they end, and releases what it holds. Called once. */
  protected abstract release(): Promise<void>;

  /** Returns `release()`, with a synchronous throw turned into a rejection. */
  #callRelease(): Promise<void> {
    try {
      return this.release();
    } catch (error) {
      return Promise.reject(error);
    }
  }
}

/** Gives `prototype` an `[Symbol.asyncDispose]` method that calls its `close()`, where the runtime has that symbol;
 *  elsewhere nothing is defined. For classes that close without extending Closeable. */
export function defineAsyncDispose(prototype: { close(): Promise<void> }): void {
  if (typeof Symbol.asyncDispose !== "symbol") return;
  Object.defineProperty(prototype, Symbol.asyncDispose, {
    value(this: { close(): Promise<void> }): Promise<void> {
      return this.close();
    },
    writable: true,
    configurable: true,
  });
}
