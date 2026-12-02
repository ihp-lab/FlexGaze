// The synchronous counterpart of the root's `defineAsyncDispose`: `[Symbol.dispose]` is defined only where the runtime
// has that symbol, so `using` works where it can and nothing is defined where it cannot.

/** Gives `prototype` a `[Symbol.dispose]` method that calls its `dispose()`, where the runtime has that symbol;
 *  elsewhere nothing is defined. */
export function defineDispose(prototype: { dispose(): void }): void {
  if (typeof Symbol.dispose !== "symbol") return;
  Object.defineProperty(prototype, Symbol.dispose, {
    value(this: { dispose(): void }): void {
      this.dispose();
    },
    writable: true,
    configurable: true,
  });
}
