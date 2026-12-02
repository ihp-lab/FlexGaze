// Calling the caller's callbacks. A callback that throws never breaks the library's own flow: what it throws is
// rethrown in a microtask of its own, where it surfaces as an uncaught error. `onProgress` and `onCrash` are called
// this way.

/** Calls a caller's callback, if any, with `argument`, reporting what it throws in a microtask without letting it break
 *  the caller of this. */
export function invokeCallback<A>(callback: ((argument: A) => void) | undefined, argument: A): void {
  if (!callback) return;
  try {
    callback(argument);
  } catch (error) {
    queueMicrotask(() => {
      throw error;
    });
  }
}
