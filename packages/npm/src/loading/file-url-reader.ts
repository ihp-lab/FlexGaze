// Reading a `file:` URL from disk in Node.js, for the files FileDownloader downloads there. It gives what a response
// gives FileDownloader, headers and a reader of the body, so the file is counted, checked and canceled as a response
// is: the headers' Content-Length is the file's size, and the reader is a ReadableStream's, whose every chunk is a
// buffer of its own. The file's handle is closed however reading ends: at the file's end, when the reader is canceled
// (whose cancel settles only once the handle is closed), when a read fails, and on any failure before the reader is
// handed over. The Node.js built-ins are imported by specifiers no bundler follows, so the browser builds that reach
// FileDownloader take none of them in.

import type { FetchResponse } from "../contracts/services.js";
import { DownloadError, allocateBytes } from "../errors/error-classification.js";

/** The most bytes one read of the file gives. */
const CHUNK = 1 << 20;

/** Headers and a reader of a body, as FileDownloader reads a response: what `openFileUrl` gives, with the file's size
 *  as the Content-Length. */
export interface OpenedFile {
  readonly headers: FetchResponse["headers"];
  readonly reader: ReturnType<NonNullable<FetchResponse["body"]>["getReader"]>;
}

type FileHandle = import("node:fs/promises").FileHandle;

/** Returns whether `url` is read from disk: in Node.js, a URL whose protocol is `file:`. Anywhere else, and for any
 *  other address (one that does not parse as a URL included), the request goes to the fetch function. */
export function isFileUrl(url: string): boolean {
  const process = (globalThis as { process?: { versions?: { node?: unknown } } }).process;
  if (typeof process?.versions?.node !== "string") return false;
  try {
    return new URL(url).protocol === "file:";
  } catch {
    return false;
  }
}

/** Opens the file a `file:` URL names and returns headers whose Content-Length is its size and a reader of its bytes.
 *  Rejects with a DownloadError when the URL names no path, the file does not exist, is not a file or cannot be read;
 *  with the signal's reason when the signal has aborted before the reader is handed over, the handle closed first. */
export async function openFileUrl(url: string, options: { signal?: AbortSignal }): Promise<OpenedFile> {
  const { signal } = options;
  signal?.throwIfAborted();
  let fs: typeof import("node:fs/promises"), nodeUrl: typeof import("node:url");
  try {
    [fs, nodeUrl] = await Promise.all([
      importBuiltin<typeof import("node:fs/promises")>("fs/promises"),
      importBuiltin<typeof import("node:url")>("url"),
    ]);
  } catch (error) {
    throw new DownloadError(`${url} cannot be read`, { cause: error });
  }
  signal?.throwIfAborted();
  let path: string;
  try {
    path = nodeUrl.fileURLToPath(url);
  } catch (error) {
    throw new DownloadError(`${url} names no file path`, { cause: error });
  }
  let handle: FileHandle;
  try {
    handle = await fs.open(path, "r");
  } catch (error) {
    throw openFailure(url, error);
  }
  try {
    signal?.throwIfAborted();
    let stats: { size: number; isFile(): boolean };
    try {
      stats = await handle.stat();
    } catch (error) {
      throw new DownloadError(`${url} cannot be read`, { cause: error });
    }
    if (!stats.isFile()) throw new DownloadError(`${url} is not a file`);
    signal?.throwIfAborted();
    const size = stats.size;
    const headers = { get: (name: string) => (name.toLowerCase() === "content-length" ? String(size) : null) };
    return { headers, reader: fileStream(url, handle).getReader() };
  } catch (error) {
    await closeQuietly(handle);
    throw error;
  }
}

/** Imports the Node.js built-in `node:<name>`, by a specifier made when this runs, which no bundler resolves. */
function importBuiltin<T>(name: string): Promise<T> {
  const specifier = ["node", name].join(":");
  return import(/* webpackIgnore: true */ specifier) as Promise<T>;
}

/** Returns the DownloadError for a file that failed to open: one that does not exist, a directory, or another
 *  failure. */
function openFailure(url: string, error: unknown): DownloadError {
  const code: unknown = typeof error === "object" && error !== null ? (error as { code?: unknown }).code : undefined;
  if (code === "ENOENT" || code === "ENOTDIR") return new DownloadError(`${url} does not exist`, { cause: error });
  if (code === "EISDIR") return new DownloadError(`${url} is not a file`, { cause: error });
  return new DownloadError(`${url} cannot be read`, { cause: error });
}

/** Returns a stream of the bytes of the file `handle` holds open, read in chunks of at most CHUNK bytes, each into a
 *  buffer of its own, as the stream is read. The handle is closed at the file's end before the stream closes, before
 *  the stream errors when a read fails (with a DownloadError) or a buffer cannot be allocated, and on cancel, whose
 *  promise settles once a read still under way has settled and the handle is closed. No chunk is enqueued once the
 *  stream is canceled. */
function fileStream(url: string, handle: FileHandle): ReadableStream<Uint8Array> {
  let closed: Promise<void> | null = null;
  const close = (): Promise<void> => (closed ??= closeQuietly(handle));
  let canceled = false,
    reading: Promise<unknown> = Promise.resolve();
  return new ReadableStream<Uint8Array>(
    {
      async pull(controller) {
        try {
          const buffer = allocateBytes(CHUNK, url);
          const read = handle.read(buffer, 0, CHUNK, null);
          reading = read.catch(() => {});
          let bytesRead: number;
          try {
            ({ bytesRead } = await read);
          } catch (error) {
            throw new DownloadError(`${url} cannot be read`, { cause: error });
          }
          if (canceled) return;
          if (bytesRead > 0) {
            controller.enqueue(buffer.subarray(0, bytesRead));
            return;
          }
          await close();
          if (!canceled) controller.close();
        } catch (error) {
          await close();
          if (!canceled) controller.error(error);
        }
      },
      async cancel() {
        canceled = true;
        await reading;
        await close();
      },
    },
    { highWaterMark: 0 },
  );
}

/** Closes a file handle, whatever it does; settles once the close has. */
async function closeQuietly(handle: FileHandle): Promise<void> {
  try {
    await handle.close();
  } catch {
    // A handle that fails to close has nothing more to end.
  }
}
