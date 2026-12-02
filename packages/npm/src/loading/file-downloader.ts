// Checked downloads of the package's file descriptors, by FileDownloader, which `flexgaze` exports and every load
// downloads with. A pinned file resolves to its bytes only when they match its size and SHA-256; an archive member is
// read from a .tar.gz, stopping as soon as the member is complete, and checked the same way. Checking needs
// `crypto.subtle`, which browsers give only in secure contexts (https, localhost).
//
// Requests: in Node.js, a `file:` URL is read from disk (file-url-reader.ts), with the file's size as its
// Content-Length, and goes to no fetch function. Every other request is made with the downloader's FetchFunction, or
// `globalThis.fetch` as it is at the time of the request, with `{ signal, cache: "no-store" }`, and whatever answers is
// read through FetchResponse and checked by its shape. A download settles only once its own work has ended: the body's
// reader is canceled and released however reading ends (a file read from disk has its handle closed by then), a
// response refused, or one that comes after the signal aborted, has its body canceled first, and a digest being checked
// is waited for. Once the signal has aborted, no chunk a read gives is used and the download rejects with the signal's
// reason.
//
// What the package refuses in a download (a status that is not OK, a response or a chunk of the wrong shape, a body of
// the wrong length, a digest that differs, a damaged archive or a missing member, a `file:` URL whose file does not
// exist or cannot be read) is a DownloadError or a DownloadShapeError, never taken to say that memory ran out. A buffer
// that cannot be allocated is an AllocationError, which does say so. Progress goes through `invokeCallback`, so a
// callback that throws never stops a download.
//
// Progress counts bytes as they cross the network or are read from disk; `loaded` never passes `total` and never goes
// down. A pinned file served or read as it is counts exactly. A compressed transfer counts the bytes decoded so far,
// scaled to the transfer's size, and is estimated. An archive member counts the compressed bytes read, and is always
// estimated, since the read stops at the member's end.
//
// A tar member is found by its full path: a ustar header's prefix joined to its name, a GNU long name, or the path of a
// POSIX extended header. Every size field is checked before any buffer is allocated or any byte is skipped by it.

import type { FetchFunction, FetchResponse } from "../contracts/services.js";
import type { ArchivedFile, ByteProgress, PinnedFile } from "../contracts/types.js";
import { invokeCallback } from "../core/callbacks.js";
import { isUint8Array, readDownloadOptions, readFileDescriptor, readFileDownloaderOptions } from "../core/inputs.js";
import { DownloadError, DownloadShapeError, allocateBytes } from "../errors/error-classification.js";
import { isFileUrl, openFileUrl } from "./file-url-reader.js";
import type { OpenedFile } from "./file-url-reader.js";

/** Options of a FileDownloader. */
export interface FileDownloaderOptions {
  /** How the requests are made; `globalThis.fetch` as it is at the time of each request when left out. The bytes are
   *  checked against the file's size and SHA-256 whatever it returns. In Node.js a `file:` URL is read from disk and
   *  goes to no fetch function. */
  fetch?: FetchFunction;
}

/** Options of one download. */
export interface DownloadOptions {
  /** Aborts the download, while waiting for the response, while reading its body and while checking it; the promise
   *  then rejects with the signal's reason once the download's work has stopped. */
  signal?: AbortSignal;
  /** Called as bytes arrive. What it throws is reported as an uncaught error and does not stop the download. */
  onProgress?: (progress: ByteProgress) => void;
}

const BLOCK = 512;

/** A tar entry's typeflag byte: a regular file, a GNU long name for the next entry, and POSIX extended headers for the
 *  next entry. */
const REGULAR = new Set([0, 0x30, 0x37]);
const LONG_NAME = 0x4c;
const PAX_HEADER = 0x78;

/** Downloads the package's file descriptors and checks them: a pinned file, such as an entry of FLEXGAZE_MODELS, as it
 *  is, and a file pinned inside a .tar.gz archive, such as an entry of DEIM_MODELS from `flexgaze/detection`, out of
 *  its archive, read only up to the end of the member. Its requests go to the fetch function it is given, or else to
 *  `globalThis.fetch` as it is at each request; in Node.js a `file:` URL is read from disk. One downloader serves any
 *  number of downloads, each with a signal and a progress callback of its own. Checking needs `crypto.subtle`, which
 *  browsers give only in secure contexts (https, localhost). */
export class FileDownloader {
  readonly #fetch: FetchFunction | undefined;

  /** The options are read when this is called; a `fetch` that is not a function is a TypeError. */
  constructor(options: FileDownloaderOptions = {}) {
    this.#fetch = readFileDownloaderOptions(options).fetch;
  }

  /** Downloads `file`, as it is for `kind: "file"` or out of its archive for `kind: "archive-member"`, and resolves
   *  with its bytes once they match its size and SHA-256. The descriptor and the options are read when this is called;
   *  a descriptor of neither kind, or options that cannot work, reject the promise with a TypeError. Any other failure
   *  rejects it with an Error that says what went wrong. */
  download(file: PinnedFile | ArchivedFile, options?: DownloadOptions): Promise<Uint8Array> {
    let descriptor: PinnedFile | ArchivedFile, read: DownloadOptions;
    try {
      descriptor = readFileDescriptor(file, "FileDownloader.download's file");
      read = readDownloadOptions(options);
    } catch (error) {
      return Promise.reject(error);
    }
    return this.#withAbortReason(
      () =>
        descriptor.kind === "file" ? this.#downloadPinned(descriptor, read) : this.#downloadArchived(descriptor, read),
      read,
    );
  }

  /** Returns what `download` gives, once it has ended; the signal's reason when the signal has aborted by then,
   *  whatever the download gave or failed with. */
  async #withAbortReason<T>(download: () => Promise<T>, options: { signal?: AbortSignal }): Promise<T> {
    const { signal } = options;
    signal?.throwIfAborted();
    try {
      const result = await download();
      signal?.throwIfAborted();
      return result;
    } catch (error) {
      throw signal?.aborted ? signal.reason : error;
    }
  }

  /** Downloads a pinned file into one buffer of the pinned size and checks it. The buffer is allocated before the
   *  request, so a size that cannot be allocated never opens a response. */
  async #downloadPinned(pinned: PinnedFile, options: DownloadOptions): Promise<Uint8Array> {
    const { signal, onProgress } = options;
    const out = allocateBytes(pinned.size, pinned.url);
    const { headers, reader } = await open(pinned.url, { fetch: this.#fetch, signal });
    const stop = cancelOnAbort(reader, { signal });
    let loaded = 0;
    try {
      const { total, exact } = transferSize(pinned, headers);
      for (;;) {
        // A signal that aborted, a progress callback's own abort included, has had the reader canceled.
        signal?.throwIfAborted();
        const result = await reader.read();
        // A chunk handed over as the signal aborts is neither copied nor reported.
        signal?.throwIfAborted();
        const chunk = chunkOf(result);
        if (chunk === null) break;
        if (loaded + chunk.length > out.length) {
          throw new DownloadError(`${pinned.url} is longer than ${out.length} bytes`);
        }
        out.set(chunk, loaded);
        loaded += chunk.length;
        invokeCallback(
          onProgress,
          exact
            ? { loaded, total, estimated: false }
            : { loaded: Math.min(total, Math.round((loaded * total) / out.length)), total, estimated: true },
        );
      }
    } finally {
      await stop();
      releaseReader(reader);
    }
    signal?.throwIfAborted();
    if (loaded !== out.length) throw new DownloadError(`${pinned.url} ended after ${loaded} of ${out.length} bytes`);
    return verifyDigest(pinned, out);
  }

  /** Streams a .tar.gz and returns one member, checked. The streams it reads through are made before the request, and
   *  the body is piped into the counter and the counter into gunzip. Reading stops as soon as the member is complete:
   *  the decompressed stream's reader and the body's own reader are canceled then, as however else reading ends, and
   *  the member is checked, or the download rejects, only once those cancels, a read of the body still pending and both
   *  pipes have settled, and the two readers are released. */
  async #downloadArchived(archived: ArchivedFile, options: DownloadOptions): Promise<Uint8Array> {
    const { signal, onProgress } = options;
    const decoders = archiveDecoders(archived, { onProgress, signal });
    const { headers, reader: source } = await open(archived.url, { fetch: this.#fetch, signal });
    const body = bodyStream(source, { signal });
    let reader: BodyReader | null = null,
      pipes: Promise<unknown> = Promise.resolve();
    let member: Uint8Array;
    try {
      signal?.throwIfAborted();
      decoders.measure(contentLength(headers));
      pipes = Promise.allSettled([
        body.stream.pipeTo(decoders.counter.writable),
        decoders.counter.readable.pipeTo(decoders.gunzip.writable),
      ]);
      reader = decoders.gunzip.readable.getReader();
      member = await readMember(archived, reader, { signal });
    } finally {
      await Promise.all([reader === null ? null : cancelReader(reader), body.stop(), pipes]);
      if (reader !== null) releaseReader(reader);
    }
    signal?.throwIfAborted();
    return verifyDigest(archived, member);
  }
}

/** Returns `bytes`, once they are `file.size` long and match `file.sha256`; otherwise the promise rejects. A stored
 *  copy is checked by this, so bytes of the right digest and the wrong size count as damaged. */
export async function verifyDigest(file: PinnedFile | ArchivedFile, bytes: Uint8Array): Promise<Uint8Array> {
  if (bytes.length !== file.size) {
    const name = file.kind === "archive-member" ? `${file.member} in ${file.url}` : file.url;
    throw new DownloadError(`${name} holds ${bytes.length} bytes, expected ${file.size}`);
  }
  const found = await sha256Hex(bytes);
  if (found !== file.sha256) {
    throw new DownloadError(`${file.url} arrived with SHA-256 ${found}, expected ${file.sha256}`);
  }
  return bytes;
}

/** The bytes after a tar header being read: `then` takes them once whole and gives the member's bytes, or null when
 *  they were metadata for the next entry; padding fills out the last block. */
interface Entry {
  into: Uint8Array;
  got: number;
  then: (bytes: Uint8Array) => Uint8Array | null;
  padding: number;
}

/** A reader of a response's body. */
type BodyReader = ReturnType<NonNullable<FetchResponse["body"]>["getReader"]>;

/** What one `read()` of a BodyReader gives. */
type ReadResult = Awaited<ReturnType<BodyReader["read"]>>;

/** Returns the headers and a reader of the body of the response for `url`, made with `fetch` (or `globalThis.fetch` as
 *  it is now); in Node.js, for a `file:` URL, those of the file it names, read from disk (`openFileUrl`). The response
 *  is refused unless it has the shape of a FetchResponse, is OK and has a body; a response refused, or one that comes
 *  after the signal aborted, has its body canceled before this rejects. */
async function open(url: string, options: { fetch?: FetchFunction; signal?: AbortSignal }): Promise<OpenedFile> {
  if (isFileUrl(url)) return openFileUrl(url, { signal: options.signal });
  const { fetch: chosen, signal } = options;
  const fetch = chosen ?? (globalThis.fetch as FetchFunction);
  const answer: unknown = await fetch(url, { signal, cache: "no-store" });
  const refuse = async (error: unknown): Promise<never> => {
    await cancelStream(bodyOf(answer));
    throw error;
  };
  if (signal?.aborted) return refuse(signal.reason);
  const response = readResponse(answer);
  if (response === null)
    return refuse(
      new DownloadShapeError(`the fetch for ${url} resolved with no response { ok, status, headers, body }`),
    );
  const { ok, status, headers, body } = response;
  if (!ok) return refuse(new DownloadError(`${url} answered HTTP ${status}`));
  if (body === null) throw new DownloadError(`${url} answered without a body`);
  let reader: BodyReader;
  try {
    reader = body.getReader();
  } catch (error) {
    return refuse(error);
  }
  return { headers, reader };
}

/** Cancels `reader` as soon as the signal aborts, so that a read still pending settles; at once when it has aborted
 *  already, before this was called. Gives `stop`, which cancels the reader (once, whichever comes first) and settles
 *  once that cancel has. */
function cancelOnAbort(reader: BodyReader, options: { signal?: AbortSignal }): () => Promise<void> {
  const { signal } = options;
  let canceled: Promise<void> | null = null;
  const cancel = (): Promise<void> => (canceled ??= cancelReader(reader));
  const onAbort = (): void => void cancel();
  signal?.addEventListener("abort", onAbort, { once: true });
  if (signal?.aborted) void cancel();
  return async () => {
    signal?.removeEventListener("abort", onAbort);
    await cancel();
  };
}

/** Returns the size of a pinned file's transfer, and whether it is the file as it is: the response's Content-Length
 *  when it gives one, otherwise `downloadSize` when the file names it, otherwise the file's size. */
function transferSize(pinned: PinnedFile, headers: FetchResponse["headers"]): { total: number; exact: boolean } {
  const length = contentLength(headers);
  if (length !== null) return { total: length, exact: length === pinned.size };
  if (pinned.downloadSize !== undefined) return { total: pinned.downloadSize, exact: false };
  return { total: pinned.size, exact: true };
}

/** Returns the chunk a read gave, or null at the body's end; a chunk must be a Uint8Array. */
function chunkOf(result: ReadResult): Uint8Array | null {
  const { done, value } = result;
  if (done) return null;
  if (!isUint8Array(value)) throw new DownloadShapeError("a response body gave a chunk that is not a Uint8Array");
  return new Uint8Array(value.buffer, value.byteOffset, value.byteLength);
}

/** Releases a reader's lock on its stream, when the reader has a function `releaseLock`, whatever it does; called once
 *  the reader's cancel and the reads begun with it have settled. */
function releaseReader(reader: BodyReader): void {
  try {
    const release: unknown = (reader as { releaseLock?: unknown }).releaseLock;
    if (typeof release === "function") release.call(reader);
  } catch {
    // A reader that fails to release has nothing more to end.
  }
}

/** Returns the transforms an archive's bytes are read through: one counting the compressed bytes for progress, then
 *  gunzip; and `measure`, which tells the counter the response's Content-Length (or null) before any byte comes. The
 *  count is reported against that length, never above it, or without one against `downloadSize` raised to the bytes
 *  read once they pass it; always estimated, since the read stops at the member's end. A chunk counted as the signal
 *  aborts, the progress callback's own abort included, goes no further: the counter errors with the signal's reason. */
function archiveDecoders(
  archived: ArchivedFile,
  options: { onProgress: DownloadOptions["onProgress"]; signal?: AbortSignal },
): {
  counter: TransformStream<Uint8Array, Uint8Array>;
  gunzip: TransformStream<Uint8Array, Uint8Array>;
  measure(length: number | null): void;
} {
  const { onProgress, signal } = options;
  let compressed = 0,
    length: number | null = null;
  const counter = new TransformStream<Uint8Array, Uint8Array>({
    transform(chunk, controller) {
      compressed += chunk.length;
      invokeCallback(
        onProgress,
        length === null
          ? { loaded: compressed, total: Math.max(archived.downloadSize, compressed), estimated: true }
          : { loaded: Math.min(compressed, length), total: length, estimated: true },
      );
      signal?.throwIfAborted();
      controller.enqueue(chunk);
    },
  });
  const gunzip = new DecompressionStream("gzip") as unknown as TransformStream<Uint8Array, Uint8Array>;
  return {
    counter,
    gunzip,
    measure(given) {
      length = given;
    },
  };
}

/** Returns a ReadableStream of the chunks a body's reader gives, so that it can be piped through decoders, and `stop`,
 *  which ends reading: the reader is canceled (at once, too, when the signal aborts), and it settles once that cancel
 *  and a read still pending have settled and the reader is released. No read is begun once the stream is canceled or
 *  stopped, or once the signal has aborted, which errors the stream with its reason, as a read that returns once the
 *  signal has aborted does, its chunk unused. A read that fails errors the stream. */
function bodyStream(
  reader: BodyReader,
  options: { signal?: AbortSignal },
): { stream: ReadableStream<Uint8Array>; stop(): Promise<void> } {
  const { signal } = options;
  const stopReader = cancelOnAbort(reader, { signal });
  let stopped = false,
    pending: Promise<unknown> = Promise.resolve();
  const stream = new ReadableStream<Uint8Array>({
    async pull(controller) {
      if (stopped) return;
      signal?.throwIfAborted();
      const read = reader.read();
      pending = read.catch(() => {});
      const result = await read;
      signal?.throwIfAborted();
      const chunk = chunkOf(result);
      if (stopped) return;
      if (chunk === null) controller.close();
      else controller.enqueue(chunk);
    },
    cancel() {
      stopped = true;
    },
  });
  return {
    stream,
    async stop() {
      stopped = true;
      await stopReader();
      await pending;
      releaseReader(reader);
    },
  };
}

/** Returns the response's Content-Length when it gives a valid one (decimal digits only, as HTTP writes it, around
 *  which whitespace is ignored, making a whole number of bytes above 0), otherwise null. */
function contentLength(headers: FetchResponse["headers"]): number | null {
  const header: unknown = headers.get("Content-Length");
  const digits = typeof header === "string" ? header.trim() : "";
  const length = /^[0-9]+$/.test(digits) ? Number(digits) : NaN;
  return Number.isSafeInteger(length) && length > 0 ? length : null;
}

/** Reads the tar stream `reader` gives up to the end of `archived.member`, and resolves with the member's bytes as soon
 *  as they are complete, before they are checked; rejects when the archive ends first or is damaged, and with the
 *  signal's reason before any read once the signal has aborted, and as soon as a read returns once it has. */
async function readMember(
  archived: ArchivedFile,
  reader: BodyReader,
  options: { signal?: AbortSignal },
): Promise<Uint8Array> {
  const { signal } = options;
  const decoder = new TextDecoder();
  const field = (header: Uint8Array, at: number, length: number): string =>
    decoder.decode(header.subarray(at, at + length)).replace(/\0[\s\S]*$/, "");
  // What the bytes after a header are: the member, metadata for the next entry, or skipped.
  let reading: Entry | null = null;
  let rest = new Uint8Array(0),
    skip = 0;
  // A path and size an extended header or a long name gives the next entry.
  let next: { path?: string; size?: number } = {};
  /** Read the `size` bytes after a header, padded to whole blocks, into `into` and hand them to `then`. */
  const entry = (into: Uint8Array, then: (bytes: Uint8Array) => Uint8Array | null): Entry => ({
    into,
    got: 0,
    then,
    padding: Math.ceil(into.length / BLOCK) * BLOCK - into.length,
  });
  for (;;) {
    signal?.throwIfAborted();
    const result = await reader.read();
    signal?.throwIfAborted();
    const value = chunkOf(result);
    if (value === null) break;
    let chunk: Uint8Array = value;
    if (rest.length) {
      chunk = new Uint8Array(rest.length + value.length);
      chunk.set(rest);
      chunk.set(value, rest.length);
      rest = new Uint8Array(0);
    }
    let p = 0;
    while (p < chunk.length) {
      if (reading !== null) {
        const current: Entry = reading;
        const n = Math.min(current.into.length - current.got, chunk.length - p);
        current.into.set(chunk.subarray(p, p + n), current.got);
        current.got += n;
        p += n;
        if (current.got === current.into.length) {
          reading = null;
          skip = current.padding;
          const member = current.then(current.into);
          if (member !== null) return member;
        }
      } else if (skip) {
        const n = Math.min(skip, chunk.length - p);
        skip -= n;
        p += n;
      } else if (chunk.length - p < BLOCK) {
        rest = chunk.slice(p);
        break;
      } else {
        const header = chunk.subarray(p, p + BLOCK);
        p += BLOCK;
        const name = field(header, 0, 100);
        if (!name) continue;
        // Octal digits, padded with spaces or NULs; an empty field is zero.
        const sizeField = field(header, 124, 12).trim();
        const headerSize = sizeField === "" ? 0 : entrySize(sizeField, 8, archived.url);
        const type = header[156];
        if (type === LONG_NAME) {
          reading = entry(new Uint8Array(headerSize), (bytes) => {
            next = { ...next, path: decoder.decode(bytes).replace(/\0[\s\S]*$/, "") };
            return null;
          });
          continue;
        }
        if (type === PAX_HEADER) {
          reading = entry(new Uint8Array(headerSize), (bytes) => {
            next = { ...next, ...paxRecords(bytes, archived.url) };
            return null;
          });
          continue;
        }
        // A POSIX ustar header ("ustar\0") splits a long path into a prefix and a name; a GNU header ("ustar \0") uses
        // those bytes for other fields.
        const posix = decoder.decode(header.subarray(257, 263)) === "ustar\0";
        const prefix = posix ? field(header, 345, 155) : "";
        const path = next.path ?? (prefix ? `${prefix}/${name}` : name);
        const size = next.size ?? headerSize;
        next = {};
        if (REGULAR.has(type) && path === archived.member) {
          if (size !== archived.size)
            throw new DownloadError(`${archived.member} holds ${size} bytes, expected ${archived.size}`);
          if (size === 0) return new Uint8Array(0);
          reading = entry(allocateBytes(size, `${archived.member} in ${archived.url}`), (bytes) => bytes);
        } else skip = Math.ceil(size / BLOCK) * BLOCK;
      }
    }
  }
  throw new DownloadError(`${archived.url} holds no file ${archived.member}`);
}

/** Cancels a body's reader, whatever it does; settles once the cancel has. */
async function cancelReader(reader: BodyReader): Promise<void> {
  try {
    await reader.cancel();
  } catch {
    // A reader that fails to cancel has nothing more to end.
  }
}

/** Returns the SHA-256 of some bytes as lowercase hex. */
async function sha256Hex(bytes: Uint8Array): Promise<string> {
  const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", overArrayBuffer(bytes)));
  return Array.from(digest, (b) => b.toString(16).padStart(2, "0")).join("");
}

/** Cancels a body read from what a fetch answered, when it has a function `cancel`, whatever it does; settles once the
 *  cancel has. */
async function cancelStream(body: unknown): Promise<void> {
  try {
    if ((typeof body === "object" || typeof body === "function") && body !== null) {
      const cancel: unknown = (body as { cancel?: unknown }).cancel;
      if (typeof cancel === "function") await (cancel as () => Promise<void>).call(body);
    }
  } catch {
    // A cancel that fails leaves nothing more to cancel.
  }
}

/** Returns the `body` of what a fetch answered; undefined when there is none. */
function bodyOf(answer: unknown): unknown {
  return (typeof answer === "object" || typeof answer === "function") && answer !== null
    ? (answer as { body?: unknown }).body
    : undefined;
}

/** Returns what a fetch answered as a FetchResponse, when it has that shape: `ok`, `status`, `headers.get`, and a
 *  `body` with `getReader` or null; otherwise null. */
function readResponse(value: unknown): FetchResponse | null {
  if (typeof value !== "object" || value === null) return null;
  const { ok, status, headers, body } = value as Record<string, unknown>;
  if (!(typeof ok === "boolean" && typeof status === "number" && typeof headers === "object" && headers !== null))
    return null;
  if (typeof (headers as { get?: unknown }).get !== "function") return null;
  if (!(
    body === null ||
    (typeof body === "object" && body !== null && typeof (body as { getReader?: unknown }).getReader === "function")
  ))
    return null;
  return { ok, status, headers: headers as FetchResponse["headers"], body: body as FetchResponse["body"] };
}

/** Returns a size read from a tar header or an extended header: decimal or octal digits only, making a safe integer;
 *  anything else is a damaged archive, refused before any byte is allocated or skipped by it. */
function entrySize(digits: string, radix: 8 | 10, url: string): number {
  const valid = radix === 8 ? /^[0-7]+$/ : /^[0-9]+$/;
  const size = valid.test(digits) ? parseInt(digits, radix) : NaN;
  if (!(Number.isSafeInteger(size) && size >= 0))
    throw new DownloadError(`${url} is a damaged tar archive: an entry's size is ${JSON.stringify(digits)}`);
  return size;
}

/** Returns the records of a POSIX extended header ("<length> <key>=<value>\n" each) that bear on finding a member: its
 *  path and size. */
function paxRecords(bytes: Uint8Array, url: string): { path?: string; size?: number } {
  const decoder = new TextDecoder();
  const found: { path?: string; size?: number } = {};
  let at = 0;
  while (at < bytes.length) {
    // The length counts the record's bytes, its own digits and the trailing newline included.
    let space = at;
    while (space < bytes.length && bytes[space] !== 0x20) space++;
    const length = Number(decoder.decode(bytes.subarray(at, space)));
    if (!(Number.isSafeInteger(length) && length > space - at + 1 && at + length <= bytes.length)) break;
    const record = decoder.decode(bytes.subarray(space + 1, at + length)).replace(/\n$/, "");
    const equals = record.indexOf("=");
    if (equals > 0) {
      const key = record.slice(0, equals),
        value = record.slice(equals + 1);
      if (key === "path") found.path = value;
      else if (key === "size") found.size = entrySize(value, 10, url);
    }
    at += length;
  }
  return found;
}

/** Returns `bytes` over an ArrayBuffer, as `crypto.subtle` takes them: the same view when it is over one, otherwise a
 *  copy. */
function overArrayBuffer(bytes: Uint8Array): Uint8Array<ArrayBuffer> {
  const buffer = bytes.buffer;
  return buffer instanceof ArrayBuffer ? new Uint8Array(buffer, bytes.byteOffset, bytes.byteLength) : bytes.slice();
}
