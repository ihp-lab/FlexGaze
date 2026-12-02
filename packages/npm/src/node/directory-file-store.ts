// Downloaded files kept on disk in Node.js, one file per SHA-256 in a directory the caller names. As with every
// FileStore, a failure counts as the file not being there.

import { mkdir, open, readFile, readdir, rename, rm, stat } from "node:fs/promises";
import { join, resolve } from "node:path";
import { pid } from "node:process";
import type { FileStore } from "../contracts/types.js";
import { markPackageStore } from "../loading/builtin-instances.js";

const DIGEST = /^[0-9a-f]{64}$/;

/** A FileStore in a directory, one file per SHA-256, made when the first file is put. There is no default directory:
 *  the caller names it. A file is written under a temporary name of its own, created exclusively, and renamed once
 *  complete, so neither an interrupted write nor two writes of one digest at once ever leave a partial file under its
 *  digest; `clear` removes only files named by a digest. A store of your own implements `FileStore`; extending this
 *  class is not a supported way to customize it: a subclass keeps every contract of DirectoryFileStore, and FlexGaze
 *  treats it as a DirectoryFileStore. */
export class DirectoryFileStore implements FileStore {
  readonly #directory: string;

  /** @param directory the directory to keep files in, not empty. */
  constructor(directory: string) {
    if (typeof directory !== "string" || !directory) throw new TypeError("DirectoryFileStore takes a directory");
    this.#directory = resolve(directory);
    // Every DirectoryFileStore is a built-in store and shares no buffer with FlexGaze: `get` gives a view of the new
    // memory `readFile` resolves with, which nothing else holds, and `put` only reads its bytes, while it writes them
    // to the file, until its promise settles.
    markPackageStore(this);
  }

  async has(sha256: string): Promise<boolean> {
    try {
      return (await stat(this.#pathOf(sha256))).isFile();
    } catch {
      return false;
    }
  }

  /** Resolves with the file's bytes, a Uint8Array viewing the new buffer the read gave rather than a copy of it; null
   *  when the file cannot be read. */
  async get(sha256: string): Promise<Uint8Array | null> {
    try {
      const read = await readFile(this.#pathOf(sha256));
      return new Uint8Array(read.buffer, read.byteOffset, read.byteLength);
    } catch {
      return null;
    }
  }

  async put(sha256: string, bytes: Uint8Array): Promise<void> {
    // Each put writes a temporary file of its own, created exclusively under a random name, and removes only that file
    // when it fails.
    let created: string | null = null;
    try {
      const path = this.#pathOf(sha256);
      await mkdir(this.#directory, { recursive: true });
      const partial = `${path}.${pid}.${crypto.randomUUID()}.partial`;
      const file = await open(partial, "wx");
      created = partial;
      try {
        await file.writeFile(bytes);
      } finally {
        await file.close();
      }
      await rename(partial, path);
      created = null;
    } catch {
      if (created !== null) await rm(created, { force: true }).catch(() => {});
    }
  }

  async delete(sha256: string): Promise<void> {
    try {
      await rm(this.#pathOf(sha256), { force: true });
    } catch {
      // Already gone or unavailable.
    }
  }

  /** Resolves with the stored files, as a map from SHA-256 to size in bytes: each file named by a digest. A file that
   *  cannot be looked at once listed (another store of the same directory removed it meanwhile) is left out, and the
   *  others are still counted. */
  async sizes(): Promise<Map<string, number>> {
    const files = new Map<string, number>();
    for (const name of await this.#digests()) {
      try {
        files.set(name, (await stat(join(this.#directory, name))).size);
      } catch {
        // Gone since it was listed.
      }
    }
    return files;
  }

  /** Removes every file of this store, and nothing else: each file named by a digest, as listed; one already gone does
   *  not stop the others. */
  async clear(): Promise<void> {
    for (const name of await this.#digests()) await rm(join(this.#directory, name), { force: true }).catch(() => {});
  }

  /** Returns the path of a digest's file; a TypeError for anything that is not a digest. */
  #pathOf(sha256: string): string {
    if (!DIGEST.test(sha256)) throw new TypeError(`not a SHA-256 digest: ${sha256}`);
    return join(this.#directory, sha256);
  }

  /** Returns the names of the directory's files that are digests; none when it cannot be listed. */
  async #digests(): Promise<string[]> {
    try {
      return (await readdir(this.#directory)).filter((name) => DIGEST.test(name));
    } catch {
      return [];
    }
  }
}
