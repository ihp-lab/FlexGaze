// Types shared by the package's entry points. Nothing here depends on browser types, so the Node.js entry can use them
// as they are. Descriptors are plain, structured-cloneable data: written as object literals, posted to workers as they
// are, and checked by their fields, never by their class.

/** A head box in pixels, [x0, y0, x1, y1], in continuous coordinates where pixel u covers [u, u + 1). */
export type Box = [number, number, number, number];

/** An RGBA image, four bytes per pixel, row by row; `data` holds exactly width x height x 4 bytes. An ImageData is
 *  one. */
export interface Frame {
  data: Uint8Array | Uint8ClampedArray;
  width: number;
  height: number;
}

/** A 3D direction in camera coordinates: x right, y down, z forward. */
export type Direction = [number, number, number];

/** A camera's intrinsics in OpenCV's convention. A `Camera` is one; so is a plain object. */
export interface CameraIntrinsics {
  /** The 3 x 3 camera matrix, row by row, with pixel centers at integers. */
  readonly matrix: readonly (readonly number[])[];
  /** Distortion coefficients in OpenCV's order (4, 5, 8, 12 or 14 of them), or null for a pinhole camera. */
  readonly distortion: readonly number[] | null;
}

/** A file downloaded as it is, pinned by its address, SHA-256 and size. */
export interface PinnedFile {
  readonly kind: "file";
  /** Where the file is downloaded from. In Node.js it may be a `file:` URL, whose file is read from disk rather than
   *  fetched. */
  readonly url: string;
  /** Lowercase hex SHA-256 of the file; downloads that differ are refused. */
  readonly sha256: string;
  /** Size of the file in bytes. */
  readonly size: number;
  /** About how many bytes the response body weighs when the transfer is compressed; an estimate. Download progress
   *  counts against it when the response gives no Content-Length. */
  readonly downloadSize?: number;
}

/** A file pinned inside a .tar.gz archive: `url` is the archive and `member` the file's full path in it; `sha256` and
 *  `size` are the member's, and `downloadSize` estimates how much of the archive is read to reach the member's end.
 *  Download progress counts against it when the response gives no Content-Length, raised to the bytes read once they
 *  pass it. */
export interface ArchivedFile {
  readonly kind: "archive-member";
  /** Where the archive is downloaded from. In Node.js it may be a `file:` URL, whose file is read from disk rather than
   *  fetched. */
  readonly url: string;
  readonly member: string;
  readonly sha256: string;
  readonly size: number;
  readonly downloadSize: number;
}

/** Progress of a download, in bytes crossing the network, or read from disk for a `file:` URL in Node.js. Within one
 *  download `loaded` never passes `total` and never goes down. */
export interface ByteProgress {
  /** Bytes transferred so far; for a compressed transfer, the bytes decoded so far scaled to the transfer's size. */
  loaded: number;
  /** Bytes the transfer takes: the response's Content-Length when it gives one (for a file read from disk, its size on
   *  disk), otherwise the file's `downloadSize` (for an archive member, raised to the bytes read once they pass it),
   *  otherwise its size. */
  total: number;
  /** Whether the counts may be estimates: they may be for a compressed transfer, and always are for an archive member,
   *  whose last `loaded` may stay below `total`. */
  estimated: boolean;
}

/** One head's gaze. */
export interface GazePrediction {
  /** The head box the prediction is for, in the input image's pixels. */
  box: Box;
  /** Unit gaze direction in camera coordinates. */
  direction: Direction;
  /** Concentration of the von Mises-Fisher distribution around `direction`; larger is more certain. */
  kappa: number;
  /** The detection score, present only when a detector found the head; absent for boxes the caller gave and from
   *  `FlexGazeModel.predict`. */
  detectionScore?: number;
}

/** Downloaded files kept by their SHA-256. Every method is async, and every failure (thrown or rejected) counts as the
 *  file not being there, so a store never stops a download. Two stores of the same storage may be in use at once (the
 *  two workers of a pipeline, or two FlexGaze instances), so an implementation keeps each file whole under concurrent
 *  `put`, `get` and `delete`. When FlexGaze closes a store, every call it made to the store has settled, and once
 *  loading stops it begins no new call. A store of your own implements this interface; extending CacheStorageFileStore
 *  or DirectoryFileStore is not a supported way to customize one. */
export interface FileStore {
  /** Resolves with whether a file with this digest is stored. */
  has(sha256: string): Promise<boolean>;
  /** Resolves with the stored bytes, or null. The store never changes, reuses or transfers the buffer of bytes it has
   *  given; a store that needs that buffer again gives a copy. A store vouched for with `cacheSharesNoBuffers` gives
   *  memory made for this call alone. */
  get(sha256: string): Promise<Uint8Array | null>;
  /** Stores bytes under their digest; failures are silent. The store may keep, change or transfer `bytes`, unless it is
   *  vouched for with `cacheSharesNoBuffers`: then it only reads them until its promise settles and keeps no reference
   *  to them. */
  put(sha256: string, bytes: Uint8Array): Promise<void>;
  /** Removes one file. */
  delete(sha256: string): Promise<void>;
}
