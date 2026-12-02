// The part of mp4box.js (vendored under demo/vendor/mp4box, mapped to "mp4box" by the page's import map) that
// webcodecs-video-source.ts reads: the file parser, the movie and track summary it reports, a track's sample table and
// edit list, QuickTime metadata, and the stream that writes a codec configuration box back out. Boxes are declared as
// the shapes read, not as their classes.

declare module "mp4box" {
  export enum Endianness {
    BIG_ENDIAN = 1,
    LITTLE_ENDIAN = 2,
  }

  /** An ArrayBuffer that knows where in the file it starts. */
  export class MP4BoxBuffer extends ArrayBuffer {
    fileStart: number;
    static fromArrayBuffer(buffer: ArrayBuffer, fileStart: number): MP4BoxBuffer;
  }

  /** Reads and writes scalars over a growing buffer; `buffer` is trimmed to the bytes written. */
  export class DataStream {
    constructor(arrayBuffer?: ArrayBuffer | DataView | number, byteOffset?: number, endianness?: Endianness);
    get buffer(): MP4BoxBuffer;
    set buffer(value: MP4BoxBuffer);
  }

  /** A box that writes itself, header included. */
  export interface WritableBox {
    write(stream: DataStream): void;
  }

  /** A sample description; a video one holds its codec configuration box. */
  export interface SampleEntry {
    avcC?: WritableBox;
    hvcC?: WritableBox;
    av1C?: WritableBox;
  }

  /** One entry of an edit list: `segment_duration` in movie timescale units, `media_time` in track units (-1 for an
   *  empty edit). */
  export interface EditListEntry {
    segment_duration: number;
    media_time: number;
    media_rate_integer: number;
    media_rate_fraction: number;
  }

  /** One sample of a track's sample table, times in track timescale units. */
  export interface Sample {
    offset: number;
    size: number;
    cts: number;
    duration: number;
    is_sync: boolean;
  }

  export interface TrakBox {
    edts?: { elst?: { entries: EditListEntry[] } };
    samples: Sample[];
    mdia: { minf: { stbl: { stsd: { entries: SampleEntry[] } } } };
  }

  /** A QuickTime metadata value: `raw` its bytes, `value` those decoded by `valueType` where the parser knows the
   *  type. */
  export interface DataBox {
    valueType: number;
    raw: Uint8Array;
    value: string | number | bigint | undefined;
  }

  /** A metadata box; in QuickTime form it names its keys by index (from 1) and holds the item of each index. */
  export interface MetaBox {
    keys?: { keys: Record<string, string> };
    ilst?: { list: Record<string, DataBox> };
  }

  export interface MoovBox {
    meta?: MetaBox;
    udta?: { meta?: MetaBox };
  }

  /** A track as the movie summary reports it; `video` is set on a video track. */
  export interface Track {
    id: number;
    codec: string;
    timescale: number;
    nb_samples: number;
    matrix: Int32Array;
    video?: { width: number; height: number };
  }

  /** The movie summary reported once the moov box is read. */
  export interface Movie {
    duration: number;
    timescale: number;
    isFragmented: boolean;
    tracks: Track[];
  }

  export class ISOFile {
    moov?: MoovBox;
    onReady?: (info: Movie) => void;
    onError?: (module: string, message: string) => void;
    /** Parses a buffer; returns the file position to read from next, or undefined when the buffer was not taken. */
    appendBuffer(buffer: MP4BoxBuffer, last?: boolean): number | undefined;
    getTrackById(id: number): TrakBox | undefined;
  }

  export function createFile(keepMdatData?: boolean): ISOFile;
}
