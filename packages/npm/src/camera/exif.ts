// The lens focal length from the EXIF block of a JPEG (APP1 "Exif\0\0") or a PNG (eXIf chunk), as a 35 mm equivalent.
// Pure byte parsing, so it runs in a window, a worker or Node.js; every malformed or unsupported input yields null.
// `Camera` offers this as `Camera.focalLength35mmFromExif`.

import { FILM_DIAGONAL_MM } from "./camera-constants.js";

/** Millimeters per unit of FocalPlaneResolutionUnit: inch, cm, mm, µm. */
const MM_PER_UNIT: Record<number, number> = { 2: 25.4, 3: 10, 4: 1, 5: 0.001 };
const EXIF_HEADER = [0x45, 0x78, 0x69, 0x66, 0, 0]; // "Exif\0\0"
const TYPE_SIZE: Record<number, number> = { 1: 1, 3: 2, 4: 4, 5: 8, 6: 1, 8: 2, 9: 4, 10: 8, 11: 4, 12: 8 };

/** Returns the 35 mm equivalent focal length in millimeters in a JPEG's or PNG's EXIF, or null. The pixel focal length
 *  at the given size is that * hypot(width, height) / FILM_DIAGONAL_MM.
 *  @param bytes the encoded file.
 *  @param width the decoded, orientation-corrected image width.
 *  @param height the decoded, orientation-corrected image height. */
export function focalLength35mmFromExif(bytes: Uint8Array, width: number, height: number): number | null {
  try {
    if (!(
      typeof width === "number" &&
      typeof height === "number" &&
      width > 0 &&
      height > 0 &&
      Number.isFinite(width * height)
    ))
      return null;
    const u8 = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
    const tiff = tiffBlock(u8);
    const tags = tiff && readTags(tiff);
    if (!tags) return null;

    const focal35 = tags.get(0xa405);
    if (focal35 !== undefined && focal35 > 0) return focal35;

    const focal = tags.get(0x920a);
    const mmPerUnit = MM_PER_UNIT[tags.get(0xa210) ?? 2];
    const resX = tags.get(0xa20e);
    const resY = tags.get(0xa20f);
    if (!(
      focal !== undefined &&
      focal > 0 &&
      resX !== undefined &&
      resX > 0 &&
      resY !== undefined &&
      resY > 0 &&
      mmPerUnit
    ))
      return null;

    // Focal plane resolution is per stored-orientation pixel of a PixelX/YDimension sized image; orientations 5-8 store
    // the image transposed relative to its display.
    const orientation = tags.get(0x0112);
    const transposed = orientation !== undefined && orientation >= 5 && orientation <= 8;
    const [storedW, storedH] = transposed ? [height, width] : [width, height];
    const dimX = tags.get(0xa002);
    const dimY = tags.get(0xa003);
    const fx = (focal / mmPerUnit) * resX * (dimX !== undefined && dimX > 0 ? storedW / dimX : 1);
    const fy = (focal / mmPerUnit) * resY * (dimY !== undefined && dimY > 0 ? storedH / dimY : 1);
    const result = (((fx + fy) / 2) * FILM_DIAGONAL_MM) / Math.hypot(width, height);
    return Number.isFinite(result) && result > 0 ? result : null;
  } catch {
    return null;
  }
}

/** Returns the TIFF bytes carried by a JPEG or PNG file, or null. */
function tiffBlock(u8: Uint8Array): Uint8Array | null {
  const view = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
  if (u8[0] === 0xff && u8[1] === 0xd8) {
    for (let at = 2; at + 4 <= u8.length;) {
      if (u8[at] !== 0xff) return null;
      const marker = u8[at + 1];
      if (marker === 0xff) {
        at += 1;
        continue;
      } // fill byte
      if (marker === 0xd9 || marker === 0xda) return null; // EOI, or SOS: no metadata follows
      if (marker === 0x01 || (marker >= 0xd0 && marker <= 0xd7)) {
        at += 2;
        continue;
      }
      const end = at + 2 + view.getUint16(at + 2);
      if (end > u8.length) return null;
      if (marker === 0xe1 && startsWith(u8, at + 4, EXIF_HEADER)) return u8.subarray(at + 10, end);
      at = end;
    }
    return null;
  }
  if (startsWith(u8, 0, [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a])) {
    for (let at = 8; at + 12 <= u8.length;) {
      const end = at + 8 + view.getUint32(at);
      if (end + 4 > u8.length) return null;
      const type = String.fromCharCode(...u8.subarray(at + 4, at + 8));
      if (type === "eXIf") {
        const data = u8.subarray(at + 8, end);
        return startsWith(data, 0, EXIF_HEADER) ? data.subarray(6) : data;
      }
      if (type === "IEND") return null;
      at = end + 4;
    }
  }
  return null;
}

/** Returns a map from each tag to its first value as a finite number, for the IFD0 and Exif IFD of a TIFF block. */
function readTags(tiff: Uint8Array): Map<number, number> | null {
  const view = new DataView(tiff.buffer, tiff.byteOffset, tiff.byteLength);
  const order = String.fromCharCode(tiff[0], tiff[1]);
  if (order !== "II" && order !== "MM") return null;
  const le = order === "II";
  if (view.getUint16(2, le) !== 42) return null;

  const value = (type: number, count: number, field: number): number | undefined => {
    const size = TYPE_SIZE[type];
    if (!size || count < 1) return undefined;
    const at = size * count <= 4 ? field : view.getUint32(field, le);
    if (at + size * count > tiff.length) return undefined;
    switch (type) {
      case 1:
        return view.getUint8(at);
      case 6:
        return view.getInt8(at);
      case 3:
        return view.getUint16(at, le);
      case 8:
        return view.getInt16(at, le);
      case 4:
        return view.getUint32(at, le);
      case 9:
        return view.getInt32(at, le);
      case 5:
        return view.getUint32(at, le) / view.getUint32(at + 4, le);
      case 10:
        return view.getInt32(at, le) / view.getInt32(at + 4, le);
      case 11:
        return view.getFloat32(at, le);
      case 12:
        return view.getFloat64(at, le);
    }
    return undefined;
  };

  const tags = new Map<number, number>();
  const readIfd = (offset: number): void => {
    if (!(offset >= 8 && offset + 2 <= tiff.length)) return;
    // Only entries lying wholly inside the block are read, whatever the declared count.
    const entries = Math.min(view.getUint16(offset, le), Math.floor((tiff.length - offset - 2) / 12));
    for (let i = 0; i < entries; i++) {
      const entry = offset + 2 + 12 * i;
      const v = value(view.getUint16(entry + 2, le), view.getUint32(entry + 4, le), entry + 8);
      if (v !== undefined && Number.isFinite(v)) tags.set(view.getUint16(entry, le), v);
    }
  };
  readIfd(view.getUint32(4, le));
  const exifIfd = tags.get(0x8769);
  tags.delete(0x8769);
  if (exifIfd !== undefined) readIfd(exifIfd); // Exif IFD values take precedence over IFD0's.
  return tags;
}

/** Returns whether the bytes of `u8` from `at` begin with `prefix`. */
function startsWith(u8: Uint8Array, at: number, prefix: readonly number[]): boolean {
  return prefix.every((b, i) => u8[at + i] === b);
}
