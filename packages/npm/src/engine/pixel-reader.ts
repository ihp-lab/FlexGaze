// Reading an ImageBitmap's pixels in a browser, in a window or a worker. Both modes take images with `readBrowserImage`
// and read frames with this same class. Only browser code imports this module.

import type { Frame } from "../contracts/types.js";
import { readFrame } from "../core/inputs.js";
import { AllocationError, ImageTooLargeError, nameOf } from "../errors/error-classification.js";
import type { FrameScale } from "./frame-steps.js";

/** The largest image a browser's canvas holds, where a larger one reads as transparent black rather than failing
 *  (`browserReadLimit`): at most `maxDimension` pixels a side and `maxArea` pixels. */
export interface CanvasReadLimit {
  readonly maxDimension: number;
  readonly maxArea: number;
}

/** The largest side and the largest area (in pixels) most browsers can read an image at, which an image too large is
 *  shrunk to fit. */
const SHRINK_MAX_DIMENSION = 4096;
const SHRINK_MAX_AREA = 16777216;

/** The largest canvas WebKit holds on iPhone and iPad, in pixels. */
const WEBKIT_MOBILE_AREA = 67108864;

/** The error of a read whose pixels the canvas could not give back, which fails the read whatever the bitmap's size. */
class ReadBackError extends Error {}

/** Reads ImageBitmaps through a canvas of its own, kept between frames of one size until `release()` and cleared before
 *  each, so a frame with transparent pixels reads as itself and not over the frame read before it. A read that fails
 *  lets go of the canvas, so the next read makes a new one. */
export class PixelReader {
  readonly #readLimit: CanvasReadLimit | null;
  #context: OffscreenCanvasRenderingContext2D | null = null;

  /** @param limit the largest image this browser reads, or null for none known: by default this thread's own, and in a
   *    worker the one the caller's thread worked out, which a worker cannot tell. */
  constructor(limit: CanvasReadLimit | null = browserReadLimit()) {
    this.#readLimit = limit;
  }

  /** Returns whether `image` is an ImageBitmap: the browser's own `width` getter answers only for a real one, and
   *  throws for anything else. */
  static isImageBitmap(image: unknown): image is ImageBitmap {
    if (typeof ImageBitmap === "undefined" || typeof image !== "object" || image === null) return false;
    const width = Object.getOwnPropertyDescriptor(ImageBitmap.prototype, "width")?.get;
    if (width === undefined) return false;
    try {
      width.call(image);
      return true;
    } catch {
      return false;
    }
  }

  /** Returns the bitmap's pixels and their scale, read at the bitmap's own size. A bitmap larger than the browser can
   *  read is refused with an ImageTooLargeError naming its size; with `options.shrinkIfTooLarge` it is read at the
   *  largest size most browsers can read instead: the long side is scaled down and rounded down, the short side is
   *  scaled by the same ratio to the nearest pixel, and each axis's scale is its own exact ratio, so coordinates map
   *  back exactly. A bitmap whose short side would come out under half a pixel is refused with a RangeError. A read
   *  refused for the bitmap's origin (a SecurityError), whose pixels cannot be allocated (an AllocationError), or whose
   *  pixels the canvas cannot give back fails with that error, whatever the bitmap's size.
   *  @param options.signal the frame's signal: once it has aborted as the shrunk bitmap comes, its pixels are not read,
   *    the shrunk bitmap is closed and the read rejects with the signal's reason. */
  async read(
    bitmap: ImageBitmap,
    options: { shrinkIfTooLarge?: boolean; signal?: AbortSignal } = {},
  ): Promise<{ frame: Frame; scale: FrameScale }> {
    const { shrinkIfTooLarge = false, signal } = options;
    const { width, height } = bitmap;
    const fitRatio = Math.min(
      SHRINK_MAX_DIMENSION / width,
      SHRINK_MAX_DIMENSION / height,
      Math.sqrt(SHRINK_MAX_AREA / (width * height)),
    );
    let failure: unknown;
    const canvasLimit = this.#readLimit;
    if (
      canvasLimit === null ||
      (Math.max(width, height) <= canvasLimit.maxDimension && width * height <= canvasLimit.maxArea)
    ) {
      try {
        return { frame: this.#readWhole(bitmap), scale: { x: 1, y: 1 } };
      } catch (error) {
        if (
          !(fitRatio < 1) ||
          nameOf(error) === "SecurityError" ||
          error instanceof AllocationError ||
          error instanceof ReadBackError
        )
          throw error;
        failure = error;
      }
    }
    if (!shrinkIfTooLarge)
      throw new ImageTooLargeError(`a ${width} x ${height} image is too large for this browser to read`);
    const size = smallerSize(width, height, fitRatio);
    if (size === null) {
      throw new RangeError(
        `a ${width} x ${height} image cannot be read whole, and scaled to fit ${SHRINK_MAX_DIMENSION} pixels a side its ` +
          `${width < height ? "width" : "height"} would come out under half a pixel`,
        { cause: failure },
      );
    }
    this.#context = null;
    const smaller = await createImageBitmap(bitmap, {
      resizeWidth: size.width,
      resizeHeight: size.height,
      resizeQuality: "high",
    });
    try {
      signal?.throwIfAborted();
      return { frame: this.#readWhole(smaller), scale: { x: size.width / width, y: size.height / height } };
    } finally {
      smaller.close();
    }
  }

  /** Lets go of the canvas kept between frames, so that it can be collected; a later read makes a new one. Called once
   *  no read is under way. */
  release(): void {
    this.#context = null;
  }

  /** Returns the bitmap's pixels at its own size. Pixels that cannot be allocated are an AllocationError, and pixels
   *  the canvas cannot give back fail the read with a ReadBackError. A large canvas on a thread that cannot tell an
   *  iPad from a Mac (`mayBeIPad`) is first checked to keep what is drawn on it, and fails the read with an Error when
   *  it does not. Whatever fails lets go of the canvas, so the next read makes a new one. */
  #readWhole(bitmap: ImageBitmap): ImageData {
    try {
      if (this.#context?.canvas.width !== bitmap.width || this.#context?.canvas.height !== bitmap.height) {
        this.#context = new OffscreenCanvas(bitmap.width, bitmap.height).getContext("2d", { willReadFrequently: true });
        if (
          this.#context !== null &&
          bitmap.width * bitmap.height > WEBKIT_MOBILE_AREA &&
          mayBeIPad() &&
          !keepsDrawing(this.#context)
        )
          throw new Error(`a ${bitmap.width} x ${bitmap.height} canvas reads as transparent black`);
      }
      const context = this.#context;
      if (context === null) throw new Error("this browser gives no 2D context to read the image with");
      if (contextLost(context)) throw new ReadBackError("the 2D context to read the image with was lost");
      context.clearRect(0, 0, bitmap.width, bitmap.height);
      context.drawImage(bitmap, 0, 0);
      let pixels: ImageData;
      try {
        pixels = context.getImageData(0, 0, bitmap.width, bitmap.height);
      } catch (error) {
        const name = nameOf(error);
        if (name === "InvalidStateError") {
          throw new ReadBackError(`could not read back the pixels of a ${bitmap.width} x ${bitmap.height} image`, {
            cause: error,
          });
        }
        if (name !== "RangeError" && !geckoOutOfMemory(error)) throw error;
        throw new AllocationError(`could not allocate the pixels of a ${bitmap.width} x ${bitmap.height} image`, {
          cause: error,
        });
      }
      if (contextLost(context)) throw new ReadBackError("the 2D context to read the image with was lost");
      return pixels;
    } catch (error) {
      this.#context = null;
      throw error;
    }
  }
}

/** Returns the image as an `estimate` call takes it in a browser: an open ImageBitmap itself, or a Frame as `readFrame`
 *  reads it. Both engines take images with this. A closed ImageBitmap (its size reads as 0 x 0) is refused with an
 *  InvalidStateError. */
export function readBrowserImage(image: unknown): ImageBitmap | Frame {
  if (!PixelReader.isImageBitmap(image)) return readFrame(image);
  if (!(image.width > 0 && image.height > 0)) {
    throw new DOMException("The ImageBitmap is closed.", "InvalidStateError");
  }
  return image;
}

/** Returns the largest image this browser's canvas holds, where a larger one reads as transparent black rather than
 *  failing, told by the user agent for Chromium and WebKit; null where no such limit is known. */
export function browserReadLimit(): CanvasReadLimit | null {
  const scope = globalThis as { navigator?: { userAgent?: unknown; maxTouchPoints?: unknown } };
  const agent = scope.navigator?.userAgent;
  if (typeof agent !== "string") return null;
  if (/Chrome\//.test(agent)) return { maxDimension: 65535, maxArea: 268435456 };
  if (!/\bAppleWebKit\//.test(agent)) return null;
  const touch = scope.navigator?.maxTouchPoints;
  const mobile =
    /\b(iPhone|iPad|iPod)\b/.test(agent) || (/\bMacintosh\b/.test(agent) && typeof touch === "number" && touch > 1);
  return { maxDimension: Infinity, maxArea: mobile ? WEBKIT_MOBILE_AREA : 268435456 };
}

/** Returns the size to read a `width` x `height` image at, at most `ratio` of it: the long side scaled by `ratio` and
 *  rounded down, and the short side scaled by the long side's actual ratio to the nearest pixel (one pixel less where
 *  that would pass the largest area); null when the short side would be under one pixel. */
function smallerSize(width: number, height: number, ratio: number): { width: number; height: number } | null {
  const long = Math.max(width, height),
    short = Math.min(width, height);
  const longSide = Math.floor(long * ratio);
  const scale = longSide / long;
  let shortSide = Math.round(short * scale);
  if (longSide * shortSide > SHRINK_MAX_AREA) shortSide -= 1;
  if (!(longSide >= 1 && shortSide >= 1)) return null;
  return width >= height ? { width: longSide, height: shortSide } : { width: shortSide, height: longSide };
}

/** Returns whether this thread's WebKit may be an iPad's as well as a Mac's: a Mac's user agent with a navigator that
 *  does not tell its touch points, as a worker's does not. */
function mayBeIPad(): boolean {
  const scope = globalThis as { navigator?: { userAgent?: unknown; maxTouchPoints?: unknown } };
  const agent = scope.navigator?.userAgent;
  return (
    typeof agent === "string" &&
    !/Chrome\//.test(agent) &&
    /\bAppleWebKit\//.test(agent) &&
    /\bMacintosh\b/.test(agent) &&
    typeof scope.navigator?.maxTouchPoints !== "number"
  );
}

/** Returns whether the canvas of `context` keeps what is drawn on it: a pixel filled opaque black reads back opaque. A
 *  canvas WebKit gives no pixels to, being larger than it holds, reads as transparent black. */
function keepsDrawing(context: OffscreenCanvasRenderingContext2D): boolean {
  context.fillStyle = "#000";
  context.fillRect(0, 0, 1, 1);
  return context.getImageData(0, 0, 1, 1).data[3] === 255;
}

/** Returns whether `context` tells it is lost; a context without `isContextLost` tells nothing. */
function contextLost(context: OffscreenCanvasRenderingContext2D): boolean {
  return typeof context.isContextLost === "function" && context.isContextLost();
}

/** Returns whether `error` is Gecko's out-of-memory exception, told by its `result` code. */
function geckoOutOfMemory(error: unknown): boolean {
  return typeof error === "object" && error !== null && (error as { result?: unknown }).result === 0x8007000e;
}
