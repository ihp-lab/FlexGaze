// The layers over a picture: glass arrows and cones of light drawn in a WebGL 2 canvas, and an SVG layer with the head
// boxes, their numbers, and a box being dragged out with the pointer. Where WebGL 2 is missing, the SVG layer draws
// flat arrows and cones of the same geometry. The caller places `elements` over the picture, stretched to its size:
//   position: absolute; inset: 0; width: 100%; height: 100%;
// the marks canvas with pointer-events: none, the SVG taking pointer events for dragging.
//
// The SVG's viewBox is the picture's pixel grid in continuous coordinates, where pixel u spans [u, u + 1), so the
// browser scales it with the picture; image positions, which put pixel centers at integers, are shifted by half a
// pixel. Head boxes are one CSS pixel wide whatever the picture's size. Each box's number sits in a badge at its
// top-left corner, kept inside the picture, Overlay.BADGE_RADIUS_PX CSS pixels in radius (SMALL_BADGE_RADIUS_PX with
// more than MANY_HEADS heads), with the middle of the number's ink on the circle's center and its inked bounds inside
// the circle's edge. Each drawing replaces the last whole; a box being dragged out is drawn above it and stays while
// new drawings arrive. One pointer drags at a time: while it is down, other pointers are ignored.

/// <reference lib="esnext.disposable" preserve="true" />

import type { Box, Direction } from "../contracts/types.js";
import { ArrowLengthEstimator } from "./arrow-length-estimator.js";
import type { ArrowStandard } from "./arrow-length-estimator.js";
import { defineDispose } from "./dispose.js";
import { GazeArrow } from "./gaze-arrow.js";
import type { CameraLike } from "./gaze-arrow.js";
import { ARROW_SHAPE, MarksLayer, arrowMark } from "./marks.js";
import type { Mark } from "./marks.js";

/** One head to draw an arrow and cone for. */
export interface HeadDrawing {
  readonly box: Box;
  /** Gaze in camera coordinates, of any length. */
  readonly direction: readonly number[];
  /** Cone half-angle in radians, 0 for none. */
  readonly halfAngle: number;
  /** The color of this head's arrow and cone, sRGB [r, g, b] from 0 to 1, as the glass arrow, the flat arrow and
   *  `Overlay.arrows` all take it; left out, the color of the gaze's angle away from the camera,
   *  `arrowColor(awayAngleFraction(direction))`. */
  readonly srgb?: readonly [number, number, number];
}

/** What `show` draws. */
export interface OverlayShowOptions {
  /** Heads to draw arrows and cones for; they need `camera`. */
  heads?: readonly HeadDrawing[];
  /** The camera that took the picture. */
  camera?: CameraLike | null;
  /** The arrow standard in picture pixels (from `ArrowLengthEstimator`): the standard length is the on-screen length,
   *  through the camera matrix alone with no lens distortion, of an arrow along the camera's x axis at the depth of a
   *  head whose box has the standard side. Left out, `ArrowLengthEstimator.forBoxes` of the boxes shown, with the
   *  picture's longer side (`setSize`) as `pictureSide`. */
  standard?: ArrowStandard;
  /** Whether the picture shows a new frame since the last drawing (default true); the glass arrows refract the picture,
   *  so they take its new pixels. */
  newFrame?: boolean;
  /** Each box's number, drawn in a badge at its top-left corner; none without them. */
  numbers?: readonly (number | null | undefined)[];
  /** Opacity of arrows, glow and cones together, 0 to 1 (default 1). */
  opacity?: number;
  /** Whether the picture holds still (default false), in which case the arrows are drawn with more care. */
  still?: boolean;
}

/** An arrow as drawn: where it stands in 3D (root, unit direction and length in meters), its cone, its color, and its
 *  root and tip on the picture. */
export interface DrawnArrow {
  origin: Direction;
  direction: Direction;
  length: number;
  halfAngle: number;
  /** "#rrggbb". */
  color: string;
  /** sRGB [r, g, b] from 0 to 1. */
  srgb: [number, number, number];
  /** Image positions [u, v] of the root and the tip, pixel centers at integers. */
  root: number[];
  tip: number[];
}

// The private methods read these module constants rather than the class's static copies of them: tsc compiles a `#`
// member that names its own class to read an alias assigned only after the class body, so a `static {}` block that
// reaches such a member would throw while the module loads.
const BOX_COLOR = "rgb(230, 230, 230)";
const BOX_OPACITY = 0.67;
const CONE_OPACITY = 0.25;
const BADGE_FILL = "#121214";
const BADGE_RADIUS_PX = 9;
const SVG_NAMESPACE = "http://www.w3.org/2000/svg";
const MIN_LINE_PX = 1.5;
const MIN_DRAG_PX = 4;
const SMALL_BADGE_RADIUS_PX = 7;
const MANY_HEADS = 12;
const BADGE_RING = "rgb(230 230 230)";
const BADGE_TEXT = "#f5f5f5";
const BADGE_FONT = "system-ui, sans-serif";
const BADGE_WEIGHT = 700;
const MAX_PLACED_LABELS = 256;
const MEASURE_PX = 256;
const BAND_FILL = "rgb(230 230 230 / 0.15)";
const BAND_STROKE = "rgb(230 230 230)";
const BAND_DASHES = "6 4";
// The badge placements measured so far, by label, size and radius, and the canvas that measures them.
const placedLabels = new Map<string, PlacedLabel | null>();
let measuringContext: CanvasRenderingContext2D | null | undefined;

/** Arrows, cones, boxes and box dragging over a picture. */
export class Overlay implements Disposable {
  /** Color of head boxes. */
  static readonly BOX_COLOR: string = BOX_COLOR;
  /** Opacity of head boxes. */
  static readonly BOX_OPACITY = BOX_OPACITY;
  /** Opacity of a flat cone. */
  static readonly CONE_OPACITY = CONE_OPACITY;
  /** Fill color of number badges. */
  static readonly BADGE_FILL: string = BADGE_FILL;
  /** Radius of a box's number badge in CSS pixels. */
  static readonly BADGE_RADIUS_PX = BADGE_RADIUS_PX;
  /** The glass arrow's geometry, in arrow lengths: shaft radius, head radius, head length, root ball radius and smooth
   *  union. */
  static readonly ARROW_SHAPE = ARROW_SHAPE;

  /** Called with each box a pointer drags out, in picture pixels. */
  onBoxDrawn: ((box: Box) => void) | null = null;
  readonly #svg = element("svg", {
    attributes: { class: "flexgaze-overlay", "aria-hidden": "true", preserveAspectRatio: "none" },
  });
  readonly #elements: readonly Element[];
  #layer = element("g", { parent: this.#svg });
  #marksLayer: MarksLayer | null = null;
  #width = 1;
  #height = 1;
  #lastDrawing: Drawing = { boxes: [], heads: [], camera: null, standard: { length: 0, side: 0 }, options: {} };
  #marks: Mark[] = [];
  readonly #drags = new Set<() => void>();
  readonly #resizing: ResizeObserver;
  readonly #onPointerDown = (event: PointerEvent): void => this.#drag(event);
  declare readonly [Symbol.dispose]: () => void;

  static {
    defineDispose(Overlay.prototype);
  }

  /** Layers over `picture`, the canvas the frames are shown on. */
  constructor(picture: HTMLCanvasElement) {
    const marksLayer = MarksLayer.create(picture);
    this.#marksLayer = marksLayer;
    if (marksLayer) marksLayer.onLost = () => this.#onMarksLayerLost(marksLayer);
    this.#elements = Object.freeze(marksLayer ? [marksLayer.canvas, this.#svg] : [this.#svg]);
    this.#resizing = new ResizeObserver(() => this.#render(this.#lastDrawing));
    this.#resizing.observe(this.#svg);
    this.#svg.addEventListener("pointerdown", this.#onPointerDown);
  }

  /** The elements to place over the picture, a frozen array: the marks canvas (class "flexgaze-marks", when WebGL 2 is
   *  there) and the SVG (class "flexgaze-overlay"). Each covers the picture exactly, such as with `position: absolute;
   *  inset: 0; width: 100%; height: 100%` in the picture's positioned parent, and the marks canvas takes
   *  `pointer-events: none`. */
  get elements(): readonly Element[] {
    return this.#elements;
  }

  /** The arrows of the last drawing, made anew on each read: changing them changes nothing drawn. */
  get arrows(): DrawnArrow[] {
    return this.#marks.map((m): DrawnArrow => {
      const { origin, direction, length, halfAngle } = m.arrow;
      return {
        origin: [origin[0], origin[1], origin[2]],
        direction: [direction[0], direction[1], direction[2]],
        length,
        halfAngle,
        color: m.color,
        srgb: [m.srgb[0], m.srgb[1], m.srgb[2]],
        root: [...m.root],
        tip: [...m.tip],
      };
    });
  }

  /** Draws `boxes` and what `options` give, replacing the last drawing: for every head an arrow and its cone, as seen
   *  by the camera, all of one length in 3D (`GazeArrow`), so that perspective shows nearer heads' arrows longer and
   *  farther heads' shorter; each box's number; arrows and cones at the opacity given; with more care when the picture
   *  holds still.
   *  @throws {TypeError} when a head's `srgb` is neither undefined nor an array of three numbers from 0 to 1, before
   *    anything is drawn. */
  show(boxes: readonly Box[], options: OverlayShowOptions = {}): void {
    const { heads = [], camera = null, standard: given, newFrame = true, numbers, opacity, still } = options;
    for (const head of heads) {
      if (head.srgb !== undefined && !isSrgbColor(head.srgb))
        throw new TypeError("Overlay.show: a head's srgb must be three numbers from 0 to 1");
    }
    // A copy of the standard given, so that drawing again, as on a resize, draws what this call was given.
    const standard = given
      ? { length: given.length, side: given.side }
      : ArrowLengthEstimator.forBoxes(boxes, { pictureSide: Math.max(this.#width, this.#height) });
    if (newFrame) this.#marksLayer?.takeFrame();
    this.#render({
      boxes,
      heads: camera ? heads : [],
      camera,
      standard,
      options: { numbers, opacity, still },
    });
  }

  /** Sets the picture's size in pixels. */
  setSize(width: number, height: number): void {
    this.#width = width;
    this.#height = height;
    this.#svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  }

  /** Releases the WebGL context and removes the layers' observers and listeners. */
  dispose(): void {
    this.#resizing.disconnect();
    this.#svg.removeEventListener("pointerdown", this.#onPointerDown);
    for (const stop of [...this.#drags]) stop();
    this.#marksLayer?.dispose();
  }

  /** Draws a state given to `show`. */
  #render(state: Drawing): void {
    this.#lastDrawing = state;
    const { camera, standard, options = {} } = state;
    const opacity = options.opacity ?? 1;
    const cssPixelSize = this.#cssPixelSize();
    const minLineWidth = MIN_LINE_PX * cssPixelSize;
    // Heads are kept only with a camera.
    this.#marks = camera
      ? state.heads.map((h) =>
          arrowMark(new GazeArrow(camera, h, standard), camera, {
            width: this.#width,
            height: this.#height,
            cssPixelSize,
            srgb: h.srgb,
          }),
        )
      : [];
    this.#marksLayer?.draw(this.#marks, camera, {
      width: this.#width,
      height: this.#height,
      standardLength: standard.length,
      opacity,
      still: !!options.still,
    });
    const layer = element("g");
    const boxes = element("g", {
      attributes: { opacity: BOX_OPACITY, fill: "none", stroke: BOX_COLOR, "stroke-width": cssPixelSize },
      parent: layer,
    });
    for (const [x0, y0, x1, y1] of state.boxes)
      element("rect", { attributes: { x: x0, y: y0, width: x1 - x0, height: y1 - y0 }, parent: boxes });
    if (!this.#marksLayer) this.#drawFlat(layer, minLineWidth, opacity);
    if (options.numbers) this.#drawBadges(layer, { boxes: state.boxes, numbers: options.numbers }, cssPixelSize);
    this.#layer.replaceWith(layer);
    this.#layer = layer;
  }

  /** Returns the picture's units per CSS pixel. */
  #cssPixelSize(): number {
    const shown = this.#svg.getBoundingClientRect().width;
    return shown > 0 ? this.#width / shown : 1;
  }

  /** Draws flat arrows and cones of the same geometry, for browsers without WebGL 2. */
  #drawFlat(layer: SVGGElement, minLineWidth: number, opacity = 1): void {
    const camera = this.#lastDrawing.camera;
    // Arrows are drawn only with a camera.
    if (!camera) return;
    for (const m of this.#marks) {
      element("polygon", {
        attributes: {
          points: m.arrow.coneOutline(camera).map(svgPoint).join(" "),
          fill: m.color,
          "fill-opacity": CONE_OPACITY * opacity,
        },
        parent: layer,
      });
    }
    for (const m of this.#marks) {
      const [begin, end] = [m.root, m.tip];
      const angle = Math.atan2(begin[1] - end[1], begin[0] - end[0]);
      const tip = Math.hypot(begin[0] - end[0], begin[1] - end[1]) * ARROW_SHAPE.headLength;
      const side = (turn: number): number[] => [
        end[0] + tip * Math.cos(angle + turn),
        end[1] + tip * Math.sin(angle + turn),
      ];
      element("path", {
        attributes: {
          d: `M${svgPoint(begin)}L${svgPoint(end)}M${svgPoint(side(Math.PI / 6))}L${svgPoint(end)}L${svgPoint(side(-Math.PI / 6))}`,
          fill: "none",
          stroke: m.color,
          "stroke-opacity": opacity,
          "stroke-width": Math.max(2 * m.shaftPx, minLineWidth),
          "stroke-linecap": "round",
          "stroke-linejoin": "round",
        },
        parent: layer,
      });
    }
  }

  /** Draws each box's number in a badge at its top-left corner, kept inside the picture; `cssPixelSize` is the
   *  picture's units per CSS pixel. */
  #drawBadges(layer: SVGGElement, { boxes, numbers }: NumberedBoxes, cssPixelSize: number): void {
    const radius = boxes.length > MANY_HEADS ? SMALL_BADGE_RADIUS_PX : BADGE_RADIUS_PX;
    const r = radius * cssPixelSize;
    const size = radius > BADGE_RADIUS_PX - 1 ? 12 : 10;
    const group = element("g", { attributes: { class: "flexgaze-badges" }, parent: layer });
    boxes.forEach(([x0, y0], n) => {
      if (numbers[n] === undefined || numbers[n] === null) return;
      const x = Math.min(this.#width - r, Math.max(r, x0 - 0.2 * r)),
        y = Math.min(this.#height - r, Math.max(r, y0 - 0.2 * r));
      const badge = element("g", { attributes: { transform: `translate(${x},${y})` }, parent: group });
      element("circle", {
        attributes: {
          r: r - 0.75 * cssPixelSize,
          fill: BADGE_FILL,
          "fill-opacity": 0.84,
          stroke: BADGE_RING,
          "stroke-width": 1.5 * cssPixelSize,
        },
        parent: badge,
      });
      const label = String(numbers[n]);
      const place = placeBadgeLabel(label, size, radius);
      const text = element("text", {
        attributes: {
          "text-anchor": "middle",
          ...(place
            ? { x: place.x * cssPixelSize, y: place.y * cssPixelSize, "font-size": place.size * cssPixelSize }
            : { "dominant-baseline": "central", "font-size": size * cssPixelSize }),
          "font-weight": BADGE_WEIGHT,
          "font-family": BADGE_FONT,
          fill: BADGE_TEXT,
        },
        parent: badge,
      });
      text.textContent = label;
    });
  }

  /** Handles a pointer going down: while `onBoxDrawn` is set, dragging on the picture calls it with the new box [x0,
   *  y0, x1, y1]. A drag follows the one pointer that began it; a pointer put down while a drag goes on is ignored, and
   *  so are its moves and its release. */
  #drag(event: PointerEvent): void {
    if (!this.onBoxDrawn || event.button !== 0 || this.#drags.size > 0) return;
    event.preventDefault();
    const screen = this.#svg.getScreenCTM();
    // An SVG that is not rendered has no position on screen to drag on.
    if (!screen) return;
    const toPicture = screen.inverse();
    const at = (e: PointerEvent): [number, number] => {
      const p = new DOMPoint(e.clientX, e.clientY).matrixTransform(toPicture);
      return [Math.min(this.#width, Math.max(0, p.x)), Math.min(this.#height, Math.max(0, p.y))];
    };
    const from = at(event);
    const band = element("rect", {
      attributes: {
        class: "flexgaze-band",
        fill: BAND_FILL,
        stroke: BAND_STROKE,
        "stroke-dasharray": BAND_DASHES,
        "vector-effect": "non-scaling-stroke",
        "stroke-width": MIN_LINE_PX * this.#cssPixelSize(),
      },
      parent: this.#svg,
    });
    const box = (e: PointerEvent): Box => {
      const to = at(e);
      return [Math.min(from[0], to[0]), Math.min(from[1], to[1]), Math.max(from[0], to[0]), Math.max(from[1], to[1])];
    };
    const pointer = event.pointerId;
    const move = (e: PointerEvent): void => {
      if (e.pointerId !== pointer) return;
      const [x0, y0, x1, y1] = box(e);
      Object.entries({ x: x0, y: y0, width: x1 - x0, height: y1 - y0 }).forEach(([k, v]) =>
        band.setAttribute(k, String(v)),
      );
    };
    const stop = (): void => {
      this.#svg.removeEventListener("pointermove", move);
      this.#svg.removeEventListener("pointerup", end);
      this.#svg.removeEventListener("pointercancel", end);
      this.#svg.removeEventListener("lostpointercapture", end);
      band.remove();
      this.#drags.delete(stop);
    };
    // A drag whose pointer loses its capture without a release ends without a box, so that it never keeps other
    // pointers from dragging.
    const end = (e: PointerEvent): void => {
      if (e.pointerId !== pointer) return;
      stop();
      const result = box(e),
        minDragSize = MIN_DRAG_PX * this.#cssPixelSize();
      if (e.type === "pointerup" && result[2] - result[0] >= minDragSize && result[3] - result[1] >= minDragSize)
        this.onBoxDrawn?.(result);
    };
    this.#drags.add(stop);
    this.#svg.setPointerCapture(pointer);
    this.#svg.addEventListener("pointermove", move);
    this.#svg.addEventListener("pointerup", end);
    this.#svg.addEventListener("pointercancel", end);
    this.#svg.addEventListener("lostpointercapture", end);
  }

  /** Handles the loss of the WebGL context of `marksLayer`: clears its callback and releases the layer (removing its
   *  listener, so the old canvas holds nothing of this overlay), removes its canvas, and has the SVG layer draw the
   *  arrows flat. */
  #onMarksLayerLost(marksLayer: MarksLayer): void {
    marksLayer.onLost = null;
    marksLayer.dispose();
    marksLayer.canvas.remove();
    this.#marksLayer = null;
    this.#render(this.#lastDrawing);
  }
}

/** A drawing as `show` was given it, drawn again when the layers change size or lose WebGL. */
interface Drawing {
  boxes: readonly Box[];
  heads: readonly HeadDrawing[];
  camera: CameraLike | null;
  /** The arrow standard: the one given, or that of the boxes shown. */
  standard: ArrowStandard;
  options: Pick<OverlayShowOptions, "numbers" | "opacity" | "still">;
}

/** Boxes and their numbers, by place; a box whose number is null or undefined has no badge. */
interface NumberedBoxes {
  boxes: readonly Box[];
  numbers: readonly (number | null | undefined)[];
}

type Attributes = Record<string, string | number>;

/** Where a badge's number goes, in CSS pixels: the offset right of the badge's center of the middle of its advance
 *  (where `text-anchor="middle"` puts it), the alphabetic baseline's offset below the center, and the font size. */
interface PlacedLabel {
  x: number;
  y: number;
  size: number;
}

/** The ink of a text in the badge font, per pixel of font size: how far it rises above and falls below the alphabetic
 *  baseline, how far right of the middle of the advance the middle of the ink lies, and half the ink's width. */
interface Ink {
  ascent: number;
  descent: number;
  middle: number;
  half: number;
}

/** Returns a new SVG element named `name`, with `options.attributes` set on it and appended to `options.parent` when
 *  one is given. */
function element<K extends keyof SVGElementTagNameMap>(
  name: K,
  options: { attributes?: Attributes; parent?: Element | null } = {},
): SVGElementTagNameMap[K] {
  const { attributes = {}, parent = null } = options;
  const node = document.createElementNS(SVG_NAMESPACE, name);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, String(value));
  parent?.append(node);
  return node;
}

/** Returns whether `value` is an sRGB color: three numbers from 0 to 1, each of the three slots read and checked, so a
 *  hole is not a number. */
function isSrgbColor(value: unknown): boolean {
  if (!(Array.isArray(value) && value.length === 3)) return false;
  for (let n = 0; n < 3; n++) {
    const c: unknown = value[n];
    if (!(typeof c === "number" && c >= 0 && c <= 1)) return false;
  }
  return true;
}

function svgPoint([x, y]: readonly number[]): string {
  return `${x + 0.5},${y + 0.5}`;
}

/** Returns the placement that puts the middle of the ink of `label`, set at `size` CSS pixels in the badge font, on the
 *  center of a badge of `radius` CSS pixels, across and up and down. A label of more than one character is set smaller
 *  where its ink would reach past the badge's edge; a single character keeps `size`. The bounds are the glyphs' own as
 *  the browser draws them, so the placement holds whatever baseline tables, font metrics or side bearings the engine
 *  uses. Null where the browser cannot measure the ink; the caller then sets the label on its central baseline,
 *  centered on its advance. */
function placeBadgeLabel(label: string, size: number, radius: number): PlacedLabel | null {
  const key = `${label}|${size}|${radius}`;
  const known = placedLabels.get(key);
  if (known !== undefined) return known;
  let placed: PlacedLabel | null = null;
  const at = measureInk(label);
  if (at) {
    const reach = Math.hypot(at.half, (at.ascent + at.descent) / 2) * size;
    const fitted = label.length > 1 && reach > radius ? (size * radius) / reach : size;
    placed = { x: -at.middle * fitted, y: ((at.ascent - at.descent) / 2) * fitted, size: fitted };
  }
  if (placedLabels.size >= MAX_PLACED_LABELS) placedLabels.clear();
  placedLabels.set(key, placed);
  return placed;
}

/** Returns the ink of `text` in the badge font, measured at MEASURE_PX, where the engines' rounding of glyph bounds to
 *  whole pixels is small next to the badge sizes; null where it cannot be measured. The ink's rise and fall come from
 *  the text engine's metrics. Its reach across comes from the text drawn on the measuring canvas (`measureInkAcross`),
 *  as the engines' metrics across are not all the glyphs' own; where the canvas cannot be read, from those metrics,
 *  with the ink taken as centered on the advance and as wide as its larger reach either side. */
function measureInk(text: string): Ink | null {
  if (measuringContext === undefined) {
    try {
      measuringContext = document.createElement("canvas").getContext("2d", { willReadFrequently: true });
    } catch {
      measuringContext = null;
    }
  }
  if (!measuringContext) return null;
  setBadgeFont(measuringContext);
  const m = measuringContext.measureText(text);
  const {
    actualBoundingBoxLeft: left,
    actualBoundingBoxRight: right,
    actualBoundingBoxAscent: ascent,
    actualBoundingBoxDescent: descent,
  } = m;
  if (!Number.isFinite(ascent) || !Number.isFinite(descent) || ascent + descent <= 0) return null;
  const across =
    measureInkAcross(measuringContext, text, m.width) ??
    (Number.isFinite(left) && Number.isFinite(right) && left + right > 0
      ? { middle: 0, half: Math.max(left, right) / MEASURE_PX }
      : null);
  return across && { ascent: ascent / MEASURE_PX, descent: descent / MEASURE_PX, ...across };
}

/** Sets `context` to draw and measure text in the badge font at MEASURE_PX, centered on its advance, on its alphabetic
 *  baseline. */
function setBadgeFont(context: CanvasRenderingContext2D): void {
  context.font = `${BADGE_WEIGHT} ${MEASURE_PX}px ${BADGE_FONT}`;
  context.textAlign = "center";
  context.textBaseline = "alphabetic";
}

/** Returns the ink of `text` across, per pixel of font size, from the columns that hold ink when it is drawn at
 *  MEASURE_PX on the canvas of `context`, centered on its `advance`: how far right of the middle of the advance the
 *  middle of the ink lies, and half the ink's width. Null where the canvas cannot be read or what it reads is no
 *  drawing of the text, as where a browser hides what canvases hold. */
function measureInkAcross(
  context: CanvasRenderingContext2D,
  text: string,
  advance: number,
): { middle: number; half: number } | null {
  if (!(advance > 0)) return null;
  const width = 2 * Math.ceil(advance / 2 + MEASURE_PX),
    height = 2 * MEASURE_PX;
  try {
    // Setting the size clears the canvas and its drawing state.
    context.canvas.width = width;
    context.canvas.height = height;
    setBadgeFont(context);
    context.fillStyle = "#000";
    context.fillText(text, width / 2, 1.5 * MEASURE_PX);
    const { data } = context.getImageData(0, 0, width, height);
    let first = width,
      last = -1;
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        // A pixel at least half covered is ink.
        if (data[(y * width + x) * 4 + 3] < 128) continue;
        if (x < first) first = x;
        if (x > last) last = x;
      }
    }
    if (last < 0 || first === 0 || last === width - 1) return null;
    return { middle: ((first + last + 1) / 2 - width / 2) / MEASURE_PX, half: (last + 1 - first) / 2 / MEASURE_PX };
  } catch {
    return null;
  }
}
