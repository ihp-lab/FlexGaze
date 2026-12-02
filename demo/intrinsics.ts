// The camera intrinsics form on the setup screen. Three ways to state the camera: a diagonal field of view, a 35 mm
// equivalent focal length (on the 43.27 mm diagonal of 35 mm film), or the pinhole matrix entries fx, fy, cx, cy in
// pixels of the picture chosen, with OpenCV distortion coefficients as an option. Switching between them fills the new
// fields from the current values; each field keeps its exact value until it is edited, so conversions do not drift.
// `camera(width, height)` gives the camera for a frame: the field of view and the focal length become a pinhole camera
// centered on the frame; the matrix entries are scaled to a frame of the picture's shape. A frame of another shape (a
// camera turned between landscape and portrait, or cropped) keeps only the focal length, scaled with the diagonal,
// centered and without distortion. Matrix entries typed or pasted for one picture are kept for the next picture of the
// same size that states nothing about its lens.

import { Camera } from "flexgaze";
import type { ParsedCalibration } from "flexgaze";

/** The ways of stating the camera. */
export type LensMode = "fov" | "focal" | "matrix";
/** Where a picture came from: a photo or a video file, or a camera (a photo taken in the browser too). */
export type PictureKind = "photo" | "video" | "camera";
/** One choice of a segmented control, as the demo's template draws it. */
export type Choice = (group: string, value: string, text: string, options?: ChoiceOptions) => string;
/** How a choice is drawn: `size` names the file whose size it shows, and `checked` selects it. */
export interface ChoiceOptions {
  size?: string;
  checked?: boolean;
}

export const TYPICAL_FOV = 80;

const NOTES: Readonly<Record<string, string>> = {
  photo: "Read from the photo.",
  video: "Read from the video.",
  missing: "Not found in the file. A typical value is filled in.",
  typical: "A typical value is filled in.",
  calibration: "Filled in from the calibration.",
  kept: "Kept from the previous picture.",
};
const INVALID: Readonly<Record<LensMode, string>> = {
  fov: "The angle must be between 0° and 180°.",
  focal: "The focal length must be above 0 mm.",
  matrix: "fx and fy must be above 0, and cx and cy numbers.",
};

// A pasted calibration's numbers, read as `Camera.parseCalibration` reads them: only the numbers count, a word never
// contributes one, and the number right after `rows`, `cols`, `dims`, `YAML`, `rms`, `ret` or `error` is skipped.
const TOKEN = /[A-Za-z_][A-Za-z0-9_]*|[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?|\S/g;
const NUMBER = /^[+-]?(?:\d|\.\d)/;
const NOT_FINITE = new Set(["nan", "inf", "infinity"]);
const LABEL_BEFORE_NON_VALUE = new Set(["rows", "cols", "dims", "yaml", "rms", "ret", "error"]);
const PUNCTUATION_AFTER_LABEL = new Set([":", "=", "%"]);

export class IntrinsicsForm {
  width = 0;
  height = 0;
  kind: PictureKind | null = null;
  // The exact value behind each field.
  exact: Record<string, number> = {};
  distortion: number[] | null = null;
  previous: Previous | undefined = undefined;
  shownMode: LensMode | undefined = undefined;
  readonly #fieldset: HTMLFieldSetElement;
  readonly #onChange: (() => void) | undefined;
  readonly #inputs: Record<string, HTMLInputElement>;

  /** @param fieldset the element renderIntrinsicsForm made; `onChange` follows every change of the values or of their
   *  validity. */
  constructor(fieldset: HTMLFieldSetElement, { onChange }: { onChange?: () => void } = {}) {
    this.#fieldset = fieldset;
    this.#onChange = onChange;
    this.#inputs = Object.fromEntries(
      [...fieldset.querySelectorAll<HTMLInputElement>("[data-value]")].map((input) => [input.dataset.value!, input]),
    );
    fieldset.addEventListener("change", (event) => {
      if ((event.target as HTMLInputElement).name === "lens")
        this.switchTo((event.target as HTMLInputElement).value as LensMode);
    });
    fieldset.addEventListener("input", (event) => {
      const name = (event.target as HTMLElement).dataset.value;
      if (name) {
        delete this.exact[name];
        this.note("");
        this.update();
      } else if ((event.target as Element).matches("[data-paste]"))
        this.paste((event.target as HTMLTextAreaElement).value);
    });
    for (const button of fieldset.querySelectorAll<HTMLElement>("[data-open]")) {
      button.addEventListener("click", () =>
        this.reveal(button.dataset.open!, { open: button.getAttribute("aria-expanded") !== "true" }),
      );
    }
  }

  get mode(): LensMode {
    return this.#fieldset.querySelector<HTMLInputElement>('input[name="lens"]:checked')!.value as LensMode;
  }

  get valid(): boolean {
    return !!this.width && !this.problem();
  }

  /** Sets the picture the values are for and fills the form afresh: its size, where it came from ("photo" or "video"
   *  for a file, "camera" for a camera or a photo taken in the browser) and what the file says about its lens ({
   *  focalLength35mm } or null). */
  setPicture({
    width,
    height,
    kind,
    lens = null,
  }: {
    width: number;
    height: number;
    kind: PictureKind;
    lens?: { focalLength35mm: number } | null;
  }): void {
    const kept = this.previous;
    this.width = width;
    this.height = height;
    this.kind = kind;
    this.#fieldset.disabled = false;
    if (
      !((lens?.focalLength35mm ?? 0) > 0) &&
      kind !== "camera" &&
      kept?.matrix &&
      kept.kind === kind &&
      kept.width === width &&
      kept.height === height
    ) {
      this.restore(kept.values);
      this.check("matrix");
      this.shownMode = "matrix";
      this.note(NOTES.kept);
      this.update();
      return;
    }
    this.restore(null);
    this.distortion = null;
    this.#inputs.distortion.value = "";
    this.#fieldset.querySelector<HTMLTextAreaElement>("[data-paste]")!.value = "";
    this.reveal("distortion", { open: false });
    this.reveal("paste", { open: false });
    if (lens && lens.focalLength35mm > 0) {
      this.check("focal");
      this.set("focal", lens.focalLength35mm, 2);
      this.note(NOTES[kind] ?? NOTES.photo);
    } else {
      this.check("fov");
      this.set("fov", TYPICAL_FOV, 2);
      this.note(kind === "camera" ? NOTES.typical : NOTES.missing);
    }
    this.fill(this.mode);
    this.update();
  }

  /** Returns the camera for a frame of `width` x `height`. */
  camera(width: number, height: number): Camera {
    const mode = this.mode;
    if (mode === "fov") return Camera.fromDiagonalFov(width, height, this.value("fov"));
    if (mode === "focal")
      return Camera.fromFocalLength(
        width,
        height,
        (this.value("focal") * Math.hypot(width, height)) / Camera.FILM_DIAGONAL_MM,
      );
    this.problem();
    if (Math.abs(width * this.height - height * this.width) > 0.01 * width * this.height) {
      const focal =
        ((this.value("fx") + this.value("fy")) / 2) * (Math.hypot(width, height) / Math.hypot(this.width, this.height));
      return Camera.fromFocalLength(width, height, focal);
    }
    const sx = width / this.width,
      sy = height / this.height;
    const matrix = [
      [this.value("fx") * sx, 0, (this.value("cx") + 0.5) * sx - 0.5],
      [0, this.value("fy") * sy, (this.value("cy") + 0.5) * sy - 0.5],
      [0, 0, 1],
    ];
    return new Camera(matrix, this.distortion);
  }

  /** Empties the form for no picture: it cannot be used and shows no values. Matrix entries typed or pasted are put
   *  aside for the next picture of the same size. */
  clear(): void {
    if (this.width) {
      const matrix = this.mode === "matrix" && this.valid && ["", NOTES.calibration, NOTES.kept].includes(this.note());
      this.previous = {
        width: this.width,
        height: this.height,
        kind: this.kind,
        matrix,
        values: matrix ? this.saved() : null,
      };
    }
    this.#fieldset.disabled = true;
    this.width = this.height = 0;
    this.restore(null);
    this.#fieldset.querySelector<HTMLTextAreaElement>("[data-paste]")!.value = "";
    this.#fieldset.querySelector<HTMLElement>("[data-paste-error]")!.hidden = true;
    this.reveal("distortion", { open: false });
    this.reveal("paste", { open: false });
    this.note("");
    this.update();
  }

  /** Switches the way of stating the camera, filling the new fields from the current values. */
  switchTo(mode: LensMode): void {
    const previous = this.shownMode;
    const focal = this.focalPixels(previous);
    this.check(mode);
    if (Number.isFinite(focal)) this.fill(mode, { focal, from: previous });
    this.update();
  }

  /** Sets the note on where the values come from; without `text`, returns the note shown. */
  note(): string;
  note(text: string): void;
  note(text?: string): string | null | undefined {
    const note = this.#fieldset.querySelector("[data-lens-note]")!;
    if (text === undefined) return note.textContent;
    note.textContent = text;
  }

  update(): void {
    const problem = this.width ? this.problem() : "";
    const invalid = this.#fieldset.querySelector<HTMLElement>("[data-lens-invalid]")!;
    invalid.textContent = problem;
    invalid.hidden = !problem;
    for (const field of Object.values(this.#inputs)) field.removeAttribute("aria-invalid");
    if (problem) this.#fieldset.querySelector("[data-mode]:not([hidden]) input")?.setAttribute("aria-invalid", "true");
    const basis = this.#fieldset.querySelector("[data-basis]")!;
    basis.textContent = this.width ? `In pixels of the ${this.width} × ${this.height} picture.` : "";
    this.#onChange?.();
  }

  /** Fills the matrix entries and distortion coefficients from a pasted calibration, or says what is wrong. */
  paste(text: string): void {
    const error = this.#fieldset.querySelector<HTMLElement>("[data-paste-error]")!;
    try {
      if (!text.trim()) throw new Error("");
      const {
        matrix: [[fx, , cx], [, fy, cy]],
        distortion,
      } = parseSkewless(text);
      for (const [name, v] of Object.entries({ fx, fy, cx, cy })) this.set(name, v, 6);
      this.#inputs.distortion.value = distortion?.length ? distortion.join(", ") : "";
      this.reveal("distortion", { open: !!distortion?.length });
      error.hidden = true;
      this.#fieldset.querySelector("[data-paste]")!.removeAttribute("aria-invalid");
      this.note(NOTES.calibration);
    } catch (problem) {
      error.textContent = (problem as Error).message;
      error.hidden = !(problem as Error).message;
      this.#fieldset.querySelector("[data-paste]")!.toggleAttribute("aria-invalid", !!(problem as Error).message);
    }
    this.update();
  }

  reveal(row: string, { open }: { open: boolean }): void {
    this.#fieldset.querySelector<HTMLElement>(`[data-row="${row}"]`)!.hidden = !open;
    this.#fieldset.querySelector(`[data-open="${row}"]`)!.setAttribute("aria-expanded", String(open));
  }

  /** Puts saved values back in the fields, or empties them all. */
  restore(values: Saved | null): void {
    this.exact = values ? { ...values.exact } : {};
    for (const [name, field] of Object.entries(this.#inputs)) field.value = values?.text[name] ?? "";
    if (values) this.reveal("distortion", { open: values.distortion });
  }

  check(mode: LensMode): void {
    this.#fieldset.querySelector<HTMLInputElement>(`input[name="lens"][value="${mode}"]`)!.checked = true;
    for (const values of this.#fieldset.querySelectorAll<HTMLElement>("[data-mode]"))
      values.hidden = values.dataset.mode !== mode;
  }

  set(name: string, value: number, places: number): void {
    this.exact[name] = value;
    this.#inputs[name].value = fieldText(value, places);
  }

  /** Fills the fields of `mode` from a focal length in pixels; the matrix entries keep their principal point when they
   *  already state the same focal length. */
  fill(mode: LensMode, { focal = this.focalPixels(), from = mode }: { focal?: number; from?: LensMode } = {}): void {
    this.shownMode = mode;
    if (!Number.isFinite(focal) || mode === from) return;
    const diagonal = Math.hypot(this.width, this.height);
    if (mode === "fov") this.set("fov", toDegrees(2 * Math.atan(diagonal / 2 / focal)), 2);
    else if (mode === "focal") this.set("focal", (focal * Camera.FILM_DIAGONAL_MM) / diagonal, 2);
    else if (!(Math.abs(this.focalPixels("matrix") - focal) <= 1e-9 * focal)) {
      this.set("fx", focal, 2);
      this.set("fy", focal, 2);
      this.set("cx", (this.width - 1) / 2, 2);
      this.set("cy", (this.height - 1) / 2, 2);
    }
  }

  value(name: string): number {
    if (name in this.exact) return this.exact[name];
    const text = this.#inputs[name].value.trim();
    return text === "" ? NaN : Number(text);
  }

  /** Returns the reason the values cannot be used, or "". */
  problem(): string {
    const mode = this.mode;
    if (mode !== "matrix") return Number.isFinite(this.focalPixels(mode)) ? "" : INVALID[mode];
    if (!(
      Number.isFinite(this.focalPixels("matrix")) &&
      Number.isFinite(this.value("cx")) &&
      Number.isFinite(this.value("cy"))
    ))
      return INVALID.matrix;
    const text = this.#inputs.distortion.value;
    this.distortion = null;
    if (!text.trim()) return "";
    try {
      this.distortion = Camera.parseDistortion(text);
      return "";
    } catch (error) {
      return (error as Error).message;
    }
  }

  /** Returns the fields' values and exact values, to be restored. */
  saved(): Saved {
    return {
      text: Object.fromEntries(Object.entries(this.#inputs).map(([name, field]) => [name, field.value])),
      exact: { ...this.exact },
      distortion: !this.#fieldset.querySelector<HTMLElement>('[data-row="distortion"]')!.hidden,
    };
  }

  /** Returns the focal length in pixels of the picture that the current values state, or NaN. */
  focalPixels(mode: LensMode = this.mode): number {
    const diagonal = Math.hypot(this.width, this.height);
    if (mode === "fov") {
      const fov = this.value("fov");
      return fov > 0 && fov < 180 ? diagonal / 2 / Math.tan(toRadians(fov) / 2) : NaN;
    }
    if (mode === "focal") {
      const focal = this.value("focal");
      return focal > 0 ? (focal * diagonal) / Camera.FILM_DIAGONAL_MM : NaN;
    }
    const fx = this.value("fx"),
      fy = this.value("fy");
    return fx > 0 && fy > 0 ? (fx + fy) / 2 : NaN;
  }
}

/** Returns the form's markup, for IntrinsicsForm to take; `choice` draws the choices of how the camera is stated. */
export function renderIntrinsicsForm(choice: Choice): string {
  return `
  <fieldset class="demo-field" data-intrinsics disabled>
    <legend>Camera intrinsics</legend>
    <div class="demo-segments">${choice("lens", "fov", "Field of view", { checked: true })}${choice("lens", "focal", "35 mm focal length")}${choice("lens", "matrix", "fx, fy, cx, cy")}</div>
    <div class="demo-values" data-mode="fov"><div class="demo-value-one"><label class="demo-affix">${input("fov", ' aria-label="Field of view"')}<span>° diagonal</span></label></div></div>
    <div class="demo-values" data-mode="focal" hidden><div class="demo-value-one"><label class="demo-affix">${input("focal", ' aria-label="35 mm focal length"')}<span>mm</span></label></div></div>
    <div class="demo-values" data-mode="matrix" hidden>
      <div class="demo-matrix">${field("fx", "fx")}${field("fy", "fy")}${field("cx", "cx")}${field("cy", "cy")}</div>
      <p class="demo-note" data-basis></p>
      <div class="demo-row">
        <button type="button" class="demo-button" data-open="distortion" aria-expanded="false">Add distortion</button>
        <button type="button" class="demo-button" data-open="paste" aria-expanded="false">Paste calibration</button>
      </div>
      <label class="demo-affix" data-row="distortion" hidden><span>Distortion</span><input type="text" autocomplete="off" spellcheck="false" placeholder="k1, k2, p1, p2, k3" data-value="distortion"></label>
      <div class="demo-values" data-row="paste" hidden>
        <textarea class="demo-paste" rows="4" spellcheck="false" aria-label="Calibration" placeholder="Camera matrix and distortion coefficients, as OpenCV prints them" data-paste></textarea>
        <p class="demo-note demo-alert" data-paste-error hidden></p>
      </div>
    </div>
    <p class="demo-note demo-lens-note" data-lens-note></p>
    <p class="demo-note demo-alert" data-lens-invalid hidden></p>
  </fieldset>`;
}

/** The fields' text, their exact values, and whether the distortion row is open. */
interface Saved {
  text: Record<string, string>;
  exact: Record<string, number>;
  distortion: boolean;
}

/** Matrix entries put aside for the next picture of the same size. */
interface Previous {
  width: number;
  height: number;
  kind: PictureKind | null;
  matrix: boolean;
  values: Saved | null;
}

/** Parses a pasted calibration, refusing a camera matrix with a skew: the demo's cameras have none. A calibration with
 *  a skew is refused for its skew before any problem with its focal lengths. */
function parseSkewless(text: string): ParsedCalibration {
  let parsed: ParsedCalibration;
  try {
    parsed = Camera.parseCalibration(text);
  } catch (error) {
    const values = calibrationValues(text);
    const counted =
      !!values &&
      values.length >= 9 &&
      (values.length === 9 || (Camera.DISTORTION_COUNTS as readonly number[]).includes(values.length - 9));
    if (counted && values[6] === 0 && values[7] === 0 && values[8] === 1 && values[3] === 0 && values[1] !== 0)
      throw skewError(values[1]);
    throw error;
  }
  const skew = parsed.matrix[0][1];
  if (skew !== 0) throw skewError(skew);
  return parsed;
}

/** Returns a number as shown in a field: at most `places` decimals, without trailing zeros. */
function fieldText(value: number, places: number) {
  return String(Number(value.toFixed(places)));
}

function toDegrees(angle: number) {
  return (angle * 180) / Math.PI;
}

function toRadians(degrees: number) {
  return (degrees * Math.PI) / 180;
}

function input(name: string, attributes = "") {
  return `<input type="text" inputmode="decimal" autocomplete="off" spellcheck="false" data-value="${name}"${attributes}>`;
}

function field(name: string, label: string) {
  return `<label class="demo-affix"><span>${label}</span>${input(name)}</label>`;
}

/** Every calibration value in `text`, in order, or null when `Camera.parseCalibration` refuses a value. */
function calibrationValues(text: string): number[] | null {
  const values: number[] = [];
  let skipNext = false;
  for (const [token] of text.replace(/−/g, "-").matchAll(TOKEN)) {
    if (NUMBER.test(token)) {
      const value = Number(token);
      if (!Number.isFinite(value)) return null;
      if (skipNext) skipNext = false;
      else values.push(value);
    } else if (/^[A-Za-z_]/.test(token)) {
      const word = token.toLowerCase();
      if (NOT_FINITE.has(word)) return null;
      skipNext = LABEL_BEFORE_NON_VALUE.has(word);
    } else if (!PUNCTUATION_AFTER_LABEL.has(token)) {
      skipNext = false;
    }
  }
  return values;
}

function skewError(skew: number) {
  return new Error(`The matrix has a skew of ${readableNumber(skew)}; only 0 is supported.`);
}

/** Returns a number as a visitor would write it, with at most six significant digits. */
function readableNumber(n: number) {
  return String(Number(n.toPrecision(6)));
}
