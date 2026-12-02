// Where every head looks, in angles: a map of yaw against pitch with a numbered dot for each head, and a table of the
// numbers with each head's kappa, the concentration the FlexGaze model predicts (its raw output, before the scaling the
// cones use). Yaw and pitch are those of `yawDegrees` and `pitchDegrees`: yaw 0 looks at the camera and grows toward
// the picture's right, pitch grows upward. The map runs from -180 to +180 degrees of yaw and from -90 to +90 of pitch,
// a degree as long either way; its scales lie outside it, where they hide no head. A head's number and badge color are
// those on the picture. The table is as tall as the map and scrolls for more; a head still followed but not found in
// the frame keeps its row, with dashes. The dots follow every frame; the table changes at most every TABLE_MS, so that
// it can be read while a video plays, and always ends on the last frame's numbers.
//
// The color ramp: the arrows' colors from looking at the camera (0 degrees from its axis) to looking away (180), with
// each head's badge where its gaze lies. Pointing at the ramp, dragging along it or moving along it with the arrow keys
// shows the angle there.

import { arrowColor, hexColor } from "flexgaze/drawing";

export type Row = FoundRow | MissingRow;

/** A head found in the frame: its number, the color of its arrow, its yaw and pitch in degrees, its angle from the
 *  camera's axis in degrees, and the model's kappa. */
export interface FoundRow {
  number: number;
  color: string;
  yaw: number;
  pitch: number;
  angle: number;
  kappa: number;
}

/** A head still followed but not found in the frame: only its number. */
export interface MissingRow {
  number: number;
  color?: undefined;
  yaw?: undefined;
  pitch?: undefined;
  angle?: undefined;
  kappa?: undefined;
}

export const READOUT_TEMPLATE = `
  <div class="demo-heads-body">
    <div class="demo-map" role="img" aria-label="Yaw and pitch of every head">
      <div class="demo-map-y" aria-hidden="true">${["+90°", "+45°", "0°", "−45°", "−90°"].map((label, k) => `<span style="top:${25 * k}%">${label}</span>`).join("")}</div>
      <div class="demo-map-frame" data-map-frame></div>
      <div class="demo-map-x" aria-hidden="true">${["−180°", "−90°", "0°", "+90°", "+180°"].map((label, k) => `<span style="left:${25 * k}%">${label}</span>`).join("")}</div>
    </div>
    <div class="demo-readings-cell">
    <p class="demo-note demo-no-heads" data-no-heads hidden>No heads found</p>
    <div class="demo-readings-scroll" data-readings hidden><table class="demo-readings">
      <colgroup><col class="demo-readings-head"><col><col><col></colgroup>
      <thead><tr><th scope="col"><span class="sr-only">Head</span></th><th scope="col">Yaw</th><th scope="col">Pitch</th><th scope="col"><span aria-hidden="true">κ</span><span class="sr-only">Kappa</span></th></tr></thead>
      <tbody></tbody>
    </table></div>
    </div>
  </div>`;

export const RAMP_TEMPLATE = `
  <div class="demo-ramp-lane" data-ramp-lane>
    <div class="demo-ramp-marks" data-ramp-marks aria-hidden="true"></div>
    <div class="demo-ramp" data-ramp tabindex="0" role="slider" aria-label="Angle from the camera's axis" aria-valuemin="0" aria-valuemax="180" aria-valuenow="0" aria-valuetext="0°" aria-describedby="demo-ramp-heads">
      <span class="demo-ramp-probe" data-ramp-probe hidden><span data-ramp-angle></span></span>
    </div>
  </div>
  <ul class="demo-ramp-names" aria-hidden="true"><li>toward camera</li><li>sideways</li><li>away from camera</li></ul>
  <p class="sr-only" id="demo-ramp-heads" data-ramp-heads></p>`;

const TABLE_MS = 100;
const RAMP_STEPS = 36;
const RAMP_KEY_STEP = 5;
const RAMP_PAGE_STEP = 30;

export class Readout {
  colors = new Map<number, string>();
  rows: Row[] = [];
  noneFound = false;
  written = 0;
  tableTimer = 0;
  fadeRequest = 0;
  readonly #mapFrame: HTMLElement;
  readonly #none: HTMLElement;
  readonly #scroller: HTMLElement;
  readonly #body: HTMLTableSectionElement;

  /** The readout inside `root`, the element READOUT_TEMPLATE made. */
  constructor(root: HTMLElement) {
    this.#mapFrame = root.querySelector<HTMLElement>("[data-map-frame]")!;
    this.#none = root.querySelector<HTMLElement>("[data-no-heads]")!;
    this.#scroller = root.querySelector<HTMLElement>("[data-readings]")!;
    this.#body = this.#scroller.querySelector("tbody")!;
    this.#scroller.addEventListener("scroll", () => this.fade());
  }

  /** Shows `rows`, in the order of their numbers: a FoundRow for a head found in the frame, { number } for one followed
   *  but not found. With no rows, `none` says that no heads were found. */
  show(rows: Row[], { none = false }: { none?: boolean } = {}): void {
    for (const row of rows) if (row.color) this.colors.set(row.number, row.color);
    this.rows = rows;
    this.noneFound = none && !rows.length;
    // Lower numbers are drawn on top.
    keepBadges(this.#mapFrame, rows.filter((row): row is FoundRow => row.yaw !== undefined).reverse(), (dot, row) => {
      setStyle(dot, "left", inside((row.yaw + 180) / 360));
      setStyle(dot, "top", inside((90 - row.pitch) / 180));
    });
    const wait = this.written + TABLE_MS - performance.now();
    if (wait <= 0) this.table();
    else if (!this.tableTimer) this.tableTimer = setTimeout(() => this.table(), wait);
  }

  /** Writes the table from the rows last shown. */
  table(): void {
    clearTimeout(this.tableTimer);
    this.tableTimer = 0;
    this.written = performance.now();
    const rows = this.rows;
    this.#none.hidden = !this.noneFound;
    this.#scroller.hidden = !rows.length;
    this.#body.replaceChildren(
      ...rows.map((row) => {
        const tr = document.createElement("tr");
        const head = document.createElement("th");
        head.scope = "row";
        head.append(
          badge(row.number, row.color ?? this.colors.get(row.number)),
          Object.assign(document.createElement("span"), { className: "sr-only", textContent: `Head ${row.number}` }),
        );
        const found = row.yaw !== undefined;
        tr.classList.toggle("demo-readings-absent", !found);
        const cells = found
          ? [signedDegrees(row.yaw), signedDegrees(row.pitch), kappaText(row.kappa)]
          : ["–", "–", "–"];
        tr.append(head, ...cells.map((textContent) => Object.assign(document.createElement("td"), { textContent })));
        return tr;
      }),
    );
    this.fade();
  }

  /** Fades the list out at its foot while more heads lie below, and makes it focusable to scroll. It is measured at the
   *  next animation frame, so that writing the table never forces the page's layout. */
  fade(): void {
    if (this.fadeRequest) return;
    this.fadeRequest = requestAnimationFrame(() => {
      this.fadeRequest = 0;
      const more = this.#scroller.scrollHeight - this.#scroller.clientHeight;
      this.#scroller.classList.toggle("demo-readings-more", more > 1 && this.#scroller.scrollTop < more - 1);
      if (more > 1) this.#scroller.tabIndex = 0;
      else this.#scroller.removeAttribute("tabindex");
    });
  }

  /** Empties the readout: nothing to show yet. */
  clear(): void {
    clearTimeout(this.tableTimer);
    this.tableTimer = 0;
    this.colors.clear();
    this.rows = [];
    keepBadges(this.#mapFrame, [], () => {});
    this.#body.replaceChildren();
    this.#scroller.hidden = true;
    this.#none.hidden = true;
  }
}

export class GazeColorRamp {
  angle = 0;
  pointing = false;
  readonly #ramp: HTMLElement;
  readonly #marks: HTMLElement;
  readonly #probe: HTMLElement;
  readonly #label: HTMLElement;
  readonly #heads: HTMLElement;

  /** The ramp inside `root`, the element RAMP_TEMPLATE made. */
  constructor(root: HTMLElement) {
    this.#ramp = root.querySelector<HTMLElement>("[data-ramp]")!;
    this.#marks = root.querySelector<HTMLElement>("[data-ramp-marks]")!;
    this.#probe = root.querySelector<HTMLElement>("[data-ramp-probe]")!;
    this.#label = root.querySelector<HTMLElement>("[data-ramp-angle]")!;
    this.#heads = root.querySelector<HTMLElement>("[data-ramp-heads]")!;
    const stops = Array.from(
      { length: RAMP_STEPS + 1 },
      (_, k) => `${hexColor(arrowColor(k / RAMP_STEPS))} ${((100 * k) / RAMP_STEPS).toFixed(3)}%`,
    );
    this.#ramp.style.background = `linear-gradient(to right, ${stops.join(", ")})`;
    const at = (event: PointerEvent) => {
      const r = this.#ramp.getBoundingClientRect();
      return Math.min(180, Math.max(0, ((event.clientX - r.left) / Math.max(1, r.width)) * 180));
    };
    this.#ramp.addEventListener("pointerenter", () => (this.pointing = true));
    this.#ramp.addEventListener("pointermove", (event) => this.point(at(event)));
    this.#ramp.addEventListener("pointerdown", (event) => {
      this.#ramp.setPointerCapture(event.pointerId);
      this.point(at(event));
    });
    this.#ramp.addEventListener("pointerleave", () => {
      this.pointing = false;
      if (document.activeElement !== this.#ramp) this.#probe.hidden = true;
    });
    this.#ramp.addEventListener("focus", () => this.point(this.angle));
    this.#ramp.addEventListener("blur", () => {
      if (!this.pointing) this.#probe.hidden = true;
    });
    this.#ramp.addEventListener("keydown", (event) => {
      const moves: Record<string, number> = {
        ArrowLeft: -RAMP_KEY_STEP,
        ArrowDown: -RAMP_KEY_STEP,
        ArrowRight: RAMP_KEY_STEP,
        ArrowUp: RAMP_KEY_STEP,
        PageDown: -RAMP_PAGE_STEP,
        PageUp: RAMP_PAGE_STEP,
      };
      let angle: number | null = null;
      if (event.key in moves) angle = Math.round(this.angle / RAMP_KEY_STEP) * RAMP_KEY_STEP + moves[event.key];
      else if (event.key === "Home") angle = 0;
      else if (event.key === "End") angle = 180;
      if (angle === null) return;
      event.preventDefault();
      this.point(Math.min(180, Math.max(0, angle)));
    });
  }

  /** Shows each head's badge at its angle: `rows` as for Readout.show, with `angle` in degrees. */
  show(rows: Row[]): void {
    const found = rows.filter((row): row is FoundRow => row.angle !== undefined);
    keepBadges(this.#marks, [...found].reverse(), (mark, row) =>
      setStyle(mark, "left", `${((100 * row.angle) / 180).toFixed(3)}%`),
    );
    const heads = found.map((row) => `Head ${row.number} at ${Math.round(row.angle)}°.`).join(" ");
    if (this.#heads.textContent !== heads) this.#heads.textContent = heads;
  }

  /** Shows the angle at `degrees` on the ramp. */
  point(degrees: number): void {
    this.angle = degrees;
    const text = `${Math.round(degrees)}°`;
    this.#probe.hidden = false;
    this.#probe.style.left = `${(100 * degrees) / 180}%`;
    this.#label.textContent = text;
    this.#ramp.setAttribute("aria-valuenow", String(Math.round(degrees)));
    this.#ramp.setAttribute("aria-valuetext", text);
  }

  clear(): void {
    keepBadges(this.#marks, [], () => {});
    this.#heads.textContent = "";
  }
}

/** Returns the model's concentration kappa as text: three significant figures below 100, whole numbers from there. */
export function kappaText(kappa: number): string {
  if (!Number.isFinite(kappa)) return "–";
  return kappa < 100 ? kappa.toPrecision(3) : String(Math.round(kappa));
}

/** Returns an angle in degrees as text: one decimal, a plus or a minus sign (U+2212), and no sign for zero. */
export function signedDegrees(degrees: number): string {
  const text = Math.abs(degrees).toFixed(1);
  return `${text === "0.0" ? "" : degrees < 0 ? "−" : "+"}${text}°`;
}

/** An element holding badges, with the badges it keeps by number. */
type BadgeContainer = HTMLElement & { demoBadges?: Map<number, HTMLElement> };

/** Keeps one badge per row in `container`, reusing the badges already there: `rows` in drawing order (later ones on
 *  top), `put(node, row)` places each. Only what changed is written. */
function keepBadges<R extends Row>(container: HTMLElement, rows: R[], put: (node: HTMLElement, row: R) => void): void {
  const kept = ((container as BadgeContainer).demoBadges ??= new Map());
  const wanted = new Set(rows.map((row) => row.number));
  for (const [number, node] of kept)
    if (!wanted.has(number)) {
      node.remove();
      kept.delete(number);
    }
  const nodes = rows.map((row) => {
    let node = kept.get(row.number);
    if (!node) {
      node = badge(row.number, row.color);
      node.setAttribute("aria-hidden", "true");
      kept.set(row.number, node);
    } else if (row.color && node.style.getPropertyValue("--demo-badge-ring") !== row.color)
      node.style.setProperty("--demo-badge-ring", row.color);
    put(node, row);
    return node;
  });
  const shown = [...container.children].filter(
    (node) => kept.has(Number(node.textContent)) && kept.get(Number(node.textContent)) === node,
  );
  if (shown.length !== nodes.length || shown.some((node, k) => node !== nodes[k])) container.append(...nodes);
}

function setStyle(node: HTMLElement, name: "left" | "top", value: string) {
  if (node.style[name] !== value) node.style[name] = value;
}

// A dot is kept half a badge inside the map's edges.
function inside(share: number) {
  return `clamp(0.5625rem, ${(100 * share).toFixed(2)}%, calc(100% - 0.5625rem))`;
}

/** A badge: the circle, with the number in a span of its own, which the circle centers. */
function badge(number: number, color: string | undefined) {
  const node = Object.assign(document.createElement("span"), { className: "demo-badge" });
  node.append(Object.assign(document.createElement("span"), { textContent: String(number) }));
  if (color) node.style.setProperty("--demo-badge-ring", color);
  return node;
}
