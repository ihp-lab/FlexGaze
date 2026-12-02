// The ways a picture comes in at setup besides choosing a file: dropping an image or a video on the demo, pasting an
// image or a link, opening a link to an image or a video, taking a photo with a camera, and the examples listed in
// EXAMPLES. Every one ends in `open(kind, load, origin)`, the path a chosen file takes, with `load({ signal, onProgress
// })` resolving to the File. The page fetches a link itself, without credentials, which works only where the site lets
// other pages read the file. The photo camera is a CameraFeed like the camera input, shown in the picture's well; it is
// off as soon as the photo is taken or given up, and while the page is hidden.

import { CameraFeed } from "./camera-feed.js";
import { CameraSource, frameGivenUp } from "./sources.js";

/** What the intake is told and asks; see the constructor. */
export interface IntakeHooks {
  inputKind: () => InputKind;
  choose: (kind: FileKind) => boolean;
  open: (kind: InputKind, load: LoadInputFile, origin: Origin) => void;
  cancel: () => void;
  onSetupScreen: () => boolean;
  onPhoto?: () => void;
  onPhotoError?: (message: string) => void;
  onDropError?: (message: string) => void;
}

/** The inputs of the demo. */
export type InputKind = "image" | "video" | "camera";
/** The inputs that open a file. */
export type FileKind = "image" | "video";
/** Where a picture came from: a file chosen, dropped or pasted, a link, or a photo taken here. */
export type Origin = "file" | "link" | "camera";
/** Resolves to the file of a picture: `signal` gives the reading up, `onProgress` follows it. */
export type LoadInputFile = (options: { signal: AbortSignal; onProgress: InputFileProgress }) => Promise<File>;
/** Bytes read so far and the bytes expected, or null when the site does not say. */
export type InputFileProgress = (received: number, total: number | null) => void;
/** A file read from a link, with the sentence to show when it cannot be opened. */
export type LinkedFile = File & { linkFailed?: string };
/** An error whose message is meant for the visitor. */
export type ShownError = Error & { shown?: string };

/** An example image offered at setup. */
export interface Example {
  src: string;
  name: string;
  width: number;
  height: number;
}

/** Example images offered at setup: { src, name, width, height }. With none, nothing is shown. */
export const EXAMPLES: Example[] = [];

export const LINK_FAILED: Readonly<Record<string, string>> = {
  image: "The image could not be read from this link.",
  video: "The video could not be read from this link.",
};
const LINK_LABEL: Readonly<Record<string, string>> = { image: "Image link", video: "Video link" };
const LINK_PLACEHOLDER: Readonly<Record<string, string>> = {
  image: "https://…/photo.jpg",
  video: "https://…/clip.mp4",
};

export const INTAKE_TEMPLATE = `
  <div class="demo-row demo-ways" data-intake>
    <label class="demo-button demo-file" data-file-button><input type="file" accept="image/*" data-file><span data-file-label>Choose an image</span></label>
    <button type="button" class="demo-button" data-way="link" aria-expanded="false">Use a link</button>
    <button type="button" class="demo-button" data-way="photo" aria-expanded="false">Take a photo</button>
    ${EXAMPLES.length ? '<button type="button" class="demo-button" data-way="example">Try an example</button>' : ""}
  </div>
  <div class="demo-row demo-row-fill" data-link-row hidden>
    <input class="demo-input" type="url" inputmode="url" autocomplete="off" spellcheck="false" placeholder="${LINK_PLACEHOLDER.image}" aria-label="${LINK_LABEL.image}" data-link>
    <button type="button" class="demo-button" data-link-open>Open</button>
  </div>
  <div class="demo-photo" data-photo hidden>
    <div class="demo-row demo-row-fill">
      <select class="demo-select" data-photo-camera aria-label="Camera"></select>
      <button type="button" class="demo-button" data-photo-mirror aria-pressed="true">Mirror</button>
    </div>
    <div class="demo-row demo-row-fill">
      <button type="button" class="demo-button demo-primary" data-shutter disabled>Take photo</button>
      <button type="button" class="demo-button" data-photo-cancel>Cancel</button>
    </div>
  </div>`;

const LINKED: Readonly<Record<string, string>> = { image: "Linked image", video: "Linked video" };
const CAMERA_FAILED = "The camera could not be opened.";
const CAMERA_STOPPED = "The camera stopped.";
const UNSUPPORTED_FILE = "This file type isn't supported.";
// The kind of file each extension names, for a file whose type does not say: the MP4 and MOV videos openVideo reads,
// and the images every supported browser decodes in createImageBitmap.
const KIND_BY_EXTENSION: ReadonlyMap<string, FileKind> = new Map([
  ...["mp4", "mov"].map((extension) => [extension, "video"] as const),
  ...["jpg", "jpeg", "png", "gif", "webp", "bmp", "ico", "avif"].map((extension) => [extension, "image"] as const),
]);

export class Intake {
  drag = 0;
  busy = false;
  example: number | undefined = undefined;
  readonly #root: HTMLElement;
  readonly #inputKind: IntakeHooks["inputKind"];
  readonly #choose: IntakeHooks["choose"];
  readonly #open: IntakeHooks["open"];
  readonly #cancel: IntakeHooks["cancel"];
  readonly #onSetupScreen: IntakeHooks["onSetupScreen"];
  readonly #onPhoto: IntakeHooks["onPhoto"];
  readonly #onPhotoError: IntakeHooks["onPhotoError"];
  readonly #onDropError: IntakeHooks["onDropError"];
  readonly #ways: HTMLElement;
  readonly #linkRow: HTMLElement;
  readonly #link: HTMLInputElement;
  readonly #linkOpen: HTMLButtonElement;
  readonly #photo: HTMLElement;
  readonly #view: HTMLElement;
  readonly #cameraList: HTMLSelectElement;
  readonly #shutter: HTMLButtonElement;
  readonly #mirror: HTMLButtonElement;
  readonly #photoCancel: HTMLButtonElement;
  readonly #cameraFeed = new CameraFeed({ onEnded: () => this.#photoFailed(CAMERA_STOPPED) });
  // Whether keyboard focus was lent to the photo camera's Cancel while the shutter is off, for the shutter to take back
  // once it is on again, unless the focus has moved on since.
  #focusLent = false;

  /** @param root the demo's root element; `inputKind()` is the input chosen; `choose(kind)` switches the input and is
   *  false when that input is not available; `open(kind, load, origin)` opens a picture, origin "file", "link" or
   *  "camera"; `cancel()` gives up the picture being opened, a link being read included, and leaves a picture that has
   *  opened; `onPhoto()` follows the photo camera turning on, off or changing size; `onPhotoError(message)` says why it
   *  could not be opened or stopped, or with "" that nothing is wrong; `onDropError(message)` says why a dropped file
   *  is not opened. */
  constructor(
    root: HTMLElement,
    { inputKind, choose, open, cancel, onSetupScreen, onPhoto, onPhotoError, onDropError }: IntakeHooks,
  ) {
    this.#root = root;
    this.#inputKind = inputKind;
    this.#choose = choose;
    this.#open = open;
    this.#cancel = cancel;
    this.#onSetupScreen = onSetupScreen;
    this.#onPhoto = onPhoto;
    this.#onPhotoError = onPhotoError;
    this.#onDropError = onDropError;
    const $ = <E extends Element = HTMLElement>(selector: string) => root.querySelector<E>(selector)!;
    this.#ways = $("[data-intake]");
    this.#linkRow = $("[data-link-row]");
    this.#link = $<HTMLInputElement>("[data-link]");
    this.#linkOpen = $<HTMLButtonElement>("[data-link-open]");
    this.#photo = $("[data-photo]");
    this.#view = $("[data-photo-view]");
    this.#cameraList = $<HTMLSelectElement>("[data-photo-camera]");
    this.#shutter = $<HTMLButtonElement>("[data-shutter]");
    this.#mirror = $<HTMLButtonElement>("[data-photo-mirror]");
    this.#photoCancel = $<HTMLButtonElement>("[data-photo-cancel]");

    $('[data-way="link"]').addEventListener("click", () => this.showLink({ open: this.#linkRow.hidden as boolean }));
    this.#linkOpen.addEventListener("click", () =>
      this.busy ? this.#cancel() : this.openLink(this.#link.value.trim()),
    );
    this.#link.addEventListener("keydown", (event) => {
      if (event.key !== "Enter") return;
      event.preventDefault();
      if (!this.busy) this.openLink(this.#link.value.trim());
    });
    this.#link.addEventListener("input", () => this.#link.removeAttribute("aria-invalid"));
    $('[data-way="photo"]').addEventListener("click", () =>
      this.#photo.hidden ? this.openPhoto() : this.closePhoto(),
    );
    this.#photoCancel.addEventListener("click", () => this.closePhoto());
    this.#shutter.addEventListener("click", () => this.takePhoto());
    this.#cameraList.addEventListener("change", () => this.openPhoto(this.#cameraList.value));
    this.#mirror.addEventListener("click", () => {
      const on = this.#mirror.getAttribute("aria-pressed") !== "true";
      this.#mirror.setAttribute("aria-pressed", String(on));
      this.#view.classList.toggle("demo-mirrored", on);
    });
    $('[data-way="example"]')?.addEventListener("click", () => this.openExample());

    root.addEventListener("dragenter", (event) => this.dragging(event, 1));
    root.addEventListener("dragover", (event) => this.dragging(event, 0));
    root.addEventListener("dragleave", (event) => this.dragging(event, -1));
    root.addEventListener("drop", (event) => this.dropped(event));
    document.addEventListener("paste", (event) => this.pasted(event));
  }

  /** The photo camera: its camera, and whether it is opening, open or failed. */
  get cameraFeed(): CameraFeed {
    return this.#cameraFeed;
  }

  /** The list of cameras to take a photo with. */
  get cameraList(): HTMLSelectElement {
    return this.#cameraList;
  }

  /** Shows the ways that suit the input chosen, and turns any photo camera off. */
  setInput(kind: InputKind): void {
    this.closePhoto();
    this.opened(null);
    this.showLink({ open: false });
    this.reading({ busy: false });
    this.#ways.hidden = kind === "camera";
    for (const way of this.#ways.querySelectorAll<HTMLElement>('[data-way="photo"], [data-way="example"]'))
      way.hidden = kind !== "image";
    const shown = [...this.#ways.children].filter((way) => !(way as HTMLElement).hidden);
    this.#ways.querySelector("[data-file-button]")!.classList.toggle("demo-way-alone", shown.length % 2 === 1);
    this.#root.querySelector("[data-file-label]")!.textContent =
      kind === "video" ? "Choose a video" : "Choose an image";
    if (kind in LINK_LABEL) {
      this.#link.setAttribute("aria-label", LINK_LABEL[kind]);
      this.#link.placeholder = LINK_PLACEHOLDER[kind];
    }
  }

  /** Tells that a picture is being opened: after a photo taken here, taking another is offered as Retake. */
  opened(origin: Origin | null): void {
    this.#root.querySelector('[data-way="photo"]')!.textContent = origin === "camera" ? "Retake" : "Take a photo";
  }

  /** Tells whether a link is being read, which turns its Open into Cancel; `failed` when it could not be read. */
  reading({ busy, failed = false }: { busy: boolean; failed?: boolean }): void {
    this.busy = busy;
    this.#linkOpen.textContent = busy ? "Cancel" : "Open";
    this.#link.toggleAttribute("aria-invalid", failed);
  }

  /** Shows the photo camera in the well, opening `deviceId` or the camera in use. A picture still being opened is given
   *  up; one that has opened stays until a photo replaces it. Keyboard focus on the ways in, which hide, is lent to the
   *  photo camera's Cancel until the shutter is on. */
  async openPhoto(deviceId: string | null = null): Promise<void> {
    this.#cancel();
    const focused = holdsFocus(this.#ways);
    this.showLink({ open: false });
    this.#photo.hidden = false;
    this.#ways.hidden = true;
    this.#root.querySelector('[data-way="photo"]')!.setAttribute("aria-expanded", "true");
    if (focused) this.#lendFocus();
    this.#setShutter({ on: false });
    const opening = this.#cameraFeed.open(deviceId);
    // While it opens, the well says so rather than why a camera before it failed.
    this.#onPhotoError?.("");
    let opened: boolean;
    try {
      opened = await opening;
    } catch {
      return this.#photoFailed(CAMERA_FAILED);
    }
    if (opened) await this.#photoOpened();
  }

  /** Hides the photo camera and turns it off; the shutter is off until a camera opens again. Keyboard focus on the
   *  photo camera's controls goes back to Take a photo (or Retake). Resolves once the camera is off and the request it
   *  gave up has ended. */
  closePhoto(): Promise<void> {
    const was = this.#cameraFeed.state !== "off" || !this.#photo.hidden;
    const focused = holdsFocus(this.#photo);
    const closed = this.#cameraFeed.close();
    this.#shutter.disabled = true;
    this.#focusLent = false;
    this.#view.replaceChildren();
    this.#view.hidden = true;
    this.#photo.hidden = true;
    if (this.#inputKind() !== "camera") this.#ways.hidden = false;
    const photoWay = this.#root.querySelector<HTMLElement>('[data-way="photo"]');
    photoWay?.setAttribute("aria-expanded", "false");
    if (focused && photoWay && !photoWay.hidden && !this.#ways.hidden) photoWay.focus({ preventScroll: true });
    if (was) {
      this.#onPhotoError?.("");
      this.#onPhoto?.();
    }
    return closed;
  }

  /** Suspends the photo camera while the page is hidden and opens it again once the page is shown. */
  visibility({ hidden }: { hidden: boolean }): void {
    const feed = this.#cameraFeed;
    if (hidden) feed.suspend();
    else if (feed.suspended) {
      // No photo is taken until the camera is open again; one that cannot reopen says so.
      this.#setShutter({ on: false });
      feed.resume().then(
        (opened) => (opened ? this.#photoOpened() : undefined),
        () => this.#photoFailed(CAMERA_FAILED),
      );
    }
  }

  /** Shows or hides the link row; shown, it takes keyboard focus. `asked` is true when the visitor asked for it (Use a
   *  link), and the page then scrolls to it; a link pasted on the page moves the focus there without scrolling. */
  showLink({ open, asked = true }: { open: boolean; asked?: boolean }): void {
    this.#linkRow.hidden = !open;
    this.#root.querySelector('[data-way="link"]')!.setAttribute("aria-expanded", String(open));
    if (open) {
      this.closePhoto();
      this.#link.focus({ preventScroll: !asked });
    }
  }

  openLink(url: string): void {
    if (!url) return;
    // Links are offered only with Image or Video chosen.
    const kind = this.#inputKind() as FileKind;
    this.#open(kind, (options) => fetchLinked(url, kind, options), "link");
  }

  /** Takes the photo: the camera's frame as it is, unmirrored, opened as a PNG file. The photo belongs to the feed's
   *  generation when the shutter is pressed, and one no longer current is dropped without a word. A failure of the
   *  current photo stops the camera, which says so, with Try again. */
  async takePhoto(): Promise<void> {
    const feed = this.#cameraFeed,
      camera = feed.source;
    if (!camera || !feed.ready || this.#shutter.disabled) return;
    const generation = feed.generation;
    const current = () => generation === feed.generation;
    this.#setShutter({ on: false });
    let bitmap: ImageBitmap;
    try {
      ({ bitmap } = await camera.capture());
    } catch (error) {
      if (!current()) return;
      // The camera has no frame yet: the shutter is offered again.
      if (frameGivenUp(error)) {
        this.#setShutter({ on: true });
        return;
      }
      return this.#failPhotoCapture();
    }
    if (!current()) {
      bitmap.close();
      return;
    }
    let photo: File;
    try {
      // The bitmap is closed once it is drawn, or as soon as the canvas cannot be made or drawn on.
      let canvas: OffscreenCanvas;
      try {
        canvas = new OffscreenCanvas(bitmap.width, bitmap.height);
        canvas.getContext("2d")!.drawImage(bitmap, 0, 0);
      } finally {
        bitmap.close();
      }
      photo = new File([await canvas.convertToBlob({ type: "image/png" })], "Photo", { type: "image/png" });
    } catch {
      if (current()) this.#failPhotoCapture();
      return;
    }
    // The photo camera is turned off only once the photo is made, then the photo is handed over.
    if (!current()) return;
    this.closePhoto();
    this.#open("image", async () => photo, "camera");
  }

  openExample(): void {
    const example = EXAMPLES[(this.example = ((this.example ?? -1) + 1) % EXAMPLES.length)];
    this.#open(
      "image",
      (options) =>
        fetchLinked(new URL(example.src, document.baseURI).href, "image", options).then(
          (file) => new File([file], example.name, { type: file.type }),
        ),
      "link",
    );
  }

  dragging(event: DragEvent, step: number): void {
    if (!event.dataTransfer?.types.includes("Files") || !this.#onSetupScreen()) return;
    event.preventDefault();
    this.drag = Math.max(0, this.drag + step);
    if (step === 0) this.drag ||= 1;
    this.#root.classList.toggle("demo-dropping", this.drag > 0);
  }

  dropped(event: DragEvent): void {
    if (!event.dataTransfer?.types.includes("Files") || !this.#onSetupScreen()) return;
    event.preventDefault();
    this.drag = 0;
    this.#root.classList.remove("demo-dropping");
    const file = event.dataTransfer.files[0];
    if (!file) return;
    // A file of a kind the demo does not open is not opened, and the demo says so.
    if (kindOf(file)) this.openLocalFile(file);
    else this.#onDropError?.(UNSUPPORTED_FILE);
  }

  /** Opens a file that was dropped or pasted, switching to its kind of input. */
  openLocalFile(file: File, name = file.name): void {
    const kind = kindOf(file);
    if (!kind) return;
    if (this.#inputKind() !== kind && !this.#choose(kind)) return;
    const named = name === file.name ? file : new File([file], name, { type: file.type });
    this.#open(kind, async () => named, "file");
  }

  /** Handles a paste while the focus is inside the demo, on no editable element: with Image chosen, an image or a link
   *  to one; with Video chosen, a link to a video. Anything else is left to the page. */
  pasted(event: ClipboardEvent): void {
    // The target may be the document itself, which has no `closest`.
    const editable = (node: EventTarget | null) =>
      (node as Element | null)?.closest?.("input, textarea, select, [contenteditable]:not([contenteditable=false])");
    const kind = this.#inputKind();
    if (
      !this.#onSetupScreen() ||
      !(kind === "image" || kind === "video") ||
      !holdsFocus(this.#root) ||
      editable(event.target) ||
      editable(document.activeElement)
    )
      return;
    const file = kind === "image" ? [...(event.clipboardData?.files ?? [])].find((f) => kindOf(f) === "image") : null;
    const text = event.clipboardData?.getData("text")?.trim() ?? "";
    if (!file && !isUrl(text)) return;
    event.preventDefault();
    if (file) this.openLocalFile(file, "Pasted image");
    else {
      this.showLink({ open: true, asked: false });
      this.#link.value = text;
      this.openLink(text);
    }
  }

  /** Tells that the photo camera could not be opened, or stopped: the well says `message` at once, with Try again. The
   *  controls stay, and the cameras are listed afresh with the one asked for selected, unless something was asked of
   *  the feed since. */
  async #photoFailed(message: string): Promise<void> {
    const generation = this.#cameraFeed.generation;
    this.#view.replaceChildren();
    this.#view.hidden = true;
    this.#setShutter({ on: false });
    this.#onPhotoError?.(message);
    const cameras = await CameraSource.devices().catch(() => []);
    if (generation !== this.#cameraFeed.generation) return;
    const chosen = this.#cameraFeed.deviceId;
    this.#cameraList.replaceChildren(
      ...cameras.map(({ deviceId: id, label }) => new Option(label, id, false, id === chosen)),
    );
    this.#setListShown({ shown: cameras.length > 0 });
  }

  /** Lends keyboard focus to the photo camera's Cancel while the shutter is off. */
  #lendFocus(): void {
    this.#photoCancel.focus({ preventScroll: true });
    this.#focusLent = true;
  }

  /** Turns the shutter on or off. Turned off with the focus on it, it lends the focus to Cancel; turned on, it takes
   *  back focus lent while that is still where it was lent. */
  #setShutter({ on }: { on: boolean }): void {
    if (!on && document.activeElement === this.#shutter) this.#lendFocus();
    this.#shutter.disabled = !on;
    if (!on) return;
    if (this.#focusLent && document.activeElement === this.#photoCancel) this.#shutter.focus({ preventScroll: true });
    this.#focusLent = false;
  }

  /** Shows the photo camera that opened in the well, ready to take a photo, then lists the cameras with it chosen,
   *  unless something was asked of the feed since. */
  async #photoOpened(): Promise<void> {
    const camera = this.#cameraFeed.source;
    if (!camera || !this.#cameraFeed.ready) return;
    const generation = this.#cameraFeed.generation;
    if (this.#view.firstChild !== camera.video) this.#view.replaceChildren(camera.video);
    this.#view.hidden = false;
    this.#view.classList.toggle("demo-mirrored", this.#mirror.getAttribute("aria-pressed") === "true");
    this.#setShutter({ on: true });
    this.#onPhotoError?.("");
    this.#onPhoto?.();
    const cameras = await CameraSource.devices().catch(() => []);
    if (generation !== this.#cameraFeed.generation) return;
    this.#cameraList.replaceChildren(
      ...cameras.map(({ deviceId: id, label }) => new Option(label, id, false, id === camera.deviceId)),
    );
    this.#setListShown({ shown: cameras.length > 0 });
  }

  /** Handles a failure to take the current photo: stops the photo camera, which says so, with Try again. */
  #failPhotoCapture(): Promise<void> {
    this.#cameraFeed.fail();
    return this.#photoFailed(CAMERA_STOPPED);
  }

  /** Shows or hides the list of cameras to take a photo with. The focus it has as it hides goes to Try again when it is
   *  offered, else to the photo camera's Cancel. */
  #setListShown({ shown }: { shown: boolean }): void {
    const focused = document.activeElement === this.#cameraList;
    this.#cameraList.hidden = !shown;
    if (!focused || shown) return;
    const retry = this.#root.querySelector<HTMLElement>("[data-camera-retry]");
    (retry && !retry.hidden ? retry : this.#photoCancel).focus({ preventScroll: true });
  }
}

/** Whether keyboard focus is on `element` or inside it. */
function holdsFocus(element: Element): boolean {
  const focused = document.activeElement;
  return !!focused && element.contains(focused);
}

/** Fetches a linked file whole, telling `onProgress` the bytes read so far. */
async function fetchLinked(
  url: string,
  kind: FileKind,
  { signal, onProgress = () => {} }: { signal: AbortSignal; onProgress?: InputFileProgress },
): Promise<LinkedFile> {
  const failed = (): ShownError => Object.assign(new Error(LINK_FAILED[kind]), { shown: LINK_FAILED[kind] });
  let response: Response;
  try {
    response = await fetch(url, { signal, mode: "cors", credentials: "omit", referrerPolicy: "no-referrer" });
  } catch (error) {
    if (signal.aborted) throw error;
    throw failed();
  }
  if (!response.ok) {
    // The body of a refusal is not read; it is canceled so that its stream is let go of.
    await response.body?.cancel().catch(() => {});
    throw failed();
  }
  const stated = Number(response.headers.get("Content-Length"));
  const total = stated > 0 && !response.headers.get("Content-Encoding") ? stated : null;
  const parts: Uint8Array<ArrayBuffer>[] = [];
  let received = 0;
  onProgress(0, total);
  try {
    const reader = response.body!.getReader();
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      parts.push(value);
      received += value.length;
      onProgress(received, total && Math.max(total, received));
    }
    reader.releaseLock();
  } catch (error) {
    if (signal.aborted) throw error;
    throw failed();
  }
  const type = response.headers.get("Content-Type")?.split(";")[0].trim() ?? "";
  return Object.assign(new File(parts, linkName(url, kind), { type }), { linkFailed: LINK_FAILED[kind] });
}

/** The input a file opens in: by its type, or, when the browser gives none or only application/octet-stream, by the
 *  extension of its name; null for any other file. */
function kindOf(file: File): FileKind | null {
  const type = file.type === "application/octet-stream" ? "" : file.type;
  if (!type) return KIND_BY_EXTENSION.get(/\.([^.]+)$/.exec(file.name)?.[1].toLowerCase() ?? "") ?? null;
  return type.startsWith("video/") ? "video" : type.startsWith("image/") ? "image" : null;
}

function isUrl(text: string) {
  return /^https?:\/\/\S+$/i.test(text);
}

/** The name a linked file is shown by: the last part of its path when it looks like a file name. */
function linkName(url: string, kind: FileKind): string {
  try {
    const last = decodeURIComponent(new URL(url).pathname.split("/").pop()!);
    return /\.\w{2,5}$/.test(last) ? last : LINKED[kind];
  } catch {
    return LINKED[kind];
  }
}
