// Video files in the ISO base media format (MP4, MOV) read with WebCodecs. mp4box.js reads the file's sample table;
// each sample is read from the file only when it is sent to the VideoDecoder, and every decoded frame is handed on, in
// presentation order, as fast as FlexGaze takes them. At most a few decoded frames wait at a time, and each decoded
// VideoFrame is closed as soon as its picture is taken. Playing never runs faster than the video unless it is set to
// play as fast as computed (setFast): a frame is not handed on before its own time on a clock that starts where playing
// goes on, and a late frame moves the clock rather than letting the next frames catch up. A seek decodes from the key
// frame before the frame sought. `lens` is the 35 mm equivalent focal length the file states, or null; `poster` is the
// first frame. `open` rejects for a file this reader does not handle (fragmented, edited into several pieces, or in a
// codec the browser cannot decode) and for one whose decoding fails while it opens.

import { DataStream, Endianness, MP4BoxBuffer, createFile } from "mp4box";
import type { DataBox, EditListEntry, MoovBox, Movie, Sample, SampleEntry } from "mp4box";
import { SerialExecutor, canvas, givenUpError, present, settled } from "./sources.js";
import type { Capture, Outcome } from "./sources.js";

/** The 35 mm equivalent focal length a file states. */
export interface Lens {
  focalLength35mm: number;
}

/** A frame capture() hands out: its index, its time in seconds (the time it is shown from), and the number of the
 *  decoder's pass through the samples (the round of Loop) that decoded it. */
export interface VideoFrameStamp {
  readonly index: number;
  readonly time: number;
  readonly pass: number;
}

// Times closer than this are the same frame.
const SAME_TIME = 1e-6;
// Bytes read at a time while looking for the sample table.
const HEADER_READ = 1 << 20;
// Chunks waiting inside the decoder, and decoded frames waiting to be processed.
const DECODE_AHEAD = 4;
const KEEP = 3;
// With a frame due and no read, decoder step or frame for this long, the video is stuck.
const STALL_MS = 10000;
// The input rate is read over this many frames on each side of the frame last taken.
const RATE_SPAN = 15;
// The QuickTime metadata key phones write for the 35 mm equivalent focal length of the lens used.
const FOCAL_35MM_KEY = "com.apple.quicktime.camera.focal_length.35mm_equivalent";

/** The source is in one state at a time:
 *  - "opening": open() decodes the first frame and makes the poster; any failure rejects the opening and closes the
 *    source. Handed over, the source is "paused".
 *  - "paused": not playing, and no frame is being decoded for a seek; decoded frames may wait.
 *  - "seeking": the frame asked for by a seek, a step, a start or a Play (`#target`) is being decoded; `#playOn` says
 *    whether playing goes on from it. Once it comes, or once the decoder shows that it never comes, the source is
 *    "playing" or "paused", as `#playOn` says.
 *  - "playing": frames are handed on in order, each at its time.
 *  - "ended": played to the end without Loop, on the last frame handed on; Play starts from the first frame.
 *  - "failed": the decoder failed or stopped responding, or the picture of a frame taken could not be made. Every
 *    capture rejects with an error of stage "video"; a seek or a step only gives up the captures in progress, and Play
 *    does nothing.
 *  - "closed": for good.
 *
 *  "paused", "seeking", "playing" and "ended" go to one another by Play, Pause, a seek, a step, a start and the end of
 *  the video, and to "failed" by a failure; stop() takes any state but "closed" to "paused", and close() any to
 *  "closed".
 *
 *  The source runs one step at a time (see SerialExecutor): each of its own calls and each event of its decoder is a
 *  step, and so is the part of a capture, of the opening or of the decoder's pump that goes on after a wait. A
 *  capture's wait for a frame and for the frame's time ends at the first of: what it waits for, the end of its
 *  generation (a seek, a step, a stop or a close), a failure of the decoder, Loop turned off letting its frame go, and
 *  (for the frame's time) a change of pace. A wait for a picture being made, a sample read or a flush lasts until that
 *  work has ended. The step after a wait first checks its ticket (its generation and the state; for a capture, also
 *  whether its frame is still on its way) and, when the ticket no longer stands, does nothing but close the picture it
 *  holds.
 *
 *  A frame sought that the decoder never gives out is settled as soon as that shows: the seek settles on the next frame
 *  that comes out, or, after the final flush, on the frame last taken; a step back goes on to the frame before the one
 *  missing. Later steps pass over the frames found missing.
 *
 *  With Loop, playing goes on past the last frame from the first, in a new pass of the decoder through the samples;
 *  every frame decoded and handed out carries the number of its pass (its `stamp`), which present() is given back.
 *  Turned off, Loop ends playing with the current pass, that of the frame on show: the frames of later passes are let
 *  go and not drawn, and Loop turned on again before the end goes on from the first frame. */
export class WebCodecsVideoSource {
  /** No <video> plays under the canvas. */
  video: null = null;
  onFrame: (() => void) | null = null;
  onChange: (() => void) | null = null;
  // Set by open(), to the first frame's size; the canvas takes that size there.
  width = 0;
  height = 0;
  readonly element = canvas(0, 0);
  poster: ImageBitmap | null = null;
  readonly #duration: number;
  readonly #lens: Lens | null;
  readonly #config: VideoDecoderConfig;
  readonly #transform: readonly [number, number, number, number];
  readonly #sampleCount: number;
  readonly #offsets: Float64Array;
  readonly #sizes: Uint32Array;
  readonly #keys: Uint8Array;
  readonly #timestamps: Float64Array;
  readonly #sampleOf: Int32Array;
  readonly #times: Float64Array;
  readonly #frameAt: Map<number, number>;
  readonly #file: Blob;
  readonly #executor = new SerialExecutor();
  // Frames the decoder was found never to give out; steps pass over them.
  readonly #missing = new Set<number>();
  #state: State = "opening";
  #loop = false;
  #fast = false;
  // The work under way that close() waits for: captures, pumps, the opening and pictures being closed.
  readonly #work = new Set<Promise<unknown>>();
  // In "seeking": whether playing goes on from the frame sought.
  #playOn = false;
  // The decoder in hand and its pass through the samples; null without a decoder. Passes are numbered in the order they
  // begin, `#passes` being the last number given.
  #pass: Pass | null = null;
  #passes = 0;
  // The decoder whose pump runs.
  #pumping: VideoDecoder | null = null;
  // The frame sought while "seeking", the frame expected next otherwise, and the frame last taken for processing.
  #target: number | null = null;
  #expected = 0;
  #taken: number | null = null;
  // The frames handed out in the generation in hand and not drawn yet, in order, and the frame drawn last of those,
  // null before one is (see present()). Frames let go by Loop turned off after they were handed out are in
  // `#discardedStamps`, which present() does not draw.
  #handedOut: VideoFrameStamp[] = [];
  #drawn: VideoFrameStamp | null = null;
  readonly #discardedStamps = new WeakSet<VideoFrameStamp>();
  // Decoded frames waiting: { index, bitmap, pass }, `sought` on the frame a seek asked for. `owed` is set once the
  // next frame was offered while playing; it is still handed on after a pause.
  #queue: Decoded[] = [];
  #owed = false;
  // The frames that captures of the generation in hand took from those waiting, their pictures not yet handed out:
  // playing has not reached its end while one is on its way.
  #inFlight = new Set<Decoded>();
  // The frame a seek or step asked for, until it is taken or found never to come; `#aimBack` when a step back asked for
  // it.
  #aim: number | null = null;
  #aimBack = false;
  // The playing clock, { wall, media, last }: the frame time `media` is due at performance.now() `wall`; `last` is the
  // time of the frame last handed on by it.
  #clock: { wall: number; media: number; last: number } | null = null;
  // Raised by a seek, a step and a stop: a capture begun before it is given up. Each capture keeps the epoch and the
  // signal of `#captureAbortController`, which aborts as the epoch is raised and as the decoder fails, ending the
  // captures' waits at once.
  #epoch = 0;
  #captureAbortController = new AbortController();
  // Aborts as setFast() changes the pace, ending the captures' waits for their frames' time; each then reads the pace
  // again.
  #paceAbortController = new AbortController();
  // The waits for a condition, woken at every change of the source that may meet it.
  #waiters: (() => void)[] = [];
  #failed: VideoFailure | null = null;
  #stallTimer = 0;
  #transformContext: OffscreenCanvasRenderingContext2D | null = null;

  constructor(file: Blob, track: TrackTable) {
    this.#duration = track.duration;
    this.#lens = track.lens;
    this.#config = track.config;
    this.#transform = track.transform;
    this.#sampleCount = track.sampleCount;
    this.#offsets = track.offsets;
    this.#sizes = track.sizes;
    this.#keys = track.keys;
    this.#timestamps = track.timestamps;
    this.#sampleOf = track.sampleOf;
    this.#times = track.times;
    this.#frameAt = track.frameAt;
    this.#file = file;
  }

  /** The length in seconds: where the last frame shown ends. The position bar spans it, and with Loop the first frame
   *  is due when it is reached. */
  get duration(): number {
    return this.#duration;
  }

  /** The 35 mm equivalent focal length the file states, or null. */
  get lens(): Lens | null {
    return this.#lens;
  }

  get frameCount(): number {
    return this.#times.length;
  }

  /** Whether the video plays: "playing", or "seeking" to go on playing. */
  get playing(): boolean {
    return this.#state === "playing" || (this.#state === "seeking" && this.#playOn);
  }

  /** Whether the video played to its end. */
  get finished(): boolean {
    return this.#state === "ended";
  }

  /** The playing position to show: the frame a seek or a step asked for (or settled on), or else the frame last
   *  taken. */
  get position(): number {
    return this.#times[this.#aim ?? this.#taken ?? 0];
  }

  /** The time of the frame last taken, null before the first. */
  get frameTime(): number | null {
    return this.#taken === null ? null : this.#times[this.#taken];
  }

  /** Whether playing past the last frame goes on from the first. */
  get #shouldLoop(): boolean {
    return this.#loop && this.frameCount > 1;
  }

  /** Opens a source for the file. Resolves once the first frame is decoded and the poster made. Rejects when this
   *  reader does not handle the file or cannot read it, and when the first frame cannot be decoded or its picture
   *  taken; the source is then closed. Once `signal` aborts, the opening stops and rejects with the signal's reason
   *  after the source is closed. */
  static async open(file: Blob, { signal }: { signal?: AbortSignal } = {}): Promise<WebCodecsVideoSource> {
    signal?.throwIfAborted();
    let source: WebCodecsVideoSource | null = null;
    // Closing the source ends the opening's waits, each once the work it waits for has ended.
    const abandon = () => void source?.close();
    signal?.addEventListener("abort", abandon);
    try {
      const track = await readTrack(file, { signal });
      signal?.throwIfAborted();
      if (!track) throw new Error("The file holds no video track this reader decodes.");
      source = new WebCodecsVideoSource(file, track);
      const opened = await source.#track(source.#openFirst());
      signal?.throwIfAborted();
      if (!opened) throw new Error("The video's first frame could not be decoded.");
      return source;
    } catch (error) {
      await source?.close();
      throw signal?.aborted ? signal.reason : error;
    } finally {
      signal?.removeEventListener("abort", abandon);
    }
  }

  /** Resolves to the next frame to process, at its time while playing. Rejects with an error of stage "video" once the
   *  video has stopped responding, and as given up (see frameGivenUp()) when there is no frame to take, or when a seek,
   *  a step or a stop comes before the frame's picture is handed out: a frame is never processed twice, and the frame a
   *  seek or a step asks for goes to a call begun after it. Whichever of these comes first settles the call; a frame it
   *  took is then closed, and the call settles once its picture is. Any other rejection is a failure. */
  capture(): Promise<Capture> {
    return this.#track(this.#capture(this.#ticket()));
  }

  /** Draws a processed frame on the canvas, as present() of sources.js draws it, and returns whether it was drawn. A
   *  frame that Loop turned off let go after it was handed out (see isFrameDiscarded()) is closed undrawn. `stamp` is
   *  the one capture() handed out with the frame. */
  present(bitmap: ImageBitmap, stamp?: VideoFrameStamp): boolean {
    return this.#executor.step(() => {
      if (stamp && this.isFrameDiscarded(stamp)) {
        bitmap.close();
        return false;
      }
      const at = stamp ? this.#handedOut.indexOf(stamp) : -1;
      if (at >= 0) {
        this.#drawn = this.#handedOut[at];
        this.#handedOut.splice(0, at + 1);
      }
      present.call(this, bitmap);
      return true;
    });
  }

  /** The file's frame rate around the frame last taken, from the frames' own times. */
  frameRate(): number | null {
    const at = this.#taken ?? 0,
      low = Math.max(0, at - RATE_SPAN),
      high = Math.min(this.frameCount - 1, at + RATE_SPAN);
    return high > low ? (high - low) / (this.#times[high] - this.#times[low]) : null;
  }

  /** Whether a step by `direction` (−1 back, +1 on) has a frame to go to: one not found missing. */
  canStep(direction: number): boolean {
    return this.#neighbor(this.#aim ?? this.#taken ?? 0, direction) !== null;
  }

  /** Whether Loop turned off let the frame of `stamp` go after capture() handed it out (see the class); present()
   *  closes that frame undrawn. */
  isFrameDiscarded(stamp: VideoFrameStamp): boolean {
    return this.#discardedStamps.has(stamp);
  }

  /** Hands on the frame to show first: the one decoded on opening, or after a stop the one last processed. */
  start(): void {
    this.#executor.post(() => {
      if (this.#queue[0]?.sought) this.onFrame?.();
      else if (this.#target === null && this.#state !== "failed" && this.#state !== "closed")
        this.#go(this.#taken ?? 0, { playOn: this.playing });
    });
  }

  /** Plays or pauses; playing from the end starts again from the first frame. A video that stopped responding does
   *  neither. */
  setPlaying({ playing }: { playing: boolean }): void {
    this.#executor.post(() => this.#setPlaying({ playing }));
  }

  /** Turns Loop on or off (see the class). Turned off, playing ends with the pass of the frame on show; turned on
   *  before the end, it goes on from the first frame after the last. */
  setLoop({ loop }: { loop: boolean }): void {
    this.#executor.post(() => this.#setLoop({ loop }));
  }

  /** Plays as fast as computed, each frame handed on as soon as it is taken, or (the default) never faster than the
   *  video. Either way the clock starts again at the next frame played, and a frame waiting for its time reads the pace
   *  again. */
  setFast({ fast }: { fast: boolean }): void {
    this.#executor.post(() => {
      this.#clock = null;
      if (fast === this.#fast) return;
      this.#fast = fast;
      this.#paceAbortController.abort();
      this.#paceAbortController = new AbortController();
    });
  }

  /** Goes to `time`: the frame on show there is processed next, and playing goes on from it. A video that stopped
   *  responding, or is closed, only gives up the captures in progress; a seek to the frame already sought changes
   *  nothing. */
  seek(time: number): void {
    this.#executor.post(() => {
      if (this.#state === "failed" || this.#state === "closed") return this.#giveUp();
      let index = 0;
      for (let low = 0, high = this.frameCount - 1; low <= high;) {
        const mid = (low + high) >> 1;
        if (this.#times[mid] <= time + SAME_TIME) [index, low] = [mid, mid + 1];
        else high = mid - 1;
      }
      if (index !== this.#target) this.#reach(index, { back: false });
    });
  }

  /** Pauses and goes to the neighboring frame not found missing; each step in quick succession goes one frame further.
   *  A video that stopped responding, or is closed, only gives up the captures in progress. */
  step(direction: number): void {
    this.#executor.post(() => {
      if (this.#state === "failed" || this.#state === "closed") return this.#giveUp();
      if (this.playing) this.#setPlaying({ playing: false });
      const index = this.#neighbor(this.#aim ?? this.#taken ?? 0, direction);
      if (index === null) return;
      this.#reach(index, { back: direction < 0 });
      this.onChange?.();
    });
  }

  /** Stops playing and decoding; starting again shows the frame last processed. A video that stopped responding can be
   *  started again. */
  stop(): void {
    this.#executor.post(() => this.#stop());
  }

  /** Closes for good, giving up the captures in progress. Resolves once all the source began has ended: the captures,
   *  the opening, the decoder's pump and the pictures being closed. */
  async close(): Promise<void> {
    await new Promise<void>((resolve) =>
      this.#executor.post(() => {
        resolve();
        if (this.#state === "closed") return;
        this.#stop();
        this.#state = "closed";
        this.poster?.close();
      }),
    );
    while (this.#work.size) await Promise.allSettled([...this.#work]);
  }

  /** Decodes the first frame and makes the poster, a copy of its picture; returns whether both came with the opening
   *  standing. The first frame waits for the first capture. A failure of the decoder or a close ends the opening, and
   *  what it made is closed. A poster that cannot be made leaves the video without one. */
  async #openFirst(): Promise<boolean> {
    const ticket = this.#executor.step(() => {
      this.#go(0, { playOn: false });
      return this.#ticket();
    });
    let first: Decoded | false | null = null;
    while (first === null) {
      first = this.#executor.step((): Decoded | false | null => {
        if (!this.#opening(ticket)) return false;
        return this.#queue[0] ?? (this.#waiting() ? null : false);
      });
      if (first === null) await this.#woken(ticket);
    }
    if (!first) return false;
    const picture = await settled(first.bitmap);
    const copy = this.#executor.step(() => {
      if (!this.#opening(ticket) || "error" in picture) return null;
      const { width, height } = picture.value;
      return { width, height, poster: createImageBitmap(picture.value).catch(() => null) };
    });
    if (!copy) return false;
    const poster = await copy.poster;
    return this.#executor.step(() => {
      if (!this.#opening(ticket)) {
        poster?.close();
        return false;
      }
      this.poster = poster;
      this.width = this.element.width = copy.width;
      this.height = this.element.height = copy.height;
      this.#state = "paused";
      return true;
    });
  }

  /** Counts `work` as under way until it settles (see close()) and returns it. */
  #track<T>(work: Promise<T>): Promise<T> {
    const ended = () => this.#work.delete(work);
    this.#work.add(work);
    work.then(ended, ended);
    return work;
  }

  /** What the waits of a capture or of the opening begun now belong to: the epoch in hand. */
  #ticket(): Ticket {
    return { epoch: this.#epoch, signal: this.#captureAbortController.signal };
  }

  /** Runs the capture of `ticket` (see capture()) in its turn; each step after a wait first checks the ticket and the
   *  frame it holds. A capture that ends without handing out the frame's picture closes it, once made, before it
   *  settles. */
  async #capture(ticket: Ticket): Promise<Capture> {
    await this.#executor.turn();
    let found: Decoded | null = null;
    while (!found) {
      found = this.#executor.step(() => this.#take(ticket));
      if (!found) await this.#woken(ticket);
    }
    const frame = found;
    try {
      // The pace the frame waits at; a wait that ran its time hands the frame on, and one that a change of pace ended
      // reads the pace again.
      let pace: AbortSignal | null = null;
      for (;;) {
        const wait = this.#executor.step(() => {
          this.#assertCaptureCurrent(ticket, frame);
          if (pace && !pace.aborted) return 0;
          return this.playing && !this.#fast ? this.#dueIn(frame) : 0;
        });
        if (wait <= 0) break;
        pace = this.#paceAbortController.signal;
        await delay(wait, { signal: AbortSignal.any([ticket.signal, frame.release.signal, pace]) });
      }
      const picture = await settled(frame.bitmap);
      return this.#executor.step(() => this.#deliver(ticket, frame, picture));
    } catch (error) {
      await this.#drop(frame);
      throw error;
    }
  }

  /** The nearest frame from frame `from` toward `direction` not found missing, or null. */
  #neighbor(from: number, direction: number): number | null {
    for (let at = from + direction; at >= 0 && at < this.frameCount; at += direction) {
      if (!this.#missing.has(at)) return at;
    }
    return null;
  }

  /** Decodes afresh from the key frame before frame `index`, handing on that frame first, and gives up the captures in
   *  progress; playing goes on from it with `playOn`. */
  #go(index: number, { playOn }: { playOn: boolean }): void {
    this.#clock = null;
    this.#giveUp();
    this.#decodeFrom(index, { playOn });
  }

  #setPlaying({ playing }: { playing: boolean }): void {
    const state = this.#state;
    this.#clock = null;
    if (state === "failed" || state === "closed" || state === "opening") {
      // Nothing plays.
    } else if (!playing) {
      if (state === "playing") this.#state = "paused";
      else if (state === "seeking") this.#playOn = false;
    } else if (state === "ended" || this.#atEnd() || this.#lastSought()) {
      this.#go(0, { playOn: true });
    } else if (state === "seeking") {
      this.#playOn = true;
    } else if (!this.#pass) {
      this.#go(this.#taken ?? 0, { playOn: true });
    } else {
      this.#state = "playing";
      this.#pump();
      if (this.#queue.length) this.#offer();
    }
    // A capture waiting for a frame looks again: paused, none may be due.
    this.#changed();
    this.#refreshStallTimer();
    this.onChange?.();
  }

  /** Sets Loop (see setLoop()). A video that stopped responding, is closed or is opening only takes the setting.
   *  Playing that has nothing left of its pass once Loop is off ends here; the waits for a frame look again either
   *  way. */
  #setLoop({ loop }: { loop: boolean }): void {
    this.#loop = loop;
    const state = this.#state;
    if (state === "failed" || state === "closed" || state === "opening") return;
    if (this.#shouldLoop) this.#pump();
    else this.#discardLaterPasses();
    if (this.playing && this.#atEnd()) this.#finish();
    this.#changed();
    this.#refreshStallTimer();
  }

  /** Gives up the captures in progress: raises `#epoch`, which ends their waits at once; the frames they took no longer
   *  count as on their way. */
  #giveUp(): void {
    this.#epoch++;
    this.#handedOut = [];
    this.#drawn = null;
    this.#inFlight = new Set();
    this.#captureAbortController.abort();
    this.#captureAbortController = new AbortController();
  }

  /** Hands on frame `index` next: from the frames decoded already when it is among them, by decoding on when the
   *  decoder is on its way to it with no nearer key frame between, and by decoding afresh from its key frame otherwise.
   *  `back` when a step back asked for it. */
  #reach(index: number, { back }: { back: boolean }): void {
    const playOn = this.playing;
    this.#aim = index;
    this.#aimBack = back;
    this.#owed = false;
    this.#clock = null;
    this.#giveUp();
    const pass = this.#pass;
    if (pass && this.#target === null) {
      while (this.#queue[0] && this.#queue[0].index < index) void this.#drop(this.#queue.shift()!);
      if (this.#queue[0]?.index === index) {
        this.#queue[0].sought = true;
        this.#state = playOn ? "playing" : "paused";
        this.onFrame?.();
        return;
      }
      if (
        !this.#queue.length &&
        index >= this.#expected &&
        pass.phase !== "done" &&
        this.#keyBefore(index) < pass.sent
      ) {
        this.#target = index;
        this.#playOn = playOn;
        this.#state = "seeking";
        this.#refreshStallTimer();
        this.#pump();
        return;
      }
    }
    this.#go(index, { playOn });
  }

  #stop(): void {
    if (this.#state === "closed") return;
    this.#clock = null;
    this.#giveUp();
    this.#failed = null;
    clearTimeout(this.#stallTimer);
    this.#closeDecoder();
    this.#target = this.#aim = null;
    for (const frame of this.#queue.splice(0)) void this.#drop(frame);
    this.#state = "paused";
    this.#changed();
  }

  /** Whether the opening of `ticket` still stands: the source neither closed nor failed. */
  #opening(ticket: Ticket): boolean {
    return ticket.epoch === this.#epoch && this.#state === "opening";
  }

  /** Whether a frame is due: one sought, or the next while playing. */
  #waiting(): boolean {
    return !!this.#pass && (this.#target !== null || (this.playing && !this.#queue.length && !this.#drained()));
  }

  /** Resolves once the source changes in a way that may meet a wait of `ticket`, or as soon as the ticket's signal
   *  aborts. */
  #woken(ticket: Ticket): Promise<void> {
    return untilWokenOrAborted((wake) => this.#waiters.push(wake), { signal: ticket.signal });
  }

  /** Takes the frame to hand on next from the frames waiting, counting it as on its way, or returns null to wait on.
   *  Throws as the capture ends (see #ending()), and as given up when no frame is to be handed on now. */
  #take(ticket: Ticket): Decoded | null {
    const ending = this.#ending(ticket);
    if (ending) throw ending;
    const head = this.#queue[0];
    if (head && (this.playing || head.sought || this.#owed)) {
      this.#queue.shift();
      this.#inFlight.add(head);
      return head;
    }
    if (this.#waiting()) return null;
    if (this.playing && this.#atEnd()) this.#finish();
    throw givenUpError("No frame to take.");
  }

  /** Throws how the capture of `ticket` ends once it no longer stands, after letting go of the frame it holds. A frame
   *  no longer on its way (its generation over, or Loop turned off with the frame in a later pass) ends the capture as
   *  given up, ahead of a later failure of the decoder. */
  #assertCaptureCurrent(ticket: Ticket, frame: Decoded): void {
    const ending = this.#inFlight.has(frame) ? this.#ending(ticket) : givenUpError("The frame was given up.");
    if (!ending) return;
    this.#inFlight.delete(frame);
    throw ending;
  }

  /** How long the frame waits for its time on the playing clock, in ms. The frame a seek, a step or a start asked for
   *  is due at once, and the clock starts at it. When Loop goes back to the start, the first frame is due when the
   *  video's end would be. The clock starts again at a frame that is late. */
  #dueIn(frame: Decoded): number {
    const time = this.#times[frame.index],
      now = performance.now();
    if (this.#clock && time < this.#clock.last - SAME_TIME)
      this.#clock = { wall: this.#clock.wall + (this.#duration - this.#clock.media) * 1000, media: time, last: time };
    const at =
      !frame.sought && this.#clock && time > this.#clock.media - SAME_TIME
        ? this.#clock.wall + (time - this.#clock.media) * 1000
        : -Infinity;
    if (at <= now) {
      this.#clock = { wall: now, media: time, last: time };
      return 0;
    }
    // A wait ahead comes only from a clock.
    this.#clock!.last = time;
    return at - now;
  }

  /** Runs the last step of a capture: hands out the frame's picture, or settles the capture as its ticket says (see
   *  #ending()) and lets the frame go. A picture that could not be made stops the video. */
  #deliver(ticket: Ticket, frame: Decoded, picture: Outcome<ImageBitmap>): Capture {
    this.#assertCaptureCurrent(ticket, frame);
    this.#inFlight.delete(frame);
    if ("error" in picture) {
      // The picture of the frame taken could not be made: the video stops.
      this.#fail(picture.error);
      throw this.#failed!;
    }
    this.#taken = frame.index;
    const stamp: VideoFrameStamp = { index: frame.index, time: this.#times[frame.index], pass: frame.pass };
    this.#handedOut.push(stamp);
    this.#owed = false;
    if (frame.index === this.#aim) this.#aim = null;
    if (this.playing && this.#atEnd()) this.#finish();
    else if (this.playing && this.#queue.length) this.#offer();
    this.#pump();
    this.#refreshStallTimer();
    return { bitmap: picture.value, returnBitmap: true, stamp };
  }

  /** Lets go of a decoded frame, closing its picture once it is made. Resolves once it is closed. */
  #drop(frame: Decoded): Promise<void> {
    return this.#track(
      frame.bitmap.then(
        (bitmap) => bitmap.close(),
        () => {},
      ),
    );
  }

  /** Decodes afresh from the key frame before frame `index`, handing on that frame first, with `playOn`; the frames
   *  waiting are let go, and the captures in progress go on. */
  #decodeFrom(index: number, { playOn }: { playOn: boolean }): void {
    this.#closeDecoder();
    for (const frame of this.#queue.splice(0)) void this.#drop(frame);
    this.#pass = {
      decoder: this.#newDecoder(),
      number: ++this.#passes,
      sent: this.#keyBefore(index),
      phase: "sending",
    };
    this.#target = this.#expected = index;
    this.#owed = false;
    this.#playOn = playOn;
    if (this.#state !== "opening") this.#state = "seeking";
    this.#refreshStallTimer();
    this.#pump();
  }

  /** Whether no frame comes after the one last taken, without Loop: nothing is sought, waits or is on its way, and the
   *  frame last taken is the last frame or the decoder in hand gave every frame it will. */
  #atEnd(): boolean {
    if (this.#shouldLoop || this.#target !== null || this.#queue.length || this.#inFlight.size) return false;
    return this.#taken === this.frameCount - 1 || this.#pass?.phase === "done";
  }

  /** Whether the frame a seek, a step or a start asked for is the last frame not found missing, without Loop: playing
   *  from it would end at once, so Play starts from the first frame, as it does at the end. */
  #lastSought(): boolean {
    const sought = this.#target ?? (this.#queue[0]?.sought ? this.#queue[0].index : null);
    return !this.#shouldLoop && sought !== null && sought === this.#neighbor(this.frameCount, -1);
  }

  /** Starts the pump of the decoder in hand, unless it runs: it sends samples while the decoder and the frames waiting
   *  have room; after the last sample it flushes, and with Loop, while playing, goes on from the first frame's key
   *  frame. The step after each of its waits goes on only while its pass is the one in hand, so that a read or a flush
   *  of a pass gone neither calls a decoder nor touches the seek in hand. */
  #pump(): void {
    const decoder = this.#pass?.decoder;
    if (!decoder || this.#pumping === decoder) return;
    this.#pumping = decoder;
    void this.#track(this.#runPump(decoder));
  }

  /** Asks for the next frame to be processed. */
  #offer(): void {
    if (this.playing) this.#owed = true;
    this.onFrame?.();
  }

  /** Wakes the waits for a condition, which read it again. */
  #changed(): void {
    this.#waiters.splice(0).forEach((wake) => wake());
  }

  /** Restarts the stall timer while a frame is due, as work moved on. */
  #refreshStallTimer(): void {
    clearTimeout(this.#stallTimer);
    if (this.#waiting()) {
      this.#stallTimer = setTimeout(
        () =>
          this.#executor.post(() => {
            if (this.#waiting()) this.#fail(new Error("no progress"));
          }),
        STALL_MS,
      );
    }
  }

  /** Lets go of the frames of passes after the current one, as Loop is off (see the class): those handed out are not
   *  drawn, those on their way end their captures, and those waiting are closed. A decoder on a later pass gives way to
   *  a fresh one whose pass is done, so that its pump sends nothing until Loop is on again. */
  #discardLaterPasses(): void {
    const pass = this.#pass;
    // The current pass is that of the frame drawn last, else of the first frame handed out, else of the first frame to
    // come (on its way, then waiting), else the pass in hand.
    const current =
      this.#drawn?.pass ?? this.#handedOut[0]?.pass ?? [...this.#inFlight, ...this.#queue][0]?.pass ?? pass?.number;
    if (current === undefined) return;
    const handedLater = this.#handedOut.filter((stamp) => stamp.pass > current);
    if (handedLater.length) {
      for (const stamp of handedLater) this.#discardedStamps.add(stamp);
      this.#handedOut = this.#handedOut.filter((stamp) => stamp.pass <= current);
      // A frame is drawn or handed out with the current pass, so one of them is there.
      this.#taken = (this.#handedOut.at(-1) ?? this.#drawn)!.index;
    }
    for (const frame of this.#inFlight) {
      if (frame.pass <= current) continue;
      this.#inFlight.delete(frame);
      frame.release.abort();
    }
    const later = this.#queue.filter((frame) => frame.pass > current);
    if (later.length) {
      this.#queue = this.#queue.filter((frame) => frame.pass <= current);
      for (const frame of later) void this.#drop(frame);
    }
    if (pass && pass.number > current) {
      this.#closeDecoder();
      this.#pass = {
        decoder: this.#newDecoder(),
        number: current,
        sent: this.#sampleCount,
        phase: "done",
      };
    }
  }

  /** Ends playing on the last frame. */
  #finish(): void {
    this.#state = "ended";
    this.#refreshStallTimer();
    this.#changed();
    this.onChange?.();
  }

  /** The sample to start decoding from for frame `index`: the key frame before it, in decoding order and in time. */
  #keyBefore(index: number): number {
    let key = this.#sampleOf[index];
    while (key > 0 && !(this.#keys[key] && this.#timestamps[key] <= this.#timestamps[this.#sampleOf[index]])) key--;
    return key;
  }

  #closeDecoder(): void {
    const pass = this.#pass;
    this.#pass = null;
    if (!pass) return;
    if (pass.decoder.state !== "closed") pass.decoder.close();
  }

  /** Every sample sent and decoded, and no Loop to go on with. */
  #drained(): boolean {
    return this.#pass?.phase === "done" && !(this.#shouldLoop && this.playing);
  }

  /** The error a capture of `ticket` ends with: given up once its generation has ended, the video's failure once the
   *  decoder has failed; null while neither. */
  #ending(ticket: Ticket): Error | null {
    if (ticket.epoch !== this.#epoch) return givenUpError("The frame was given up.");
    return this.#failed;
  }

  /** Fails the video: ends the captures' waits at once and closes the decoder; every capture rejects with the failure
   *  until stop(). */
  #fail(cause: unknown): void {
    if (this.#failed || this.#state === "closed") return;
    this.#failed = Object.assign(new Error("The video stopped responding."), { stage: "video" as const, cause });
    this.#state = "failed";
    clearTimeout(this.#stallTimer);
    this.#captureAbortController.abort();
    this.#closeDecoder();
    this.#changed();
    this.onFrame?.();
  }

  /** Returns a decoder configured for the track, whose frames, failure and dequeue events come as steps and count only
   *  while it is the decoder in hand. */
  #newDecoder(): VideoDecoder {
    const decoder: VideoDecoder = new VideoDecoder({
      output: (frame) => this.#executor.post(() => this.#receive(frame, decoder)),
      error: (error) =>
        this.#executor.post(() => {
          if (decoder === this.#pass?.decoder) this.#fail(error);
        }),
    });
    decoder.addEventListener("dequeue", () =>
      this.#executor.post(() => {
        if (decoder !== this.#pass?.decoder) return;
        this.#refreshStallTimer();
        this.#pump();
      }),
    );
    decoder.configure(this.#config);
    return decoder;
  }

  /** Runs the pump of `decoder` (see #pump()). */
  async #runPump(decoder: VideoDecoder): Promise<void> {
    try {
      for (;;) {
        const sending = this.#executor.step(() => this.#send(decoder));
        if (!sending) return;
        const outcome = await settled(sending.arrival);
        if (!this.#executor.step(() => this.#handleSendResult(sending, outcome))) return;
      }
    } finally {
      this.#executor.step(() => {
        if (this.#pumping === decoder) this.#pumping = null;
      });
    }
  }

  /** Receives a decoded frame of `decoder`, kept when it is the frame sought or comes after the frames kept so far. A
   *  frame after the frame sought shows that the frame sought never comes: the seek settles on this frame, or a step
   *  back goes on to the frame before the one missing. A picture that cannot be taken at once stops the video; one that
   *  fails later stops it only when its frame is taken, so that a frame left behind fails nothing. */
  #receive(frame: VideoFrame, decoder: VideoDecoder): void {
    const index = this.#frameAt.get(frame.timestamp);
    if (decoder !== this.#pass?.decoder || index === undefined || index < (this.#target ?? this.#expected)) {
      frame.close();
      return;
    }
    const target = this.#target;
    if (target !== null && index > target) {
      for (let missed = target; missed < index; missed++) this.#missing.add(missed);
      const back = this.#aim !== null && this.#aimBack ? this.#neighbor(target, -1) : null;
      if (back !== null) {
        frame.close();
        this.#aim = back;
        this.#decodeFrom(back, { playOn: this.#playOn });
        this.onChange?.();
        return;
      }
    }
    let bitmap: Promise<ImageBitmap>;
    try {
      bitmap = this.#picture(frame);
    } catch (error) {
      frame.close();
      this.#fail(error);
      return;
    }
    // Whoever takes the frame reads the failure; a frame left waiting does not report it.
    bitmap.catch(() => {});
    const sought = target !== null;
    if (sought) {
      this.#target = null;
      if (this.#aim !== null) this.#aim = index;
      if (this.#state === "seeking") this.#state = this.#playOn ? "playing" : "paused";
      if (index > target) this.onChange?.();
    }
    this.#expected = index + 1;
    this.#queue.push({ index, bitmap, sought, pass: this.#pass!.number, release: new AbortController() });
    this.#refreshStallTimer();
    this.#changed();
    if (this.playing || sought) this.#offer();
  }

  /** Runs the step of the pump of `decoder` that sends: returns the read of the next sample or the final flush to wait
   *  for, or null when the pump stops (its decoder gone, no room, or nothing more to send). With Loop, while playing, a
   *  pass that is done gives way to the next pass, from the first frame's key frame. */
  #send(decoder: VideoDecoder): Sending | null {
    let pass = this.#pass;
    if (pass?.decoder !== decoder || decoder.state !== "configured") return null;
    if (pass.sent >= this.#sampleCount) {
      if (pass.phase === "sending") {
        pass.phase = "flushing";
        return { pass, at: null, arrival: decoder.flush() };
      }
      if (pass.phase === "flushing" || !this.#shouldLoop || !this.playing) return null;
      pass = this.#pass = { ...pass, number: ++this.#passes, sent: this.#keyBefore(0), phase: "sending" };
      this.#expected = 0;
    }
    if (decoder.decodeQueueSize >= DECODE_AHEAD || (this.#target === null && this.#queue.length >= KEEP)) return null;
    const at = pass.sent;
    return {
      pass,
      at,
      arrival: this.#file.slice(this.#offsets[at], this.#offsets[at] + this.#sizes[at]).arrayBuffer(),
    };
  }

  /** Runs the step of the pump after a read or a flush and returns whether the pump goes on. A read or a flush of a
   *  pass no longer in hand changes nothing; one that failed stops the video; a flush done ends the pass (see
   *  #passDone()); a sample read is sent to the decoder. */
  #handleSendResult({ pass, at }: Sending, outcome: Outcome<unknown>): boolean {
    if (pass !== this.#pass || pass.decoder.state !== "configured") return false;
    if ("error" in outcome) {
      this.#fail(outcome.error);
      return false;
    }
    if (at === null) {
      this.#passDone();
      return true;
    }
    this.#refreshStallTimer();
    try {
      pass.decoder.decode(
        new EncodedVideoChunk({
          type: this.#keys[at] ? "key" : "delta",
          timestamp: this.#timestamps[at],
          data: outcome.value as ArrayBuffer,
        }),
      );
    } catch (error) {
      this.#fail(error);
      return false;
    }
    pass.sent = at + 1;
    return true;
  }

  /** Returns the frame's picture, turned and mirrored as the track's matrix says, and closes the frame. */
  #picture(frame: VideoFrame): Promise<ImageBitmap> {
    const [a, b, c, d] = this.#transform;
    if (a === 1 && d === 1) return createImageBitmap(frame).finally(() => frame.close());
    const { displayWidth: w, displayHeight: h } = frame;
    // The bounds of the frame transformed: a quarter turn swaps its width and height.
    const width = Math.abs(a) * w + Math.abs(c) * h,
      height = Math.abs(b) * w + Math.abs(d) * h;
    try {
      if (this.#transformContext?.canvas.width !== width || this.#transformContext?.canvas.height !== height) {
        this.#transformContext = new OffscreenCanvas(width, height).getContext("2d")!;
      }
      // The frame's center goes to the canvas's center.
      this.#transformContext.setTransform(a, b, c, d, width / 2, height / 2);
      this.#transformContext.drawImage(frame, -w / 2, -h / 2, w, h);
    } finally {
      frame.close();
    }
    return Promise.resolve(this.#transformContext.canvas.transferToImageBitmap());
  }

  /** Ends the pass in hand once its final flush is done. A frame still sought never comes, nor any after it: a step
   *  back goes on to the frame before it, and otherwise the seek settles on the frame last taken. Without Loop, playing
   *  ends once nothing is sought, waits or is on its way. The waits for a frame look again. */
  #passDone(): void {
    this.#pass!.phase = "done";
    const target = this.#target;
    if (target !== null) {
      for (let missed = target; missed < this.frameCount; missed++) this.#missing.add(missed);
      const back = this.#aim !== null && this.#aimBack ? this.#neighbor(target, -1) : null;
      if (back !== null) {
        this.#aim = back;
        this.#decodeFrom(back, { playOn: this.#playOn });
        this.onChange?.();
        return;
      }
      this.#target = this.#aim = null;
      if (this.#state === "seeking") this.#state = this.#playOn ? "playing" : "paused";
      this.onChange?.();
    }
    if (this.playing && this.#atEnd()) this.#finish();
    this.#refreshStallTimer();
    this.#changed();
  }
}

/** A state of a WebCodecsVideoSource (see the class). */
type State = "opening" | "paused" | "seeking" | "playing" | "ended" | "failed" | "closed";

/** The error every capture rejects with once the video has stopped responding. */
type VideoFailure = Error & { stage: "video"; cause: unknown };

/** What the waits of a capture or of the opening belong to: the epoch they began in, and the signal that aborts as soon
 *  as they may have to end. */
interface Ticket {
  epoch: number;
  signal: AbortSignal;
}

/** A decoder and its pass through the samples: the pass's number, the next sample to send, and whether the pass is
 *  sending, flushing after the last sample, or done. A pass after a Loop shares its decoder. */
interface Pass {
  decoder: VideoDecoder;
  number: number;
  sent: number;
  phase: "sending" | "flushing" | "done";
}

/** A wait of the pump: the read of sample `at`, or with `at` null the final flush, of `pass`. */
interface Sending {
  pass: Pass;
  at: number | null;
  arrival: Promise<unknown>;
}

/** A video track read for decoding: the decoder configuration, the transform the track's matrix gives a frame, the
 *  length in seconds; per sample (in decoding order) its place in the file, whether it is a key frame and its
 *  presentation timestamp in microseconds, which the decoder is given and gives back; per frame (in presentation order)
 *  its sample and the time in seconds it is shown from; the frame of each timestamp; and the lens the file states. */
interface TrackTable {
  config: VideoDecoderConfig;
  transform: readonly [number, number, number, number];
  duration: number;
  sampleCount: number;
  offsets: Float64Array;
  sizes: Uint32Array;
  keys: Uint8Array;
  timestamps: Float64Array;
  sampleOf: Int32Array;
  times: Float64Array;
  frameAt: Map<number, number>;
  lens: Lens | null;
}

/** The part of a TrackTable that the edit list decides: per sample its presentation timestamp, per frame its sample and
 *  its time, the frame of each timestamp, and the length. */
type FrameTimeline = Pick<TrackTable, "timestamps" | "sampleOf" | "times" | "frameAt" | "duration">;

/** A decoded frame waiting to be processed: its index, its picture, whether a seek asked for it, the number of the pass
 *  that decoded it, and `release`, which aborts as Loop turned off lets the frame go while a capture holds it. */
interface Decoded {
  index: number;
  bitmap: Promise<ImageBitmap>;
  sought: boolean;
  pass: number;
  release: AbortController;
}

/** Reads the file's first video track as typed arrays; resolves to null when this reader does not handle it, and when
 *  `signal` aborts, which ends the reading. Frames are shown at the times and over the span the file's edit list
 *  states; samples outside it are decoded but not shown. */
async function readTrack(file: Blob, { signal }: { signal?: AbortSignal } = {}): Promise<TrackTable | null> {
  const mp4 = createFile();
  // Set by the parser's callbacks, which control flow analysis does not follow.
  let info = null as Movie | null,
    broken = false;
  mp4.onReady = (ready) => (info = ready);
  mp4.onError = () => (broken = true);
  for (let at = 0; !info && !broken && at < file.size;) {
    const buffer = await file.slice(at, at + HEADER_READ).arrayBuffer();
    // Once `signal` has aborted, the bytes read are not parsed and nothing more is read or probed.
    if (signal?.aborted) return null;
    const next = mp4.appendBuffer(MP4BoxBuffer.fromArrayBuffer(buffer, at));
    // A buffer the parser does not take gives undefined, which compares false.
    at = next! > at ? next! : at + buffer.byteLength;
  }
  const track = info?.tracks.find((t) => t.video);
  // A track found means the summary was read.
  if (!track || info!.isFragmented || !track.nb_samples) return null;
  const trak = mp4.getTrackById(track.id)!;
  const samples = trak.samples,
    sampleCount = samples.length;
  const timeline = frameTimeline(trak.edts?.elst?.entries ?? [], samples, {
    movie: info!.timescale,
    track: track.timescale,
  });
  if (!timeline) return null;
  const offsets = new Float64Array(sampleCount),
    sizes = new Uint32Array(sampleCount),
    keys = new Uint8Array(sampleCount);
  samples.forEach((s, n) => {
    offsets[n] = s.offset;
    sizes[n] = s.size;
    keys[n] = s.is_sync ? 1 : 0;
  });

  const config = {
    codec: track.codec,
    codedWidth: track.video!.width,
    codedHeight: track.video!.height,
    description: description(trak.mdia.minf.stbl.stsd.entries[0]),
  };
  if (!(await VideoDecoder.isConfigSupported(config).catch(() => null))?.supported) return null;
  // The track header's matrix (a, b, u, c, d, v, x, y, w in file order) maps the frame as the canvas transform (a, b,
  // c, d, x, y) does. Its 2-D part is taken as the turn by the multiple of 90° nearest to the angle of (a, b), mirrored
  // when a d − b c is negative.
  const [a, b, , c, d] = track.matrix;
  const quarter = ((Math.round(Math.atan2(b, a) / (Math.PI / 2)) % 4) + 4) % 4;
  const cos = [1, 0, -1, 0][quarter],
    sin = [0, 1, 0, -1][quarter];
  const transform = a * d - b * c < 0 ? ([cos, sin, sin, -cos] as const) : ([cos, sin, -sin, cos] as const);
  return {
    config,
    transform,
    duration: timeline.duration,
    sampleCount,
    offsets,
    sizes,
    keys,
    timestamps: timeline.timestamps,
    sampleOf: timeline.sampleOf,
    times: timeline.times,
    frameAt: timeline.frameAt,
    lens: lensFromMetadata(mp4.moov),
  };
}

/** Maps a track's samples onto its edit list. `edits` is the track's edit list, `samples` gives each sample's
 *  composition time and duration in the track's timescale, and `timescales` gives the movie's timescale (that of the
 *  edits' spans) and the track's. A frame is shown when the time its sample covers meets the edit, from the edit's
 *  start when it begins before it; empty edits before the media edit delay every frame. Returns null for an edit list
 *  this reader does not handle (more than one media edit, or one at a rate other than 1), when two samples shown have
 *  the same timestamp to the microsecond, and when no frame is shown. */
export function frameTimeline(
  edits: readonly EditListEntry[],
  samples: readonly Pick<Sample, "cts" | "duration">[],
  timescales: { movie: number; track: number },
): FrameTimeline | null {
  const media = edits.filter((e) => e.media_time !== -1);
  const unitRate = !media[0] || (media[0].media_rate_integer === 1 && media[0].media_rate_fraction === 0);
  if (media.length > 1 || !unitRate) return null;
  const delay =
    edits.slice(0, edits.findIndex((e) => e.media_time !== -1) >>> 0).reduce((sum, e) => sum + e.segment_duration, 0) /
    timescales.movie;
  const start = media[0]?.media_time ?? 0;
  const end = media[0]?.segment_duration ? delay + media[0].segment_duration / timescales.movie : Infinity;

  const timestamps = new Float64Array(samples.length),
    shown: number[] = [];
  // Where the last frame shown ends: the latest end of a shown sample, within the edit.
  let last = -Infinity;
  samples.forEach((s, n) => {
    const time = (s.cts - start) / timescales.track + delay,
      ends = time + s.duration / timescales.track;
    timestamps[n] = Math.round(time * 1e6);
    // Shown when the time the sample covers meets the edit.
    if (time < end - SAME_TIME && (ends > delay + SAME_TIME || time > delay - SAME_TIME)) {
      shown.push(n);
      last = Math.max(last, Math.min(end, ends));
    }
  });
  shown.sort((a, b) => timestamps[a] - timestamps[b]);
  // Frames in presentation order: their sample, the time they are shown from, and the frame of each timestamp, which
  // stays the one the decoder gives back.
  const sampleOf = Int32Array.from(shown),
    times = Float64Array.from(shown, (n) => Math.max(timestamps[n] / 1e6, delay));
  const frameAt = new Map(shown.map((n, k) => [timestamps[n], k]));
  if (frameAt.size !== shown.length || !shown.length) return null;
  // At least one frame is shown, so where the last one ends is there.
  return { timestamps, sampleOf, times, frameAt, duration: last };
}

/** Resolves after `ms`, or as soon as `signal` aborts (at once when it has aborted already). */
function delay(ms: number, { signal }: { signal: AbortSignal }): Promise<void> {
  return new Promise((resolve) => {
    if (signal.aborted) return resolve();
    const done = () => {
      clearTimeout(timer);
      signal.removeEventListener("abort", done);
      resolve();
    };
    const timer = setTimeout(done, ms);
    signal.addEventListener("abort", done);
  });
}

/** Resolves once `start(wake)` calls `wake`, or as soon as `signal` aborts (at once when it has aborted already). */
function untilWokenOrAborted(start: (wake: () => void) => void, { signal }: { signal: AbortSignal }): Promise<void> {
  return new Promise((resolve) => {
    if (signal.aborted) return resolve();
    const wake = () => {
      signal.removeEventListener("abort", wake);
      resolve();
    };
    signal.addEventListener("abort", wake);
    start(wake);
  });
}

/** Returns the codec configuration record of a sample entry, as WebCodecs takes it. */
function description(entry: SampleEntry): Uint8Array | undefined {
  const box = entry.avcC ?? entry.hvcC ?? entry.av1C;
  if (!box) return undefined;
  const stream = new DataStream(undefined, 0, Endianness.BIG_ENDIAN);
  box.write(stream);
  return new Uint8Array(stream.buffer, 8);
}

/** The lens the file's QuickTime metadata (in moov or in its udta) states, or null. */
function lensFromMetadata(moov: MoovBox | undefined): Lens | null {
  for (const meta of [moov?.meta, moov?.udta?.meta]) {
    const keys = meta?.keys?.keys,
      list = meta?.ilst?.list;
    if (!keys || !list) continue;
    const index = Object.keys(keys).find((k) => String(keys[k]).endsWith(FOCAL_35MM_KEY));
    const focalLength35mm = index === undefined ? NaN : itemNumber(list[index]);
    if (focalLength35mm > 0 && Number.isFinite(focalLength35mm)) return { focalLength35mm };
  }
  return null;
}

/** The number held by a metadata item: text, or a big-endian integer or float by its type; NaN for a key with no
 *  item. */
function itemNumber(item: DataBox): number {
  if (typeof item?.value === "number") return item.value;
  if (item?.valueType === 1) return Number(item.value);
  const raw = item?.raw instanceof Uint8Array ? item.raw : null;
  if (!raw) return NaN;
  const view = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
  const size = raw.byteLength;
  if (item.valueType === 23 && size === 4) return view.getFloat32(0);
  if (item.valueType === 24 && size === 8) return view.getFloat64(0);
  if ((item.valueType === 21 || item.valueType === 22) && [1, 2, 4].includes(size)) {
    const signed = item.valueType === 21;
    return size === 1
      ? signed
        ? view.getInt8(0)
        : view.getUint8(0)
      : size === 2
        ? signed
          ? view.getInt16(0)
          : view.getUint16(0)
        : signed
          ? view.getInt32(0)
          : view.getUint32(0);
  }
  return NaN;
}
