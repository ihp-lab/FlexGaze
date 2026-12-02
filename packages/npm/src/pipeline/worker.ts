// The pipeline's worker script, run as two module workers that make a two-stage pipeline: the "detect" stage reads
// pixels and finds heads, the "gaze" stage runs the FlexGaze model (`DetectStage`, `GazeStage`). This script owns what
// comes before a stage exists: it says "alive" once it has run, holds the Web Lock the caller's thread names and
// answers "held" or "unlocked", and makes the stage of its role when told to load, handing it every message after that.
// A message that cannot be read, on either port, or one that comes out of order, is reported as "fatal".
//
// The lock: without Web Locks, or when the request rejects before the lock is held or throws, the answer is "unlocked".
// Once held, the lock is kept until the worker ends, so the caller's thread, which waits for the same lock, is granted
// it only when the worker is gone.

import { DetectStage } from "./detect-stage.js";
import { GazeStage } from "./gaze-stage.js";
import type { FromWorker, ToWorker } from "./protocol.js";

/** The parts of a dedicated worker's global scope this script uses. */
interface WorkerScope {
  postMessage(message: FromWorker, options?: StructuredSerializeOptions): void;
  onmessage: ((event: MessageEvent<ToWorker>) => void) | null;
  onmessageerror: ((event: MessageEvent) => void) | null;
}

/** What a message that cannot be read is reported as. */
const UNREADABLE = "A message between the pipeline's threads could not be read.";

/** The worker's side of the handshake, and the stage it runs once loaded. */
class PipelineWorker {
  readonly #scope: WorkerScope;
  /** The stage of this worker's role, once told to load. */
  #stage: DetectStage | GazeStage | null = null;

  constructor(scope: WorkerScope) {
    this.#scope = scope;
  }

  /** Takes the caller's thread's messages, and says "alive". */
  listen(): void {
    this.#scope.onmessage = ({ data, ports }) => this.#receive(data, ports);
    this.#scope.onmessageerror = () => this.#post({ type: "fatal", message: UNREADABLE });
    this.#post({ type: "alive" });
  }

  #receive(message: ToWorker, ports: readonly MessagePort[]): void {
    const stage = this.#stage;
    if (message.type === "hold") {
      if (stage === null) this.#hold(message.name);
      else this.#outOfOrder(message.type);
    } else if (message.type === "load") {
      const port = ports[0];
      if (stage !== null || port === undefined) {
        this.#outOfOrder(message.type);
        return;
      }
      port.onmessageerror = () => this.#post({ type: "fatal", message: UNREADABLE });
      const link = { post: (sent: FromWorker, transfer?: Transferable[]) => this.#post(sent, transfer), port };
      this.#stage = message.role === "detect" ? new DetectStage(link, message) : new GazeStage(link, message);
      this.#stage.start();
    } else if (stage !== null) {
      stage.receive(message);
    } else if (message.type === "release") {
      this.#post({ type: "closed" });
    } else {
      if (message.type === "frame" && message.image.kind === "bitmap") message.image.bitmap.close();
      this.#outOfOrder(message.type);
    }
  }

  /** Holds the Web Lock `name` until this worker ends, answering "held" once held or "unlocked". */
  #hold(name: string): void {
    const locks = typeof navigator === "undefined" ? undefined : (navigator as { locks?: LockManager }).locks;
    let holding = false;
    try {
      if (!locks) throw new Error("no Web Locks");
      locks
        .request(name, () => {
          holding = true;
          this.#post({ type: "held" });
          return new Promise<never>(() => {});
        })
        .catch(() => {
          if (!holding) this.#post({ type: "unlocked" });
        });
    } catch {
      this.#post({ type: "unlocked" });
    }
  }

  #outOfOrder(type: ToWorker["type"]): void {
    this.#post({ type: "fatal", message: `A pipeline worker was sent "${type}" out of order.` });
  }

  #post(message: FromWorker, transfer: Transferable[] = []): void {
    this.#scope.postMessage(message, { transfer });
  }
}

new PipelineWorker(globalThis as unknown as WorkerScope).listen();
