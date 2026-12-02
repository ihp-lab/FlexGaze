// The backend check a load runs when the caller asks for it (`verifyBackends`): before the detector starts on a
// backend, a one-node model runs on that very backend and its result is compared with the exact one. The node is a
// MatMul whose second operand is a vector, the 2 x 3 matrix [[1, 2, 3], [4, 5, 6]] times the weights [1, 10, 100] (an
// initializer), exactly [321, 654] in float32; some execution providers compute such a product wrongly without any
// error, and a model with such a node then gives wrong results. The output's values are compared as they are, each
// strictly equal to its number, so an output of another type, or one off by any amount, fails the check. The check
// shows what the session computed, not which execution provider computed it.
//
// The model's bytes are written here in ONNX's protobuf encoding, so nothing is downloaded or shipped for it. The
// check's session starts under the load's signal and is released before the check settles, unless the signal has
// aborted by then or aborts while it is released: the load then releases it, or waits for its release, side by side
// with everything else it holds.

import { callRuntime, callRuntimeSync, messageOf } from "../errors/error-classification.js";
import type { BackendSessionOptions, OrtNamespace, OrtSession } from "./ort.js";
import {
  awaitReleaseUnlessAborted,
  disposeOutputs,
  releaseAfterAbort,
  releaseSession,
  startSession,
} from "./sessions.js";

/** The matrix the check multiplies, row by row, its shape, and the exact product. */
const MATRIX = [1, 2, 3, 4, 5, 6] as const;
const MATRIX_SHAPE = [2, 3] as const;
const WEIGHTS = [1, 10, 100] as const;
const PRODUCT = [321, 654] as const;

/** Runs the backend check on the backend `sessionOptions` names. Resolves once the product is right and the check's
 *  session is released; rejects with an Error saying the check failed when the product is wrong, with a SelfCheckError
 *  whose cause is what starting or running the session failed with, or with the signal's reason; the run's output is
 *  not read once the signal has aborted. */
export async function checkBackend(
  ort: OrtNamespace,
  sessionOptions: BackendSessionOptions,
  options: { signal: AbortSignal },
): Promise<void> {
  const { signal } = options;
  const provider = sessionOptions.executionProviders[0];
  const name = typeof provider === "string" ? provider : provider.name;
  const couldNotRun = (error: unknown): unknown => {
    if (signal.aborted) return signal.reason;
    return new SelfCheckError(`the backend self-check could not run on "${name}": ${messageOf(error)}`, {
      cause: error,
    });
  };
  let session: OrtSession;
  try {
    session = await startSession(ort, checkModelBytes(), { sessionOptions, signal });
  } catch (error) {
    throw couldNotRun(error);
  }
  let product: ArrayLike<unknown> | null;
  try {
    signal.throwIfAborted();
    const feeds = {
      a: callRuntimeSync(() => new ort.Tensor("float32", Float32Array.from(MATRIX), MATRIX_SHAPE)),
    };
    const outputs = await callRuntime(() => session.run(feeds));
    try {
      signal.throwIfAborted();
      product = outputValues(outputs.y?.data);
    } finally {
      disposeOutputs(outputs);
    }
  } catch (error) {
    throw couldNotRun(error);
  } finally {
    if (signal.aborted) await releaseAfterAbort(() => releaseSession(session), { signal });
    else await awaitReleaseUnlessAborted(releaseSession(session), { signal });
  }
  signal.throwIfAborted();
  if (!isExactProduct(product)) {
    throw new Error(
      `the backend self-check failed on "${name}": a MatMul of [[1, 2, 3], [4, 5, 6]] by the vector [1, 10, 100] gave ${describeOutput(product)}, not [321, 654]`,
    );
  }
}

/** Returns what the backend check could not run for, when `error` is a SelfCheckError; otherwise null. */
export function selfCheckFailure(error: unknown): { cause: unknown } | null {
  return error instanceof SelfCheckError ? { cause: error.cause } : null;
}

/** A backend check that could not run on a backend: its session failed to start or to run. The failure is its cause,
 *  and its message is part of the message. */
class SelfCheckError extends Error {}

/** Returns the check's model: one MatMul of the input "a" (float32, 2 x 3) by the initializer "b" (float32, [1, 10,
 *  100]) into the output "y" (float32, 2), ONNX IR version 8, opset 17. */
function checkModelBytes(): Uint8Array {
  const tensorType = (dims: readonly number[]): Uint8Array =>
    // TypeProto { tensor_type: { elem_type: FLOAT, shape: { dim: [{ dim_value }] } } }
    field(1, [
      ...varintField(1, 1),
      ...field(
        2,
        dims.flatMap((dim) => [...field(1, varintField(1, dim))]),
      ),
    ]);
  const valueInfo = (name: string, dims: readonly number[]): number[] => [
    ...field(1, text(name)),
    ...field(2, tensorType(dims)),
  ];
  // raw_data holds the floats little-endian, whatever the platform.
  const weights = new Uint8Array(4 * WEIGHTS.length);
  const view = new DataView(weights.buffer);
  WEIGHTS.forEach((weight, n) => view.setFloat32(4 * n, weight, true));
  const graph = [
    // NodeProto { input: ["a", "b"], output: ["y"], op_type: "MatMul" }
    ...field(1, [...field(1, text("a")), ...field(1, text("b")), ...field(2, text("y")), ...field(4, text("MatMul"))]),
    ...field(2, text("flexgaze-backend-check")),
    // TensorProto { dims: [3], data_type: FLOAT, name: "b", raw_data }
    ...field(5, [
      ...varintField(1, WEIGHTS.length),
      ...varintField(2, 1),
      ...field(8, text("b")),
      ...field(9, weights),
    ]),
    ...field(11, valueInfo("a", MATRIX_SHAPE)),
    ...field(12, valueInfo("y", [PRODUCT.length])),
  ];
  // ModelProto { ir_version: 8, graph, opset_import: [{ domain: "", version: 17 }] }
  return Uint8Array.from([
    ...varintField(1, 8),
    ...field(7, graph),
    ...field(8, [...field(1, []), ...varintField(2, 17)]),
  ]);
}

/** Returns the values of the check's output as they are: its `data` when that is a typed array or an array, otherwise
 *  null. */
function outputValues(data: unknown): ArrayLike<unknown> | null {
  return (ArrayBuffer.isView(data) && !(data instanceof DataView)) || Array.isArray(data)
    ? (data as unknown as ArrayLike<unknown>)
    : null;
}

/** Returns whether the output's values are exactly the product, each strictly equal to its number. */
function isExactProduct(values: ArrayLike<unknown> | null): boolean {
  return values !== null && values.length === PRODUCT.length && PRODUCT.every((value, n) => values[n] === value);
}

/** Returns the output's values for a message, each as `String` writes it (a bigint with its "n"). */
function describeOutput(values: ArrayLike<unknown> | null): string {
  if (values === null) return "no array of values";
  return `[${Array.from(values, (value) => (typeof value === "bigint" ? `${value}n` : String(value))).join(", ")}]`;
}

/** Returns a protobuf field of wire type 2 (length-delimited) holding `bytes`. */
function field(number: number, bytes: ArrayLike<number>): Uint8Array {
  return Uint8Array.from([...varint((number << 3) | 2), ...varint(bytes.length), ...Array.from(bytes)]);
}

/** Returns a protobuf field of wire type 0 (varint) holding `value`. */
function varintField(number: number, value: number): number[] {
  return [...varint(number << 3), ...varint(value)];
}

/** Returns the UTF-8 bytes of `value`. */
function text(value: string): Uint8Array {
  return new TextEncoder().encode(value);
}

/** Returns a non-negative integer in protobuf's base-128 varint encoding. */
function varint(value: number): number[] {
  const bytes: number[] = [];
  let rest = value;
  while (rest >= 0x80) {
    bytes.push((rest & 0x7f) | 0x80);
    rest = Math.floor(rest / 0x80);
  }
  bytes.push(rest);
  return bytes;
}
