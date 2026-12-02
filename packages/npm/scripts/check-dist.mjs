// Checks the build before packing; it depends on no package. Run after a clean build:
//
//   node scripts/check-dist.mjs
//
// How projects that install the package compile its declarations is checked next, by scripts/check-consumer-types.mjs.
//
// 1. Every file the "exports" map of package.json points to exists, and lies under a path the "files" list publishes
//    (package.json is always published).
// 2. Every module the published entries reach exists and is published. A module is reached through a relative static
//    import or re-export, a dynamic import of a string literal, a `new URL("<literal>", import.meta.url)` (how the
//    pipeline starts its worker), or the type declarations' imports. Modules the package loads by URL at run time must
//    be among them: REQUIRED below lists them. A module the package keeps to itself (INTERNAL below) is no export
//    target, and no declaration the entries reach names it.
// 3. No emitted .js file that runs anything is left unreached by both graphs (a stale or dead module would be
//    published). A module of types only emits an empty file, which nothing needs to reach.
// 4. No emitted .js file holds a down-leveling helper or a class alias (FORBIDDEN below). This text scan catches the
//    helper code described under "What the compiler must not emit".
// 5. Every emitted .js file that runs anything is imported as an ES module in a worker thread of its own, and must
//    evaluate without throwing. The pipeline's worker entry runs its top level there against a stand-in `postMessage`
//    and must announce itself ("alive"). This catches what a text scan cannot: a module that fails while it loads, for
//    any reason.
//
// What the compiler must not emit
//
// The package is compiled by tsc alone, with no bundler, and published as the compiler writes it, so the source is
// written so that tsc emits it as written. tsc adds helper code in these cases, and each breaks the package:
//
// - A class alias. When a class names itself inside one of its own `#` members (a private method, or a private field's
//   initializer), tsc rewrites those references to an alias, at the ES2024 target too: it declares `var _a` and assigns
//   `_a = TheClass` after the class body. A `static {}` block runs before that assignment, so a static block that
//   reaches such a member reads undefined and throws while the module loads. The source therefore keeps `#` members
//   from naming their own class: they read module constants rather than the class's static copies of them, and call
//   module functions rather than the class's static methods.
// - Private-member helpers (`__classPrivateFieldGet` and its kin), emitted for a target below ES2022. The target is
//   ES2024, which has `#` members natively.
// - `using` helpers (`__addDisposableResource`, `__disposeResources`). They throw where the runtime has no
//   `Symbol.dispose` or `Symbol.asyncDispose`, as some browsers do, so the package never uses `using`; it defines
//   `[Symbol.dispose]` and `[Symbol.asyncDispose]` only where the runtime has them.
// - Decorator helpers (`__esDecorate`, `__runInitializers`, `__decorate`); the package uses no decorators.
// - Other down-leveling helpers (`__awaiter`, `__generator`, `__extends`, `__assign`, `__spreadArray` and the like),
//   which mean the target fell below the syntax the source uses.

import { readFileSync, readdirSync, statSync } from "node:fs";
import { dirname, join, relative, resolve, sep } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { Worker } from "node:worker_threads";

/** Modules the package loads at run time by URL or as plugins, which a reader of the exports map would not see. Each
 *  must be reached and published. */
const REQUIRED = [
  "dist/browser/cache-storage-file-store.js",
  "dist/detection/deim-detector.js",
  "dist/pipeline/worker.js",
  "dist/tracking/index.js",
  "dist/tracking/greedy-head-tracker.js",
  "dist/tracking/gaussian-gaze-smoother.js",
  "dist/tracking/head-numbering.js",
];

/** Modules the package keeps to itself: never an export target, and named by no declaration a published entry reaches,
 *  so no public type leads to them. */
const INTERNAL = ["dist/loading/builtin-instances.js"];

/** The pipeline's worker entry, which announces itself when its top level runs. */
const WORKER_ENTRY = "dist/pipeline/worker.js";

/** Text that only down-leveled output holds. */
const FORBIDDEN = [
  [/\bvar _[a-z]\d*\b/, "a class alias declared by the compiler (var _a)"],
  [/(^|[^\w$.])_[a-z]\d*\s*=(?!=)/m, "a class alias assigned by the compiler (_a = …)"],
  [/\b__classPrivateField(Get|Set|In)\b/, "a private-member helper (__classPrivateField…)"],
  [/\b__(addDisposableResource|disposeResources)\b/, "a `using` helper (__addDisposableResource)"],
  [
    /\b__(esDecorate|runInitializers|decorate|decorateClass|param|metadata)\b/,
    "a decorator helper (__esDecorate, __runInitializers)",
  ],
  [
    /\b__(awaiter|generator|asyncGenerator|asyncValues|await|extends|assign|rest|spread(Array)?|read|values|setFunctionName|propKey|importStar|importDefault|createBinding|exportStar)\b/,
    "a down-levelling helper",
  ],
];

const root = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const manifest = JSON.parse(readFileSync(join(root, "package.json"), "utf8"));
const problems = [];

// 1. The exports map.
const found = targets(manifest.exports, "exports");
if (!found.length) throw new Error("package.json has no exports targets");
const starts = [];
for (const [path, target] of found) {
  if (!target.startsWith("./")) problems.push(`${path}: ${target} is not a relative path starting with ./`);
  else if (!isFile(join(root, ...target.slice(2).split("/")))) problems.push(`${path}: ${target} does not exist`);
  else if (!published(target.slice(2))) problems.push(`${path}: ${target} is not under any entry of "files"`);
  else if (target !== "./package.json") starts.push(join(root, ...target.slice(2).split("/")));
}

// 2. The module graph the entries reach.
const reached = new Set();
const pending = [...starts];
while (pending.length) {
  const file = pending.pop();
  if (reached.has(file)) continue;
  reached.add(file);
  for (const target of references(file)) {
    if (!isFile(target)) problems.push(`${fromRoot(file)} refers to ${fromRoot(target)}, which does not exist`);
    else if (!published(fromRoot(target)))
      problems.push(`${fromRoot(file)} refers to ${fromRoot(target)}, which is not published`);
    else pending.push(target);
  }
}
for (const required of REQUIRED) {
  if (!reached.has(join(root, ...required.split("/"))))
    problems.push(`${required} is not reached from the exports map`);
}
for (const internal of INTERNAL) {
  if (found.some(([, target]) => target === `./${internal}`)) problems.push(`${internal} is an export target`);
  if (reached.has(join(root, ...internal.replace(/\.js$/, ".d.ts").split("/"))))
    problems.push(`${internal} is named by a declaration a published entry reaches`);
}

// 3 and 4. Every emitted module, by its text.
const emitted = walk(join(root, "dist")).filter((path) => path.endsWith(".js"));
const running = [];
for (const file of emitted) {
  const name = fromRoot(file);
  const text = readFileSync(file, "utf8");
  if (!typeOnly(text)) running.push(file);
  if (!reached.has(file) && !reached.has(file.replace(/\.js$/, ".d.ts")) && !typeOnly(text))
    problems.push(`${name} is reached by no entry`);
  for (const [pattern, what] of FORBIDDEN) {
    const match = pattern.exec(text);
    if (match) {
      const line = text.slice(0, match.index).split("\n").length;
      problems.push(`${name}:${line} holds ${what}: ${JSON.stringify(match[0].trim())}`);
    }
  }
}

// 5. Every module that runs anything, evaluated.
for (const file of running) {
  const outcome = await evaluate(file);
  const name = fromRoot(file);
  if (outcome.error !== null) problems.push(`${name} throws while it loads: ${outcome.error}`);
  else if (name === WORKER_ENTRY && !outcome.posted.includes("alive"))
    problems.push(`${name} loads without announcing itself ("alive")`);
}

if (problems.length) {
  console.error(problems.join("\n"));
  process.exit(1);
}
console.log(
  `dist: ${found.length} export targets present; ${reached.size} modules reached; ${emitted.length} emitted modules free of down-levelling helpers; ${running.length} evaluated as ES modules`,
);

/** Returns every string target under an exports entry, with the condition path that leads to it. */
function targets(entry, path) {
  if (typeof entry === "string") return [[path, entry]];
  if (Array.isArray(entry)) return entry.flatMap((item, n) => targets(item, `${path}[${n}]`));
  if (entry && typeof entry === "object")
    return Object.entries(entry).flatMap(([key, value]) => targets(value, `${path} > ${key}`));
  return [];
}

function isFile(path) {
  try {
    return statSync(path).isFile();
  } catch {
    return false;
  }
}

/** Returns whether a path relative to the package root is published by the "files" list. */
function published(relativePath) {
  if (relativePath === "package.json") return true;
  return (manifest.files ?? []).some((name) => {
    const prefix = name.replace(/^\.\//, "").replace(/\/$/, "");
    return relativePath === prefix || relativePath.startsWith(`${prefix}/`);
  });
}

/** Returns the relative module specifiers a file names, each resolved against the file. A declaration file's ".js"
 *  specifiers resolve to the matching ".d.ts". */
function references(file) {
  const text = readFileSync(file, "utf8");
  const declaration = file.endsWith(".d.ts");
  const found = [];
  const patterns = [
    /\b(?:import|export)\s[^"'`;]*?\bfrom\s*["'](\.{1,2}\/[^"']+)["']/g,
    /\bimport\s*["'](\.{1,2}\/[^"']+)["']/g,
    /\bimport\s*\(\s*["'](\.{1,2}\/[^"']+)["']\s*\)/g,
    /\bnew\s+URL\s*\(\s*["'](\.{1,2}\/[^"']+)["']\s*,\s*import\.meta\.url\s*\)/g,
  ];
  for (const pattern of patterns) {
    for (const match of text.matchAll(pattern)) {
      let target = resolve(dirname(file), match[1]);
      if (declaration) target = target.replace(/\.js$/, ".d.ts");
      found.push(target);
    }
  }
  return found;
}

/** Returns a path relative to the package root, with forward slashes. */
function fromRoot(path) {
  return relative(root, path).split(sep).join("/");
}

/** Returns every file below a directory. */
function walk(directory) {
  return readdirSync(directory, { withFileTypes: true }).flatMap((entry) => {
    const path = join(directory, entry.name);
    return entry.isDirectory() ? walk(path) : [path];
  });
}

/** Returns whether an emitted module holds nothing that runs: the output of a module of types only, which other modules
 *  import as types and so never load. */
function typeOnly(text) {
  const code = text
    .replace(/\/\*[\s\S]*?\*\//g, "")
    .replace(/^\s*\/\/.*$/gm, "")
    .replace(/\bexport\s*\{\s*\};?/g, "")
    .trim();
  return code === "";
}

/** Imports `file` as an ES module in a worker thread of its own, whose `postMessage` records the type of each message
 *  posted, and resolves with the error it throws while loading (or null) and the types posted. */
function evaluate(file) {
  const code = `
    import { parentPort, workerData } from "node:worker_threads";
    const posted = [];
    globalThis.postMessage = (message) => { posted.push(message?.type ?? null); };
    try {
      await import(workerData.url);
      parentPort.postMessage({ error: null, posted });
    } catch (error) {
      const where = String(error?.stack ?? "").split("\\n").find((line) => line.includes("file:"))?.trim();
      parentPort.postMessage({ error: String(error) + (where ? " (" + where + ")" : ""), posted });
    }
  `;
  const worker = new Worker(new URL(`data:text/javascript,${encodeURIComponent(code)}`), {
    workerData: { url: pathToFileURL(file).href },
  });
  return new Promise((resolve) => {
    worker.once("message", (outcome) => {
      worker.terminate();
      resolve(outcome);
    });
    worker.once("error", (error) => resolve({ error: String(error?.stack ?? error), posted: [] }));
    worker.once("exit", (code) =>
      resolve({ error: `the worker thread exited with code ${code} before answering`, posted: [] }),
    );
  });
}
