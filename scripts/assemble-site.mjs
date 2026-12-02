// Gathers the site into _site/: the page's static files named in SITE_FILES, the JavaScript tsc
// compiled into build/site/ at the same paths as its TypeScript sources (npm run build empties
// build/site/ before compiling, so no script of a removed source is left there), and the flexgaze package's
// built files at vendor/flexgaze/, where the import map in index.html points. It depends on no package.
// Only what is listed is copied, so other directories of the page (tooling, tests) never reach the
// site. Afterwards it checks that every script index.html loads and every import map target exists,
// and that each served package's license text is there.
//
// Run tsc -p . first, which fills build/site/, and install flexgaze (or link a built working tree),
// which fills node_modules/flexgaze/dist.
//
//   node scripts/assemble-site.mjs           assemble
//   node scripts/assemble-site.mjs --clean   remove _site/ and build/

import { cpSync, existsSync, mkdirSync, readFileSync, readdirSync, rmSync, statSync } from "node:fs";
import { dirname, join, relative, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const page = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const site = join(page, "_site");
const compiled = join(page, "build", "site");
const flexgaze = join(page, "node_modules", "flexgaze", "dist");

// The page's static files and directories, copied as they are.
const SITE_FILES = [
  "index.html",
  "style.css",
  ".nojekyll",
  "assets/icons",
  "assets/images",
  "demo/demo.css",
  "demo/vendor",
];

// The full license text of every package the site serves, beside its files: ONNX Runtime Web (MIT,
// with the notices of the projects built into it), mp4box.js (BSD-3-Clause) and flexgaze.
const LICENSES = [
  "demo/vendor/onnxruntime-web.LICENSE.txt",
  "demo/vendor/onnxruntime-web.ThirdPartyNotices.txt",
  "demo/vendor/mp4box/LICENSE",
  "vendor/flexgaze/LICENSE",
];

rmSync(site, { recursive: true, force: true });
if (process.argv.includes("--clean")) {
  rmSync(join(page, "build"), { recursive: true, force: true });
  process.exit(0);
}

for (const name of SITE_FILES) {
  const from = join(page, ...name.split("/"));
  if (!existsSync(from)) throw new Error(`${name} is missing`);
  if (statSync(from).isDirectory())
    for (const rel of files(from)) copy(join(from, rel), join(site, ...name.split("/"), rel));
  else copy(from, join(site, ...name.split("/")));
}

// Compiled page scripts, at the paths of their sources.
if (!existsSync(compiled)) throw new Error("build/site/ is missing");
for (const rel of files(compiled)) {
  if (rel.endsWith(".js") || rel.endsWith(".js.map")) copy(join(compiled, rel), join(site, rel));
}

// The flexgaze package.
if (!existsSync(flexgaze)) throw new Error("node_modules/flexgaze/dist is missing");
for (const rel of files(flexgaze)) {
  if (rel.endsWith(".js") || rel.endsWith(".js.map")) copy(join(flexgaze, rel), join(site, "vendor", "flexgaze", rel));
}
copy(join(flexgaze, "..", "LICENSE"), join(site, "vendor", "flexgaze", "LICENSE"));

// Every script index.html loads and every import map target must exist.
const html = readFileSync(join(site, "index.html"), "utf8");
const wanted = [...html.matchAll(/<script[^>]*\bsrc="([^"]+)"/g)].map((m) => m[1]);
const map = html.match(/<script type="importmap">([\s\S]*?)<\/script>/);
if (map) wanted.push(...Object.values(JSON.parse(map[1]).imports));
const missing = wanted
  .filter((url) => !/^[a-z]+:/i.test(url))
  .filter((url) => {
    const path = join(site, ...url.replace(/^\.\//, "").split("/"));
    return !existsSync(path) || !statSync(path).isFile();
  });
if (missing.length) throw new Error(`index.html refers to files _site/ lacks: ${missing.join(", ")}`);

// Every served package's license text must be there.
const unlicensed = LICENSES.filter((name) => !existsSync(join(site, ...name.split("/"))));
if (unlicensed.length) throw new Error(`_site/ lacks the license texts ${unlicensed.join(", ")}`);
console.log(`_site/: ${files(site).length} files`);

/** Every file under `root`, as paths relative to it. */
function files(root) {
  const found = [];
  const walk = (directory) => {
    for (const entry of readdirSync(directory, { withFileTypes: true })) {
      const path = join(directory, entry.name);
      if (entry.isDirectory()) walk(path);
      else if (entry.isFile()) found.push(relative(root, path));
    }
  };
  walk(root);
  return found;
}

/** Copy the file `from` to `to`, making the directories it goes in. */
function copy(from, to) {
  mkdirSync(dirname(to), { recursive: true });
  cpSync(from, to);
}
