// Links node_modules/flexgaze to a working tree of the flexgaze package, for developing the page
// against an unpublished build of the package. It leaves package.json and package-lock.json alone.
// The package directory is given as the only argument; a relative one is taken from the current
// directory (under npm run, the page). Without it the script stops with a usage line and changes
// nothing. `--remove` deletes the link and takes no directory.
//
// Only a link is ever removed: a junction or symbolic link, whatever it points to. A real directory
// at node_modules/flexgaze is an installed copy of the package; it is left as it is, and the script
// stops and says so. When linking, the target is resolved to its real path first, through any links
// on the way (node_modules/flexgaze itself included), and checked there (a package.json naming
// flexgaze), so a bad target leaves the current link in place; the link made points to that real
// path. A link that already points there is left as it is.
//
// To link the working tree in place of an installed copy, remove the copy yourself first
// (npm uninstall flexgaze). A target without dist is linked with a warning; npm run build there
// builds its dist.
//
//   node scripts/link-local-flexgaze.mjs <package directory>   link    (npm run link:local -- <package directory>)
//   node scripts/link-local-flexgaze.mjs --remove              unlink  (npm run unlink:local)

import { existsSync, lstatSync, mkdirSync, readFileSync, realpathSync, symlinkSync, unlinkSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const page = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const link = join(page, "node_modules", "flexgaze");
const args = process.argv.slice(2);
const removing = args.length === 1 && args[0] === "--remove";
const given = args.length === 1 && !args[0].startsWith("--") ? args[0] : null;
const target = given === null ? null : resolve(given);

const state = linkState();
if (!removing && target === null) {
  refuse("usage: link-local-flexgaze.mjs <package directory>, or --remove; nothing was changed");
}
if (state === "other") {
  refuse(`${link} is not a link but a real directory (an installed copy of flexgaze); it was left as it is.`);
}

if (removing) {
  if (state === "link") removeLink();
  console.log(state === "link" ? `removed ${link}` : `no link at ${link}`);
} else {
  const real = realTarget();
  const manifestPath = join(real, "package.json");
  if (!existsSync(manifestPath))
    refuse(`no package at ${real}: it has no package.json; the current link was left as it is`);
  let name;
  try {
    name = JSON.parse(readFileSync(manifestPath, "utf8")).name;
  } catch (error) {
    refuse(`${manifestPath} could not be read (${error.message}); the current link was left as it is`);
  }
  if (name !== "flexgaze")
    refuse(`${real} holds the package ${JSON.stringify(name)}, not flexgaze; the current link was left as it is`);
  if (!existsSync(join(real, "dist"))) console.warn(`${real} has no dist yet`);
  if (state === "link" && linkedTo() === real) {
    console.log(`${link} -> ${real} already`);
  } else {
    if (state === "link") removeLink();
    mkdirSync(dirname(link), { recursive: true });
    symlinkSync(real, link, process.platform === "win32" ? "junction" : "dir");
    console.log(`${link} -> ${real}`);
  }
}

/** What is at `link`: "none", "link" (a junction or symbolic link, which lstat reports as a symbolic
 *  link on every platform), or "other" (a real directory or file). */
function linkState() {
  let stats;
  try {
    stats = lstatSync(link);
  } catch (error) {
    if (error.code === "ENOENT") return "none";
    throw error;
  }
  return stats.isSymbolicLink() ? "link" : "other";
}

/** Stop with a message, leaving everything as it is. */
function refuse(message) {
  console.error(message);
  process.exit(1);
}

/** Remove the link at `link` (a Windows junction too). Unlinking never touches what it points to, and
 *  fails rather than empties a real directory. */
function removeLink() {
  unlinkSync(link);
}

/** The real path of the target, every link on the way resolved; stops, leaving everything as it is,
 *  when there is nothing there. */
function realTarget() {
  try {
    return realpathSync(target);
  } catch (error) {
    if (error.code === "ENOENT")
      refuse(`no package at ${target}: nothing is there; the current link was left as it is`);
    throw error;
  }
}

/** The real path `link` points to, or null when it points nowhere. */
function linkedTo() {
  try {
    return realpathSync(link);
  } catch {
    return null;
  }
}
