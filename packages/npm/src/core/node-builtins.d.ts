// The few Node.js built-ins `DirectoryFileStore` and the reading of `file:` URLs use, declared for this package's own
// build only. The package takes no dependency on Node.js type packages, and no declaration file it ships refers to
// these.

declare module "node:fs/promises" {
  export interface FileHandle {
    read(buffer: Uint8Array, offset: number, length: number, position: number | null): Promise<{ bytesRead: number }>;
    stat(): Promise<{ size: number; isFile(): boolean }>;
    writeFile(data: Uint8Array): Promise<void>;
    close(): Promise<void>;
  }
  export function mkdir(path: string, options: { recursive: true }): Promise<string | undefined>;
  export function open(path: string, flags: "r" | "wx"): Promise<FileHandle>;
  export function readFile(path: string): Promise<Uint8Array>;
  export function readdir(path: string): Promise<string[]>;
  export function rename(from: string, to: string): Promise<void>;
  export function rm(path: string, options: { force: true }): Promise<void>;
  export function stat(path: string): Promise<{ size: number; isFile(): boolean }>;
}

declare module "node:path" {
  export function join(...parts: string[]): string;
  export function resolve(...parts: string[]): string;
}

declare module "node:process" {
  export const pid: number;
}

declare module "node:url" {
  export function fileURLToPath(url: string): string;
}
