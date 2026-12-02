// flexgaze/browser: downloaded files kept in the browser's Cache Storage, as a store to hand over (`new
// CacheStorageFileStore(name)`) or as a spec FlexGaze creates the store from wherever it runs
// (`CacheStorageFileStore.spec(name)`). For a directory in Node.js, see `DirectoryFileStore` in `flexgaze/node`.

export { CacheStorageFileStore } from "./cache-storage-file-store.js";
export type { FileStoreSpec } from "../contracts/services.js";
export type { FileStore } from "../contracts/types.js";
