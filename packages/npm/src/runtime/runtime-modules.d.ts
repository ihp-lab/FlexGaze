// The ONNX Runtime packages FlexGaze imports itself when the caller gives no runtime, declared for this package's own
// build only. They are optional peer dependencies, and what they export is checked by its shape when imported; no
// declaration file the package ships refers to these.

declare module "onnxruntime-web/webgpu";
declare module "onnxruntime-web/wasm";
declare module "onnxruntime-node";
