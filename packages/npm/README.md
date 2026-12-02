# flexgaze

3D gaze estimation in browsers and Node.js, on ONNX Runtime. Given an image and its camera intrinsics, it returns each
head's gaze direction and how certain it is.

[Homepage](https://github.com/ihp-lab/FlexGaze) ·
[Live demo](https://ihp-lab.github.io/FlexGaze/#demo) ·
[Models](https://huggingface.co/ZongjianLi/FlexGaze)

## Install

For browsers:

```sh
npm install flexgaze onnxruntime-web
```

For Node.js:

```sh
npm install flexgaze onnxruntime-node
```

FlexGaze loads ONNX Runtime by itself.

## Quick start

```js
import { Camera, FLEXGAZE_MODELS, FlexGaze, pitchDegrees, yawDegrees } from "flexgaze";
import { CacheStorageFileStore } from "flexgaze/browser";
import { DeimDetector } from "flexgaze/detection";

// Downloads and caches the models on first use.
await using fg = await FlexGaze.create({
  backends: ["webgpu", "wasm"],
  model: FLEXGAZE_MODELS.base[0], // base or small; [0]–[2] differ only in their training seed
  detector: DeimDetector.spec({ size: "s", scoreThreshold: 0.35, iouThreshold: 0.6 }),
  cache: CacheStorageFileStore.spec("grand-gaze-gallery"),
});

const response = await fetch("gaggle-of-guests.jpg");
const bitmap = await createImageBitmap(await response.blob());

// The camera that took the photo: a phone's main camera, with a 35 mm-equivalent focal length of 26 mm.
const camera = Camera.fromFocalLength35mm(bitmap.width, bitmap.height, 26);

const { predictions } = await fg.estimate(bitmap, { camera });
for (const { box, direction, kappa } of predictions) {
  const yaw = yawDegrees(direction);
  const pitch = pitchDegrees(direction);
  console.log(box, { yaw, pitch, kappa }); // larger kappa means more certain
}
```

### Node.js

The same API, with three differences:

- Images are RGBA frames `{ data, width, height }`.
- Backends are names such as `["cpu"]`.
- `DirectoryFileStore` from `flexgaze/node` caches the downloads.

To run offline, give the gaze model and the head-detection model `file:` URLs.

## Exports

| Import from          | For                                 |
| -------------------- | ----------------------------------- |
| `flexgaze`           | estimating gaze                     |
| `flexgaze/detection` | the built-in head detector          |
| `flexgaze/drawing`   | drawing gaze arrows and head boxes  |
| `flexgaze/tracking`  | following heads across video frames |
| `flexgaze/browser`   | keeping downloads in the browser    |
| `flexgaze/node`      | keeping downloads in Node.js        |

## Requirements

- Chrome 119, Edge 119, Firefox 121 or Safari 17.4 or later, on https or localhost.
- Node.js 22 or later.

## Models

The FlexGaze models are downloaded from the [model repository](https://huggingface.co/ZongjianLi/FlexGaze) at first
use; their license is on its model card.

The head detector, DEIM-Wholebody28 by Katsuya Hyodo
([PINTO_model_zoo](https://github.com/PINTO0309/PINTO_model_zoo/tree/main/465_DEIM-Wholebody28)), is built on
[DEIM](https://github.com/ShihuaHuang95/DEIM). Both are under the
[Apache License 2.0](https://github.com/PINTO0309/PINTO_model_zoo/blob/main/465_DEIM-Wholebody28/LICENSE); its files are
downloaded from the author's release at first use.

## License

Free for research and non-commercial use under the [USC Research License](LICENSE). Third-party models have their own
terms.
