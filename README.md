<div align="center">

# FlexGaze: Weakly Supervised Gaze Estimation at Scale

Zongjian Li, Mohammad Soleymani<br>
USC Institute for Creative Technologies

[![arXiv](https://img.shields.io/badge/arXiv-2611.30012-b31b1b?logo=arxiv)](https://arxiv.org/abs/2611.30012)
[![Project Page](https://img.shields.io/badge/Project-Page-b14e1b)](https://ihp-lab.github.io/FlexGaze/)
[![Dataset](https://img.shields.io/badge/Hugging%20Face-Dataset-ffcc4d?logo=huggingface)](https://huggingface.co/datasets/ZongjianLi/FlexGaze)
[![Weights](https://img.shields.io/badge/Hugging%20Face-Weights-ffcc4d?logo=huggingface)](https://huggingface.co/ZongjianLi/FlexGaze)
[![License](https://img.shields.io/badge/License-USC%20Research-blue)](LICENSE)

</div>

<p align="center">
  <a href="https://ihp-lab.github.io/FlexGaze/">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="assets/teaser-dark.jpg">
      <img src="assets/teaser.jpg" alt="FlexGaze overview: example predictions, model size versus error on Gaze360, and the label generation pipeline" width="100%">
    </picture>
  </a>
</p>

## Overview

FlexGaze is a family of 3D gaze estimators trained with weak supervision at scale. They need only a crop of the head, with no face detection, facial landmarks or head pose estimation, and generalize to unseen benchmarks while being several times smaller than comparable public models.

- **Head crop only.** No face detection or head pose estimation is needed, and profile and rear views still get an estimate.
- **Small and accurate.** Compact models, in two sizes, that match or beat much larger gaze estimators.
- **Publicly available.** The code, all trained models and the generated gaze labels are free for research and non-commercial use.

Try it in your browser in the [live demo](https://ihp-lab.github.io/FlexGaze/#demo).

## Repository layout

This repository holds the code. The generated gaze labels and the models are in the [dataset repository](https://huggingface.co/datasets/ZongjianLi/FlexGaze) and the [model repository](https://huggingface.co/ZongjianLi/FlexGaze).

- [`minimal-inference/`](minimal-inference/): the smallest complete code for running FlexGaze, with only NumPy, OpenCV and ONNX Runtime.
- [`packages/`](packages/): the code of the published FlexGaze packages.
- [`full-codebase/`](full-codebase/): the full FlexGaze framework, covering gaze label generation, training and fine-tuning, the evaluation toolkit, and inference. Coming soon.

The three parts do not depend on each other.

## License

This code is released under the USC Research License (see [`LICENSE`](LICENSE)).
Third-party components, the model weights and the dataset follow their own terms.

## Citation

```bibtex
@article{li2026flexgaze,
  title   = {FlexGaze: Weakly Supervised Gaze Estimation at Scale},
  author  = {Li, Zongjian and Soleymani, Mohammad},
  journal = {arXiv preprint arXiv:2611.30012},
  year    = {2026}
}
```
