<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# 31. The accuracy evaluation dataset: Imagenette, or an owner provided ImageNet validation subset

- **Status:** Proposed (the owner decides)
- **Date:** 2026-12-23
- **Phase:** P3, release 3.0.0
- **Diataxis type:** explanation

## Context

Later phases report accuracy: a compiled model on the NPU against the same
model in onnxruntime, and a quantized model against its float original. That
needs labelled images, and the trained models are ImageNet-1K classifiers.
Images must never be committed. The owner has not yet chosen the dataset;
P3 builds the interface and one backend so the choice does not block P4.

## Options

**A. Imagenette** (fast.ai), the 320 pixel version, validation split: 3,925
images of 10 ImageNet classes.

- Downloadable by anyone, at run time, from
  <https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz>
  (341,663,724 bytes); CI can run it.
- Licence: the Imagenette repository is Apache-2.0
  (<https://github.com/fastai/imagenette/blob/master/LICENSE>). The images
  are a subset of ImageNet, so ImageNet's terms apply as well:
  non-commercial research and educational use
  (<https://image-net.org/download.php>).
- Ten classes, scored on the models' 1000-way output. The accuracies are
  not comparable with published ImageNet numbers, only with each other;
  that is what a compiler's accuracy check needs (the NPU against
  onnxruntime, INT8 against FP32).
- The pin is trust on first use: no second source publishes a hash of the
  archive.

**B. An ImageNet validation subset the owner provides**, for example a
fixed 1,000 or 5,000 image sample of the 50,000.

- Comparable with published top-1 numbers.
- Requires the owner's own ImageNet access and acceptance of its terms; the
  images cannot be downloaded by CI, so the evaluation is local only. The
  subset would be pinned by a committed listing of file names, sha256 and
  labels, with the images outside the repository.

## Proposal

Option A now, behind the `EvaluationDataset` interface
(`python/npu_suite/dataset.py`), with option B as a second backend if the
owner provides the subset. Built in P3:

- the interface: `fetch` (download, verify by sha256 before opening,
  unpack with the `data` extraction filter) and `samples` (path, ImageNet
  index, wnid, in a fixed order);
- the Imagenette backend, archive sha256
  `569b4497c98db6dd29f335d1f109cf315fe127053cedf69010d047f0188e158c`;
- the label table from Imagenette's ten WordNet ids to ImageNet-1K indices,
  checked by a test against timm's synset list and torchvision's category
  names. Written from memory it had the parachute as `n03888605`, which is
  "parallel bars"; the archive's folder and both lists say `n03888257`,
  index 701;
- each trained model's evaluation transform, as its library defines it.

A smoke run on every tenth validation image (393 images, onnxruntime, the
suite's exports, 2026-12-23) gave top-1 of 0.79 (ResNet-18), 0.79
(MobileNetV2), 0.80 (MobileNetV3-Small), 0.88 (EfficientNet-B0) and 0.81
(ViT-Tiny): the weights, the exports, the labels and the transforms agree.
It is not a committed result.

## Consequences

- If the owner accepts A, this ADR becomes Accepted and P4 measures accuracy
  on it. If B, a listing file and a second backend are added, and the
  evaluation is local only.
- 320 pixels rather than 160: every transform resizes the shorter side to
  between 232 and 256, and a 160 pixel image would be scaled up first.
