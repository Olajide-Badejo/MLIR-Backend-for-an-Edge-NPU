<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# 31. The accuracy evaluation dataset: ImageNetV2, with Imagenette for calibration

- **Status:** Accepted (decided by the owner on 2026-12-23)
- **Date:** 2026-12-23 (proposed in P3, accepted during P5)
- **Phase:** P3, release 3.0.0
- **Diataxis type:** explanation

## Context

Later phases report accuracy: a compiled model on the NPU against the same
model in onnxruntime, and a quantized model against its float original. That
needs labelled images, and the trained models are ImageNet-1K classifiers.
Images must never be committed. When this record was proposed the owner had
not chosen the dataset, so P3 built the interface and one backend to keep
the choice from blocking P4. The owner chose on 2026-12-23 (Decision).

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

**C. ImageNetV2, matched frequency** (Recht et al. 2019): 10,000 images, 10
per class across all 1,000 ImageNet classes.

- Downloadable at run time from
  <https://huggingface.co/datasets/vaishaal/ImageNetV2/resolve/main/imagenetv2-matched-frequency.tar.gz>
  (`imagenetv2-matched-frequency.tar.gz`, 1,264,079,360 bytes, sha256
  `f0c37fdf925916b19ea1323cd9a2208cdb6959ba2c32eef2a7fc393835c9ca7c`).
- The pin has two independent sources, unlike Imagenette's trust on first
  use: the Hugging Face LFS `X-Linked-ETag` of the file, and TensorFlow
  Datasets' `tensorflow_datasets/datasets/imagenet_v2/checksums.tsv`. Both
  were checked on 2026-12-23 without downloading the archive.
- Licence: the upstream repository, <https://github.com/modestyachts/ImageNetV2>,
  is MIT, and its README says that licence does not cover the image data;
  the images come from Flickr under their own licences. So the archive is
  fetched at run time and never committed or redistributed.
- All 1,000 classes, so the models' 1000-way output is scored as trained.
  Scores run below the published ImageNet numbers (Recht et al. 2019
  measured the drop), so they are not compared with those numbers; what is
  reported is the gap between precisions and between the NPU and the
  reference, which is what a compiler's accuracy check needs.
- To verify in P7, not assumed: the archive's class folders are believed to
  be named by the ImageNet index, 0 to 999.

## Decision

The owner decided on 2026-12-23:

1. **Accuracy evaluation uses ImageNetV2 matched frequency (option C).**
   Its backend is built in P7, behind the same `EvaluationDataset`
   interface, with the pin above.
2. **INT8 calibration uses the Imagenette train split, never evaluation
   images.** The train split is in the same `imagenette2-320.tgz` already
   pinned. Imagenette's train split is a subset of ImageNet's train set, so
   it is disjoint from ImageNetV2. (Amended in P7: by file name, 286 of
   the 300 calibration images are ImageNet train images and 14 are
   ImageNet val images, and 482 of the 500 selection images, drawn from
   Imagenette's validation split, are ImageNet train images. Both splits
   are still disjoint from ImageNetV2. ADR 0048 gives what this means for
   selection top-1.)
3. **The Imagenette validation backend stays as built in P3**, as the
   small, fast smoke check.
4. **The real ImageNet validation set (option B) is deferred** to an
   optional step after the last planned phase, at the owner's request. The
   owner would obtain the ILSVRC2012 validation set (free under ImageNet's
   non-commercial terms, through image-net.org or the gated
   `ILSVRC/imagenet-1k` dataset on Hugging Face) and add it as a second
   backend that reads a local folder pinned by a committed listing. Its runs
   are local only, and its numbers are comparable with published top-1.
   Nothing before then may depend on it.

## What P3 built

Option A, behind the `EvaluationDataset` interface
(`python/npu_suite/dataset.py`), as P3's proposal; it stays as the smoke
check (Decision, point 3). Built in P3:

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

- P7 adds the ImageNetV2 backend and reports accuracy on it; the
  calibration code reads only the Imagenette train split, which a test
  should hold.
- Imagenette validation remains the quick check, in CI where it fits.
- ImageNet validation, if it comes, is a second backend after the last
  planned phase, local only; no result before then depends on it.
- 320 pixels rather than 160: every transform resizes the shorter side to
  between 232 and 256, and a 160 pixel image would be scaled up first.
