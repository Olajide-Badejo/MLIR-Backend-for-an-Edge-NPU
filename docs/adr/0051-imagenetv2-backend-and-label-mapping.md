<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# 51. ImageNetV2 as the evaluation set, and its label mapping

- **Status:** Accepted
- **Date:** 2026-12-24
- **Phase:** P7, release 3.0.0
- **Diataxis type:** explanation

## Context

ADR 0031 chose ImageNetV2 matched frequency as the accuracy set of 3.0.0
(the ImageNet validation set needs an account and terms this project does
not accept). The suite's four trained CNNs output 1000 logits in
ImageNet-1K's class order. An evaluation set whose labels are mapped
wrongly gives numbers that look plausible and mean nothing, so the
mapping is checked, not assumed.

## Decision

**The backend** (`npu_suite.dataset.ImageNetV2`): the archive
`imagenetv2-matched-frequency.tar.gz` from the authors' Hugging Face
dataset, pinned by its size (1,264,079,360 bytes) and sha256
(`f0c37fdf...ca7c`), the pin TensorFlow Datasets also carries; both were
verified on download on 2026-12-24. Despite its name the file is an
uncompressed POSIX tar; it is opened with `tarfile` mode `r:*` and
extracted with the `data` filter. The unpacked tree must equal the
committed listing `models/datasets/imagenetv2-matched-frequency.tsv`
exactly (10,000 files, 10 per class, path, sha256 and label): a changed,
missing or extra file is refused (`test_dataset.py`, red on each). The
images are fetched at run time and never committed; the licence note
(MIT code, Flickr images under their own terms) is in the backend.

**The label mapping.** Each class folder is named `0` to `999`, the
ImageNet-1K class index in sorted wnid order, which is the order of the
suite's torchvision models (`models/datasets/imagenet1k_wnids.txt`, copied
from timm, the same order). The check: for each folder, the most frequent
top-1 class of the FP32 model on the CPU over its 10 images (a tie goes to
the lowest class index). `scripts/evaluate.py summary` recomputes it into
the `label_mapping` key of experiments/p7/accuracy/summary.json.

| Model (FP32, CPU) | Folders whose modal top-1 is the folder's index | ... is the next index (an off by one) |
|---|---|---|
| resnet18 | 922 of 1000 | 3 |
| mobilenet_v2 | 938 | 5 |
| mobilenet_v3_small | 912 | 3 |
| efficientnet_b0 | 951 | 3 |

A shifted or permuted mapping would put the first column near 0; the
misses are classes the models confuse. The mapping holds.

**The FP32 sanity check.** Recht et al. (2019) report that ImageNet models
lose 11 to 14 points of top-1 on matched frequency. Against the top-1 the
weights' publisher (torchvision) gives on ImageNet:

| Model | ImageNet top-1 (torchvision) | ImageNetV2 top-1 here (FP32, CPU) | Drop |
|---|---|---|---|
| resnet18 (IMAGENET1K_V1) | 69.76 | 57.27 | 12.5 |
| mobilenet_v2 (IMAGENET1K_V2) | 72.15 | 59.67 | 12.5 |
| mobilenet_v3_small (IMAGENET1K_V1) | 67.67 | 54.72 | 13.0 |
| efficientnet_b0 (IMAGENET1K_V1) | 77.69 | 66.05 | 11.6 |

Every drop is inside the published 11 to 14 points, with each model's own
evaluation transform (`dataset.PREPROCESSING`), so preprocessing and labels
are as intended. The FP32 numbers trace to
`experiments/p7/accuracy/imagenetv2/<member>-fp32.json`.

## Consequences

- The accuracy is on 10,000 images: a 95 percent interval on one top-1 is
  about plus or minus 1 point, and on a paired delta much less where the
  two models agree on most images (docs/QUANTIZATION.md).
- The selection split (ADR 0048) is Imagenette, a 10 class subset of
  ImageNet scored over all 1000 classes; it chooses settings and is never
  reported as accuracy. 482 of its 500 images are ImageNet training
  images by file name (and 286 of the calibration split's 300), which the
  torchvision models saw in training. So selection top-1 is inflated and
  relative: it ranks configurations on the same images, and it is not an
  estimate of accuracy on unseen images (ADR 0048).
