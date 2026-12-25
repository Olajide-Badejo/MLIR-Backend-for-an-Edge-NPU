<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# 52. The headline INT8 configuration, and NNCF as the comparator

- **Status:** Accepted
- **Date:** 2026-12-24
- **Phase:** P7, release 3.0.0
- **Diataxis type:** explanation

## Context

P7 builds every CNN in eight INT8 configurations (four calibration
methods, symmetric and asymmetric activations; ADR 0048). Latency,
throughput, compile time, the device SQNR and the README need one INT8
build per member: the headline. Law 4: no setting is chosen on the
evaluation set, so ImageNetV2 cannot pick it, and the brief asks that the
headline be fixed before any INT8 ImageNetV2 result exists and named in the
prediction. The brief also asks for NNCF, OpenVINO's own post training
quantizer, at its defaults as a comparator.

## Decision

**The rule** (`scripts/headline.py`, `experiments/p7/headline.json`, which
CI recomputes):

1. The member's compiler type: PLUGIN, unless the D-0080 guard failed a
   PLUGIN configuration of the member on a quantizer (P7's words: "PLUGIN
   dropped a quantizer"; D-0100 showed those quantizers are in their
   blobs, ADR 0054's correction), and then DRIVER for all eight.
2. Eligible: the configurations whose guard report with that compiler type
   passed.
3. A trained member: the most top-1 correct on the Imagenette selection
   split (500 images from Imagenette's `val` folder, seed 20261225,
   disjoint from the 300 calibration images, ADR 0031 and ADR 0048), then
   the higher computed output SQNR, then the order of
   `npu_quant.methods.CONFIGS`. By file name, 482 of the 500 are ImageNet
   training images and 18 are ImageNet val images.
4. A synthetic member, which has no labels: the higher computed output
   SQNR (16 seeded inputs no calibration saw), then the order.

Top-1 on Imagenette's ten classes is a coarse signal (a model can only be
right on ten of the thousand classes) but it is a labelled one, disjoint
from ImageNetV2, and it ranks the configurations that destroy a model
correctly. It is also inflated: the torchvision models were trained on
ImageNet train, so they saw most of the selection images in training.
FP32 `resnet18` scores 75.4 percent there, against the 69.758 torchvision
publishes on ImageNet val (the ten classes differ from the thousand too,
so not all of that gap is the training images). Selection top-1 is
therefore a relative number. It ranks the eight configurations of one
member against each other on the same images, which is all the rule asks
of it. It is not an estimate of accuracy on unseen images, and it is not
presented as one; ImageNetV2 is the estimate. The SQNR breaks ties
without labels. The rule was committed in cb34cd8, after some selection
results (`resnet18` and `mobilenet_v2`) had been seen; that is allowed,
the selection split being the one made for choosing, and no INT8
ImageNetV2 number existed.

**How it was fixed before ImageNetV2.** `headline.json` was committed, then
the prediction `p7-int8-accuracy`, naming each trained member's headline,
and only then did any INT8 ImageNetV2 run start; every INT8 ImageNetV2 file
names the prediction and was measured at a commit that descends from it
(`test_predictions.py`). All eight configurations are still evaluated on
ImageNetV2 and reported; none of those numbers can change the headline.

**NNCF.** NNCF 3.5.0 (Apache-2.0, its package's License-Expression) in its
own environment with OpenVINO pinned to the project's 2026.5.1,
`nncf.quantize(model, nncf.Dataset(...))` with nothing else set, on
OpenVINO's own import of the member's ONNX file and the same 300
calibration images with the member's transform (`scripts/nncf_ptq.py`).
Its IR stays in scratch. Its D-0080 check is the profile (every quantized
contraction a DPU layer) and the CPU agreement: on the stress inputs the
NPU must be closer to OpenVINO's CPU plugin running the quantized IR than
half the distance between that and the IR with every activation
FakeQuantize bypassed, which the bypassed IR on the NPU must fail. On the
regular inputs the NPU must also be nearer the quantized output than the
whole effect of bypassing (D-0095).

## Results

`experiments/p7/headline.json` (50f5fed) lists every candidate. The
table below gives the winner and the runner-up for each trained member.

| Member | Compiler type | Headline | Selection top-1 of 500 (FP32) | Runner-up | Output SQNR, dB |
|---|---|---|---|---|---|
| `resnet18` | PLUGIN | `mse-symmetric` | 384 (377) | `minmax-asymmetric` 383 | 27.5 |
| `mobilenet_v2` | PLUGIN | `minmax-symmetric` | 366 (364) | `mse-symmetric`, `mse-asymmetric`, `percentile-asymmetric` 365 | 18.1 |
| `mobilenet_v3_small` | DRIVER | `percentile-asymmetric` | 93 (372) | `entropy-asymmetric` 72 | 2.4 |
| `efficientnet_b0` | DRIVER | `percentile-asymmetric` | 419 (435) | `entropy-symmetric` 402 | 9.9 |

The synthetic CNNs, by SQNR:
- `conv_bn_relu_stack` and `lenet`: `percentile-symmetric`.
- `depthwise_separable`: `minmax-asymmetric`.
- `dilated_stack`: `minmax-symmetric`.
- `inception_block`: `percentile-asymmetric`.
- `lenet_batched`: `mse-asymmetric`.
- `resnet_block`: `mse-symmetric`.

The prediction `p7-int8-accuracy` (4bbc92f) named the four trained
headlines and was then answered on ImageNetV2. The headline came within
1.0 point of the best guarded configuration's top-1 for every member:
- `resnet18`: 0.19 below `minmax-asymmetric`.
- `mobilenet_v2`: 0.06 below `minmax-asymmetric`.
- `mobilenet_v3_small` and `efficientnet_b0`: the headline was the best.

So selection on Imagenette chose well. Entropy is the clearest case. On
`mobilenet_v2` both entropy configurations score 0 and 1 of 500 on
selection, and 0.21 and 0.32 percent top-1 on ImageNetV2.

**NNCF.** NNCF's check passes only for `resnet18` (D-0089, D-0095). On
ImageNetV2 it gets 56.97 percent top-1, 0.06 points above the headline
`mse-symmetric` build. Its model is wrong on the NPU for the other three
members, so no NNCF number is reported for them. The audit of ADR 0055
later found the cause in Intel's compiler, not in NNCF (D-0089). For `efficientnet_b0`
the check first passed at the stress scale alone. The ImageNetV2 run then
showed chance accuracy, which led to the regular scale check (D-0095).

## Consequences

- One INT8 build per member enters the latency, throughput, compile and
  device SQNR cells and the README; the accuracy tables show all eight.
- A member whose eight configurations all fail its guard has no headline
  and no INT8 latency.
- NNCF's model is compiled by PLUGIN for every member, because it is
  OpenVINO's own graph. Its comparison stands for `resnet18` only.
