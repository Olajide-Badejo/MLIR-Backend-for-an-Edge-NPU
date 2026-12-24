<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# Prediction: INT8 ImageNetV2 accuracy of the headline builds

- **id:** p7-int8-accuracy
- **written:** 2026-12-24
- **result field:** `delta_vs_fp32.top1.delta` and `delta_vs_fp32.top5.delta` of each trained member's headline INT8 run in `experiments/p7/accuracy/summary.json`, dataset `imagenetv2`. The runs are `resnet18` `int8-mse-symmetric`, `mobilenet_v2` `int8-minmax-symmetric`, `mobilenet_v3_small` `int8-percentile-asymmetric-DRIVER` and `efficientnet_b0` `int8-percentile-asymmetric-DRIVER`, as `experiments/p7/headline.json` names them. Also the `nncf` run against the headline run, and `fp16-DRIVER` against `fp32`
- **direction:** INT8 loses top-1 against FP32 on every trained member, by little on the two networks with plain ReLU activations and by a lot on the two with SiLU or hard swish activations. NNCF is at least as accurate as this project's INT8 build
- **magnitude bracket:** INT8 minus FP32, top-1, in percentage points: `resnet18` -1.5 to +0.3; `mobilenet_v2` -3.0 to +0.3; `mobilenet_v3_small` -52.7 to -39.7; `efficientnet_b0` -12.0 to -2.0. Top-5 deltas fall inside the same brackets. Among the configurations whose guard passed, the headline's ImageNetV2 top-1 is within 1.0 point of the best for each member. NNCF minus the headline, top-1: `resnet18` -1.0 to +1.0; `efficientnet_b0` -1.0 to +10.0. FP16 with DRIVER minus FP32, top-1: within plus or minus 0.3 for `mobilenet_v3_small` and `efficientnet_b0`
- **answered at:** P7

## Hypothesis

I am writing this before any INT8 build has run on an ImageNetV2 image.
The headline was fixed by `scripts/headline.py`, using the Imagenette
selection split (500 val images), the computed SQNR and the guard. The
accuracy was evaluated on ImageNetV2 afterwards. What I know:

- **FP32 and FP16 on ImageNetV2.** FP32 top-1 is 57.27 (`resnet18`), 59.67
  (`mobilenet_v2`), 54.72 (`mobilenet_v3_small`) and 66.05
  (`efficientnet_b0`). FP16 on the NPU with PLUGIN is within 0.05 of FP32.
- **The selection split.** Out of 500 images, FP32 gets 377, 364, 372 and
  435 right. The headline INT8 builds get 384, 366, 93 and 419.
- **The computed output SQNR** of the headline builds is 27.5, 18.1, 2.4
  and 9.9 dB.

**The ReLU networks.** The selection split cannot tell the headline build
of `resnet18` or `mobilenet_v2` from FP32. Seven images out of 500 is
noise. An SQNR of 18 to 28 dB moves the top-1 class of an image whose two
best logits are close. ImageNetV2 has 1000 classes and many such images.
I therefore expect a small loss, larger for `mobilenet_v2`, whose SQNR is
lower and whose depthwise layers have per tensor activation ranges.

**`mobilenet_v3_small`.** Its stem hard swish has a range near 98. The
first depthwise convolution after it then sees a per tensor scale that
rounds most of its input to a few levels. On the ten easy Imagenette
classes it keeps a quarter of FP32's correct answers. On ImageNetV2's
thousand classes, chance is 0.1 percent. A model this broken keeps a
smaller share of its accuracy on harder classes, so I expect INT8 top-1
between 2 and 15 percent.

**`efficientnet_b0`.** On selection it keeps 419 of FP32's 435, and its
SQNR is 9.9 dB. The noise is larger than for the ReLU networks but the
model is not broken. The images where it changes the answer are mostly
already hard, and ImageNetV2 has more of those, so the loss should be
several times the selection loss of 3.2 points.

**The other configurations.** Selection ranks the configurations that
destroy a model correctly, but it cannot separate configurations within a
point of each other. I expect the headline to be at most a point below the
best configuration on ImageNetV2.

**NNCF.** NNCF keeps more of the graph in float where that matters and
quantizes with its own range rules. On `resnet18` it should tie with
min-max and MSE. On `efficientnet_b0` it should be well ahead.

## What would falsify it

Any of the points above falling outside its bracket. Each point is
answered on its own.

## How this gets checked

`scripts/evaluate.py run --dataset imagenetv2 --prediction
p7-int8-accuracy` is run for every guarded configuration of the four
trained members, for NNCF and for FP16 with DRIVER. It is run in a clean
worktree at a commit that descends from this one. Then `scripts/evaluate.py
summary` recomputes `experiments/p7/accuracy/summary.json`. The answer
goes in docs/QUANTIZATION.md and the engineering log, with each point
marked met or not. This file is not edited after it lands, and
`test_predictions.py` checks that.
