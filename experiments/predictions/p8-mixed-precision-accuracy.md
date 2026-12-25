<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# Prediction: ImageNetV2 accuracy of the -O2 builds

- **id:** p8-mixed-precision-accuracy
- **written:** 2026-12-25
- **result field:** in `experiments/p8/accuracy/summary.json`, dataset `imagenetv2`, per trained member, the -O2 run (`O2`, or `O2-DRIVER` for the two DRIVER members): `percent.delta_vs_fp32.top1.delta` and `percent.delta_vs_p7_headline.top1.delta`, and the `gained` and `lost` counts of `delta_vs_p7_headline`
- **direction:** The mixed precision policy recovers almost all of `mobilenet_v3_small`'s collapse and a little of `efficientnet_b0`'s loss. `resnet18` and `mobilenet_v2` are unchanged, because their -O2 blob is P7's headline blob
- **magnitude bracket:** O2 minus FP32, top-1, percentage points: `mobilenet_v3_small` -8.0 to -1.0; `efficientnet_b0` -2.0 to +0.3. O2 minus the P7 headline build: `mobilenet_v3_small` +36.0 to +44.5; `efficientnet_b0` -0.3 to +2.5; `resnet18` and `mobilenet_v2` exactly 0, with 0 images gained and 0 lost
- **answered at:** P8

## Hypothesis

I am writing this before any -O2 build has run on an ImageNetV2 image.
The policy (`experiments/p8/mixed_precision/policy.json`) was fixed by the
rule of ADR 0057 on the Imagenette calibration and selection splits. What
I know:

- **P7 on ImageNetV2**, top-1: FP32 54.72 and headline INT8 9.26 for
  `mobilenet_v3_small`; FP32 66.05 and headline INT8 63.80 for
  `efficientnet_b0`.
- **The selection split** (500 images, relative, not an estimate of
  accuracy on unseen images): `mobilenet_v3_small` 365 at -O2 against 93
  for the P7 headline and 372 for FP32; `efficientnet_b0` 426 against 419
  and 435.
- **The blobs.** The -O2 blobs of `resnet18` and `mobilenet_v2` (whose
  policies are empty) are byte identical to their P7 headline blobs, and
  the NPU's output has been deterministic run to run in every check so
  far. So their ImageNetV2 ranks should be identical.

**`mobilenet_v3_small`.** Keeping the five contractions after its worst
quantizers in f16 takes it from 25 percent of FP32's selection hits to 98
percent. ImageNetV2 is harder, and a model that is slightly damaged loses
more on hard images, so I expect it to keep a bit less: 46.7 to 53.7
top-1, which is the bracket against FP32.

**`efficientnet_b0`.** On selection the policy recovers 7 of the 16
images the headline lost. On ImageNetV2 the headline lost 2.25 points;
recovering a third to all of that gives the bracket, with room for the
recovery to be noise.

## What would falsify it

Any delta outside its bracket, or any image gained or lost by `resnet18`
or `mobilenet_v2` against the P7 headline build.

## How this gets checked

`scripts/evaluate.py run --dataset imagenetv2 --variant O2
--prediction p8-mixed-precision-accuracy` for the four trained members,
each with its guard passing for the blob, from a clean worktree at a
commit that descends from this one; then `scripts/evaluate.py summary`.
The answer goes in ADR 0057 and the engineering log. This file is not
edited after it lands.
