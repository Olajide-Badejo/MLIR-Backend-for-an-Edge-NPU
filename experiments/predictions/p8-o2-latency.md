<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# Prediction: what -O2 and each of its pieces do to device time

- **id:** p8-o2-latency
- **written:** 2026-12-25
- **result field:** in `experiments/p8/ablation/summary.json`, per member: `comparisons["O2 vs O0"].device_us`, `comparisons.quantize.device_us` (O2 against O2-no-quantize) and, for `mobilenet_v3_small`, `comparisons.fold_hard_sigmoid.device_us` with its `profile_difference`
- **direction:** -O2 is faster than -O0 on the four trained CNNs, by about what P7's INT8 build gained over FP16, and a little more on `mobilenet_v3_small`. On the synthetic CNNs INT8 gains nothing and is slower on some. The hard sigmoid fold is a gain on `mobilenet_v3_small` and removes every HSigmoid layer from SHAVE. ViT-Tiny and the 26 microbenchmarks are not changed by -O2
- **magnitude bracket:** O2 over O0 device time ratio: `resnet18` 0.53 to 0.63; `mobilenet_v2` 0.66 to 0.78; `mobilenet_v3_small` 0.65 to 0.88; `efficientnet_b0` 0.80 to 0.95; `lenet` 0.95 to 1.10; `lenet_batched` 1.05 to 1.25; `inception_block` 1.05 to 1.25; `conv_bn_relu_stack` 0.97 to 1.03; `depthwise_separable` 0.75 to 1.02; `dilated_stack` 0.95 to 1.15; `resnet_block` 0.90 to 1.15. The quantize comparison falls in the same bracket for every member but `mobilenet_v3_small`, where it is 0.78 to 0.95. The fold on `mobilenet_v3_small`: 0.75 to 0.97, verdict gain, and the profile difference shows `HSigmoid on Shave` going from 9 layers to 0. ViT-Tiny and the microbenchmarks: verdict "no change: the same blob" for O2 against O1
- **answered at:** P8

## Hypothesis

I am writing this before any -O2 cell has run, and before the mixed
precision policy is final. What I know:

- **P7's device times**, INT8 headline over FP16 (FP16 with DRIVER for
  the two DRIVER members), sessions 1 and 2: `resnet18` 0.582 and 0.582,
  `mobilenet_v2` 0.729 and 0.726, `mobilenet_v3_small` 0.853 and 0.862,
  `efficientnet_b0` 0.857 and 0.865; `lenet` 1.06 and 1.01,
  `lenet_batched` 1.19 and 1.15, `inception_block` 1.20 and 1.13,
  `conv_bn_relu_stack` 1.00 and 1.00, `depthwise_separable` 0.76 and
  0.97, `dilated_stack` 0.98 and 1.13, `resnet_block` 0.94 and 1.12.
- **-O2 quantizes exactly as P7's headline did.** The fold changes no
  quantized value and the hygiene runs after quantization; on every
  member but `mobilenet_v3_small` the -O2 module is P7's INT8 module plus
  the hygiene, which on -O1 changes no blob but `conv_bn_relu_stack`'s.
  So the O2 over O0 ratios should repeat P7's.
- **The mixed precision policy** may keep a few contractions of a
  trained member in f16 (at most ten percent). Kept layers run at FP16
  speed, so a member with a policy can lose a little of its INT8 gain;
  the brackets of `mobilenet_v3_small` and `efficientnet_b0` allow for it.
- **The fold.** P7's INT8 profile of `mobilenet_v3_small` has nine
  `HSigmoid` layers on SHAVE, 40.5 us of SHAVE busy time in a device time
  of 145 us, each layer about 5 us of span on the squeeze and excitation
  path, which is serial (pool, two convolutions, the gate, the multiply).
  A clamp after a convolution is fused into the DPU convolution as ReLU
  is, so each gate should leave SHAVE. If all nine spans come off the
  critical path, the device time falls by up to 45 us; tile parallelism
  hides some, so I expect 5 to 35 us, a ratio of 0.75 to 0.97.
- **The synthetic CNNs** are small: their device time is dominated by
  the fixed cost of a few layers and the result copy, and INT8 adds
  quantize layers. P7's ratios scatter around 1 and the sessions disagree
  on three of them, so the brackets are wide.

## What would falsify it

Any ratio outside its bracket, a verdict other than the one stated, or a
`mobilenet_v3_small` profile at -O2 that still has an `HSigmoid` layer on
SHAVE. Each point is answered on its own.

## How this gets checked

`scripts/run_benchmarks.py prepare --level O2` (and `--without` for each
leave one out variant), each quantized build with a passing guard under
`experiments/p8/guard/`, then `latency --warmup-ms 2000 --prediction
p8-o2-latency` for both sessions from a clean worktree at a commit that
descends from this one, and `scripts/ablation.py`. The answers go in ADR
0058, ADR 0060 and the engineering log. This file is not edited after it
lands.
