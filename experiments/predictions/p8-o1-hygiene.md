<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# Prediction: the -O1 hygiene gains nothing on the device

- **id:** p8-o1-hygiene
- **written:** 2026-12-25
- **result field:** `members.<member>.comparisons["O1 vs O0"].device_us` (`ratio`, `verdict`) in `experiments/p8/ablation/summary.json`, for all 38 members
- **direction:** none. The -O1 blob is byte identical to the -O0 blob for 37 members; for `conv_bn_relu_stack`, the one member whose blob changes, no change beyond the overlap
- **magnitude bracket:** `conv_bn_relu_stack` O1 over O0 device time ratio between 0.98 and 1.02, verdict "no change beyond the overlap". Every other member: verdict "no change: the same blob". Host latency: the same verdicts
- **answered at:** P8

## Hypothesis

I am writing this before any -O1 cell has run. What I know from compiling
every member at -O0 and -O1, offline for PLUGIN and on the device for the
two DRIVER members, before any timing:
- On 37 members the -O1 module differs from the -O0 module only in the
  order of its constants, which canonicalization moves to the top. The
  serialized IR then names the same layers, and the blob is byte
  identical. These comparisons are no change by construction.
- On `conv_bn_relu_stack` the batch normalization fold removes its two
  `BatchNormInference` layers and eight constants, and the blob changes.
  But P7's FP16 profile of the -O0 blob already shows no batch
  normalization layer: Intel's compiler folds it into the convolution
  itself (the two convolutions are named `Multiply_...`). The device
  should therefore run the same layers with weights that differ in their
  last f16 bit at most.

So the hygiene should do nothing the device can see. A device time ratio
outside 0.98 to 1.02 for `conv_bn_relu_stack` would mean the compiler
schedules the folded convolution differently, which I do not expect.

## What would falsify it

`conv_bn_relu_stack` with a verdict of gain or loss, or a ratio outside
the bracket; or any member's -O1 blob differing from its -O0 blob other
than `conv_bn_relu_stack`.

## How this gets checked

`scripts/run_benchmarks.py prepare --level O0` and `--level O1`, then
`latency --warmup-ms 2000 --prediction p8-o1-hygiene` for both sessions,
from a clean worktree at a commit that descends from this one, and
`scripts/ablation.py`. The answer goes in ADR 0056 and the engineering
log. This file is not edited after it lands.
