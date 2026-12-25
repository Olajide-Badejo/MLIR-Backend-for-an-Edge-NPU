<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# The optimization levels and their passes

*Diataxis type: reference.*

`npu-compile --level O0|O1|O2` and `npu-opt --npu-o0|--npu-o1|--npu-o2`
select a level (spec Section 13). Every pass below is this project's and
runs before OpenVINO. Intel's NPU compiler then does all the optimization
a blob contains (tiling, scheduling, fusion, layout), at every level; no
gain in this document is credited to this project unless the ablation
of ADR 0060 shows it with the compiler, its type, the driver and OpenVINO
held fixed (law 4).

| Level | Passes, in order | Decided by |
|---|---|---|
| `-O0` | `convert-npu-to-ovir` (the lowering) | ADR 0033 |
| `-O1` | `canonicalize`, `cse`, the lowering | ADR 0056 |
| `-O2` | `npu-fold-hard-sigmoid`, `npu-quantize` (headline configuration, mixed precision policy), `canonicalize`, `cse`, the lowering | ADR 0057, 0058, 0059 |

The module the reference interpreter checks the device against is the one
after the level's own rewrites and quantization and before the hygiene and
the lowering (`NAME.npu.mlir`); `test_levels.py` checks that the staged
route equals the one shot `npu-opt --npu-o2` pipeline.

## -O1: hygiene (ADR 0056)

`--canonicalize` applies the npu dialect's folders (since P2) and the
patterns below, and removes every op without a use (every npu op is
pure). `--cse` merges equal ops. Each pattern has a debug name; its lit
test under `test/Transforms/O1/` runs a second time with the pattern
disabled and requires the checks to fail.

| Pattern | Rewrite | Exact? | Test |
|---|---|---|---|
| `npu-fold-batch-norm-into-conv` | `batch_norm(conv2d(x, W, b))` to `conv2d(x, W k, (b - mean) k + beta)`, `k = gamma / sqrt(var + eps)`, when every parameter is an f32 constant and nothing else reads the convolution | in real arithmetic; the weights are rounded to f32 once | `fold-batch-norm.mlir`, `fold-batch-norm-kept.mlir` |
| `npu-compose-transposes` | two transposes to one | yes | `compose-transposes.mlir` |
| `npu-fold-constant-transpose` | a transpose of a constant to a constant | yes | `fold-constant-transpose.mlir` |
| `npu-fold-constant-reshape` | a reshape of a constant to a constant | yes | `fold-constant-reshape.mlir` |
| `npu-remove-whole-slice` | a slice that keeps everything | yes | `remove-whole-slice.mlir` |
| `npu-remove-single-concat` | a concatenation of one operand | yes | `remove-single-concat.mlir` |
| `npu-remove-add-of-zero` | `x + 0` with a splat zero, when `x` has the result type | yes | `remove-add-of-zero.mlir` |
| `npu-remove-mul-by-one` | `x * 1` with a splat one, when `x` has the result type | yes | `remove-mul-by-one.mlir` |

`test/Transforms/O1/pipeline.mlir` checks that `--npu-o1` runs them and
`--npu-o0` does not.

**What Intel's compiler does in its place.** The same folding and dead
code removal on the OpenVINO IR: for 37 of the 38 members the -O1 blob is
byte identical to the -O0 blob. Only the batch normalization fold of
`conv_bn_relu_stack` changes a blob.

## -O2 (ADR 0059)

### `npu-fold-hard-sigmoid` (ADR 0058)

`hard_sigmoid(conv2d(x, W, b))` to `clamp(conv2d(x, alpha W, alpha b +
beta), 0, 1)` when nothing else reads the convolution, its filter or its
bias. The constants change in place and the clamp takes the hard
sigmoid's place, so no op moves and the calibration keys stay valid; the
pass runs before quantization. Test: `test/Transforms/fold-hard-sigmoid.mlir`.

### `npu-quantize` with `keep-float` (ADR 0049, ADR 0057)

The P7 pass at the member's headline configuration
(`experiments/p7/headline.json`) with its committed calibration file. The
mixed precision policy (`experiments/p8/mixed_precision/policy.json`)
names the contractions kept in f16. Tests: `test/Transforms/keep-float.mlir`,
`test/Transforms/o2-pipeline.mlir`.

A member with no calibration file is not quantized at -O2: the float
microbenchmarks, ViT-Tiny, and the four `mb_qdq_*` microbenchmarks, which
arrive quantized (ADR 0059).

## Results

Device time ratios from `experiments/p8/ablation/summary.json` (two
sessions; the verdict rule and every row are in ADR 0060). Each pass is
shown against the build without it, with everything else fixed.

| Pass | Members it changes | Device time | Kept |
| --- | --- | --- | --- |
| -O1 hygiene | `conv_bn_relu_stack` only (the 37 others: the same blob) | 1.114, no change beyond the overlap | yes, for the module (ADR 0056) |
| `npu-quantize` | the 11 CNNs | gain on 6 (`resnet18` 0.575 to `depthwise_separable` 0.954), no change on 2, loss on 3 (`lenet_batched` 1.362, `resnet_block` 1.095, `inception_block` 1.166) | yes, it is what -O2 is |
| `npu-fold-hard-sigmoid` | `mobilenet_v3_small` | 0.938, gain; 9 `HSigmoid` layers leave SHAVE | yes (ADR 0058) |
| `keep-float` policy | `efficientnet_b0` (8 kept float), `mobilenet_v3_small` (5) | `efficientnet_b0` 1.010, no change; `mobilenet_v3_small` not measured: the build without the policy failed its guard (D-0099; its pair is in the blob, D-0100) | yes, for accuracy (ADR 0057) |

Every member passes against both references at every level
(`experiments/p8/levels/`, 114 of 114 cells). The gains are of the
whole pipeline including Intel's NPU compiler, which does its own
folding and fusion; the table credits a pass only with the difference
between the build with it and the build without it.
