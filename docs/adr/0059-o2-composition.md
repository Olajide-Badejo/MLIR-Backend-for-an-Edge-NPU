<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# 59. What -O2 is, and what it does to a member without calibration data

- **Status:** Accepted
- **Date:** 2026-12-25
- **Phase:** P8, release 3.0.0
- **Diataxis type:** explanation

## Context

Spec Section 13 defines `-O2` as -O1 plus INT8 quantization at the P7
headline configuration, mixed precision by layer sensitivity and SHAVE to
DPU rewrites chosen from profiles. Quantization needs calibration
statistics, and P7 calibrated only the eleven CNNs (four trained, seven
synthetic). The suite has 38 members: the eleven, ViT-Tiny, and 26
microbenchmarks, of which 22 are float and four arrive quantized (QDQ
ONNX, `mb_qdq_*`).

## Decision

**The pipeline.** `npu-fold-hard-sigmoid` (ADR 0058), `npu-quantize` at
the member's headline configuration with its committed calibration file
and the mixed precision policy (ADR 0057), then the -O1 hygiene (ADR
0056) and the lowering. `npu-opt --npu-o2="calibration=F config=C
keep-float=a,b"` runs it in one invocation; `npu_compile.levels` names,
for each member, the options the compile path passes.

**Why quantization comes before the hygiene.** The calibration keys are
op indices in program order (ADR 0048). Canonicalization removes and
merges ops, which would shift every key after the first change. The fold
moves no op, so it may run before.

**A member without calibration data is not quantized at -O2.** -O2 on
it is the fold and the hygiene. Which members, and why none is
calibrated now:
- The 22 float microbenchmarks: each is one op at one shape, with a
  seeded input; their purpose is the cost model of P6, and P7 did not
  calibrate them.
- ViT-Tiny: P7 left it float (ADR 0049); its attention and normalization
  run on SHAVE whatever the precision of the matrix products.
- The four quantized microbenchmarks (`mb_qdq_*`): they already carry
  their own quantization, which the importer keeps; -O2 does not
  requantize them.

Calibrating any of these would be a new P7 configuration choice, made
on a split chosen for them, which the brief does not ask for. A cell of
such a member at -O2 has the same precision as at -O0, and the ablation
compares it as such.

**The compiler type.** At every level and in every ablation variant, the
member's P7 headline compiler type (ADR 0054), so that only the passes
differ between variants.

## Results

**The blobs.** For 9 of the 11 members -O2 quantizes, the -O2 blob is
byte identical to the P7 headline INT8 blob: -O2 is the P7 headline
configuration with the hygiene after it. The two that differ are
`mobilenet_v3_small` (the fold and a policy of 5 contractions kept float)
and `efficientnet_b0` (a policy of 8). The other 27 members compile at
-O2 to the same blob as at -O1.

**Correctness.** 114 of 114 cells pass against both references
(`experiments/p8/levels/`), 91 at fp16 and 23 at INT8. The 11 INT8
builds this project's quantization makes were through the D-0080 guard
first. The other 12 INT8 cells are the four `mb_qdq_*` microbenchmarks
at each level, which arrive quantized and compile to the same blob at
every level; like every phase before, P8 did not guard them, since the
guard's differential needs the calibration file they do not have. The worst error ratio at -O2 is
0.704 of the tolerance (`inception_block`, INT8).

**Device time, O2 against O0** (ADR 0060 for the rule and every row):
gains for `resnet18` 0.596, `mobilenet_v2` 0.727, `mobilenet_v3_small`
0.832, `efficientnet_b0` 0.876 and `depthwise_separable` 0.960; no change
beyond the overlap for `lenet`, `lenet_batched`, `resnet_block`,
`conv_bn_relu_stack` and `dilated_stack`; a loss for `inception_block`
1.159. The prediction `p8-o2-latency` was met for 10 of 11 members
(`lenet_batched` missed).

**Accuracy** (ImageNetV2 top-1, ADR 0057 for the table and intervals):
`resnet18` 56.91, `mobilenet_v2` 59.63, `mobilenet_v3_small` 53.77,
`efficientnet_b0` 65.73.
