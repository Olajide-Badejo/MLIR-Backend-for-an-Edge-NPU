<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# 59. What -O2 is, and what it does to a member without calibration data

- **Status:** Proposed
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

To be filled.
