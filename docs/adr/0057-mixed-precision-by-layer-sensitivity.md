<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# 57. Mixed precision at -O2: the layers whose quantizer alone breaks the output stay float

- **Status:** Proposed
- **Date:** 2026-12-25
- **Phase:** P8, release 3.0.0
- **Diataxis type:** explanation

## Context

P7 quantizes every contraction of a float member at one configuration
(ADR 0049, ADR 0052). ADR 0055 found where that fails: one per tensor
activation quantizer (the stem hard swish into the first depthwise
convolution of `mobilenet_v3_small`) takes the output SQNR to 2.4 dB, and
the same quantizer in float brings the selection top-1 from 18.4 to 73.2
percent (FP32 74.4). `efficientnet_b0` has one such quantizer and nine
milder ones. Spec Section 13 asks -O2 for mixed precision by layer
sensitivity, with the rule fixed before any ImageNetV2 run of a changed
model (law 4).

## Decision

**The rule** (`scripts/mixed_precision.py`, the string `RULE` in it is
recorded in `experiments/p8/mixed_precision/policy.json`):

1. **Sensitivity.** For each activation quantizer of the member's -O2
   build without the policy (the hard sigmoid fold of ADR 0058, then the
   headline configuration), the output SQNR against the same build in
   float, with only that quantizer applied and every weight float. It runs
   in the reference interpreter, float64, on the 16 SQNR inputs of
   `scripts/sqnr.py`: selection split positions 0, 32, ..., 480 for a
   trained member, seeded inputs 8000 to 8015 for a synthetic one. The
   ranges are P7's, from the calibration split.
2. **Candidates.** The quantizers below 20 dB alone (ADR 0055's culprit
   threshold), lowest first. A quantizer is removed by keeping every
   contraction that reads it in float, its weights too. The kept
   contractions number at most 10 percent of the member's quantized
   contractions, rounded down, and at least one. A quantizer whose
   consumers would overrun the budget is skipped, not split.
3. **Acceptance.** A trained member keeps its candidates only if its
   guarded -O2 build with them gets more of the 500 selection images right
   (top-1, on the NPU) than its guarded build without them. A synthetic
   member has no labels and keeps them only if the computed output SQNR
   rises. Otherwise its policy is empty.

No step reads an ImageNetV2 image or result. The budget and the threshold
were set before any sensitivity was computed; the threshold is ADR 0055's
and the budget keeps -O2 an INT8 level: at least nine in ten contractions
stay INT8.

**The mechanism.** `npu-quantize` gained a `keep-float` option, a list of
op names (the ONNX node names the importer puts in each op's location).
A named op keeps its float weights and float input; the statistics file
is unchanged, since it was written for the whole policy. A name that is
not an op the policy quantizes is refused, so a typo cannot leave a
policy silently empty (`test/Transforms/keep-float.mlir`).

**Why not per channel activations, or CLE.** Both would change the
quantized arithmetic Intel's compiler receives, and per channel
activation FakeQuantize is outside what ADR 0038 lowers. Keeping a layer
in f16 uses a route every -O0 build already exercises. Cross layer
equalization is optional in the brief and was not attempted.

## Results

To be filled from `experiments/p8/mixed_precision/`.

## Consequences

- The -O2 build of a member with an accepted policy is INT8 with a few
  f16 contractions; its cell precision is `int8-<config>-mp`.
- The guard (ADR 0050) runs on the build as -O2 makes it; the kept
  contractions have no quantizer, so the differential and the profile
  check cover the rest.
