<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# 57. Mixed precision at -O2: the layers whose quantizer alone breaks the output stay float

- **Status:** Accepted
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

**Sensitivity and candidates** (`experiments/p8/mixed_precision/<member>.json`,
`policy.json`). No synthetic CNN and not `resnet18` has a quantizer below
20 dB alone (the lowest: `dilated_stack`'s input at 37.0 dB, `resnet18`'s
`node_relu_14` at 29.2 dB), so their policies are empty without a device
run.
- `mobilenet_v3_small`: output 2.47 dB; its stem quantizer `n0` alone
  2.51 dB, then 53 more between 18.1 and 20 dB. Budget 5 of its
  contractions: the first depthwise convolution and four more.
- `efficientnet_b0`: output 9.86 dB; ten quantizers below 20 dB, the stem
  SiLU `node_silu` lowest at 13.40 dB. Budget 8, filled by the eight
  lowest.
- `mobilenet_v2`: output 18.07 dB, and 53 quantizers between 19.1 and 20
  dB, none a culprit: every quantizer alone is close to the whole. Budget
  5.

**Acceptance on the selection split** (500 images, NPU, guarded; kept
under `experiments/p8/mixed_precision/acceptance/`):

| Member | With the candidates | Without | Decision |
|---|---|---|---|
| `mobilenet_v3_small` | 365 | 93 (the P7 headline build, D-0099) | accepted, 5 contractions in f16 |
| `efficientnet_b0` | 426 | 419 | accepted, 8 contractions in f16 |
| `mobilenet_v2` | 364 | 366 | rejected, policy empty |

**The deviation.** The -O2 build of `mobilenet_v3_small` without the
policy fails its guard: the quantizer at `node_mean_4` shows no device
change on the guard's inputs (D-0099, which P8 read as a drop; P9 showed
the pair is in the blob, D-0100). A number of it may not exist, so the comparison uses the
guarded build without the policy that exists, P7's headline build, whose
blob is byte identical to -O2 without the fold and the policy. This case
was added to the tool when it arose, after the rule was committed; it
changes nothing about which images or splits were read.

**ImageNetV2** (`experiments/p8/accuracy/summary.json`, 10000 images,
measured after `p8-mixed-precision-accuracy` landed; deltas paired, 95
percent intervals):

| Member | -O2 top-1 | minus FP32 | minus the P7 headline |
|---|---|---|---|
| `resnet18` | 56.91 | -0.36 [-0.60, -0.12] | 0.00, 0 gained and 0 lost (same blob) |
| `mobilenet_v2` | 59.63 | -0.04 [-0.39, +0.31] | 0.00, 0 gained and 0 lost (same blob) |
| `mobilenet_v3_small` | 53.77 | -0.95 [-1.38, -0.52] | +44.51 [+43.49, +45.53] |
| `efficientnet_b0` | 65.73 | -0.32 [-0.66, +0.02] | +1.93 [+1.44, +2.42] |

**The prediction**, answered point by point: `efficientnet_b0` against
FP32 (bracket -2.0 to +0.3) and against the headline (-0.3 to +2.5) are
met, and so are `resnet18` and `mobilenet_v2` (0 gained, 0 lost). The two
`mobilenet_v3_small` points are not: it recovered slightly more than
predicted, -0.95 against FP32 (bracket -8.0 to -1.0) and +44.51 against
the headline (bracket +36.0 to +44.5). Four of six met.

## Consequences

- The -O2 build of a member with an accepted policy is INT8 with a few
  f16 contractions; its cell precision is `int8-<config>-mp`.
- The guard (ADR 0050) runs on the build as -O2 makes it; the kept
  contractions have no quantizer, so the differential and the profile
  check cover the rest.

## Correction (2026-12-25, P9, D-0100)

The P9 recheck (`experiments/p9/d0093-recheck/`) found every pair the guard called dropped in its blob: compiled with and without the pair, the two blobs' NPU outputs differ on 4 to 22 of 28 inputs in all nine cases (eight of P7, one of P8). A zero device change on the guard's four inputs at one scale showed the pair inert on the device at those inputs, not absent; its effect there is mostly rounding that reaches the outputs only where it tips a later quantizer. D-0093 and D-0099 are not compiler defects as far as shown, and the guard's verdict is now named `device_inert`.

**The consequence for this ADR, stated plainly.** The build
`O2-no-mixed-precision` of `mobilenet_v3_small` was excluded on a basis
that does not hold: its pair is in its blob. It stays excluded for 3.0.0,
because the gate is conservative and no number of it was measured, so the
release still has no mixed precision comparison for `mobilenet_v3_small`
(ADR 0060), and the acceptance step's comparison against the P7 headline
build stands as recorded. Measuring that build is post-release work.
