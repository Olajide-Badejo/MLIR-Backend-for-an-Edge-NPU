<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# 58. SHAVE to DPU at -O2: the hard sigmoid folds into its convolution; attention and normalization have no DPU route

- **Status:** Accepted
- **Date:** 2026-12-25
- **Phase:** P8, release 3.0.0
- **Diataxis type:** explanation

## Context

Spec Section 13 asks -O2 for SHAVE to DPU rewrites chosen from measured
profiles, each exact or within the tolerance, lit tested, and kept only if
the ablation shows a gain and the profile shows the layer moved. The
profiles are P6's FP16 validation cells and P7's INT8 cells, which record
per layer the execution unit and the DPU, SHAVE and DMA busy time.

## Decision

**What the profiles show on SHAVE.** Busy time summed over the layers of
each type (and over the SHAVE units a layer uses), medians of session 1
of the committed cells (`experiments/p6/validation/s1/` for ViT-Tiny,
`experiments/p7/latency/s1/` for `mobilenet_v3_small`):

| Member | Layer type on SHAVE | Layers | SHAVE busy | Has a DPU route? |
|---|---|---|---|---|
| `vit_tiny_patch16_224` (device time 950 us) | ScaledDotProductAttention | 12 | 1576 us (DPU 242 us) | no: its matrix products already run on the DPU inside the layer; the softmax between them has no DPU form |
| `vit_tiny_patch16_224` | MVN (layer normalization) | 25 | 730 us | no: the square root and the division stay on SHAVE in any form, and OpenVINO ships a transformation (MVNFusion) that recognizes the decomposed form; not measured here |
| `mobilenet_v3_small` INT8 (device time 145 us) | HSigmoid | 9 | 40.5 us (FP16: 46 us) | yes: a clamp after a convolution is fused on the DPU |
| five synthetic members | Result | 1 each | 2 to 4 us | no: it is the output copy |

**The rewrite chosen.** `hard_sigmoid(y) = clamp(alpha y + beta, 0, 1)`.
When `y` is a convolution with constant filter and bias that nothing else
reads, `alpha y + beta` is the same convolution with `alpha W` and
`alpha b + beta`, and the hard sigmoid becomes a clamp, which Intel's
compiler fuses into the DPU convolution as it does every ReLU. In
`mobilenet_v3_small` each of the nine hard sigmoids is the gate of a
squeeze and excitation block and reads such a convolution. The pass is
`npu-fold-hard-sigmoid`; its rounding is one f32 rounding per weight,
below the f16 rounding the tolerance covers.

**Why it runs before quantization.** The calibration keys are op indices.
The pass changes constants in place and puts the clamp in the hard
sigmoid's slot, so no op moves and the committed calibration file still
applies; the convolution's output is not quantized, since a hard sigmoid
reads it.

**Not attempted.** Decomposing ScaledDotProductAttention into two matrix
products and a softmax would move nothing to the DPU that is not there:
the profile shows the products already on it, and the softmax stays on
SHAVE whatever form it arrives in. It would also need a softmax op in the
ovir dialect. The prediction file records the expectation for the fold
alone.

## Results

**Device time, `mobilenet_v3_small`, O2 against O2-no-fold-hard-sigmoid**
(both DRIVER): median ratio 0.938 (session 1 0.943, session 2 0.932),
envelopes apart: a gain of 6 percent, about 9.6 us of 153.7. Host latency
1.069, no change beyond the overlap.

**Profile.** `HSigmoid` layers on SHAVE go from 9 (42.1 us of SHAVE busy
time) to 0. Both conditions of ADR 0060 hold, so the fold stays in -O2.

**What else the fold touches.** No other member has a hard sigmoid read
by a convolution, so the fold changes no other module (the leave one out
variant exists only for `mobilenet_v3_small`).

**A guard failure it exposes.** With the fold and without the mixed
precision policy, the quantizer `node_mean_4/dequantize` of
`mobilenet_v3_small` shows no device change on the guard's inputs under
DRIVER, and the D-0080 guard fails the build (D-0099). P8 read this as an
upstream drop; P9 showed the pair is in the blob, inert on the device at
the guard's inputs only (D-0100). The shipped -O2 build (fold and policy) and the build
without the fold both pass their guards.

**The prediction** (`p8-o2-latency`, fold part): ratio, verdict and
profile all met.

**Not attempted, and why.** Decomposing attention, as above. Decomposing
MVN (layer normalization) into reductions and elementwise ops would not
move work to the DPU either, for the reason in the table above: the
square root and the division stay on SHAVE in any form, and OpenVINO's
MVNFusion turns the decomposed form back into MVN. Neither is built;
the CPU measurement of one attention layer (ADR 0061) is the evidence on
where attention could run instead.
