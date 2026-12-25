<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# 58. SHAVE to DPU at -O2: the hard sigmoid folds into its convolution; attention and normalization have no DPU route

- **Status:** Proposed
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

To be filled.
