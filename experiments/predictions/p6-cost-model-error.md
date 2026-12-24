<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# Prediction: the cost model's error on the suite's profiles

- **id:** p6-cost-model-error
- **written:** 2026-12-24
- **result field:** `busy_by_layer_type.<type>.median_ape`, `busy_by_layer_type.<type>.p90_ape`, `busy_all_layers.median_ape`, `dma_by_layer_type`, `device.median_ape`, `device.bias_pct`, `members.<member>.ape` and `members.<member>.signed_pct` in `experiments/p6/validation_error.json`
- **direction:** the model fitted on single op sweep models misses the suite's layers by more than it misses the sweep's (in sample, 9 percent median for convolutions, 13 percent for a sweep model's device time); DMA busy time is missed by more than busy time on a layer's own engine; whole model device time is overpredicted for the large members, because the model adds up layers that the compiler overlaps
- **magnitude bracket:** median APE of busy time on the layer's own engine: Convolution/DPU 12 to 35 percent; MatMul/DPU 10 to 35; GroupConvolution/DPU 15 to 45; Add/DPU 20 to 60; Multiply/DPU 20 to 60; AvgPool/DPU 25 to 80; MVN/Shave 10 to 40; ScaledDotProductAttention/Shave 3 to 25; HSigmoid/Shave 20 to 80; Convert/DMA 5 to 40; Transpose/DMA 15 to 70; all layers pooled 15 to 45; median APE of DMA busy time over all layers with DMA work 25 to 80; whole model device time from the IR alone, median APE over the 38 members 12 to 40 percent, worst member 50 to 300 percent, median signed error between minus 10 and plus 40 percent, and overpredicted for at least 4 of the 6 members with the most layers
- **answered at:** P6

## Hypothesis

Written after the cost model was calibrated (`python/npu_cost/constants_5010.json`
and `experiments/p6/calibration.json`, committed at fe0637b) and before
the validation sessions run. I have computed no prediction of the model
for any suite member before writing this, and I have not looked at the
DPU, SHAVE or DMA busy time of any suite layer except in the four P5 raw
profiles (efficientnet_b0, mobilenet_v3_small, vit_tiny_patch16_224,
lenet) that I read to choose the validation target, before the model had
a form. I have seen the suite's P5 device times: they are in the README.

**What the model knows.** Every constant was fitted on 152 single op sweep
models measured twice (`experiments/p6/sweep/s1`, `s2`). In sample, the
median absolute percent error of busy time on a layer's own engine is 9.2
percent for convolutions, 7.6 for MatMuls, 11.4 for depthwise
convolutions, 21.8 for elementwise Adds, 18.2 for broadcast Multiplies,
22.3 for pools, 14.6 for MVN, 5.2 for attention, 37.3 for the other SHAVE
layers and 8.3 for Converts; DMA busy time is missed by 13 to 32 percent
per group; a sweep model's device time by 12.7 percent (p90 29.3).

**Why the suite is harder.** Three differences between a sweep model and
a suite layer the sweep cannot show:

1. **Nearly every sweep layer reads a graph input or writes a graph
   output** (all but the inner layers of the attention, layer norm and
   INT8 models), so its activations are in this project's NCHW layout at
   one end or both; most of the suite's layers read and write the
   compiler's own layout inside the graph. The layout work the sweep's layers did is in their fitted rates.
2. **A suite layer carries fused work** the sweep layer did not: a bias,
   an activation, a folded batch norm, a SiLU.
3. **Layers in a graph overlap.** The compiler prefetches the next layer's
   weights and activations while one computes; the model's wall time adds
   each layer's time to the next, with parallelism fitted on models of one
   layer. So DMA busy per layer is the least predictable quantity, and
   whole model time should come out high for the members with many
   layers.

The members whose layer list the inventory's fusion rules predict exactly
(17 of 38 from the P5 layer lists) are the simple ones; the device time
from the IR alone carries the misses of that list (a Result layer not
predicted, an input Convert predicted as its own layer that the compiler
folded) on top of the per layer error.

**The pools.** The pool class has an 11 us fixed cost fitted on sweep
pools of 0.2 to 4 MB; the suite's pools are mostly global average pools
of squeeze and excitation blocks, much smaller. Their bracket is the
widest, with a positive bias expected.

## What would falsify it

Any per type median outside its bracket; a pooled median outside 15 to
45 percent; a DMA median outside 25 to 80 percent; a whole model median
outside 12 to 40 percent, a worst member outside 50 to 300 percent, a
median signed error outside minus 10 to plus 40 percent; fewer than 4 of
the 6 members with the most profiled layers overpredicted. Each point is
answered on its own.

## How this gets checked

`scripts/run_benchmarks.py latency --prediction p6-cost-model-error` runs
two sessions over the 38 members at a commit that descends from this
one, into `experiments/p6/validation/`; every result file names this
prediction by `prediction_id` and by the commit that added it.
`python -m npu_cost validate` writes `experiments/p6/validation_error.json`
from them, the committed constants and the suite inventory, and CI
recomputes it (`test_cost_model.py`). The answer goes in ADR 0046 and the
engineering log, each point marked met or not. This file is not edited
after it lands; `test_predictions.py` checks that.
