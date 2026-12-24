<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# Prediction: INT8 against FP16 device time, an ablation of Intel's compiler

- **id:** p7-int8-latency
- **written:** 2026-12-24
- **result field:** `metrics.device_us.median` of each `<member>-O0-int8-<config>-latency` cell over that of the same member's `<member>-O0-fp16-latency` cell, both sessions of `experiments/p7/latency/`, taken as the median over the two sessions of each ratio; the same for `<member>-O0-int8-nncf-latency`; `metrics.throughput` at 4 in flight, same ratio; the warm compile time ratio
- **direction:** INT8 is faster than FP16 on the two large plain convolution networks and by less, or not at all, on the networks whose time is in depthwise convolutions, SHAVE activations and DMA; the seven small synthetic CNNs, whose device time is mostly the fixed cost of an inference, do not change by much; NNCF's model is at least as fast as this project's headline INT8 build
- **magnitude bracket:** INT8 (headline config) over FP16 device time: `resnet18` 0.40 to 0.85; `mobilenet_v2` 0.60 to 1.05; `mobilenet_v3_small` 0.70 to 1.15; `efficientnet_b0` 0.65 to 1.10; each synthetic CNN 0.80 to 1.20, and their median 0.85 to 1.10. NNCF over this project's INT8, device time: 0.60 to 1.05 for each trained member. Throughput at 4 in flight, INT8 over FP16: the reciprocal of the device time ratio within plus or minus 0.15. Warm compile time, INT8 over FP16: 0.8 to 1.6 for each member
- **answered at:** P7

## Hypothesis

Written before any INT8 latency, throughput or compile cell has run. The
INT8 blobs have been compiled for the D-0080 guard, whose reports keep a
per layer profile with times; I have not read those times, nor the blob
sizes, before writing this. What I know: the FP16 device times of the
README (P5); that the DPU's int8 MAC rate is taken to be twice its fp16
rate (the usual ratio for Intel's NPUs, an assumption, not measured here);
and from P1 to P6 that the -O0 lowering of an
activation quantizer is a FakeQuantize the compiler fuses into the
convolution that produces its input (P7's D-0080 probes).

**Why the large convolution networks gain.** Nearly all of `resnet18`'s
MACs are in 3x3 convolutions, which run on the DPU; int8 halves both
the MAC time and the weight and activation bytes moved. Not all of that
reaches the device time: the first convolution reads an FP16 image (the
entry Convert and its FakeQuantize stay), the classifier is small, and
the compiler's tiling at -O0 is not tuned for int8. Hence a bracket that
reaches 0.40 at best and 0.85 at worst.

**Why the mobile networks gain less.** Depthwise convolutions are bound by
data movement, not MACs; the SiLU, hard swish and sigmoid of
`efficientnet_b0` and `mobilenet_v3_small` run on SHAVE in FP16 whatever
the convolution does, and each of them sits between a dequantize and a
quantize the compiler must honour, which can add conversions. So the ratio
may come out above 1 for `mobilenet_v3_small`, the smallest of them.

**Why the synthetic CNNs barely move.** At 25 to 53 us, most of their
device time is the fixed cost of an inference and the Converts at the
boundary, which INT8 does not change.

**Why NNCF is faster or equal.** NNCF quantizes more of the graph (the
residual additions, pools, the inputs of the activations) so fewer FP16
islands remain, and its graph is OpenVINO's own import, which the
compiler's patterns were written for.

## What would falsify it

Any member's ratio outside its bracket; the synthetic median outside 0.85
to 1.10; any NNCF ratio outside 0.60 to 1.05; any throughput ratio more
than 0.15 from the reciprocal of its device time ratio; any warm compile
ratio outside 0.8 to 1.6. Each point is answered on its own.

## How this gets checked

`scripts/run_benchmarks.py prepare` builds three work directories (FP16,
`--quantize experiments/p7/headline.json`, `--nncf`), then `latency
--warmup-ms 2000 --prediction p7-int8-latency` runs two sessions of the
FP16, INT8 and NNCF cells into `experiments/p7/latency/`, at a commit that
descends from this one, plus `throughput` and `compile` cells. The answer
goes in docs/QUANTIZATION.md and the engineering log, each point marked met
or not. This file is not edited after it lands; `test_predictions.py`
checks that.
