<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# 55. The INT8 accuracy audit: the collapses come from the policy and the method, and NNCF's failures from the compiler

- **Status:** Accepted
- **Date:** 2026-12-24
- **Phase:** P7, release 3.0.0 (the audit before merge)
- **Diataxis type:** explanation

## Context

P7 left three collapses in this project's INT8 builds:
- `mobilenet_v3_small` collapses in every configuration (9.26 percent
  ImageNetV2 top-1 at the headline, against 54.72 for FP32).
- `efficientnet_b0` collapses at min-max and at the symmetric
  configurations.
- `mobilenet_v2` collapses at both entropy configurations (0.21 and 0.32
  percent).

P7 put these down to the method or the networks without checking that
against anything independent. It also said NNCF's models were wrong on
the NPU for three members and left the cause "not located" (D-0089).
Before P7 merges, an audit has to answer two questions for each collapse:
- Is it a defect of this project?
- Or is it what per tensor post-training quantization does to that
  network?

The audit also has to say whether NNCF's failures belong to NNCF or to
Intel's compiler.

## Decision

**What decides.** A collapse is this project's defect if any of these
holds:
- An independent implementation of the same policy does not collapse.
- The IR computes something other than the reference interpreter's
  module.
- The NPU computes something other than the CPU.

Otherwise it is a property of the policy or the method, and is
documented as such.

**Only the Imagenette selection split.** The audit reads the 500
selection images, which calibration never sees (law 4), and nothing else.
482 of them are ImageNet training images, which the torchvision models
saw, so every selection figure here is relative, not an estimate of
accuracy on unseen images (ADR 0048). The verdicts rest on comparisons
on the same images (tool against tool, device against CPU, a quantizer
in float against as built), so they stand.
No ImageNetV2 image or result is read by `scripts/crosscheck.py`,
`scripts/quant_audit.py` or `scripts/nncf_attribution.py`.

**The CPU cross-check** (`scripts/crosscheck.py`). Three tools quantize
the same FP32 ONNX file on the same 300 calibration images, and each
result is scored on the selection split on the CPU:
- onnxruntime 1.32.0 `quantize_static`, QDQ, set as close to this
  project's policy as it can express:
  - weights per output channel, symmetric int8;
  - activations per tensor;
  - only the inputs of Conv, Gemm and MatMul quantized;
  - its MinMax, Percentile 99.99 and Entropy calibrators.
- NNCF 3.5.0's default models of P7 on OpenVINO's CPU plugin, f32.
- This project's eight builds, the `-O0` IR the NPU runs, on the CPU
  plugin, f32.

All of it sits beside this project's NPU selection runs and FP32, with
the top-1 delta paired on the same images. Every per image file and
`experiments/p7/crosscheck/summary.json` are committed, and pytest
recomputes the summary in CI.

**Localization** (`scripts/quant_audit.py localize`, `npu_quant.audit`).
Everything runs in the reference interpreter, float64. It measures the
output SQNR against the float module on the 16 SQNR images of
`scripts/sqnr.py`, for:
- the whole INT8 module;
- weights only;
- activations only;
- each activation quantizer alone;
- each layer's weights alone.

An activation quantizer that alone takes the output below 20 dB is a
culprit (or the lowest one, if none does). For each culprit it records:
- the calibration statistics, the chosen range, the scale, the zero point
  and the f16 limits;
- the distribution per channel on 50 selection images, the levels each
  channel spans, and its starved and outlier channels;
- the consuming convolution's weight scales, axis and layout.

Two counterfactuals are scored on all 500 selection images: the culprits
in float, and the culprits quantized per channel.

**Entropy** (`scripts/quant_audit.py entropy`). On the committed
histograms it compares this project's KL threshold with three others:
- TensorRT's search as published (Migacz, GTC 2017, in MXNet's form: 128
  levels, the remainder in the last chunk, smoothing);
- NVIDIA pytorch-quantization's `_compute_amax_entropy`;
- onnxruntime's entropy calibrator, at its defaults and at 2048 bins.

**NNCF** (`scripts/nncf_attribution.py`). NNCF's models are compared on
the CPU and the NPU with one thing changed at a time, and a minimal graph
reproduces the trigger with PLUGIN and DRIVER.

**No change of policy.** None of the collapses is a defect, so the float
policy (ADR 0049), the methods (ADR 0048) and the headline rule (ADR
0052) stay as they are. Every INT8 model and number of P7 stands. The
audit found three defects, each fixed with a red test first, and none
changed a verdict:
- D-0096, in the NNCF check's bypass;
- D-0097 and D-0098, in the audit's own tool.

Quantizing depthwise inputs per channel, or keeping those layers
in f16, is mixed precision, which is P8's work. The counterfactuals below
are the evidence P8 starts from.

## Results

### The cross-check (selection top-1 of 500, percent)

All figures are from `experiments/p7/crosscheck/summary.json`. The
settings and versions:
- onnxruntime 1.32.0 on its CPU execution provider;
- NNCF 3.5.0 and OpenVINO 2026.5.1, CPU plugin at f32;
- the NPU runs are P7's selection runs, each built by its member's
  compiler type (ADR 0054).

A `-` in the NPU column marks a configuration whose guard failed, so it
was not run (a quantizer inert on the device at the guard's inputs; P7
read it as dropped by the compiler, which D-0100 corrected). onnxruntime has no MSE calibrator. "2048 bins" is
onnxruntime's entropy at 2048 histogram bins and 255 quantized bins,
because its defaults hardly search (see below).

**`resnet18`** (FP32 75.4; NNCF on the CPU 75.6; this project's NPU runs with PLUGIN):

| Configuration | This project, NPU | This project's IR, CPU | onnxruntime, CPU |
|---|---|---|---|
| `minmax-symmetric` | 76.2 | 76.0 | 76.2 |
| `minmax-asymmetric` | 76.6 | 76.0 | 77.0 |
| `percentile-symmetric` | 76.4 | 76.2 | 75.4 |
| `percentile-asymmetric` | 76.4 | 75.8 | 76.2 |
| `mse-symmetric` | 76.8 | 76.6 | no MSE |
| `mse-asymmetric` | 76.2 | 76.2 | no MSE |
| `entropy-symmetric` | 72.4 | 72.8 | 76.0 |
| `entropy-asymmetric` | 72.2 | 72.0 | 76.4 |
| `entropy-symmetric`, 2048 bins | - | - | 33.4 |
| `entropy-asymmetric`, 2048 bins | - | - | 32.6 |

**`mobilenet_v2`** (FP32 72.8; NNCF on the CPU 73.6; this project's NPU runs with PLUGIN):

| Configuration | This project, NPU | This project's IR, CPU | onnxruntime, CPU |
|---|---|---|---|
| `minmax-symmetric` | 73.2 | 72.6 | 72.0 |
| `minmax-asymmetric` | 72.8 | 73.2 | 72.8 |
| `percentile-symmetric` | 72.4 | 72.6 | 72.2 |
| `percentile-asymmetric` | 73.0 | 72.6 | 72.2 |
| `mse-symmetric` | 73.0 | 72.8 | no MSE |
| `mse-asymmetric` | 73.0 | 73.0 | no MSE |
| `entropy-symmetric` | 0.0 | 0.0 | 73.2 |
| `entropy-asymmetric` | 0.2 | 0.2 | 72.4 |
| `entropy-symmetric`, 2048 bins | - | - | 0.0 |
| `entropy-asymmetric`, 2048 bins | - | - | 0.0 |

**`mobilenet_v3_small`** (FP32 74.4; NNCF on the CPU 76.0; this project's NPU runs with DRIVER):

| Configuration | This project, NPU | This project's IR, CPU | onnxruntime, CPU |
|---|---|---|---|
| `minmax-symmetric` | - | 5.4 | 3.6 |
| `minmax-asymmetric` | 4.6 | 4.2 | 4.4 |
| `percentile-symmetric` | 5.4 | 7.2 | 4.8 |
| `percentile-asymmetric` | 18.6 | 18.6 | 10.4 |
| `mse-symmetric` | 4.6 | 4.6 | no MSE |
| `mse-asymmetric` | 5.6 | 6.0 | no MSE |
| `entropy-symmetric` | 13.8 | 13.8 | 1.2 |
| `entropy-asymmetric` | 14.4 | 14.4 | 4.0 |
| `entropy-symmetric`, 2048 bins | - | - | 0.0 |
| `entropy-asymmetric`, 2048 bins | - | - | 0.2 |

**`efficientnet_b0`** (FP32 87.0; NNCF on the CPU 72.0; this project's NPU runs with DRIVER):

| Configuration | This project, NPU | This project's IR, CPU | onnxruntime, CPU |
|---|---|---|---|
| `minmax-symmetric` | 3.0 | 3.2 | 4.4 |
| `minmax-asymmetric` | 52.6 | 53.8 | 55.4 |
| `percentile-symmetric` | 64.8 | 63.4 | 65.0 |
| `percentile-asymmetric` | 83.8 | 82.6 | 82.2 |
| `mse-symmetric` | 54.4 | 50.8 | no MSE |
| `mse-asymmetric` | - | 76.2 | no MSE |
| `entropy-symmetric` | 80.4 | 80.2 | 25.8 |
| `entropy-asymmetric` | - | 83.8 | 65.2 |
| `entropy-symmetric`, 2048 bins | - | - | 65.2 |
| `entropy-asymmetric`, 2048 bins | - | - | 72.4 |

What the table shows:
- **Where the NPU differs from the IR on the CPU,** it is by at most 3.6
  points (`efficientnet_b0` at `mse-symmetric`), and mostly by 0 to 2. The
  NPU is not where the collapses come from.
- **Where onnxruntime can express the configuration,** it collapses with
  this project's: `mobilenet_v3_small` in every configuration, and
  `efficientnet_b0` at `minmax-symmetric` (4.4) and `minmax-asymmetric`
  (55.4).
- **onnxruntime's entropy collapses `mobilenet_v2` too** when it actually
  searches, at 2048 bins.
- **Only NNCF survives `mobilenet_v3_small`** (76.0). It quantizes
  depthwise inputs per channel.

### `mobilenet_v3_small`: one quantizer

At the headline, `percentile-asymmetric`, the module's output SQNR is
2.44 dB. With weights only it is 18.79 dB, and with activations only 2.16
dB.
- **One activation quantizer alone takes the output to 2.22 dB.** It is
  `n0`, the stem's hard swish (`op:3`), feeding the first depthwise 3x3
  convolution `node_Conv_507` (16 channels).
- Every other activation quantizer alone stays at 24.9 dB or above.
- Four are inert. The dead squeeze and excitation ReLU of D-0090 gives
  output identical bit for bit.

The culprit, `op:3`:
- **Calibration:** the range is [-0.375, 97.80] on the 300 calibration
  images. Percentile asymmetric keeps [-0.375, 33.23]: scale 0.1318,
  zero point 3, stored `ui8`, f16 limits [-0.3953, 33.22]. Min-max
  asymmetric gives scale 0.3850 and zero point 1. onnxruntime's MinMax
  gives the same scale and zero point.
- **The distribution on 50 selection images**, per channel:
  - Channel 11 reaches 95.1. It alone sets the range, and it is the
    outlier channel.
  - Channels 6, 7, 12, 13 and 14 each vary by less than 0.3 (none goes
    past 0.91), so they span 1.6 to 2.2 levels of the 255.
- **The weights:** those five channels' depthwise weights reach 24.6,
  4.9, 16.7, 22.3 and 13.4, where the BN fold made them large. Channel
  11's reach only 0.054. So the rounding of a two level channel is
  multiplied by the largest weights in the layer.
- **The weight layout is right:** shape (16, 1, 3, 3), group 16, scales
  on axis 0, one per output channel, and the scales equal onnxruntime's
  up to the f16 round up.

The counterfactuals on 500 selection images:
- As built: 92 correct (18.4 percent). The NPU and the CPU plugin give 93.
- With that one quantizer in float: 366 correct (73.2 percent). FP32
  gets 372.
- With it quantized per channel: also 366 correct.

At `minmax-asymmetric` the same quantizer is the culprit:
- Scale 0.3850 and zero point 1. Eleven of the 16 channels span fewer
  than 16 levels, and the five small channels fewer than one.
- Alone it takes the output to 1.45 dB.
- A second, milder culprit is `node_relu_2` (16.35 dB). One of its 72
  channels (channel 49) sets its range of 25.4, and 12 channels span fewer
  than 16 levels.
- As built the model scores 23 of 500 (4.6 percent, as on the NPU).
- With the two in float it scores 372 (74.4 percent, FP32's figure), and
  with them per channel 370.

**Verdict: not a defect.** It is what per tensor activation quantization
does at a depthwise input whose channels differ in range by a factor of
100. onnxruntime with the same policy collapses the same way, and so does
the IR on the CPU, so the NPU is not the cause. NNCF survives because it
quantizes depthwise inputs per channel.

### `efficientnet_b0` at min-max: the same pattern

At `minmax-asymmetric`
(`experiments/p7/audit/efficientnet_b0-minmax-asymmetric.json`):
- The module's output SQNR is -0.72 dB. With weights only it is 20.66 dB,
  and with activations only -0.35 dB.
- **The stem's SiLU output (`node_silu`, `op:4`) alone takes the output to
  1.28 dB.** It feeds the first depthwise convolution, `node_Conv_780`
  (32 channels).
- Nine more quantizers alone go below 20 dB, from 10.2 to 18.8 dB. Every
  other one stays at 21.5 dB or above.
  - Six of the nine are SiLU outputs that feed later depthwise
    convolutions.
  - Three are the scaled outputs of squeeze and excitation blocks, which
    feed 1x1 convolutions.
- `op:4`'s calibration range is [-0.278, 112.5], with scale 0.4424, zero
  point 1, `ui8`, and f16 limits [-0.4424, 112.4]. onnxruntime's MinMax
  sets the same range.
- On the selection images, channel 3 reaches 103 and alone sets the range.
  Channels 12, 13 and 17 span 1.3, 0.4 and 1.0 levels, and their
  depthwise weights reach 17.2, 76.1 and 11.0. The weights are (32, 1, 3,
  3), group 32, scales on axis 0.
- On 500 selection images:
  - as built: 271 correct (54.2 percent; the NPU gives 263, the CPU 269);
  - with the ten culprits in float: 432;
  - with the ten per channel: also 432;
  - FP32: 435.

At `minmax-symmetric`
(`experiments/p7/audit/efficientnet_b0-minmax-symmetric.json`, run with
`--skip-weights`):
- The output SQNR is -1.41 dB, and 20.58 dB with weights only.
- 16 culprits, all SiLU or squeeze and excitation outputs: 11 feed
  depthwise convolutions and 5 feed 1x1 convolutions. Alone they give 2.76
  to 19.7 dB, and every other quantizer stays at 22.2 dB or above.
- A SiLU output dips to -0.278, so symmetric quantization stores it `i8`,
  with scale `a / 127` over [-112.5, 112.5]. That spends half of the 255
  levels on a side the tensor barely reaches, which doubles the step of
  the asymmetric configuration. In the stem's output, 19 of the 32
  channels span fewer than 16 levels.
- As built: 18 of 500 (the NPU gives 15, the CPU 16, and onnxruntime 22
  at the same configuration).
- With the culprits in float: 420. With them per channel: 424.

**Verdict: not a defect.** It is the same mechanism as in
`mobilenet_v3_small`: a per tensor range at a depthwise input, set by one
channel, in a network whose BN fold gave narrow channels large weights.
At `minmax-symmetric`, the `i8` storage also halves the levels.
onnxruntime collapses with it at both min-max configurations (4.4 and
55.4). Percentile asymmetric, the headline, clips the outlier and
recovers most of the loss (83.8 percent on the NPU).

### `mobilenet_v2` at entropy: TensorRT's method on ReLU6

At `entropy-symmetric`
(`experiments/p7/audit/mobilenet_v2-entropy-symmetric.json`):
- The module's output SQNR is -0.77 dB. With weights only it is 19.34 dB,
  and with activations only -0.78 dB.
- 21 activation quantizers each alone take the output below 20 dB, the
  worst to 0.05 dB. Every other one stays at 21.5 dB or above.
  - 20 of the 21 are ReLU6 outputs.
  - The last is the classifier's input.
- KL keeps 0.96 to 4.40 of these tensors' range. Thirteen of the ReLU6
  outputs keep less than 1.5 of their 6.0, and the classifier's input
  keeps 1.28 of 5.19.
- The NPU, the CPU plugin and the reference interpreter all give 0 of 500
  selection images as built. With the 21 culprits in float the model
  scores 358, and with them per channel also 358. FP32 gets 364.
- With every range from NVIDIA's pytorch-quantization search instead
  (`entropy --selection`), the model scores 364 of 500, FP32's figure, at
  14.0 dB.

At `entropy-asymmetric` the picture is the same
(`experiments/p7/audit/mobilenet_v2-entropy-asymmetric.json`):
- -0.33 dB output SQNR.
- 21 culprits, again 20 ReLU6 outputs and the classifier's input. The
  worst alone gives 0.33 dB, and every other quantizer stays at 20.8 dB or
  above.
- The windows end at 1.22 to 4.41.
- As built, the model scores 1 of 500 (the NPU and the CPU also give 1).
  With the culprits in float it scores 357, and with them per channel
  also 357.

Nothing here is wrong with the weights, the pass, the lowering or the
device. The ranges themselves are what the entropy method chose.

The thresholds on the committed histograms, in the activation's units
(`experiments/p7/audit/mobilenet_v2-entropy.json`):

| Tensor (consumer) | This project | TensorRT, 128 levels | TensorRT, this project's levels | pytorch-quantization | This project, first bin replaced | onnxruntime, defaults | onnxruntime, 2048 bins |
|---|---|---|---|---|---|---|---|
| `op:52` (`node_Conv_837`) | 1.488 | 0.747 | 2.997 | 4.397 | 4.714 | 6.000 | 0.750 |
| `op:64` (`node_Conv_843`) | 0.958 | 0.747 | 1.497 | 4.087 | 4.251 | 6.000 | 0.750 |
| `op:72` (`node_Conv_847`) | 1.494 | 2.622 | 1.497 | 6.000 | 6.000 | 6.000 | 2.244 |
| `op:202` (`node_linear`) | 1.281 | 0.646 | 1.294 | 3.220 | 3.352 | 3.402 | 0.419 |

The first three are ReLU6 outputs, with a maximum of 6.0. The last is the
classifier's input, with a maximum of 5.185. This project's search clips
13 of the network's 34 ReLU6 outputs below 1.5 of 6.0. In those 13, bin 0
holds 55 to 78 percent of all values.

How each implementation works:
- **TensorRT** (as published, and in MXNet's code):
  - a 2048 bin histogram of `|x|` over [0, max |x|];
  - 128 quantized bins for INT8;
  - candidate windows of 128 to 2048 bins;
  - the clipped mass added to the last bin of `P`;
  - `Q` built by merging the window into 128 chunks (the remainder in
    the last) and spreading each chunk's mass evenly over its nonempty
    bins;
  - both smoothed, the first minimum taken.
- **This project:**
  - the same histogram, windows and outlier rule;
  - 256 levels for a tensor never negative on the calibration images
    (`ui8`, ADR 0048) and 128 otherwise;
  - the chunks spread evenly with no remainder chunk;
  - an empty `Q` bin where `P` has mass costs as if it held 1e-12,
    instead of being smoothed.

For the ReLU6 outputs it clips, bin 0 holds 55 to 78 percent of all
values: every zero. A window keeps that spike in a chunk of its own only
while it is shorter than twice the levels. One bin wider, and the spike
is spread over two bins of `Q`. The divergence jumps, and the search stops just
short of that width, whatever it clips. TensorRT's 128 levels stop at 255
bins (0.747 of 6.0). This project's 256 stop at about 508 bins (1.49).
NVIDIA's later tool sets `bins[0] = bins[1]` before searching for exactly
this reason, and so keeps 3 to 6. onnxruntime's defaults (128 bins, 128
quantized bins) leave almost no search: its thresholds on `mobilenet_v2`'s
ReLU6 outputs are the maxima, as min-max gives, which is why its default
entropy does not collapse. At 2048 bins and 255 levels it collapses
`mobilenet_v2` to 0 of 500.

**Verdict: not a defect of this implementation.** It follows the
published method, and on most tensors it clips less than the method's
own 128 levels. The collapse belongs to the method on ReLU6 outputs. Neither the method nor
the policy is changed: the headline rule already keeps entropy out of
`mobilenet_v2`'s headline.

### SQNR above 100 dB

`mobilenet_v3_small`'s `node_conv2d_3` (187.7 dB) and `node_conv2d_14`
(106.4 to 107.5 dB) are the second 1x1 convolutions of two squeeze and
excitation blocks. On every SQNR image their inputs are 0, in float as
in INT8 (128 and 384 values, none nonzero). So their output is their
bias, and the only error is the i32 bias rounding at the scale
`s_in * s_w`. The SQNR of the bias alone equals the reported SQNR to the
digit (`experiments/p7/audit/mobilenet_v3_small-percentile-asymmetric-high-sqnr.json`).
**The values are real, not a defect.**

### NNCF: the compiler, not NNCF

`experiments/p7/nncf/attribution.json`, on the four guard images.
"Ratio" is the NPU's distance to the CPU over the whole effect of
bypassing the activation quantizers on the CPU. "Top-1" counts the images
whose top-1 class matches the CPU's.

| NNCF model | As NNCF built it | Activation quantizers made per tensor | Depthwise weight limits one per output channel |
|---|---|---|---|
| `mobilenet_v2` | 18.9, top-1 0 of 4 | 19.4, 0 of 4 | 1.44, 4 of 4 |
| `mobilenet_v3_small` | 4.58, 0 of 4 | 0.66, 0 of 4 | 0.83, 4 of 4 |
| `efficientnet_b0` | 4.05, 0 of 4 | 1.41, 0 of 4 | 0.93, 4 of 4 |

With the activation quantizers made per tensor, a ratio below 1 (0.66 for
`mobilenet_v3_small`) comes from a larger effect on the CPU, not from a
closer NPU. Its top-1 still matches on none of the four images.

How NNCF writes a depthwise weight quantizer:
- an f16 Constant, a Convert and a Reshape to the 5D layout;
- then a FakeQuantize whose limits have shape (G, 1, 1, 1, kw), which is
  one range per output channel and kernel column.

In the minimal graph, one depthwise 3x3 convolution with weights written
that way gives an NPU output 0.341 of the output's RMS away from the CPU.
This holds with any activation FakeQuantize or none, and for PLUGIN and
DRIVER alike. One range per output channel gives 0.0038, which is f16
error.

On the CPU, NNCF's models score:
- `resnet18`: 75.6 percent (FP32 75.4).
- `mobilenet_v2`: 73.6 (72.8).
- `mobilenet_v3_small`: 76.0 (74.4).
- `efficientnet_b0`: 72.0 (87.0).

**Verdict:** NNCF's models are right on the CPU. They are wrong on the
NPU because Intel's compiler miscomputes a legal weight FakeQuantize
whose limits vary along the kernel's last axis (D-0089, corrected). The
one exception is `efficientnet_b0`'s 15.0 point loss on the CPU, which is
NNCF's own result at its defaults.

### What onnxruntime cannot express

The cross-check matches the policy where onnxruntime allows it. Where it
does not:
- **No unsigned symmetric activations.** With `ActivationSymmetric`, an
  activation is int8 with scale `a / 127`, even when it is a ReLU's
  output. This project stores such a tensor `ui8` with `a / 255`, so
  onnxruntime's symmetric configurations have half the levels on
  nonnegative tensors.
- **No f16 parameters.** onnxruntime's scales are f32. This project
  rounds weight scales up to f16, floors them at 2^-14, and writes f16
  FakeQuantize limits (ADR 0038).
- **No MSE calibrator.** MSE is not cross-checked.
- **Percentile, asymmetric, cuts 0.005 percent on each side** (half of
  `100 - p` per side), where this project cuts 0.01 percent on each side.
  onnxruntime also returns a bin edge, where this project interpolates
  inside the bin.
- **Entropy is always symmetric.** onnxruntime's thresholds are (-t, t)
  even for `QUInt8`, and its windows are centred on 0. At
  `quantize_static`'s defaults (128 bins, 128 quantized bins) it starts
  with a single window. It gains a candidate only when a later chunk
  widens the range and adds bins, so it hardly searches. `entropy2048`
  (2048 bins, 255 quantized bins) is the run at this project's
  resolution.
- **Histograms are merged between chunks.** The calibrator is driven 50
  images at a time, and onnxruntime rebins its histogram when the range
  grows. This project builds each histogram over the whole calibration
  range.

## Consequences

- No INT8 model changed, so no prediction, ImageNetV2 run or latency cell
  was needed or taken. Every P7 number stands.
- NNCF's three reports were measured again after D-0096. All three still
  fail, and no reported number depended on them.
- P8 inherits the evidence for mixed precision. In `mobilenet_v3_small`
  at its headline, one per channel activation quantizer, at the first
  depthwise input, recovers the model on the selection split (73.2
  percent against FP32's 74.4). In `efficientnet_b0` at
  `minmax-asymmetric`, ten do (86.4 against 87.0). On the NPU, per channel
  activation FakeQuantize ops compute correctly in the minimal graph:
  0.0014 to 0.0061 of the RMS away from the CPU, unless the weights have
  limits per kernel column.
- D-0089 is worth reporting upstream with the minimal graph of
  `scripts/nncf_attribution.py`.

## Addendum (2026-12-27): the third column ran without those weight quantizers

The NNCF section above reads the third column, "Depthwise weight limits
one per output channel", as the NPU agreeing with the CPU, and the
minimal graph's 0.0038 as f16 error. Both are wrong. The upstream trace
of 2026-12-27, in Intel's public npu_compiler at 2504676 built from
source, found that SplitFakeQuant's "Legacy model" branch replaces a
weight FakeQuantize on a constant stored as a float, with limits that
are not one value and equal input and output ranges, by the unquantized
constant (`split_fake_quant.cpp` lines 431 to 457). The D-0089 impact
study measured it on these models (`scripts/d0089_impact.py`,
`experiments/p7/nncf/d0089-impact.json`, prediction `d0089-impact`):

- With the reduced limits, every reduced depthwise weight quantizer is
  dropped at `split-fake-quant`: 17 in `mobilenet_v2`, 11 in
  `mobilenet_v3_small`, 16 in `efficientnet_b0`. Those layers reach the
  DPU with f16 weights. The blobs are the ones the probe ran, and the
  self-built compiler's equal them apart from `info.compiler.hash`. So the
  third column is NNCF's models with their depthwise weights unquantized
  on the NPU, against the CPU computing them quantized.
- In the minimal graph, the "int8 weights" rows take the same branch:
  the depthwise convolution with no activation quantizer (0.0038) or a
  per channel one (0.0041), and the dense convolution (0.0061). The per
  kernel column row (0.341) keeps its FakeQuantize, which runs as a
  prebuilt SHAVE kernel that loses the per channel limits.

What stands: NNCF's models are right on the CPU, and the per kernel
column form that NNCF writes is what makes them wrong on the NPU (the
first column against the third). What does not: that the compiler
handles a per output channel weight quantizer on float weights. It
drops it. The Consequences bullet "per channel activation FakeQuantize
ops compute correctly in the minimal graph: 0.0014 to 0.0061" holds for
the activation quantizers, but its upper end, 0.0061, is the dense row
with the weight quantizer dropped.

**No reported result is affected.** NNCF's `resnet18` reaches the
compiler with every weight stored as i8 (21 quantizers on i8 constants,
all quantized, the branch firing on none), and its installed blob is the
reported one. Every one of the 62 IRs of this project's own behind a
committed INT8 result lowers its quantized weights as i8 constants (ADR
0038): 1899 weight quantizers, all on i8 constants, none on a float
constant, no firing, every quantized contraction on the DPU with
quantized weights. The 18 float weights, in three `-O2` builds, are the
layers the mixed precision policy keeps in FP16, with no quantizer. D-0089 has the details;
no new defect was opened.
