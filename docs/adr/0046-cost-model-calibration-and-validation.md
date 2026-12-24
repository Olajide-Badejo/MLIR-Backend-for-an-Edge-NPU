<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# 46. The cost model's calibration on a sweep, and its validation on the suite

- **Status:** Accepted
- **Date:** 2026-12-24
- **Phase:** P6, release 3.0.0
- **Diataxis type:** explanation

## Context

ADR 0045 fixed the model's form. Law 4 fixes how its constants may be
found: every constant is an assumption until calibrated, the calibration
reads microbenchmarks only, and the suite's profiles, the validation set,
are never used to fit or tune. The prediction of the validation error is
committed before the validation runs and never edited.

## The sweep

`npu_cost.sweep` generates 152 single op ONNX models, deterministic
(opset 23, seed 20261224, generator version 1.0.0), each named by its
parameters and identified by the sha256 of its serialized bytes, made of
ops the suite already has, and never added to `models/suite.json`
(`test_cost_sweep.py`):

| Op | FP16 | INT8 (QDQ) | FP16 with FP32 graph input and output |
|---|---|---|---|
| Convolution (1x1, 3x3, the 7x7 and 3x3 stems) | 52 | 7 | |
| Depthwise convolution | 15 | 1 | |
| MatMul | 20 | 4 | |
| Add of two activations | 7 | | 5 |
| Multiply of two activations | 3 | | |
| Multiply by a per channel vector | 5 | | |
| MaxPool, AvgPool, global average pool | 5, 4, 4 | | |
| Transpose (three permutations) | 5 | | |
| HSigmoid | 5 | | |
| Layer norm | 5 | | |
| Attention | 5 | | |

The shapes cross the regimes the form has terms for: working sets from 20
KB to 19 MB, 10 under 64 KB and 17 over the presumed 4.5 MB scratchpad;
channel counts on and off the 16 grid; small and large K for the dense
ops; MatMuls with 1 to 1024 rows. The FP32 Adds give the input Convert
layers; the INT8 models give FakeQuantize layers and the INT8 DPU rate.

Each model was measured with the P5 harness and protocol
(`run_benchmarks.latency_cell`: 20 warmup runs and 2000 ms of back to back
work, then 200 timed runs; then a profiled process with the same warmup
and 30 runs), every result written through the schema with a full
manifest and the model's record (`manifest.sweep_model`), in two sessions
with the orders shuffled by seeds 1 and 2: `experiments/p6/sweep/s1` from
10:27:37 to 10:50:05 UTC and `s2` from 10:50:42 to 11:13:07 UTC, at
8a088c8 from a clean worktree. That is 304 cells.

**How the sweep was sized.** A cell costs about 9 seconds of device time
(two warmups of 2 s, 230 runs, the cooldown), so a session of 152 models
takes about 23 minutes. The P6 budget is about 3 hours of device time; two
sessions (to see the session spread) and the two validation sessions
(about 6 minutes each for 38 members) come to under an hour, with the
pilot (15 cells, about a minute), leaving room for a repeat that was not
needed. The two sessions agree: the median range of a model's device time
between them is 2.3 percent of its median, the largest 35.5 percent
(`experiments/p6/calibration.json`, `session_range_pct`). The fit reads
the median of the two session medians.

## The calibration

`python -m npu_cost calibrate` fits in three steps, every one minimising
the squared log ratio of predicted to measured:

1. **Busy time on the layer's own engine**, per class, by Nelder Mead in
   log space (NumPy only), restarted once from its optimum; the channel
   grain (1, 4, 8, 16, 32) and the smooth power (1 to 8) chosen by a grid
   over the dense classes: 16 and 1.5.
2. **DMA busy time**, per DMA group, linear with no negative coefficients,
   by Gauss Newton steps on the log from the relative least squares
   solution. The relative least squares alone left the four largest
   groups with biases of minus 16 to minus 39 percent in sample.
3. **Wall time**, from each sweep model's device time without profiling
   given its layers' measured busy times: the fixed costs per inference
   (21.6 us) and per layer (2.0 us), and the effective parallelism of the
   DPU (1.9), the SHAVE (4.4) and the DMA (3.0).

While the form was settled on the sweep (nothing else was read), the
fit's residuals led to these changes: FakeQuantize and the scale and
shift of a constant (`eltwise_const`) became classes of their own; dense
classes gained a weight streaming term, after MatMuls with one row came
out 25 to 40 percent under; FakeQuantize gained a term for the layout of
a 4D graph input; attention got a DMA group of its own (it moves its bytes
at a quarter to a half of the other groups' bandwidth); the
broadcast Multiply lost an output rate the fit drove to infinity. And a
bug: a weight dequantized from INT8 (a Const through Convert and
Multiply) was counted as an activation input, 8 MB of it for one MatMul;
it is a weight now, with a test.

**In sample**, the median absolute percent error of busy time on the
layer's own engine is 9.2 for `conv` (52 layers), 1.3 `conv_int8` (7), 11.4
`depthwise` (16), 7.6 `matmul` (20), 0.9 `matmul_int8` (4), 21.8 `eltwise`
(12), 15.6 `eltwise_const` (5), 18.2 `eltwise_broadcast` (5), 22.3 `pool`
(13), 4.1 `fakequantize` (11), 61.8 `dpu_other` (5 Transposes and a
Result), 14.6 `mvn` (5), 5.2 `attention` (5), 37.3 `shave_other` (8),
8.3 `convert` (7) and 11.8 `dma_other` (11); DMA busy time 4.6 to 31.9
per group; a sweep model's device time 12.7 (p90 29.3, bias 0.7).
`matmul_int8` has 4 layers for 3 parameters: its in sample error says
little.

Three properties the sweep shows are recorded as inferred, each computed
from the results by `calibrate.infer_properties` with its evidence: INT8
takes 1.51 times less DPU time than FP16 for the same shape (median of 12
pairs, 1.13 to 2.12; `DEVICE_GOPS` says 2); spatial layers above the
presumed scratchpad move a byte 3.0 times more slowly than those between
half of it and all of it; and all 3 Multiplies of two same shape
activations ran on the SHAVE.

## The prediction

`p6-cost-model-error` was committed at fd04fc3, after the calibration
(fe0637b) and before any validation cell. It bracketed the median error
per layer type, pooled, for DMA and for device time, and predicted that
the suite would be missed by more than the sweep, DMA by more than busy
time, and the large members overpredicted.

## The validation

`experiments/p6/validation`: two sessions over the 38 members at fd04fc3,
from a clean worktree, s1 from 11:22 to 11:27 UTC and s2 from 11:28 to
11:33 UTC; every result names the prediction, and the IRs are those the
suite inventory was built from (the same sha256 for all 38).
`experiments/p6/validation_error.json`, which `test_cost_model.py`
recomputes, holds every layer. None of the 542 profiled layers was
dropped: 539 map by name, 3 are renamed, none is a compiler layer, and
none has a zero busy time.

| Point | Bracket | Answer | Met |
|---|---|---|---|
| `Convolution/DPU` median APE (184 layers) | 12 to 35 | 159.6 | no |
| `MatMul/DPU` (67) | 10 to 35 | 26.2 | yes |
| `GroupConvolution/DPU` (49) | 15 to 45 | 140.7 | no |
| `Add/DPU` (85) | 20 to 60 | 22.2 | yes |
| `Multiply/DPU` (27) | 20 to 60 | 308.5 | no |
| `AvgPool/DPU` (33) | 25 to 80 | 39.7 | yes |
| `MVN/Shave` (25) | 10 to 40 | 17.3 | yes |
| `ScaledDotProductAttention/Shave` (12) | 3 to 25 | 61.3 | no |
| `HSigmoid/Shave` (9) | 20 to 80 | 146.2 | no |
| `Convert/DMA` (15) | 5 to 40 | 20.6 | yes |
| `Transpose/DMA` (12) | 15 to 70 | 20.7 | yes |
| All layers pooled (542) | 15 to 45 | 41.2 | yes |
| DMA busy time pooled (471) | 25 to 80 | 53.3 | yes |
| Device time from the IR, median over 38 | 12 to 40 | 14.8 | yes |
| Worst member | 50 to 300 | 432.6 (`mobilenet_v2`) | no |
| Median signed device error | minus 10 to plus 40 | plus 5.9 | yes |
| At least 4 of the 6 members with the most layers overpredicted | | all 6 | yes |

**11 of 17 points met**, and the three directions held: the suite is
missed by more than the sweep (41.2 percent pooled against 1 to 22 for
most classes in sample), DMA by more than busy time (53.3 against 41.2),
and the large members are overpredicted: `vit_tiny_patch16_224` by 83.8
percent, `efficientnet_b0` 255.5, `mobilenet_v3_small` 256.3,
`mobilenet_v2` 432.6, `resnet18` 93.2, and `lenet` (tied sixth by layers
with `lenet_batched`, 2.7) 63.4. The other layer types, per member errors
and biases are in the report and the README's traced table.

**The device time median flatters the model.** 26 of the 38 members are
the `mb_` microbenchmarks, one op each with its input and output
conversions, the sweep's kind of model, and they are predicted within 0.7
to 30.9 percent; the median sits among them. For the
networks the model is not usable as it stands.

## What the misses are (diagnosed after the validation, not fitted)

Nothing below changed a constant or the form; the committed constants are
the ones the prediction was made with.

- **Layers inside a graph are faster than the same work in a single op
  model.** The 162 convolutions with no graph input or output take a
  median 2.9 us of DPU time and are predicted at 6.4 us: the fixed cost
  (1.6 us) plus the smooth maximum of the multiply accumulate term (median
  1.2 us), the output term (3.0 us) and the weight term (0.4 us). The
  output rate, about 6200 elements per us, was learned on convolutions
  that all write a graph output in NCHW; the smooth maximum at power 1.5
  adds comparable terms. The convolutions that do write a graph output are
  predicted at a median 1.13 times their measured time. Depthwise
  convolutions, broadcast Multiplies, pools, HSigmoid and attention show
  the same pattern (`Multiply/DPU`, the squeeze and excitation scale,
  most of all).
- **The sweep cannot separate these.** Every sweep layer's work includes
  the boundary; with one layer per model there is no internal layer to fit
  an internal rate on.
- **Whole model time adds layers the compiler overlaps.** With measured
  busy times, the model's device time is still overpredicted for the
  networks (`device_from_profiled_layers`: the same pattern), so the wall
  model, fitted on one layer models, is a second cause.

## Decision

The model, its constants and this validation stand as committed, with
the misses stated: a model of single layer behaviour of Intel's compiler
output, usable for single op models and for MatMul, Add, MVN, Convert
and Transpose layers inside a graph, not for convolutions, depthwise
convolutions, broadcast Multiplies, pools or SHAVE activations inside a
graph, and not for the device time of a network.

A second round would sweep chained models (two or three layers, so that
inner layers are internal) and fit the wall time on them. It needs a
validation set this model has not been seen against: the suite's
profiles are now known, so validating a revised model on them again
would be tuning on the validation set. That choice is the owner's (open
question in `docs/PHASE_STATE.md`).

## Consequences

- `python -m npu_cost predict` prints its numbers with the class of each
  layer; COST_MODEL.md states where they can be trusted.
- The calibration, the inferred properties and the validation are pure
  functions of committed files, recomputed in CI.
- Device time used: about a minute of pilot, 45 minutes of sweep and 12
  of validation.
