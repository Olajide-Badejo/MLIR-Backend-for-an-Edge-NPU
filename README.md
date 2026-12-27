<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# MLIR Backend for an Edge NPU

**Release 3.1.0: an MLIR compiler front and middle end, a runtime and a
measurement harness for a real NPU, the Intel NPU (architecture 5010) in a
Panther Lake laptop, with an opt-in, experimental native backend for a
small FP16 subset.**

## What this project is, and what it is not

The Intel NPU's native code generator is Intel's, and by default this
project does not replace it. The default path is Option 1 of the spec:
everything up to the IR that Intel's compiler reads, and everything after
the blob it writes, is this project's; the native code in between is
Intel's. Release 3.1.0 adds Option 2 beside it, opt-in and experimental:
this project's own native code for a small subset, written from the rules
of Intel's public compiler sources (below, [Native code generation
(experimental)](#native-code-generation-experimental)).

| This project's | Intel's |
|---|---|
| The ONNX frontend, into this project's `npu` MLIR dialect | The NPU compiler (in OpenVINO's NPU plugin, or in the driver) |
| The `npu` and `ovir` dialects, their verifiers and passes: `-O1` hygiene, and at `-O2` a hard sigmoid fold, INT8 quantization with calibration and a mixed precision policy | Tiling, scheduling, fusion, layout, and the choice of DPU, SHAVE or DMA for each layer |
| `npu-translate`, a serializer to OpenVINO IR version 11 | The driver, the firmware and the device |
| `npu-run`, a Level Zero runtime that runs a blob with no OpenVINO in the loop, and `npu-objdump` | |
| The measurement: device time, host latency, throughput, compile time, per layer profiles, every number with a full version manifest | |
| A cost model of Intel's compiler output, fitted on single op sweeps | |

So a device time below is mostly Intel's compiler's work. This project
claims only what its own passes change in the IR Intel's compiler
receives, measured with the compiler, its type, the driver and OpenVINO
held fixed ([`docs/adr/0060-ablation-rule-and-results.md`](docs/adr/0060-ablation-rule-and-results.md)).
The design is explained in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md),
and the full account is the report in [`report/`](report/), whose PDF CI
builds.

## Headline results

Every number in this README traces to a committed result file with a full
version manifest; `test/Python/test_traceability.py` checks the tables and
`scripts/readme_measured.py --check` regenerates them.

- **All 38 models of the suite run on the NPU at `-O0`, `-O1` and `-O2`,**
  each checked against this project's reference interpreter and against
  onnxruntime within its precision's tolerance: 114 of 114 cells pass
  (`experiments/p8/levels/summary.json`).
- **`npu-run` agrees with OpenVINO's runtime bit for bit** on every blob of
  the suite (`experiments/p4/suite_o0.json`, and every cell of the levels
  check).
- **`-O2` is faster than `-O0` on all four trained CNNs**, by the
  ablation's rule, and its accuracy is in the optimization levels table:
  each point estimate within a point of FP32. `mobilenet_v3_small`, whose
  P7 INT8 headline build collapsed (the INT8 table), is back near FP32 at
  `-O2`, where the mixed precision policy keeps its most sensitive layers
  in f16 (ADR 0057; there is no comparison with its own `-O2` build
  without the policy, which failed its guard: D-0099, corrected by
  D-0100).
- **INT8 for every CNN**, calibrated by this project and applied only where
  the device has shown its quantizers were applied (the D-0080 guard), with
  NNCF, OpenVINO's own quantizer, measured beside it
  ([`docs/QUANTIZATION.md`](docs/QUANTIZATION.md)).
- **A cost model of Intel's compiler output**, with its error on members no
  fit read, and its weakness stated: it overpredicts the large networks.
- **Upstream defects in Intel's compiler**, each with a minimal
  reproduction, listed below.


## Quickstart: one model, end to end

After building (below, and [`docs/BUILD.md`](docs/BUILD.md)), on the laptop
with the NPU, from the repository root. The suite venv is the second venv
of `docs/BUILD.md`, section 2, made from `requirements-suite.txt`.

```
C:\dev\venvs\npu-suite\Scripts\python -I scripts\fetch_suite.py --only lenet
cd python
..\.venv\Scripts\python -m npu_compile ..\.suite-cache\onnx\synthetic\lenet.onnx --out-dir ..\out\lenet --level O2 --mode both
cd ..
.venv\Scripts\python scripts\npu_agreement.py --suite --members lenet --json out\lenet.json --work out\agree
```

The first line exports `lenet` from its pinned generator and checks its
hash against `models/suite.json`. The second imports the ONNX model into
the `npu` dialect, runs `-O2`, lowers to `ovir`, serializes OpenVINO IR,
and has Intel's compiler build a blob offline for platform 5010 and on the
device; it prints whether the two blobs are byte identical. The last
compiles `lenet` again, at `-O0`, in its own work directory, runs that blob
on the NPU through `npu-run` and through OpenVINO, requires the two to
agree bit for bit, and compares the output with the reference
interpreter and with onnxruntime; it prints `lenet: pass` and the worst
tolerance ratio. `npu-compile`'s options are in
[`docs/PIPELINE.md`](docs/PIPELINE.md).

## Native code generation (experimental)

Release 3.1.0 adds two opt-in backends beside the default path, the
results of Option 2's phases N0 to N4. Both are **experimental**
([`docs/adr/0068-release-3-1-0-native-backends-opt-in.md`](docs/adr/0068-release-3-1-0-native-backends-opt-in.md)):
the command line may change in a later 3.x release, and neither is ever
chosen unless asked for. The default path is unchanged: every blob 3.0.0
recorded offline is compiled again byte for byte
(`experiments/r310/offline-regression.json`).

- **The native backend** writes the blob itself, with this project's
  emitter and program writer, every value from a cited rule of Intel's
  public Apache-2.0 compiler sources and traced in `NAME.native.trace.tsv`:

  ```
  cd python
  ..\.venv\Scripts\python -m npu_compile ..\.suite-cache\onnx\synthetic\resnet_block.onnx --out-dir ..\out\native --backend native --tiles 3
  ```

  It covers FP16 chains of convolutions with bias, channel scale and
  ReLU, an optional residual add, on one to three tiles of the NPU, on its
  own plan, offline and at `-O0`. Everything else (INT8, SHAVE tasks,
  depthwise convolutions, pooling, matrix products, strides above one) is
  refused by name. Its blobs for `resnet_block` on one tile and on three,
  and for `mb_conv_c64_h56_k3_f16` on one tile and on three, ran on the
  NPU and computed what Intel's blobs compute (the convolution bit for
  bit, the network within the FP16 tolerance); its timing rests on two
  timed runs a call and is not a speed claim. One earlier three-tile blob
  lost the device until its fault, D-0113, was found and fixed.
- **The hybrid path** (`--backend hybrid`) hands this project's IR to
  Intel's compiler at its IE dialect and lets Intel's backend, built from
  source, finish the blob; the code it writes is Intel's.
- **`npu-objdump --decode`** reads an NPU 5010 blob's descriptors, with
  the hardware notes in [`docs/HARDWARE_NOTES.md`](docs/HARDWARE_NOTES.md).

**A new blob never runs unattended.** Any blob either backend writes that
has not run on the NPU before runs only after the owner has approved its
sha256 and is at the laptop, through a guarded script that validates it
first, runs the installed blob before and after it, and stops at the
first failure; the device recovery steps are in
[`docs/OPTION2.md`](docs/OPTION2.md), with the full account of N0 to N4.

## Measured

<!-- measured:begin -->

**Measured at `-O0`: Intel's NPU compiler's output, with no optimisation by this project yet.** Each member ran in 6 sessions, a fresh process each, spread over more than an hour; each session ran 200 timed runs back to back after a warmup of 2000 ms. The warmup matters: from idle, the NPU's device time falls to about half over the first few hundred milliseconds of sustained work and then holds (`experiments/p5/clock_ramp.json`), so these are numbers for a busy NPU, and a single inference on an idle one takes longer. Device time is the NPU's own (the global timestamps around one execution); host latency adds the submission and the waits. Each cell gives the median over the sessions and, in brackets, the lowest and highest session median (`docs/adr/0041-variance-study-and-runs-per-cell.md`). Throughput is with four requests in flight through OpenVINO (`docs/adr/0040-benchmark-harness-and-throughput-route.md`); compile time is a warm compile by the pinned compiler. Generated by `scripts/readme_measured.py` from `experiments/p5/variance-steady/` and `experiments/results/`; `test/Python/test_traceability.py` traces every number.

| Member | Device time, us | Host latency, us | Inferences per s, K=4 | Warm compile, ms |
|---|---|---|---|---|
| `conv_bn_relu_stack` | 29.8 [29.3 to 30.8] | 74.5 [66.4 to 79.2] | 27528 | 100 |
| `depthwise_separable` | 25.1 [23.8 to 29.8] | 68.6 [63.1 to 75.4] | 31314 | 92 |
| `dilated_stack` | 31.9 [31.6 to 39.1] | 78.7 [69.4 to 86.4] | 27430 | 91 |
| `efficientnet_b0` | 447 [437 to 450] | 555 [544 to 577] | 2308 | 1018 |
| `inception_block` | 31.5 [30.6 to 38.7] | 81.5 [70.0 to 89.0] | 27493 | 113 |
| `lenet` | 33.2 [32.7 to 34.8] | 71.1 [70.0 to 88.1] | 29507 | 113 |
| `lenet_batched` | 53.2 [48.6 to 54.4] | 91.8 [86.2 to 95.2] | 22022 | 158 |
| `mb_conv_c24_h56_k1_f16` | 64.6 [63.3 to 74.7] | 105 [103 to 169] | 17794 | 87 |
| `mb_conv_c24_h56_k1_f32` | 62.9 [62.4 to 86.5] | 106 [102 to 127] | 15732 | 100 |
| `mb_conv_c256_h14_k3_f16` | 58.3 [57.2 to 59.3] | 99.6 [94.5 to 122] | 19942 | 89 |
| `mb_conv_c256_h14_k3_f32` | 62.8 [59.8 to 63.1] | 107 [98.7 to 113] | 18595 | 88 |
| `mb_conv_c64_h56_k3_f16` | 52.9 [51.4 to 55.9] | 92.6 [88.3 to 94.5] | 22498 | 79 |
| `mb_conv_c64_h56_k3_f32` | 68.2 [66.7 to 74.1] | 115 [108 to 155] | 15508 | 78 |
| `mb_depthwise_c144_h56_s1_f16` | 80.8 [74.9 to 88.4] | 123 [110 to 138] | 13309 | 78 |
| `mb_depthwise_c144_h56_s1_f32` | 103 [99.3 to 107] | 147 [138 to 208] | 9478 | 98 |
| `mb_depthwise_c144_h56_s2_f16` | 57.4 [56.1 to 59.4] | 97.6 [91.2 to 122] | 18763 | 78 |
| `mb_depthwise_c144_h56_s2_f32` | 75.5 [71.0 to 76.9] | 127 [113 to 138] | 13583 | 79 |
| `mb_elementwise_add_c64_h56_f16` | 34.5 [31.1 to 35.7] | 75.0 [73.0 to 86.8] | 28989 | 69 |
| `mb_elementwise_add_c64_h56_f32` | 49.3 [47.7 to 54.5] | 89.1 [85.3 to 95.9] | 18037 | 71 |
| `mb_elementwise_mul_c112_h14_channel_f16` | 32.8 [31.2 to 46.8] | 71.1 [70.2 to 93.6] | 33746 | 80 |
| `mb_elementwise_mul_c112_h14_channel_f32` | 32.3 [30.2 to 33.3] | 73.2 [69.1 to 98.8] | 33019 | 83 |
| `mb_matmul_m197_k192_n576_f16` | 31.7 [29.6 to 32.9] | 75.4 [64.6 to 83.1] | 33395 | 77 |
| `mb_matmul_m197_k192_n576_f32` | 39.5 [39.3 to 53.7] | 76.8 [74.2 to 94.7] | 28269 | 78 |
| `mb_matmul_m197_k768_n192_f16` | 33.4 [32.0 to 33.9] | 76.4 [72.4 to 82.8] | 32398 | 78 |
| `mb_matmul_m197_k768_n192_f32` | 36.4 [34.5 to 39.1] | 77.6 [75.2 to 89.0] | 29199 | 79 |
| `mb_pooling_avg_c64_h56_k2s2_f16` | 39.2 [39.0 to 40.6] | 81.7 [76.6 to 96.2] | 27949 | 72 |
| `mb_pooling_avg_c64_h56_k2s2_f32` | 59.0 [54.8 to 61.4] | 99.6 [89.7 to 123] | 20190 | 75 |
| `mb_pooling_max_c64_h112_k3s2_f16` | 61.6 [59.5 to 64.8] | 102 [99.8 to 127] | 16886 | 78 |
| `mb_pooling_max_c64_h112_k3s2_f32` | 108 [106 to 113] | 205 [148 to 228] | 9105 | 77 |
| `mb_qdq_conv_per_channel_i8` | 35.4 [31.6 to 41.1] | 84.2 [69.8 to 90.2] | 33983 | 83 |
| `mb_qdq_conv_per_tensor_i8` | 34.1 [32.7 to 44.4] | 76.8 [72.3 to 91.2] | 32740 | 86 |
| `mb_qdq_matmul_per_channel_i8` | 38.0 [37.1 to 56.7] | 80.0 [73.6 to 96.5] | 29427 | 89 |
| `mb_qdq_matmul_per_tensor_i8` | 47.0 [37.2 to 58.0] | 83.1 [77.9 to 111] | 29156 | 88 |
| `mobilenet_v2` | 186 [178 to 187] | 265 [214 to 284] | 5759 | 471 |
| `mobilenet_v3_small` | 178 [170 to 179] | 270 [215 to 286] | 5967 | 574 |
| `resnet18` | 441 [412 to 442] | 548 [468 to 566] | 2278 | 490 |
| `resnet_block` | 25.6 [24.0 to 26.9] | 70.9 [66.2 to 73.2] | 31085 | 92 |
| `vit_tiny_patch16_224` | 985 [954 to 1059] | 1068 [1039 to 1170] | 1010 | 1567 |

<!-- measured:end -->

## Cost model

<!-- cost-model:begin -->

**A model of Intel's NPU compiler's output at `-O0`, not of this project's compiler.** `python -m npu_cost predict` gives each layer's busy time on its own engine and a model's device time from the IR alone, with constants fitted on single op sweep models only (`docs/COST_MODEL.md`). On the suite members, which no fit read, the median error of a layer's busy time is 41.2 percent and of a member's device time 14.8 percent; that median is flattered by the single op members, which are like the sweep's models, and the five networks with the most layers are overpredicted by 83.8 to 432.6 percent (`docs/adr/0046-cost-model-calibration-and-validation.md`). Error is the absolute difference over the measured value; bias is the median signed error. Generated by `scripts/readme_measured.py` from `experiments/p6/validation_error.json`, which CI recomputes from the committed results.

| Layer type | Layers | Median error, % | 90th percentile, % | Bias, % |
|---|---|---|---|---|
| `Convolution/DPU` | 184 | 159.6 | 380.1 | 159.6 |
| `Add/DPU` | 85 | 22.2 | 35.6 | -22.1 |
| `MatMul/DPU` | 67 | 26.2 | 32.4 | -26.1 |
| `GroupConvolution/DPU` | 49 | 140.7 | 286.9 | 140.7 |
| `AvgPool/DPU` | 33 | 39.7 | 161.9 | 15.6 |
| `Multiply/DPU` | 27 | 308.5 | 687.3 | 308.5 |
| `MVN/Shave` | 25 | 17.3 | 31.9 | -17.3 |
| `Convert/DMA` | 15 | 20.6 | 224.6 | 5.9 |
| `ScaledDotProductAttention/Shave` | 12 | 61.3 | 63.5 | 61.3 |
| `Transpose/DMA` | 12 | 20.7 | 20.9 | -20.7 |
| `HSigmoid/Shave` | 9 | 146.2 | 169.1 | 146.2 |
| `MaxPool/DPU` | 7 | 401.7 | 2413.1 | 401.7 |
| `Result/DPU` | 5 | 108.7 | 134.8 | 108.7 |
| `Result/Shave` | 5 | 123.6 | 173.8 | 123.6 |
| All layers | 542 | 41.2 | 315.0 | 21.3 |
| Device time, per member | 38 | 14.8 | 86.6 | 5.9 |

<!-- cost-model:end -->

## INT8

<!-- int8:begin -->

**INT8 post-training quantization, ImageNetV2 matched frequency (10000 images).** Top-1 accuracy in percent with its 95 percent Wilson interval; the INT8 delta is against FP32 on the same images, in percentage points with a paired 95 percent interval. FP32 runs on the CPU (onnxruntime), FP16 and INT8 on the NPU. The INT8 build is this project's `npu-quantize` pass at the member's headline calibration (fixed on the Imagenette selection split before any INT8 ImageNetV2 run, `docs/adr/0052-headline-config-and-nncf.md`), shown applied on the device by the D-0080 guard (`docs/adr/0050-the-d0080-guard.md`). NNCF is OpenVINO's own quantizer at its defaults on the same calibration images, for comparison. Device time is the median of each of two sessions (`docs/QUANTIZATION.md`); FP16's accuracy and device time are measured with the row's compiler type. It is Intel's compiler's work at `-O0`, an ablation, not this project's. Compiler type per row (`docs/adr/0054-int8-compiler-type.md`); versions: OpenVINO 2026.5.1, NPU driver `1004841`, compiler `524293` (PLUGIN) and `524290` (DRIVER) as OpenVINO reports them, NNCF 3.5.0. Generated by `scripts/readme_measured.py` from `experiments/p7/summary.json`.

| Model | Compiler type | Headline | FP32 top-1 | FP16 top-1 | INT8 top-1 | INT8 minus FP32 | NNCF top-1 | Device us FP16 | Device us INT8 | Device us NNCF |
|---|---|---|---|---|---|---|---|---|---|---|
| `resnet18` | PLUGIN | `mse-symmetric` | 57.3 [56.3 to 58.2] | 57.2 [56.3 to 58.2] | 56.9 [55.9 to 57.9] | -0.36 [-0.60 to -0.12] | 57.0 [56.0 to 57.9] | 413 / 415 | 240 / 241 | 228 / 229 |
| `mobilenet_v2` | PLUGIN | `minmax-symmetric` | 59.7 [58.7 to 60.6] | 59.7 [58.7 to 60.6] | 59.6 [58.7 to 60.6] | -0.04 [-0.39 to +0.31] | fails its check (`D-0089`) | 178 / 180 | 130 / 131 | fails its check (`D-0089`) |
| `mobilenet_v3_small` | DRIVER | `percentile-asymmetric` | 54.7 [53.7 to 55.7] | 54.8 [53.8 to 55.7] | 9.3 [8.7 to 9.8] | -45.46 [-46.48 to -44.44] | fails its check (`D-0089`) | 170 / 169 | 145 / 146 | fails its check (`D-0089`) |
| `efficientnet_b0` | DRIVER | `percentile-asymmetric` | 66.0 [65.1 to 67.0] | 66.1 [65.1 to 67.0] | 63.8 [62.9 to 64.7] | -2.25 [-2.77 to -1.73] | fails its check (`D-0089`) | 432 / 432 | 370 / 374 | fails its check (`D-0089`) |

<!-- int8:end -->

## Optimization levels

`npu-compile --level O0|O1|O2` (`docs/PASSES.md`). Every member passes at
every level against the reference interpreter and onnxruntime
(`experiments/p8/levels/summary.json`).

<!-- levels:begin -->

**The optimization levels on the trained CNNs.** Device time in microseconds, the median of each of two sessions (session 1 / session 2) at the P5 protocol, with the compiler, its type, the driver and OpenVINO fixed across the levels; the verdict is the rule of `docs/adr/0060-ablation-rule-and-results.md` (a gain only when the sessions' 95 percent envelopes do not overlap and both sessions agree). `-O1` is hygiene (`docs/adr/0056-o1-hygiene.md`); `-O2` adds the hard sigmoid fold, INT8 at the P7 headline configuration and the mixed precision policy (`docs/PASSES.md`). Top-1 is ImageNetV2 matched frequency in percent; the deltas are paired on the same images, in percentage points with a 95 percent interval, against FP32 and against P7's INT8 headline build. Everything below the IR is Intel's compiler's work at every level; a difference between levels is what this project's passes changed in the IR it receives. Compiler type per row; versions: OpenVINO 2026.5.1, NPU driver `1004841`, compiler `524290 (DRIVER), 524293 (PLUGIN)` as OpenVINO reports them. Generated by `scripts/readme_measured.py` from `experiments/p8/ablation/summary.json` and `experiments/p8/accuracy/summary.json`.

| Model | Compiler type | Device us O0 | Device us O1 | Device us O2 | O2 against O0 | O2 top-1 | O2 minus FP32 | O2 minus P7 INT8 |
|---|---|---|---|---|---|---|---|---|
| `resnet18` | PLUGIN | 414 / 440 | 413 / 445 | 255 / 254 | gain, ratio 0.596 | 56.9 [55.9 to 57.9] | -0.36 [-0.60 to -0.12] | +0.00 [+0.00 to +0.00] |
| `mobilenet_v2` | PLUGIN | 178 / 188 | 178 / 187 | 131 / 136 | gain, ratio 0.727 | 59.6 [58.7 to 60.6] | -0.04 [-0.39 to +0.31] | +0.00 [+0.00 to +0.00] |
| `mobilenet_v3_small` | DRIVER | 168 / 178 | 169 / 179 | 145 / 143 | gain, ratio 0.832 | 53.8 [52.8 to 54.7] | -0.95 [-1.38 to -0.52] | +44.51 [+43.49 to +45.53] |
| `efficientnet_b0` | DRIVER | 432 / 446 | 432 / 446 | 378 / 391 | gain, ratio 0.876 | 65.7 [64.8 to 66.7] | -0.32 [-0.66 to +0.02] | +1.93 [+1.44 to +2.42] |

<!-- levels:end -->

## Reproducing the results

Each result set has the script that made it, and a summary that CI or a
`--check` recomputes from the committed files. On the NPU, from a clean
tree (the files record the commit and refuse a dirty one):

| Result | Command | Doc |
|---|---|---|
| The suite on the NPU at `-O0` | `python scripts/npu_agreement.py --suite` | [`docs/PIPELINE.md`](docs/PIPELINE.md) |
| Timing, the variance study and the regression baseline | `python scripts/run_benchmarks.py`, `scripts/variance_study.py`, `scripts/regression_baseline.py check --work DIR` | [`docs/MEASUREMENT.md`](docs/MEASUREMENT.md) |
| The cost model | `python -m npu_cost predict`, `scripts/cost_sweep.py`, `scripts/calibrate.py` | [`docs/COST_MODEL.md`](docs/COST_MODEL.md) |
| INT8: calibration, the guard, accuracy | `scripts/int8_guard.py`, `scripts/evaluate.py`, `scripts/quant_summary.py --check` | [`docs/QUANTIZATION.md`](docs/QUANTIZATION.md) |
| The levels and the ablation | `scripts/levels_agreement.py run`, `scripts/ablation.py --check` | [`docs/PASSES.md`](docs/PASSES.md) |
| This README's tables | `python scripts/readme_measured.py --check` | |
| The report's numbers | `python report/scripts/results_to_tex.py --check` | [`report/`](report/) |
| Option 2, N0 to N4 (the attended runs are the owner's) | `scripts/n0_reproduce.py` to `scripts/n4c_device_run.py`, `scripts/n3_validate.py`, `scripts/n4_validate.py` | [`docs/OPTION2.md`](docs/OPTION2.md) |
| The release's offline regression check (no device) | `python scripts/r310_regression.py run --work DIR`, `check` | [`docs/RELEASE.md`](docs/RELEASE.md) |

Every gate, and the proof that each can fail, is in
[`docs/GATES.md`](docs/GATES.md); the evidence for each item of the
definition of done is in [`docs/RELEASE.md`](docs/RELEASE.md).

## Limitations

- **On the default path the native code is Intel's.** Tiling, scheduling
  and fusion are Intel's compiler's; this project's passes change only the
  IR it receives (Option 1). Every measured result above is the default
  path's.
- **The native backend is small and experimental.** It covers FP16
  convolution chains on one to three tiles; INT8, SHAVE tasks and most
  layer kinds are refused by name, Intel's DMA split is not reproduced
  (D-0109), and only four of its blobs have run on the NPU
  ([`docs/OPTION2.md`](docs/OPTION2.md),
  [`docs/RELEASE.md`](docs/RELEASE.md)).
- **Two members' INT8 builds use DRIVER**, the driver's compiler, not the
  pinned PLUGIN: `mobilenet_v3_small` and `efficientnet_b0`
  ([`docs/adr/0054-int8-compiler-type.md`](docs/adr/0054-int8-compiler-type.md)).
  The reason ADR 0054 gave was corrected by D-0100: the quantizers P7 and P8
  excluded as dropped by the compiler are in the blob, and were only inert
  on the device at the guard's four inputs. DRIVER stays, as in 3.0.0, because
  switching would change blobs that were measured. Whether ADR 0052's rule
  would pick another headline configuration with those configurations
  readmitted cannot be said from the committed selection data.
- **Accuracy is ImageNetV2 matched frequency**, not the ImageNet validation
  set (spec Section 6); the real ImageNet step is optional, after the
  release.
- **The cost model is a first round.** It is fitted on single op sweeps and
  overpredicts the networks with the most layers; the second round is
  after the release.
- **NNCF fails its check on three of the four trained networks** because of
  an Intel compiler defect (D-0089), so its accuracy and latency there are
  not reported.
- **No energy number.** No NPU power reading is exposed without
  elevation, and a package figure would charge the NPU with the host's
  work, so both energy fields are null with their reason
  ([`docs/adr/0042-energy-measurement.md`](docs/adr/0042-energy-measurement.md)).
- **The NPU's clock is not controlled.** Every timing is taken after the
  clock has settled under sustained work, and a single inference on an
  idle NPU takes longer ([`docs/MEASUREMENT.md`](docs/MEASUREMENT.md)).
- **Offline compilation needs Windows.** The Linux OpenVINO wheel ships no
  NPU compiler (D-0075), so CI compiles blobs only on its Windows runners.

## Upstream defects

Found by this project in Intel's software and logged with their evidence
in [`docs/DEFECT_LOG.md`](docs/DEFECT_LOG.md):

| Defect | What | Upstream |
|---|---|---|
| D-0080 | The NPU compiler drops a per tensor FakeQuantize that nothing quantized follows; the reason the D-0080 guard exists | [openvinotoolkit/openvino#40750](https://github.com/openvinotoolkit/openvino/issues/40750) |
| D-0089 | The NPU compiler computes a depthwise convolution wrongly when its weight quantizer has one range per kernel column, which is how NNCF writes it, and drops a weight quantizer with one range per output channel on a float constant | [openvinotoolkit/openvino#41576](https://github.com/openvinotoolkit/openvino/issues/41576) |
| D-0088 | The NPU compiler drops a FakeConvert to FP8 without a word | no issue recorded |

D-0093 and D-0099 were logged as quantizers the compiler drops. The P9
recheck (`experiments/p9/d0093-recheck/`) showed every one of those pairs
is in the blob, so neither is a compiler defect as stated, and neither was
reported (D-0100).

## Versions

Every result file records its own manifest. The release was measured with
OpenVINO 2026.5.1, the Intel NPU driver 32.0.100.4841, the NPU compiler as
OpenVINO reports it (PLUGIN 524293, DRIVER 524290), NNCF 3.5.0, LLVM and
MLIR 23.1.8 built with MSVC 19.44, and Python 3.12, on Windows 11 build
26300. [`docs/BUILD.md`](docs/BUILD.md) has every tool version.

## Earlier releases

The simulated machine lines are complete and stay reachable:

- [`v1.0.0`](https://github.com/Olajide-Badejo/MLIR-Backend-for-an-Edge-NPU/tree/v1.0.0),
  the first simulated edge NPU backend (branch `v1`).
- [`v2.0.0`](https://github.com/Olajide-Badejo/MLIR-Backend-for-an-Edge-NPU/tree/v2.0.0),
  the rebuilt simulated NPU with its ISA, binary format, simulator and cycle
  cost model (branch `v2`, commit e1a94d3). P14, its unfinished INT8 phase, is
  on `phase/p14-int8` and is not part of the tag.

## Building

Native Windows, no WSL. The full instructions, with exact versions, are in
[`docs/BUILD.md`](docs/BUILD.md). In short, inside a Visual Studio 2022 x64
developer prompt, with the published LLVM and MLIR 23.1.8 package extracted
to `C:\dev\llvm-ci` (`docs/BUILD.md`, section 1a, which also checks its
SHA-256), or LLVM built from source:

```
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements-lock.txt
cmake -G Ninja -S . -B build -DCMAKE_BUILD_TYPE=Release ^
  -DMLIR_DIR=C:/dev/llvm-ci/lib/cmake/mlir ^
  -DPython3_EXECUTABLE=C:/dev/npu-mlir/.venv/Scripts/python.exe ^
  -DPython_EXECUTABLE=C:/dev/npu-mlir/.venv/Scripts/python.exe
cmake --build build
cmake --build build --target check-npu
.venv\Scripts\python -m pytest
```

The repository must live at a path with no spaces (`C:\dev\npu-mlir`), because
lit and FileCheck do not support them. pytest skips, visibly and with the
reason, the tests that need the NPU when there is none.

The repository was renamed from `MLIR-Backend-for-a-Simulated-Edge-NPU` to
`MLIR-Backend-for-an-Edge-NPU`. GitHub redirects the old address.

## Licence

MIT, see [`LICENSE`](LICENSE). Files derived from the LLVM standalone example
keep their Apache-2.0 WITH LLVM-exception licence, and files that restate
Intel's Apache-2.0 sources are marked Apache-2.0 with Intel's notice; every file carries SPDX tags
and `reuse lint` is clean.
