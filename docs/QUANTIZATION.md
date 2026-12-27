<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# INT8 post-training quantization

*Diataxis type: reference, with a how-to for each step.*

P7 adds INT8 post-training quantization to the compiler. It covers the
eleven CNNs of the suite: the four trained ImageNet networks
(`resnet18`, `mobilenet_v2`, `mobilenet_v3_small`, `efficientnet_b0`) and
the seven synthetic ones. The project owns the calibration, the
`npu-quantize` pass and the checks. Intel's NPU compiler decides how the
quantized graph runs. Every latency number here is therefore an ablation of
Intel's compiler at `-O0`, and none of it is credited to this project.

The decisions behind this document are recorded in these ADRs:

| ADR | Subject |
|---|---|
| [0048](adr/0048-calibration-statistics-and-methods.md) | Calibration: the statistics route, the splits and the four methods |
| [0049](adr/0049-quantization-pass-and-float-policy.md) | The `npu-quantize` pass and its float policy |
| [0050](adr/0050-the-d0080-guard.md) | The D-0080 guard |
| [0051](adr/0051-imagenetv2-backend-and-label-mapping.md) | The ImageNetV2 evaluation backend and its label mapping |
| [0052](adr/0052-headline-config-and-nncf.md) | The headline configuration, and NNCF as the comparator |
| [0053](adr/0053-fp8-on-the-npu-5010.md) | FP8 on the NPU 5010 |
| [0054](adr/0054-int8-compiler-type.md) | Which compiler type builds the INT8 results |
| [0055](adr/0055-int8-accuracy-audit.md) | The INT8 accuracy audit: the collapses, entropy and NNCF |
| [0057](adr/0057-mixed-precision-by-layer-sensitivity.md) | P8: mixed precision at `-O2`, by layer sensitivity |
| [0059](adr/0059-o2-composition.md) | P8: what `-O2` is |

Every number below is quoted from `experiments/p7/summary.json`, which
`scripts/quant_summary.py` builds from the committed result files and CI
recomputes. There are two exceptions:
- the FP8 numbers, which come from `experiments/p7/fp8_probe.json`;
- the audit's numbers, which come from `experiments/p7/crosscheck/`,
  `experiments/p7/audit/` and `experiments/p7/nncf/attribution.json`.

## Pipeline

```
ONNX -> npu dialect (float)
     -> npu-quantize --calibration <member>.json --config <method>-<symmetry>
     -> npu quantize / dequantize pairs, i8 weights, i32 biases
     -> -O0 lowering (ADR 0038): FakeQuantize, i8 Const -> Convert -> Multiply
     -> OpenVINO IR -> Intel NPU compiler (PLUGIN, or DRIVER, ADR 0054) -> blob
```

To get an INT8 build, run one command:

```
python -m npu_compile resnet18.onnx --out-dir out \
    --quantize experiments/p7/calibration/resnet18.json --quantize-config mse-symmetric
```

The same pass can be run by itself:

```
npu-opt --npu-quantize="calibration=resnet18.json config=mse-symmetric" in.mlir
```

## Steps and commands

All commands are run from the repository root. Use the project's
environment, plus the suite cache (`NPU_SUITE_CACHE`) and the built tools
(`NPU_OPT`, `NPU_TRANSLATE`). Commands that need the NPU say so.

1. **Datasets.** `python scripts/dataset_listings.py --check` checks the
   ImageNetV2 matched frequency listing (10000 images) and the two Imagenette
   splits. The calibration split has 300 images from Imagenette's `train`
   folder, seed 20261224. The selection split has 500 images from its `val`
   folder, seed 20261225. The archives are fetched and verified by sha256
   (ADR 0051).

   Both splits come from `imagenette2-320`, and most of their images are
   ImageNet *training* images. By file name in the committed listings:
   - calibration: 286 of the 300 are ImageNet train names
     (`nXXXXXXXX_N.JPEG`) and 14 are `ILSVRC2012_val` names;
   - selection: 482 of the 500 are ImageNet train names and 18 are
     `ILSVRC2012_val` names.

   The suite's torchvision models were trained on ImageNet train, so they
   saw most of the selection images in training. Selection top-1 is
   therefore inflated: FP32 `resnet18` scores 75.4 percent there, against
   the 69.758 torchvision publishes on ImageNet val (the ten classes
   differ from the thousand too, so not all of that gap is the training
   images). Selection numbers are relative. They rank configurations and compare tools on the same
   images, which is all they are used for, and they are not estimates of
   accuracy on unseen images. Calibrating on training images is normal
   practice. Neither split shares an image with ImageNetV2 (a dataset
   test checks that no sha256 repeats across the three listings), so no
   ImageNetV2 result is affected.
2. **Calibration** (no device). Run `python scripts/calibrate.py
   [--members a,b] [--check]`. It writes
   `experiments/p7/calibration/<member>.json`, which holds statistics and
   no tensors (ADR 0048).
3. **The D-0080 guard** (NPU). Run `python scripts/int8_guard.py --work <dir>
   [--members a,b] [--compiler-type PLUGIN|DRIVER]`. It writes
   `experiments/p7/guard/<member>-<config>-<compiler>.json` (ADR 0050).
4. **Computed SQNR** (no device). Run `python scripts/sqnr.py computed
   --work <dir>`.
5. **Selection accuracy and the headline.** Run `python scripts/evaluate.py
   run --member M --variant int8-<config> --dataset selection --scratch
   <dir> [--compiler-type DRIVER]` (NPU), then `python scripts/headline.py`.
6. **ImageNetV2 accuracy** (NPU for FP16 and INT8). Run `python
   scripts/evaluate.py run --dataset imagenetv2 ... --prediction
   p7-int8-accuracy`, then `python scripts/evaluate.py summary`.
7. **NNCF.** Run `python scripts/nncf_ptq.py tensors`, then `quantize` in
   NNCF's own environment, then `check` (NPU) (ADR 0052).
8. **Latency, throughput and compile time** (NPU). Run `python
   scripts/run_benchmarks.py prepare --work <dir> [--quantize
   experiments/p7/headline.json | --nncf <dir> | --compiler-type DRIVER]`.
   Then run `latency --warmup-ms 2000 --session sN --prediction
   p7-int8-latency`, `throughput` and `compile`, at the P5 protocol
   (`docs/MEASUREMENT.md`).
9. **Device SQNR** (NPU). Run `python scripts/sqnr.py device --work <dir>
   --headline experiments/p7/headline.json --nncf <dir>`.
10. **Summary.** Run `python scripts/quant_summary.py`, then `python
    scripts/readme_measured.py`.

## The float policy and INT8 coverage

These rules come from ADR 0049.

**Runs in INT8:**
- every convolution, whether dense, grouped or depthwise;
- every matmul with a constant right operand;
- the first and last layers too.

**Stays in f16:**
- additions, pools and activations (ReLU, ReLU6, SiLU, hard swish,
  sigmoid);
- squeeze and excitation multiplies;
- a matmul of two activations.

**How each part is quantized:**
- Activations are quantized per tensor.
- Weights are quantized per output channel and symmetric. Each scale is
  rounded up to an f16 number and is never below `2^-14`. No channel of the
  eleven CNNs sits at that floor (`experiments/p7/weight_floor.json`).
- Biases are i32.

In every guard report, every op the pass quantized appears in the device
profile as a DPU contraction layer, found by name or as a renamed fused
layer. The counts are in the `Profile` column of the guard table below.
The profile reports no precision. The indirect evidence that the DPU did
INT8 work is that the contractions' DPU busy time falls under INT8 (the
coverage table at the end).

## Mixed precision at `-O2` (P8)

P8 kept this document's P7 route as it is (`npu-compile --quantize` at
`-O0`) and added a second one: at `-O2` the same pass, at the member's
headline configuration, runs after the hard sigmoid fold and with a
mixed precision policy ([PASSES.md](PASSES.md)). The policy is ADR 0057.
A quantizer whose output SQNR alone falls below ADR 0055's culprit
threshold is removed by keeping the contractions that read it in f16,
within a budget that keeps `-O2` an INT8 level. A trained member keeps
those contractions only if its guarded build with them gets more
selection images right on the NPU than its guarded build without them.
The rule was fixed and committed before any ImageNetV2 run of a changed
model. `npu-quantize` takes the kept ops by name (`keep-float`) and
refuses a name it does not quantize. The policy is
`experiments/p8/mixed_precision/policy.json`: it keeps contractions of
`efficientnet_b0` and `mobilenet_v3_small` in f16, and is empty for every
other member. The `-O2` builds have their own guard reports
(`experiments/p8/guard/`) and their ImageNetV2 results are in
`experiments/p8/accuracy/summary.json`, shown in the README's
optimization levels table. One limit is stated in ADR 0057: its
acceptance for `mobilenet_v3_small` compared against P7's headline
build, because the `-O2` build without the policy failed its guard
(D-0099, corrected by D-0100), so no mixed precision comparison of that
member's own `-O2` build exists.

## The D-0080 guard

The guard is ADR 0050. It runs on every model and configuration, and a
configuration whose report fails is excluded from every table. In seven
of the eight failing reports, the device ignored the removal of one
activation quantizer on the guard's inputs. P7 read that as the quantizer
gone from the compiled blob (D-0093). **P9 showed it is not**: compiled
with and without the pair, the blobs' NPU outputs differ on 4 to 19 of 28
inputs in every one of these cases (D-0100,
`experiments/p9/d0093-recheck/`); the pair is inert on the device at the
guard's inputs, an effect of sparse rounding, and the gate excludes the
build all the same. The eighth is `efficientnet_b0` at `percentile-asymmetric`
under PLUGIN, where the device's response to removing the quantizer was
less than half the reference's, a ratio of 0.44. For that reason, both
`efficientnet_b0` and `mobilenet_v3_small` are measured with DRIVER
(ADR 0054). D-0100 removes that reason; DRIVER stays for 3.0.0 because
the measured blobs are DRIVER blobs (ADR 0054's correction).

**The `mb_qdq_*` microbenchmarks** arrive quantized and have no
calibration file. Since P9 the guard builds them from their imported
pairs (`int8_guard.py --configs imported`); all four pass, on the blobs
P4, P5 and P8 measured (`experiments/p9/mb-qdq-guard/`). Every INT8 build
whose number 3.0.0 reports has passed the guard.

| Model | Compiler type | Configurations passed | Activation quantizers | Differential ratio, lowest to highest | Inert on the device at the guard's inputs (P7: dropped) | Inert in the reference | Red proof | Profile, DPU layers |
|---|---|---|---|---|---|---|---|---|
| `resnet18` | PLUGIN | 8 of 8 | 18 | 0.88 to 1.16 | none | 0 | planted | 21/21 |
| `mobilenet_v2` | PLUGIN | 8 of 8 | 53 | 0.70 to 1.33 | none | 0 | planted | 53/53 |
| `mobilenet_v3_small` | PLUGIN | 7 of 8 | 54 | 0.00 to 1.65 | `node_relu_6` at `minmax-symmetric` | 2, 4 | planted | 54/54 |
| `mobilenet_v3_small` | DRIVER | 7 of 8 | 54 | 0.00 to 1.67 | `node_relu_6` at `minmax-symmetric` | 2, 4 | planted | 54/54 |
| `efficientnet_b0` | PLUGIN | 4 of 8 | 82 | 0.00 to 3.00 | `node_mean_11` at `minmax-asymmetric`; `node_mean_11` at `minmax-symmetric`; `node_mean_11` at `percentile-asymmetric`; `node_mean_11` at `percentile-symmetric` | 0 | planted | 82/82 |
| `efficientnet_b0` | DRIVER | 6 of 8 | 82 | 0.00 to 2.05 | `node_mean_11` at `entropy-asymmetric`; `node_mean_1` at `mse-asymmetric` | 0 | planted | 82/82 |
| `lenet` | PLUGIN | 8 of 8 | 5 | 0.98 to 1.01 | none | 0 | planted | 5/5 |
| `lenet_batched` | PLUGIN | 8 of 8 | 5 | 1.00 to 1.01 | none | 0 | planted | 5/5 |
| `depthwise_separable` | PLUGIN | 8 of 8 | 2 | 1.00 to 1.00 | none | 0 | planted | 2/2 |
| `resnet_block` | PLUGIN | 8 of 8 | 2 | 1.00 to 1.00 | none | 0 | planted | 2/2 |
| `inception_block` | PLUGIN | 8 of 8 | 1 | 1.00 to 1.00 | none | 0 | doctored | 3/3 |
| `conv_bn_relu_stack` | PLUGIN | 8 of 8 | 3 | 0.97 to 1.28 | none | 0 | planted | 3/3 |
| `dilated_stack` | PLUGIN | 8 of 8 | 2 | 1.00 to 1.00 | none | 0 | planted | 2/2 |

## Results

### Accuracy on ImageNetV2 (10000 images)

Top-1 and top-5 are given in percent with 95 percent Wilson intervals. Each
delta is a paired difference against FP32 on the same images, in percentage
points with a 95 percent interval. FP32 runs on the CPU (onnxruntime). FP16,
INT8 and NNCF run on the NPU. **Bold** marks the headline configuration.
`n/a` marks a configuration whose D-0080 guard failed for the member's
compiler type: it was not run.

**`resnet18`**, INT8 compiler type PLUGIN:

| Run | Top-1 | Top-5 | Top-1 minus FP32 | Top-5 minus FP32 | Top-1 minus FP16 |
|---|---|---|---|---|---|
| `fp32` | 57.27 [56.30, 58.24] | 79.89 [79.09, 80.66] | - | - | +0.02 [-0.03, +0.07] |
| `fp16` | 57.25 [56.28, 58.22] | 79.89 [79.09, 80.66] | -0.02 [-0.07, +0.03] | +0.00 [-0.03, +0.03] | - |
| `minmax-symmetric` | 56.88 [55.91, 57.85] | 79.82 [79.02, 80.60] | -0.39 [-0.64, -0.14] | -0.07 [-0.28, +0.14] | -0.37 [-0.62, -0.12] |
| `minmax-asymmetric` | 57.10 [56.13, 58.07] | 79.59 [78.79, 80.37] | -0.17 [-0.41, +0.07] | -0.30 [-0.51, -0.09] | -0.15 [-0.38, +0.08] |
| `percentile-symmetric` | 56.77 [55.80, 57.74] | 79.70 [78.90, 80.48] | -0.50 [-0.79, -0.21] | -0.19 [-0.42, +0.04] | -0.48 [-0.77, -0.19] |
| `percentile-asymmetric` | 56.77 [55.80, 57.74] | 79.72 [78.92, 80.50] | -0.50 [-0.79, -0.21] | -0.17 [-0.40, +0.06] | -0.48 [-0.77, -0.19] |
| **`mse-symmetric`** | 56.91 [55.94, 57.88] | 79.78 [78.98, 80.56] | -0.36 [-0.60, -0.12] | -0.11 [-0.30, +0.08] | -0.34 [-0.58, -0.10] |
| `mse-asymmetric` | 57.06 [56.09, 58.03] | 79.73 [78.93, 80.51] | -0.21 [-0.45, +0.03] | -0.16 [-0.36, +0.04] | -0.19 [-0.42, +0.04] |
| `entropy-symmetric` | 55.03 [54.05, 56.00] | 78.03 [77.21, 78.83] | -2.24 [-2.77, -1.71] | -1.86 [-2.28, -1.44] | -2.22 [-2.75, -1.69] |
| `entropy-asymmetric` | 54.32 [53.34, 55.29] | 77.33 [76.50, 78.14] | -2.95 [-3.52, -2.38] | -2.56 [-3.02, -2.10] | -2.93 [-3.50, -2.36] |
| `nncf` | 56.97 [56.00, 57.94] | 79.75 [78.95, 80.53] | -0.30 [-0.60, -0.00] | -0.14 [-0.36, +0.08] | -0.28 [-0.58, +0.02] |

NNCF minus the headline: top-1 +0.06 [-0.24, +0.36], top-5 -0.03 [-0.25, +0.19].

**`mobilenet_v2`**, INT8 compiler type PLUGIN:

| Run | Top-1 | Top-5 | Top-1 minus FP32 | Top-5 minus FP32 | Top-1 minus FP16 |
|---|---|---|---|---|---|
| `fp32` | 59.67 [58.70, 60.63] | 81.95 [81.18, 82.69] | - | - | +0.01 [-0.06, +0.08] |
| `fp16` | 59.66 [58.69, 60.62] | 82.02 [81.26, 82.76] | -0.01 [-0.08, +0.06] | +0.07 [+0.01, +0.13] | - |
| **`minmax-symmetric`** | 59.63 [58.66, 60.59] | 81.75 [80.98, 82.49] | -0.04 [-0.39, +0.31] | -0.20 [-0.44, +0.04] | -0.03 [-0.38, +0.32] |
| `minmax-asymmetric` | 59.69 [58.73, 60.65] | 81.92 [81.15, 82.66] | +0.02 [-0.32, +0.36] | -0.03 [-0.28, +0.22] | +0.03 [-0.31, +0.37] |
| `percentile-symmetric` | 59.53 [58.56, 60.49] | 81.92 [81.15, 82.66] | -0.14 [-0.49, +0.21] | -0.03 [-0.28, +0.22] | -0.13 [-0.48, +0.22] |
| `percentile-asymmetric` | 59.42 [58.45, 60.38] | 81.86 [81.09, 82.60] | -0.25 [-0.59, +0.09] | -0.09 [-0.34, +0.16] | -0.24 [-0.57, +0.09] |
| `mse-symmetric` | 59.67 [58.70, 60.63] | 82.02 [81.26, 82.76] | +0.00 [-0.34, +0.34] | +0.07 [-0.18, +0.32] | +0.01 [-0.33, +0.35] |
| `mse-asymmetric` | 59.38 [58.41, 60.34] | 81.95 [81.18, 82.69] | -0.29 [-0.63, +0.05] | +0.00 [-0.24, +0.24] | -0.28 [-0.63, +0.07] |
| `entropy-symmetric` | 0.21 [0.14, 0.32] | 0.85 [0.69, 1.05] | -59.46 [-60.42, -58.50] | -81.10 [-81.87, -80.33] | -59.45 [-60.41, -58.49] |
| `entropy-asymmetric` | 0.32 [0.23, 0.45] | 1.82 [1.58, 2.10] | -59.35 [-60.32, -58.38] | -80.13 [-80.92, -79.34] | -59.34 [-60.31, -58.37] |

**`mobilenet_v3_small`**, INT8 compiler type DRIVER:

| Run | Top-1 | Top-5 | Top-1 minus FP32 | Top-5 minus FP32 | Top-1 minus FP16 |
|---|---|---|---|---|---|
| `fp32` | 54.72 [53.74, 55.69] | 77.19 [76.36, 78.00] | - | - | -0.05 [-0.19, +0.09] |
| `fp16` | 54.77 [53.79, 55.74] | 77.18 [76.35, 77.99] | +0.05 [-0.09, +0.19] | -0.01 [-0.09, +0.07] | +0.00 [+0.00, +0.00] |
| `fp16-DRIVER` | 54.77 [53.79, 55.74] | 77.18 [76.35, 77.99] | +0.05 [-0.09, +0.19] | -0.01 [-0.09, +0.07] | - |
| `minmax-symmetric` | n/a | n/a | n/a | n/a | n/a |
| `minmax-asymmetric` | 1.52 [1.30, 1.78] | 4.59 [4.20, 5.02] | -53.20 [-54.19, -52.21] | -72.60 [-73.49, -71.71] | -53.25 [-54.24, -52.26] |
| `percentile-symmetric` | 2.72 [2.42, 3.06] | 7.01 [6.53, 7.53] | -52.00 [-53.00, -51.00] | -70.18 [-71.09, -69.27] | -52.05 [-53.05, -51.05] |
| **`percentile-asymmetric`** | 9.26 [8.71, 9.84] | 20.90 [20.11, 21.71] | -45.46 [-46.48, -44.44] | -56.29 [-57.30, -55.28] | -45.51 [-46.53, -44.49] |
| `mse-symmetric` | 2.34 [2.06, 2.66] | 6.27 [5.81, 6.76] | -52.38 [-53.37, -51.39] | -70.92 [-71.83, -70.01] | -52.43 [-53.42, -51.44] |
| `mse-asymmetric` | 3.63 [3.28, 4.01] | 9.59 [9.03, 10.18] | -51.09 [-52.09, -50.09] | -67.60 [-68.54, -66.66] | -51.14 [-52.14, -50.14] |
| `entropy-symmetric` | 6.15 [5.70, 6.64] | 16.81 [16.09, 17.56] | -48.57 [-49.58, -47.56] | -60.38 [-61.37, -59.39] | -48.62 [-49.63, -47.61] |
| `entropy-asymmetric` | 8.12 [7.60, 8.67] | 19.98 [19.21, 20.78] | -46.60 [-47.62, -45.58] | -57.21 [-58.21, -56.21] | -46.65 [-47.67, -45.63] |

**`efficientnet_b0`**, INT8 compiler type DRIVER:

| Run | Top-1 | Top-5 | Top-1 minus FP32 | Top-5 minus FP32 | Top-1 minus FP16 |
|---|---|---|---|---|---|
| `fp32` | 66.05 [65.12, 66.97] | 86.08 [85.39, 86.74] | - | - | -0.02 [-0.09, +0.05] |
| `fp16` | 66.07 [65.14, 66.99] | 86.14 [85.45, 86.80] | +0.02 [-0.05, +0.09] | +0.06 [-0.00, +0.12] | +0.00 [+0.00, +0.00] |
| `fp16-DRIVER` | 66.07 [65.14, 66.99] | 86.14 [85.45, 86.80] | +0.02 [-0.05, +0.09] | +0.06 [-0.00, +0.12] | - |
| `minmax-symmetric` | 3.96 [3.60, 4.36] | 8.71 [8.17, 9.28] | -62.09 [-63.06, -61.12] | -77.37 [-78.20, -76.54] | -62.11 [-63.08, -61.14] |
| `minmax-asymmetric` | 38.63 [37.68, 39.59] | 61.11 [60.15, 62.06] | -27.42 [-28.40, -26.44] | -24.97 [-25.87, -24.07] | -27.44 [-28.43, -26.45] |
| `percentile-symmetric` | 46.69 [45.71, 47.67] | 69.60 [68.69, 70.49] | -19.36 [-20.28, -18.44] | -16.48 [-17.26, -15.70] | -19.38 [-20.30, -18.46] |
| **`percentile-asymmetric`** | 63.80 [62.85, 64.74] | 84.60 [83.88, 85.29] | -2.25 [-2.77, -1.73] | -1.48 [-1.86, -1.10] | -2.27 [-2.79, -1.75] |
| `mse-symmetric` | 44.13 [43.16, 45.11] | 67.63 [66.71, 68.54] | -21.92 [-22.85, -20.99] | -18.45 [-19.27, -17.63] | -21.94 [-22.87, -21.01] |
| `mse-asymmetric` | n/a | n/a | n/a | n/a | n/a |
| `entropy-symmetric` | 59.29 [58.32, 60.25] | 81.62 [80.85, 82.37] | -6.76 [-7.44, -6.08] | -4.46 [-4.97, -3.95] | -6.78 [-7.46, -6.10] |
| `entropy-asymmetric` | n/a | n/a | n/a | n/a | n/a |

### SQNR

Output SQNR in dB against the float module's exact output. Computed means
the reference interpreter in float64; device means the NPU. The inputs are
16 Imagenette selection images for the trained CNNs and seeded inputs 8000
to 8015 for the synthetic ones. The SQNR of every quantized op's output,
per configuration, is in `experiments/p7/sqnr/<member>.json` under
`layers_db`. Its median per configuration is in the summary.

| Model | `minmax-symmetric` | `minmax-asymmetric` | `percentile-symmetric` | `percentile-asymmetric` | `mse-symmetric` | `mse-asymmetric` | `entropy-symmetric` | `entropy-asymmetric` | Device FP16 | Device INT8 (headline) | Device NNCF |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `resnet18` | 27.1 | 27.2 | 23.0 | 22.9 | **27.5** | 27.3 | 12.6 | 11.3 | 59.4 | 27.5 | 23.3 |
| `mobilenet_v2` | **18.1** | 18.4 | 18.4 | 18.2 | 18.9 | 18.7 | -0.8 | -0.3 | 44.7 | 18.0 | n/a |
| `mobilenet_v3_small` | -1.2 | 1.0 | 1.0 | **2.4** | 1.4 | 1.3 | 2.7 | 3.2 | 43.2 | 2.4 | n/a |
| `efficientnet_b0` | -1.4 | -0.7 | 1.0 | **9.9** | 0.8 | 4.0 | 5.3 | 10.0 | 46.0 | 9.7 | n/a |
| `lenet` | 47.7 | 47.9 | **50.1** | 48.9 | 48.6 | 48.2 | 12.9 | 17.6 | 70.3 | 49.2 | n/a |
| `lenet_batched` | 48.1 | 48.5 | 48.6 | 47.9 | 48.4 | **48.7** | 13.2 | 23.8 | 69.8 | 48.3 | n/a |
| `depthwise_separable` | 48.1 | **48.4** | 47.9 | 48.1 | 48.4 | 48.3 | 20.9 | 28.0 | 76.7 | 48.5 | n/a |
| `resnet_block` | 51.3 | 51.3 | 48.6 | 48.6 | **51.5** | 51.4 | 22.3 | 27.4 | 72.3 | 51.6 | n/a |
| `inception_block` | 40.6 | 40.5 | 40.6 | **40.7** | 40.6 | 40.5 | 40.7 | 40.5 | 68.8 | 40.7 | n/a |
| `conv_bn_relu_stack` | 38.4 | 37.3 | **38.7** | 37.9 | 38.2 | 37.5 | 15.6 | 14.7 | 62.2 | 38.1 | n/a |
| `dilated_stack` | **35.7** | 35.6 | 34.1 | 34.1 | 35.2 | 34.9 | 13.1 | 18.0 | 66.9 | 35.5 | n/a |

### Device time, throughput and compile time

Device time is the median of each session's median, over two sessions, in
us. Throughput is inferences per second at 4 requests in flight. Compile time
is the median warm compile, in ms. The ratios are INT8 over FP16, with both
built by the member's compiler type.

| Model | Compiler type | Device FP16 | Device INT8 | INT8 / FP16 | Device NNCF | NNCF / INT8 | Throughput FP16 | Throughput INT8 | Warm compile FP16 | Warm compile INT8 | Cold compile FP16 | Cold compile INT8 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `resnet18` | PLUGIN | 412.6 / 415.1 | 240.3 / 241.5 | 0.58 | 228.1 / 228.7 | 0.95 | 2441 | 4261 | 487 | 507 | 538 | 516 |
| `mobilenet_v2` | PLUGIN | 178.1 / 180.4 | 129.9 / 130.9 | 0.73 | - | - | 5735 | 8039 | 471 | 630 | 513 | 662 |
| `mobilenet_v3_small` | DRIVER | 169.6 / 169.1 | 144.6 / 145.9 | 0.86 | - | - | 5987 | 7058 | 611 | 733 | 666 | 761 |
| `efficientnet_b0` | DRIVER | 432.3 / 432.3 | 370.4 / 373.8 | 0.86 | - | - | 2349 | 2728 | 1055 | 1256 | 1094 | 1291 |
| `lenet` | PLUGIN | 32.6 / 33.5 | 34.6 / 34.0 | 1.04 | - | - | 29087 | 27896 | 112 | 130 | 157 | 175 |
| `lenet_batched` | PLUGIN | 51.4 / 53.5 | 61.0 / 61.5 | 1.17 | - | - | 22440 | 17980 | 157 | 173 | 198 | 214 |
| `depthwise_separable` | PLUGIN | 29.6 / 29.1 | 22.6 / 28.2 | 0.86 | - | - | 32145 | 32247 | 92 | 100 | 129 | 142 |
| `resnet_block` | PLUGIN | 26.5 / 24.0 | 24.9 / 26.8 | 1.03 | - | - | 32101 | 31412 | 90 | 100 | 132 | 143 |
| `inception_block` | PLUGIN | 30.6 / 30.9 | 36.7 / 34.9 | 1.16 | - | - | 27378 | 27384 | 110 | 106 | 150 | 146 |
| `conv_bn_relu_stack` | PLUGIN | 29.4 / 29.6 | 29.4 / 29.5 | 1.00 | - | - | 28033 | 27740 | 102 | 110 | 142 | 151 |
| `dilated_stack` | PLUGIN | 32.1 / 34.3 | 31.5 / 38.7 | 1.05 | - | - | 27857 | 27390 | 91 | 101 | 133 | 139 |

### Coverage: contraction layers in the profile

| Model | Contraction layers, FP16 | Contraction layers, INT8 | Matched by name | INT8 faster | DPU busy FP16, us | DPU busy INT8, us |
|---|---|---|---|---|---|---|
| `resnet18` | 21 | 21 | 21 | 21 | 762.7 | 406.4 |
| `mobilenet_v2` | 53 | 53 | 53 | 52 | 384.6 | 251.4 |
| `mobilenet_v3_small` | 54 | 54 | 54 | 45 | 200.2 | 133.3 |
| `efficientnet_b0` | 82 | 82 | 82 | 75 | 665.0 | 448.0 |
| `lenet` | 5 | 5 | 5 | 3 | 6.0 | 6.0 |
| `lenet_batched` | 5 | 5 | 5 | 3 | 19.4 | 19.0 |
| `depthwise_separable` | 2 | 2 | 2 | 1 | 0.9 | 0.5 |
| `resnet_block` | 2 | 2 | 1 | 1 | 0.8 | 0.6 |
| `inception_block` | 3 | 3 | 3 | 2 | 1.7 | 1.2 |
| `conv_bn_relu_stack` | 3 | 3 | 1 | 1 | 0.2 | 0.2 |
| `dilated_stack` | 2 | 2 | 2 | 2 | 4.8 | 3.0 |


## The predictions

### `p7-int8-accuracy`

This prediction was committed at 4bbc92f, before any INT8 build ran on an
ImageNetV2 image. Its points are recomputed into `experiments/p7/summary.json`
under `accuracy_prediction`. Thirteen of the fifteen answered points were
met, and one could not be answered.

| Point | Bracket | Value | Met |
|---|---|---|---|
| `resnet18` INT8 minus FP32, top-1 | -1.5 to +0.3 | -0.36 | yes |
| `resnet18` INT8 minus FP32, top-5 | -1.5 to +0.3 | -0.11 | yes |
| `mobilenet_v2` INT8 minus FP32, top-1 | -3.0 to +0.3 | -0.04 | yes |
| `mobilenet_v2` INT8 minus FP32, top-5 | -3.0 to +0.3 | -0.20 | yes |
| `mobilenet_v3_small` INT8 minus FP32, top-1 | -52.7 to -39.7 | -45.46 | yes |
| `mobilenet_v3_small` INT8 minus FP32, top-5 | -52.7 to -39.7 | -56.29 | **no** |
| `efficientnet_b0` INT8 minus FP32, top-1 | -12.0 to -2.0 | -2.25 | yes |
| `efficientnet_b0` INT8 minus FP32, top-5 | -12.0 to -2.0 | -1.48 | **no** |
| Headline within 1.0 of the best guarded configuration | 1.0 | 0.19, 0.06, 0, 0 | yes, all four |
| NNCF minus headline, `resnet18`, top-1 | -1.0 to +1.0 | +0.06 | yes |
| NNCF minus headline, `efficientnet_b0`, top-1 | -1.0 to +10.0 | none | not answerable: NNCF's model fails its check |
| FP16 with DRIVER minus FP32, `mobilenet_v3_small` | -0.3 to +0.3 | +0.05 | yes |
| FP16 with DRIVER minus FP32, `efficientnet_b0` | -0.3 to +0.3 | +0.02 | yes |

The two misses are top-5 points.
- In the broken `mobilenet_v3_small`, top-5 falls further than top-1.
- In `efficientnet_b0`, top-5 falls less than top-1.
- The prediction gave each member one bracket for both, which was wrong
  in both directions.

### `p7-int8-latency`

This prediction was committed at 7f48a13, before any INT8 latency cell.
For a DRIVER member, INT8 is set against FP16 measured with DRIVER (ADR
0054). The ratio against PLUGIN's FP16 is also in the summary, at 0.85
for both members. Thirty-four of the thirty-five answered points were met,
and NNCF against INT8 for `efficientnet_b0` could not be answered.

| Point | Bracket | Values | Met |
|---|---|---|---|
| INT8 / FP16 device time, `resnet18` | 0.40 to 0.85 | 0.58 | yes |
| `mobilenet_v2` | 0.60 to 1.05 | 0.73 | yes |
| `mobilenet_v3_small` | 0.70 to 1.15 | 0.86 | yes |
| `efficientnet_b0` | 0.65 to 1.10 | 0.86 | yes |
| each synthetic CNN | 0.80 to 1.20 | 0.86 to 1.17 | yes, all seven |
| synthetic median | 0.85 to 1.10 | 1.04 | yes |
| NNCF / INT8 device time, `resnet18` | 0.60 to 1.05 | 0.95 | yes |
| Throughput at 4 in flight, within 0.15 of the reciprocal | | `depthwise_separable` 1.00 against 1.16 | **no**, the other ten yes |
| Warm compile INT8 / FP16 | 0.8 to 1.6 | 0.96 to 1.34 | yes, all eleven |

## What INT8 costs

INT8 cuts the contractions' DPU busy time by a third to a half on the
trained networks: 762.7 to 406.4 us summed for `resnet18`, and 200.2 to
133.3 us for `mobilenet_v3_small`. The rest of the device time does not
shrink with it:
- `resnet18` falls to 0.58 of FP16 device time.
- The mobile networks fall to 0.73 to 0.86.
- The synthetic networks stay near 1, because their time is the fixed cost
  of an inference.

The accuracy cost depends on the activations, not on the method alone:

| Model | Activations | INT8 minus FP32 (top-1, headline) |
|---|---|---|
| `resnet18` | ReLU | -0.36 points |
| `mobilenet_v2` | ReLU6 | -0.04 points |
| `efficientnet_b0` | SiLU | -2.25 points |
| `mobilenet_v3_small` | hard swish | -45.46 points |

In `mobilenet_v3_small` and `efficientnet_b0`, a per tensor activation
range after the stem's hard swish or SiLU leaves the first depthwise
convolution only a few levels. Per channel activations, or keeping that
layer in f16, are the obvious next steps (P8 and later). Neither is part
of this phase's policy. The audit below confirmed this by localization
and by an independent implementation.

Entropy calibration clips ReLU6 outputs. It destroys `mobilenet_v2`
(0.21 and 0.32 percent top-1) and costs `resnet18` 2.2 to 3.0 points. The
audit traced this to TensorRT's method itself, not to this
implementation.

NNCF at its defaults computes wrong results on the NPU for three of the
four networks (D-0089). The audit found the cause in Intel's compiler,
not in NNCF. For `resnet18` it ties with this project's build, and its
weights are quantized on the NPU: NNCF stores them as i8 constants, which
the compiler quantizes (`experiments/p7/nncf/d0089-impact.json`).

## The audit (ADR 0055)

Before P7 merged, an audit asked of each collapse whether it is a defect
of this project or what per tensor post-training quantization does to that
network. It used the Imagenette selection split only and never read
ImageNetV2. Its verdicts, with the reasoning, are in ADR 0055:
- No collapse is a defect of this project.
- Three defects were found and fixed, none of which changed a verdict:
  one in the NNCF check (D-0096) and two in the audit's own tool (D-0097,
  D-0098).
- NNCF's failures on the NPU come from Intel's compiler (D-0089).

### Steps and commands

```
# The CPU cross-check: onnxruntime, NNCF's IR, this project's IR
python scripts/crosscheck.py ort --member M --work <dir>
python scripts/crosscheck.py nncf-cpu --member M --xml <nncf>/M/model.xml --work <dir>
python scripts/crosscheck.py project-cpu --member M --work <dir>
python scripts/crosscheck.py summary [--check]
# Localization by quantizer, in the reference interpreter
python scripts/quant_audit.py localize --member M --config C --work <dir>
python scripts/quant_audit.py entropy --member mobilenet_v2 --selection --work <dir>
python scripts/quant_audit.py high-sqnr --member mobilenet_v3_small --config percentile-asymmetric --work <dir>
# NNCF: the CPU against the NPU, one change at a time, and a minimal graph
python scripts/nncf_attribution.py --nncf <nncf> --work <dir>
```

The results are under `experiments/p7/crosscheck/`, `experiments/p7/audit/`
and `experiments/p7/nncf/attribution.json`. pytest recomputes the
cross-check summary and the entropy thresholds from the committed files.

### The cross-check (selection top-1 of 500, percent)

These are selection split numbers, so they are relative: 482 of the 500
images are ImageNet training images, which the torchvision models saw
(Steps, item 1). They are not estimates of accuracy on unseen images. The
audit only compares configurations, tools and devices on the same images,
and its verdicts rest on those comparisons, so they stand.

A `-` in the NPU column marks a configuration whose guard failed under the
member's compiler type, so it was not run. onnxruntime has no MSE
calibrator. "2048 bins" is onnxruntime's entropy at 2048 histogram bins
and 255 quantized bins. Its defaults (128 and 128) hardly search. The
versions:
- onnxruntime 1.32.0 on its CPU execution provider;
- NNCF 3.5.0 and OpenVINO 2026.5.1, CPU plugin at f32.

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

onnxruntime was set as close to this policy as it can express. The gaps
are listed in ADR 0055:
- symmetric activations are always int8, `a / 127`, even after a ReLU;
- scales are f32, with no f16 limits;
- there is no MSE calibrator;
- the asymmetric percentile cuts half as much on each side;
- entropy ranges are always symmetric;
- histograms are rebinned between calibration chunks.

### Localization

| Collapse | Output SQNR, all / weights only / activations only, dB | Culprit (alone, dB) | Selection top-1 as built / culprit in float / culprit per channel (FP32) |
|---|---|---|---|
| `mobilenet_v3_small`, `percentile-asymmetric` | 2.44 / 18.79 / 2.16 | stem hard swish into the first depthwise convolution (2.22) | 18.4 / 73.2 / 73.2 (74.4) |
| `mobilenet_v3_small`, `minmax-asymmetric` | 1.03 / 21.29 / 1.10 | the same (1.45), and `node_relu_2` (16.35) | 4.6 / 74.4 / 74.0 (74.4) |
| `efficientnet_b0`, `minmax-asymmetric` | -0.72 / 20.66 / -0.35 | stem SiLU into the first depthwise convolution (1.28), and 9 milder | 54.2 / 86.4 / 86.4 (87.0) |
| `efficientnet_b0`, `minmax-symmetric` | -1.41 / 20.58 / -1.43 | the same stem SiLU (2.76), and 15 milder, all stored `i8` | 3.6 / 84.0 / 84.8 (87.0) |
| `mobilenet_v2`, `entropy-symmetric` | -0.77 / 19.34 / -0.78 | 20 ReLU6 outputs and the classifier's input (0.05 to 19.3) | 0.0 / 71.6 / 71.6 (72.8) |
| `mobilenet_v2`, `entropy-asymmetric` | -0.33 / 19.36 / -0.33 | the same 21 (0.33 to 19.4) | 0.2 / 71.4 / 71.4 (72.8) |

In `mobilenet_v3_small`, the culprit's range is set by one channel that
reaches 95. Five channels each vary by less than 0.3, which spans about two
of the 255 levels. The BN fold gave those same five channels the layer's largest
depthwise weights, up to 24.6.

The layers above 100 dB in the SQNR table (`mobilenet_v3_small`'s
`node_conv2d_3` and `node_conv2d_14`) have inputs that are 0 on every SQNR
image. Their output is their bias, and the SQNR is the i32 bias rounding.

### Entropy against TensorRT, pytorch-quantization and onnxruntime

The thresholds on `mobilenet_v2`'s committed histograms, in the
activation's units (`experiments/p7/audit/mobilenet_v2-entropy.json`):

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

This project follows TensorRT's published search. With 256 levels for an
unsigned tensor it clips less than TensorRT's own 128. The collapse comes
from the method: a zero spike in bin 0 stays in a chunk of its own only
while the window is narrower than twice the levels, so the search stops
there. NVIDIA's pytorch-quantization sets `bins[0] = bins[1]` first. With
its ranges in place of this project's, `entropy-symmetric` scores 364 of
500 on the selection split, which is FP32's 364. As built it scores 0.
onnxruntime's entropy at 2048 bins collapses the model too (0 of 500).

### NNCF on the CPU and on the NPU

NNCF writes each depthwise weight FakeQuantize with limits of shape
(G, 1, 1, 1, kw), one range per output channel and kernel column. Intel's
compiler, PLUGIN and DRIVER alike, computes such a convolution wrongly. In
a minimal graph the NPU's output is 0.341 of the RMS away from the CPU's
(`experiments/p7/nncf/attribution.json`).

With one range per output channel the compiler is not right either: it
drops the weight quantizer (D-0089, corrected on 2026-12-27). Intel's
SplitFakeQuant replaces a weight FakeQuantize on a constant stored as a
float, with limits that are not one value and equal input and output
ranges, by the unquantized constant. So the minimal graph's 0.0038 with
one range per output channel is the quantizer missing, not f16 error,
and reducing NNCF's limits to one per output channel makes the NPU agree
with the CPU only because those depthwise weights are then unquantized
on the NPU: 17, 11 and 16 quantizers dropped
(`experiments/p7/nncf/d0089-impact.json`). No reported result is
affected. Neither NNCF's `resnet18` nor any INT8 build of this
project's own has a weight FakeQuantize on a float constant, so that
branch never fires on them, and every quantized contraction reaches the
DPU with quantized weights.

On the CPU, NNCF's models score 75.6 (`resnet18`), 73.6 (`mobilenet_v2`),
76.0 (`mobilenet_v3_small`) and 72.0 (`efficientnet_b0`, against 87.0 for
FP32).

