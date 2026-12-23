<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# P3 results

The model suite imported, verified and checked against onnxruntime. No
device is involved: P3 runs no NPU, driver, compiler or OpenVINO.

| File | Written by | What it holds |
|---|---|---|
| `agreement.json` | `python -I scripts/suite_agreement.py`, after `python -I scripts/fetch_suite.py` filled the cache | Per suite member: the import (always verified by `npu-opt`), its `npu` op counts, the module size, the timings, and per output the reference against onnxruntime: the largest absolute error, the largest and median tolerance, and the worst ratio of error to tolerance |
| `../reachability/import.json` | `python -I scripts/write_import_evidence.py` | The `import` layer's evidence: each `npu` op with the mapping cases that import to it |
| `../reachability/model.json` | `python -I scripts/suite_agreement.py` | The `model` layer's evidence: each `npu` op with the suite members that import to it |

Manifest summary: commit 9791a7d (the code that produced the files),
suite manifest `models/suite.json` (sha256 in the file), npu-opt from
LLVM 23.1.8, onnx 1.24.0, onnxruntime
1.32.0 (CPU provider, every graph optimisation off),
numpy 2.5.5, Python 3.12.10, Windows 11. Input: one
standard normal tensor per graph input, numpy seed 20261223. Reference:
`npu_frontend.refexec` in float64 with 16 Monte Carlo samples (seed
20261223); tolerance 8 times the samples' RMS spread (ADR 0029).

## Result

All 38 members import, verify and agree; the worst
ratio of error to tolerance over the suite is
0.419.

| Member | Group | `npu` ops | Import (s) | Reference and onnxruntime (s) | Max abs error | Tolerance (max) | Worst error / tolerance |
|---|---|---:|---:|---:|---:|---:|---:|
| `resnet18` | trained | 92 | 3.24 | 3.52 | 2.68e-06 | 0.000489 | 0.016 |
| `mobilenet_v2` | trained | 207 | 1.49 | 4.15 | 2.68e-06 | 0.000359 | 0.031 |
| `mobilenet_v3_small` | trained | 232 | 1.27 | 1.50 | 3.22e-06 | 0.000764 | 0.0151 |
| `efficientnet_b0` | trained | 404 | 1.88 | 8.44 | 1.52e-06 | 0.000255 | 0.00782 |
| `vit_tiny_patch16_224` | trained | 450 | 1.95 | 9.95 | 7.19e-06 | 0.000703 | 0.0242 |
| `lenet` | synthetic | 25 | 0.75 | 0.01 | 2.61e-08 | 3.25e-06 | 0.0104 |
| `depthwise_separable` | synthetic | 9 | 0.74 | 0.00 | 4.52e-08 | 7.29e-07 | 0.0968 |
| `resnet_block` | synthetic | 11 | 0.74 | 0.00 | 1.97e-07 | 7.53e-06 | 0.0457 |
| `inception_block` | synthetic | 11 | 0.74 | 0.01 | 3.41e-07 | 2.47e-05 | 0.0832 |
| `conv_bn_relu_stack` | synthetic | 22 | 0.75 | 0.01 | 8.39e-08 | 1.68e-06 | 0.0591 |
| `dilated_stack` | synthetic | 10 | 0.75 | 0.00 | 3.31e-07 | 2.28e-05 | 0.0282 |
| `lenet_batched` | synthetic | 25 | 0.79 | 0.03 | 3.05e-08 | 4.04e-06 | 0.0152 |
| `mb_conv_c64_h56_k3_f32` | microbenchmarks | 3 | 0.77 | 0.21 | 2.78e-06 | 0.000226 | 0.0256 |
| `mb_conv_c256_h14_k3_f32` | microbenchmarks | 3 | 0.87 | 0.12 | 1.71e-06 | 0.000837 | 0.00362 |
| `mb_conv_c24_h56_k1_f32` | microbenchmarks | 3 | 0.75 | 0.20 | 1.94e-06 | 1.96e-05 | 0.185 |
| `mb_depthwise_c144_h56_s1_f32` | microbenchmarks | 3 | 0.74 | 0.33 | 1.02e-06 | 1.26e-05 | 0.204 |
| `mb_depthwise_c144_h56_s2_f32` | microbenchmarks | 3 | 0.74 | 0.13 | 1.01e-06 | 1.17e-05 | 0.261 |
| `mb_matmul_m197_k192_n576_f32` | microbenchmarks | 2 | 0.77 | 0.17 | 2.15e-06 | 5.94e-05 | 0.0658 |
| `mb_matmul_m197_k768_n192_f32` | microbenchmarks | 2 | 0.78 | 0.05 | 1.85e-06 | 0.000197 | 0.0185 |
| `mb_elementwise_add_c64_h56_f32` | microbenchmarks | 1 | 0.74 | 0.09 | 2.38e-07 | 1.83e-06 | 0.419 |
| `mb_elementwise_mul_c112_h14_channel_f32` | microbenchmarks | 1 | 0.75 | 0.01 | 3.71e-07 | 2.57e-06 | 0.339 |
| `mb_pooling_max_c64_h112_k3s2_f32` | microbenchmarks | 1 | 0.74 | 0.26 | 0 | 0 | 0 |
| `mb_pooling_avg_c64_h56_k2s2_f32` | microbenchmarks | 1 | 0.74 | 0.05 | 1.56e-07 | 1.94e-06 | 0.189 |
| `mb_conv_c64_h56_k3_f16` | microbenchmarks | 3 | 0.75 | 0.20 | 0.00195 | 1.85 | 0.00249 |
| `mb_conv_c256_h14_k3_f16` | microbenchmarks | 3 | 0.81 | 0.10 | 0.00195 | 6.88 | 0.000663 |
| `mb_conv_c24_h56_k1_f16` | microbenchmarks | 3 | 0.74 | 0.20 | 0.00195 | 0.151 | 0.0355 |
| `mb_depthwise_c144_h56_s1_f16` | microbenchmarks | 3 | 0.75 | 0.32 | 0.00195 | 0.0963 | 0.077 |
| `mb_depthwise_c144_h56_s2_f16` | microbenchmarks | 3 | 0.75 | 0.12 | 0.00195 | 0.096 | 0.0657 |
| `mb_matmul_m197_k192_n576_f16` | microbenchmarks | 2 | 0.76 | 0.17 | 0.00191 | 0.48 | 0.00578 |
| `mb_matmul_m197_k768_n192_f16` | microbenchmarks | 2 | 0.76 | 0.04 | 0.000976 | 1.66 | 0.00142 |
| `mb_elementwise_add_c64_h56_f16` | microbenchmarks | 1 | 0.74 | 0.09 | 0.00195 | 0.015 | 0.418 |
| `mb_elementwise_mul_c112_h14_channel_f16` | microbenchmarks | 1 | 0.74 | 0.01 | 0.00214 | 0.0211 | 0.327 |
| `mb_pooling_max_c64_h112_k3s2_f16` | microbenchmarks | 1 | 0.75 | 0.28 | 0 | 0 | 0 |
| `mb_pooling_avg_c64_h56_k2s2_f16` | microbenchmarks | 1 | 0.74 | 0.05 | 0.000732 | 0.0159 | 0.111 |
| `mb_qdq_conv_per_tensor_i8` | microbenchmarks | 7 | 0.75 | 0.06 | 3.3e-06 | 0.000115 | 0.0519 |
| `mb_qdq_matmul_per_tensor_i8` | microbenchmarks | 5 | 0.75 | 0.24 | 2.34e-06 | 5.71e-05 | 0.067 |
| `mb_qdq_conv_per_channel_i8` | microbenchmarks | 7 | 0.75 | 0.06 | 3.15e-06 | 0.000119 | 0.0634 |
| `mb_qdq_matmul_per_channel_i8` | microbenchmarks | 5 | 0.76 | 0.27 | 2.74e-06 | 5.72e-05 | 0.0713 |

The run takes 35 s of import and 31 s of reference
and onnxruntime on this laptop (Intel Core Ultra, Panther Lake), about
70 s in all; `pytest -m suite` repeats it in about the same time.

## What the run shows

- **The trained models with their real weights** import to the same `npu`
  op counts the P2 census predicted from random weights (92, 207, 232, 404
  and 450), so nothing in the importer depended on the weights' values.
- **The tolerance is tight where the arithmetic is.** The f32 ratios sit
  between 0.004 and 0.42, and the tests in `test_reference_interpreter.py`
  show the same tolerance failing for transposed convolution pads, for an
  epsilon of 1e-4 in place of 1e-5 in batch or layer normalisation, and for
  an f32 answer rounded to f16.
- **The f16 tolerance of a contraction is loose against onnxruntime.**
  `refexec` bounds an f16 convolution or matmul as if it accumulated in f16,
  because the dialect does not fix the accumulator type and a runtime that
  accumulates in f16 is a correct implementation of it. onnxruntime's CPU
  kernels accumulate f16 in f32 and round once, so their f16 contraction
  ratios are 0.0007 to 0.08, against 0.11 to 0.42 for the f16 elementwise
  ops and the four term average pool. Fixing an f32 accumulator for f16 ops in the dialect would
  tighten these bounds; that is a P4 decision, when the NPU's own f16
  arithmetic is measured.
- **The QDQ microbenchmarks import with explicit `npu.quantize` and
  `npu.dequantize`** (ADR 0024), 7 ops for the convolution and 5 for the
  matmul, and agree at f32 precision: the quantization steps are exact in
  both evaluations, and the Monte Carlo samples cover a value that lands on
  a rounding tie.
- **Import cost is dominated by `npu-opt`.** A one op member imports in
  0.75 s, which is two `npu-opt` processes; ResNet-18, the largest module
  (93 MB of text with every weight inline in hexadecimal, ADR 0028), takes
  3.3 s; ViT-Tiny's 46 MB module takes 2.0 s.
