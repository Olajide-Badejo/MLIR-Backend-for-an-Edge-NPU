<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# P4: models compiled by this project and run on the NPU

*Diataxis type: reference.*

## Part A

`part-a.json` is the output of

```
python scripts/npu_agreement.py
```

at commit 56a8f76 (clean tree), on 2026-12-23, on the development laptop:
Intel NPU 5010 ("Intel(R) AI Boost", architecture 5010), NPU driver
32.0.100.4841, OpenVINO 2026.5.1, the plugin compiler (version 524293),
Windows 11 build 26300. It holds each member's full npu-compile manifest.
No blob, IR or input is committed; every one can be rebuilt from the
commit (the reference shapes from `python/npu_compile/references.py`,
the suite members from `models/suite.json`), and the manifest's hashes say
whether a rebuild is the same.

## Members and what was checked

The four P1 reference shapes, rebuilt in ONNX (`references.py` lists the
two changes: `eltwise` uses Sigmoid for Tanh and adds `-c`, `cnn` ends at
the logits, because the `npu` dialect has no Tanh, Sub or Softmax), then
`lenet`, `conv_bn_relu_stack` and `mb_conv_c64_h56_k3_f32` from the suite.

For each: npu-compile in both modes (offline with `NPU_PLATFORM=5010`, and
on the device); the blob through npu-run (1 warmup, 5 timed runs, every
output hashed) and through OpenVINO's `import_model`; the NPU output
against onnxruntime (f32, graph optimisation off) and against the
reference interpreter.

**The tolerance is provisional.** It is `CONFIDENCE * sigma` (8 sigma) with
sigma from `refexec.execute(precision="f16")`: arguments and float
constants rounded once to f16, every op rounding in f16, with the f32
constants of ADR 0029 for the transcendental functions. Part B measures
the NPU's own f16 kernels and replaces it. As the bounds below show, it is
loose: the worst ratio is 0.056, and on `cnn` the bound (0.64) is close to
the output's magnitude (0.70), because its fully connected layer sums 1024
terms and the bound grows with the square root of the count. It catches a
wrong model, not a slightly wrong kernel.

## Results

All seven pass every check. Compile times are milliseconds, from the
manifest: "cold" is the first compile in a fresh npu-compile process,
"warm" the two after it in the same process; no compile cache is set, so
each compiles.

| Member | Offline cold | Offline warm | Device cold | Blob bytes | npu-run equals OpenVINO bitwise | Max error vs onnxruntime | Max error vs reference | Max bound | Ratio vs onnxruntime | Ratio vs reference | Max output | Device time (us, median) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `conv` | 120 | 88, 81 | 80 | 45185 | yes | 0.00121 | 0.00121 | 0.161 | 0.0158 | 0.0158 | 3.58 | 44.4 |
| `matmul` | 102 | 78, 79 | 83 | 61569 | yes | 0.00126 | 0.00126 | 0.149 | 0.0125 | 0.0125 | 3.1 | 54.8 |
| `eltwise` | 116 | 95, 97 | 96 | 102529 | yes | 0.000406 | 0.000406 | 0.0347 | 0.0563 | 0.0563 | 0.961 | 65.2 |
| `cnn` | 177 | 94, 96 | 91 | 90241 | yes | 0.00035 | 0.00035 | 0.641 | 0.000788 | 0.000788 | 0.695 | 55.9 |
| `lenet` | 178 | 112, 111 | 111 | 213121 | yes | 8.95e-05 | 8.95e-05 | 0.0284 | 0.00614 | 0.00614 | 0.196 | 59.6 |
| `conv_bn_relu_stack` | 178 | 105, 100 | 100 | 69761 | yes | 0.000245 | 0.000245 | 0.0156 | 0.0188 | 0.0188 | 0.184 | 54.7 |
| `mb_conv_c64_h56_k3_f32` | 132 | 90, 79 | 76 | 118913 | yes | 0.00199 | 0.00199 | 1.82 | 0.00188 | 0.00188 | 6.95 | 178.3 |

Also for every member: the offline blob is byte identical to the device
blob; three compiles of one IR give one blob; the 5 timed npu-run runs
give one set of output hashes; and the IR and blob hashes equal those of
an earlier run the same day, made before the code was committed.

## Measurements for the ADRs

**The f32 IR on the NPU (ADR 0033).** The same model lowered with
`compute-precision=f32` and compiled for the NPU gives a different blob and
different outputs for all seven members, by at most 5.3e-05 to 0.00195
(`f32_ir_on_npu`). The compiler's own handling of an f32 IR is not the
lowering's round once to nearest even, so the IR's precision decision is
not moot. Both pass the provisional tolerance.

**The DRIVER compiler (ADR 0034).** From the same f16 IR, on the device:
the DRIVER blob differs from the PLUGIN blob for all seven (same size),
and its outputs are bitwise equal to the PLUGIN blob's. With the driver's
cache bypassed (`NPU_BYPASS_UMD_CACHING=YES`) a DRIVER compile takes 100
to 140 ms; as the driver comes (the cache on), 1.8 to 4.3 ms, cold or
warm, because each IR had been compiled before: the driver serves it from
its cache. PLUGIN compiles take 76 to 178 ms and always compile.

## Part B

Same laptop, driver and OpenVINO. Every file below was written from a
clean tree at the commit it names; none commits a blob, IR or input.

### The accumulation study: `accumulation.json` (ff32184)

`python scripts/accumulation_study.py`. Six probes (matmul K = 4096, 1x1
convolution over 4096 channels, 3x3 over 512, depthwise 3x3, a 32x32
average pool, attention over 4096 keys) fed patterns whose rounding under
ten summation hypotheses differs, every output compared as f32 bits. f16
accumulation is refuted for every contraction; products are exact; the
accumulator is f32 and no wider; the matmul rounds its total to f16 to
nearest even, a convolution writes its f32 total (Convert fused); the pool
stages its sums in f16. ADR 0036.

### The NPU's kernels: `kernel_error.json` (f755db3)

`python scripts/npu_kernel_error.py`. Elementary kernels at most 2.20 f16
units (Gelu; constant 8), the softmax 11.35 (constant 32) with weights
below 2^-14 flushed to 0, layer norm within the NPU model (ratio 0.033),
the f32 to f16 entry conversion flushing every f16 subnormal (constant
2^-14) while f16 arithmetic keeps gradual underflow, and the FakeQuantize
on the f16 limit grid with ties rounded up. D-0080's reproducer is in it.
ADR 0037 and ADR 0038.

### The whole suite: `suite_o0.json` (8bf1a8b)

`python scripts/npu_agreement.py --suite`. All 38 members pass every
check: npu-compile offline and on the device give one blob, compiles are
deterministic, npu-run equals OpenVINO bitwise, 20 timed runs give one set
of output hashes, and the output is within the derived FP16 tolerance of
the reference interpreter and of onnxruntime. Compile times are
milliseconds: "cold" is the first compile in a fresh npu-compile process
(offline, then device), "warm" the two after it in the offline process;
no compile cache is set (`CACHE_DIR` empty, PLUGIN compiler), so every one
compiles. Errors and bounds are for the worst output element by ratio;
latencies are medians of 20 runs after 1 warmup, npu-run's device time and
host latency. Top-1 is agreement with onnxruntime f32 over 16 seeded
inputs, a sanity signal only.

| member | cold ms (offline/device) | warm ms | blob bytes | bitwise | vs refexec err / bound / ratio | vs ORT err / bound / ratio | device us | host us | top-1 |
|---|---|---|---|---|---|---|---|---|---|
| resnet18 | 521/490 | 491/491 | 23847041 | True | 0.00934 / 0.0853 / 0.28 | 0.00934 / 0.0853 / 0.28 | 808 | 983 | 16/16 |
| mobilenet_v2 | 504/481 | 468/466 | 7667841 | True | 0.0174 / 0.229 / 0.162 | 0.0174 / 0.229 / 0.162 | 365 | 474 | 16/16 |
| mobilenet_v3_small | 594/587 | 600/599 | 5763201 | True | 0.0646 / 2.88 / 0.0519 | 0.0646 / 2.88 / 0.0519 | 348 | 610 | 15/16 |
| efficientnet_b0 | 1058/1035 | 1030/1016 | 12071041 | True | 0.00788 / 4.23 / 0.0157 | 0.00788 / 4.23 / 0.0157 | 1009 | 1174 | 14/16 |
| vit_tiny_patch16_224 | 1901/1568 | 1542/1574 | 13123713 | True | 0.0346 / 1.1 / 0.0552 | 0.0346 / 1.1 / 0.0552 | 1942 | 2170 | 16/16 |
| lenet | 139/111 | 111/106 | 213121 | True | 8.95e-05 / 0.000721 / 0.193 | 8.95e-05 / 0.000721 / 0.193 | 59 | 124 | - |
| depthwise_separable | 122/88 | 86/84 | 53377 | True | 3.91e-05 / 0.00702 / 0.0782 | 3.91e-05 / 0.00702 / 0.0782 | 44 | 103 | - |
| resnet_block | 123/91 | 88/92 | 53377 | True | 0.000817 / 0.0116 / 0.359 | 0.000817 / 0.0116 / 0.359 | 44 | 293 | - |
| inception_block | 135/107 | 110/108 | 73857 | True | 0.000779 / 0.0082 / 0.322 | 0.000779 / 0.0082 / 0.322 | 57 | 113 | - |
| conv_bn_relu_stack | 131/104 | 108/98 | 69761 | True | 0.000245 / 0.0137 / 0.0353 | 0.000245 / 0.0137 / 0.0353 | 54 | 111 | - |
| dilated_stack | 119/89 | 94/89 | 73857 | True | 0.00134 / 0.013 / 0.169 | 0.00134 / 0.013 / 0.169 | 60 | 134 | - |
| lenet_batched | 216/160 | 153/163 | 344193 | True | 8.95e-05 / 0.000757 / 0.224 | 8.94e-05 / 0.000757 / 0.224 | 92 | 188 | - |
| mb_conv_c64_h56_k3_f32 | 170/79 | 79/77 | 118913 | True | 0.00199 / 0.0349 / 0.615 | 0.00199 / 0.0349 / 0.614 | 187 | 524 | - |
| mb_conv_c256_h14_k3_f32 | 113/96 | 85/90 | 1249409 | True | 0.00186 / 0.0296 / 0.479 | 0.00186 / 0.0296 / 0.473 | 153 | 283 | - |
| mb_conv_c24_h56_k1_f32 | 126/96 | 93/95 | 61569 | True | 0.00313 / 0.0397 / 0.525 | 0.00313 / 0.0397 / 0.525 | 147 | 347 | - |
| mb_depthwise_c144_h56_s1_f32 | 124/100 | 98/94 | 53377 | True | 0.00419 / 0.0498 / 0.494 | 0.00419 / 0.0498 / 0.494 | 306 | 610 | - |
| mb_depthwise_c144_h56_s2_f32 | 104/78 | 78/77 | 53377 | True | 0.00342 / 0.0464 / 0.384 | 0.00342 / 0.0464 / 0.384 | 159 | 348 | - |
| mb_matmul_m197_k192_n576_f32 | 101/76 | 78/79 | 270465 | True | 0.00157 / 0.0129 / 0.52 | 0.00157 / 0.0129 / 0.52 | 134 | 368 | - |
| mb_matmul_m197_k768_n192_f32 | 106/76 | 83/77 | 344193 | True | 0.00114 / 0.0125 / 0.524 | 0.00114 / 0.0125 / 0.522 | 71 | 126 | - |
| mb_elementwise_add_c64_h56_f32 | 132/70 | 71/68 | 49288 | True | 0.00231 / 0.0229 / 0.411 | 0.00231 / 0.0229 / 0.411 | 155 | 669 | - |
| mb_elementwise_mul_c112_h14_channel_f32 | 107/80 | 78/76 | 65672 | True | 0.00446 / 0.0335 / 0.367 | 0.00446 / 0.0335 / 0.367 | 58 | 227 | - |
| mb_pooling_max_c64_h112_k3s2_f32 | 137/74 | 82/76 | 41089 | True | 0.00195 / 0.0118 / 0.368 | 0.00195 / 0.0118 / 0.368 | 342 | 603 | - |
| mb_pooling_avg_c64_h56_k2s2_f32 | 99/70 | 74/79 | 41089 | True | 0.000596 / 0.0169 / 0.116 | 0.000596 / 0.0169 / 0.116 | 156 | 646 | - |
| mb_conv_c64_h56_k3_f16 | 138/74 | 74/74 | 118913 | True | 0.00196 / 0.0333 / 0.187 | 0.00391 / 0.0373 / 0.293 | 150 | 430 | - |
| mb_conv_c256_h14_k3_f16 | 113/85 | 86/90 | 1249409 | True | 0.00195 / 0.0308 / 0.131 | 0.00391 / 0.0346 / 0.21 | 112 | 210 | - |
| mb_conv_c24_h56_k1_f16 | 111/86 | 83/84 | 65665 | True | 0.00195 / 0.04 / 0.233 | 0.00391 / 0.0447 / 0.259 | 149 | 342 | - |
| mb_depthwise_c144_h56_s1_f16 | 109/78 | 75/77 | 53377 | True | 0.00195 / 0.046 / 0.182 | 0.00391 / 0.0514 / 0.239 | 221 | 847 | - |
| mb_depthwise_c144_h56_s2_f16 | 131/79 | 75/82 | 53377 | True | 0.00195 / 0.0437 / 0.165 | 0.000977 / 0.0488 / 0.202 | 150 | 394 | - |
| mb_matmul_m197_k192_n576_f16 | 104/73 | 77/79 | 270465 | True | 0.00191 / 0.0121 / 0.335 | 0.00195 / 0.0171 / 0.384 | 61 | 158 | - |
| mb_matmul_m197_k768_n192_f16 | 106/73 | 74/76 | 344193 | True | 0.000978 / 0.0106 / 0.331 | 0.00195 / 0.015 / 0.385 | 64 | 119 | - |
| mb_elementwise_add_c64_h56_f16 | 95/67 | 73/67 | 49288 | True | 0.00195 / 0.015 / 0.418 | 0 / 0.0212 / 0 | 101 | 347 | - |
| mb_elementwise_mul_c112_h14_channel_f16 | 106/75 | 77/75 | 65672 | True | 0.00214 / 0.0211 / 0.327 | 0 / 0.0298 / 0 | 57 | 127 | - |
| mb_pooling_max_c64_h112_k3s2_f16 | 105/76 | 77/77 | 41089 | True | 0 / 0 / 0 | 0 / 0 / 0 | 166 | 487 | - |
| mb_pooling_avg_c64_h56_k2s2_f16 | 134/71 | 70/70 | 41089 | True | 0.000732 / 0.0159 / 0.111 | 0 / 0.0225 / 0 | 94 | 356 | - |
| mb_qdq_conv_per_tensor_i8 | 104/83 | 79/86 | 61569 | True | 0.0188 / 0.155 / 0.19 | 0.0188 / 0.155 / 0.19 | 58 | 144 | - |
| mb_qdq_matmul_per_tensor_i8 | 116/86 | 90/86 | 204929 | True | 0.0157 / 0.104 / 0.319 | 0.0157 / 0.104 / 0.319 | 96 | 250 | - |
| mb_qdq_conv_per_channel_i8 | 108/81 | 84/77 | 61569 | True | 0.0202 / 0.167 / 0.234 | 0.0202 / 0.167 / 0.234 | 67 | 129 | - |
| mb_qdq_matmul_per_channel_i8 | 113/86 | 85/85 | 204929 | True | 0.0173 / 0.108 / 0.342 | 0.0173 / 0.108 / 0.342 | 127 | 463 | - |

The first run of this file, at c6d2860, failed
`mb_elementwise_mul_c112_h14_channel_f32` at ratio 159: the NPU flushes
f16 subnormal arguments at the entry Convert, which the model did not
assume. The underflow probe measured it, the model gained the flush
(ADR 0037, "What was widened"), and the run above is the one after it.

### The QDQ members' profile: `qdq_profile.json` (bceffe5)

`python scripts/qdq_profile.py`. In all four QDQ members the activation
FakeQuantize is a DPU layer of its own (8 to 12 us) beside the convolution
or matmul; the weights' Convert, Subtract and Multiply have no layer. The
profile names units, not arithmetic; whether the DPU multiplies int8 is
P7's question. ADR 0038.
