<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# P4 part A: the first models compiled by this project and run on the NPU

*Diataxis type: reference.*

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
