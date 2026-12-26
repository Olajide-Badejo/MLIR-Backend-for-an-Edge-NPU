<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# Prediction: the self-built compiler's blob agrees with the installed one for all seven N1 members

- **id:** n1-blob-agreement
- **written:** 2026-12-26
- **result field:** `summary.agreeing_count` and, per member, `members.<name>.verdict.agrees` in `experiments/n1/reproduce.json`, for the seven single-layer members of the N1 brief (`mb_conv_c64_h56_k3_f16`, `mb_conv_c24_h56_k1_f16`, `mb_depthwise_c144_h56_s2_f16`, `mb_matmul_m197_k192_n576_f16`, `mb_elementwise_add_c64_h56_f16`, `mb_pooling_max_c64_h112_k3s2_f16`, `mb_qdq_conv_per_channel_i8`), each compiled at `-O0` offline for platform 5010 by the installed and the self-built PLUGIN compiler
- **direction:** none
- **magnitude bracket:** 7 of 7 members agree: for each, the control blob (the installed compiler DLL from the copied package) byte identical to the installed blob, and the self-built blob the same size with every differing byte inside `info.compiler.hash` (at most 40 bytes)
- **answered at:** N1

## Hypothesis

I am writing this before the Stage B comparison has run for any member.
What I know:

- N0 showed one data point: for `mb_conv_c64_h56_k3_f16` the self-built
  blob differs from the installed one only in the 38 bytes of the
  compiler's commit (`experiments/n0/reproduce.json`). The control was
  identical and both compilers were deterministic.
- Eleven npu_compiler files differ in code between Intel's internal
  commit and the public 2504676 (ADR 0063), with embargo defines for
  NPU5, NPU5020 and NPU6 that no public code reads. Five of them sit on
  the path of a DPU task: VPUIP `dma.cpp`, `nce_cluster_task.cpp`,
  `nce_invariant.cpp`, `sparsity.cpp` and VPUIP `utils.hpp`. The N0
  convolution went through the DPU and DMA paths and was not changed by
  them, which I read as the removed code serving the embargoed platforms
  rather than the 5010's ordinary FP16 path.
- The new members exercise paths the N0 member did not: a 1x1
  convolution, a depthwise convolution with stride 2, a matmul (which
  the compiler turns into a convolution), an elementwise add, a max pool
  and an INT8 convolution with per channel quantization. None uses a
  SHAVE kernel (each blob inventories with DPU and DMA tasks only), so the
  prebuilt kernels play no part.

So I expect all seven to agree apart from the hash. I give this about
65 percent. The likeliest way for it to fail is the INT8 member, whose
quantized path (per channel scales in the weight table, the PPE integer
settings) is the one most different from N0's convolution and the one
an embargoed change to `nce_invariant.cpp` or VPUIP `utils.hpp` would
most plausibly reach; the next likeliest is the depthwise member, whose
weight table and kernel path differ from a dense convolution's.

## What would falsify it

Any member, out of the seven, for which: the control blob differs from
the installed blob; the self-built blob is a different size; a byte
differs outside `info.compiler.hash`; more than 40 bytes differ; or the
self-built compiler fails to compile it. A member that fails is reported
with its differing sections and kept out of the Stage E cross-check
unless the difference is explained.
