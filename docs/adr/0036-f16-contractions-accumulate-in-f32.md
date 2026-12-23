<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# 36. An f16 contraction forms its products exactly and sums them in f32

- **Status:** Accepted
- **Date:** 2026-12-23
- **Phase:** P4, release 3.0.0
- **Diataxis type:** explanation

## Context

The `npu` dialect says what `npu.conv2d`, `npu.matmul` and
`npu.scaled_dot_product_attention` compute on f16 operands only up to the
sum: f16 throughout, or f16 products summed in something wider. The
difference is the largest single term in the FP16 tolerance (ADR 0037): an
f16 running sum of K terms has an error scale of about `sqrt(K) * 2^-11`
of the sum of magnitudes, an f32 one `sqrt(K) * 2^-24`. At K = 4608 (a
3x3 convolution over 512 channels) the two differ by a factor of 8192.
Part B of P4 asks for the question to be settled on the device, with
microbenchmarks that tell the two apart, and for the dialect and the
reference interpreter to follow the answer.

## The study

`scripts/accumulation_study.py` (probes in
`python/npu_compile/accumulation.py`) runs six probes through the whole
pipeline (import, `--npu-o0`, serialization, an offline compile with
npu-compile's pins, then npu-run and OpenVINO on the NPU 5010, which agree
bitwise everywhere): a matmul with K = 4096, a 1x1 convolution over 4096
channels, a 3x3 convolution over 512 channels, a depthwise 3x3, a 32x32
average pool, and attention over 4096 keys. Each is fed patterns whose
exact sum is known and whose rounding under each hypothesis differs:
sums of ones past 2048 (where an f16 total stops counting), a large term
followed by many small ones (absorbed by f16, kept by f32), products that
need more than f16's 11 bits (`64.0625 * 64.0625 - 64 * 64.125 = 2^-8`), an
f16 overflow that comes back into range, `4096^2 + 1 - 4096^2` (exact only
wider than f32), sums that land on f16 rounding ties of both signs, and
subnormal results. Ten hypotheses (exact, f32 sequential, f32 pairwise and
f16 sequential, f16 pairwise, each with or without a final f16 rounding,
and two more) predict each output bit for bit, compared as f32 bits.

The result is `experiments/p4/accumulation.json` (at ff32184, clean tree),
re-derived by `test/Python/test_accumulation.py`:

- **f16 accumulation is refuted for every contraction**, by 10 to 34
  patterns per probe for f16 sequential summation (10 for the pool and
  attention, 21 to 34 for the others), among them every absorption pattern.
- **Products are exact**: `exact_products` comes back as 2^-8 in every probe that
  multiplies.
- **The accumulator is f32, not wider**: `wide` gives 0, not 1.
- **The matmul rounds its f32 total to f16** with round to nearest even
  (max 0.9995 f16 units from the exact sum), consistent with f32 sequential
  or pairwise summation then one rounding.
- **A convolution writes its f32 total**: with the output Convert to f32
  fused, the 1x1 and 3x3 results are within 0.04 f32 units of exact and
  are not f16 values; the depthwise result matches f32 sequential summation
  exactly.
- **Subnormal results are kept.**
- **The average pool is different**: its partial sums are rounded to f16
  (0.67 f16 units, no hypothesis matches exactly), so a pool may stage in
  f16.
- **Attention's sums behave as f32** (0.38 f16 units, consistent with an
  exact or f32 sum then one rounding).

onnxruntime's f16 CPU kernels, the other reference, also accumulate in f32
(checked while building the study; the test reads the probes back through
onnxruntime within `1e-5` of the sum of magnitudes).

## Decision

**The dialect's semantics of an f16 contraction**: `npu.conv2d`,
`npu.matmul` and both products of `npu.scaled_dot_product_attention` form
every product exactly and sum the products in f32, then round the result
once to the result type, to nearest even. The order of summation is not
specified. Pools and normalisation statistics are not contractions and may
accumulate in the compute type.

**The reference interpreter models it**: `tolerances.CONTRACTION_ACCUMULATOR
= "f32"`, used by `_Op.contraction` for every contraction whatever its
compute type, so a contraction's error scale is `sqrt(K) * u_f32` of the sum
of magnitudes plus one rounding of the result. `test_reference_interpreter
.py::test_an_npu_contraction_accumulates_in_f32` shows the setting is what
the bound uses, and `test_tolerance_constants.py` that it is the measured
one.

**The lowering is unchanged**: `PrecisionPolicy::contraction()` (ADR 0033)
already asks for the result in the compute type; the accumulator is the
Intel compiler's choice, measured here, and not this project's work.

## Consequences

- The FP16 tolerance of a large contraction is set by the operand and
  result roundings, not by the sum, which is why the suite's convolution and
  matmul members pass with ratios between 0.2 and 0.6.
- A later compiler that accumulates in f16 would fail
  `test_accumulation.py`'s device test, which re-runs the study on a machine
  with the NPU, before it widened anything.
- The average pool's f16 staging is inside the pool's own model (the
  compute type's accumulation), so it needed no change.
