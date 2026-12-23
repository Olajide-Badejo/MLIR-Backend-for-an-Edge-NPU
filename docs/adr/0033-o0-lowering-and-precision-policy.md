<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# 33. The -O0 lowering computes in f16, with the precision decisions explicit in the IR

- **Status:** Accepted
- **Date:** 2026-12-23
- **Phase:** P4, release 3.0.0
- **Diataxis type:** explanation

## Context

Spec Section 13's -O0 is the shortest path from the `npu` dialect to a
blob: lower to `ovir`, serialize, hand the IR to Intel's compiler. The
brief says that at -O0 this project makes the precision decisions and
nothing else, that the policy is FP16 and visible in the IR, with
Converts at the edges, and asks what `INFERENCE_PRECISION_HINT` is told
and why the IR's decision is not moot. The orchestrator adds that the f16
accumulator question is settled in part B by measurement, so the
lowering must let accumulator semantics change later without a redesign.

The imported models are f32 (the trained models and most synthetic ones)
or f16 (the `_f16` microbenchmarks), with i8 and u8 weights and i32
biases in the quantized ones.

## Decision

**Compute in f16; keep the interface the model was imported with.**

1. Every f32 argument gets an `ovir.Convert` to f16 at the entry, named
   `input<i>/to_f16`, and every f32 result an `ovir.Convert` back to f32 at
   the exit, `output<i>/to_f32`. The function's signature is unchanged, so
   the blob takes and returns what the ONNX model does.
2. Every f32 weight is rounded once, to nearest with ties to even, into an
   f16 `ovir.Constant`: the rounding is this project's, done once, and
   visible as the constant's type. A weight that overflows f16 (finite in
   f32, infinite in f16) is refused by name rather than lowered to an
   infinity. Values already f16 are untouched, and so is every integer
   value.
3. Quantization (ADR 0024): an activation quantize and dequantize pair
   becomes one `FakeQuantize` with limits `s (qmin - z)` and `s (qmax - z)`
   in f16; an 8 bit weight becomes its i8 or u8 constant, a Convert to
   f16, a Subtract of the zero point (omitted when it is 0) and a Multiply
   by the scale, which is the form OpenVINO's compiler recognizes; an i32
   bias is folded into one float constant, `(q - z) s` computed in double
   and rounded once, because converting the i32 first could overflow f16
   (a bias of 70000 steps is ordinary).
4. Anything the lowering cannot express exactly is refused with a named
   reason: a hard sigmoid other than `alpha = 1/6, beta = 1/2` (the only
   one HSigmoid computes), a quantize whose integer value is needed by
   anything but a matching dequantize, a dequantize of anything but a
   quantize or a constant, a constant that overflows, and any non `npu`
   op. Nothing falls back to another device.

**What INFERENCE_PRECISION_HINT is told: f16, pinned** (`pins.py`). The
NPU plugin accepts only `f16` and `i8` and refuses `f32` by name
("Wrong value f32 for property key INFERENCE_PRECISION_HINT. Supported
values: f16, i8", OpenVINO 2026.5.1), and `f16` is its default: the blob
with the hint set is byte identical to the blob without it (lenet and
`mb_conv_c64_h56_k3_f32`, measured 2026-12-23). The hint is written
anyway, so the manifest states it rather than inheriting a default that
could change.

**Why the IR's decision is not moot.** The device computes in f16 whatever
the IR says, so it could seem the IR's types do not matter. They do,
measured: the same model lowered with `compute-precision=f32` (no
Converts, f32 weights) and compiled for the NPU gives **a different blob
and different outputs** for all seven part A members (the largest
difference 0.00195, on the P1 matmul; `experiments/p4/part-a.json`,
`f32_ir_on_npu`). So the compiler's own conversion of an f32 IR is not
this project's round once to nearest even, and only an IR that is already
f16 makes the rounding this project's decision, made once, in a place a
test can see. It also halves the weights file, and it is the IR a CPU run
can check.

**Accumulation is not expressible in OpenVINO IR.** Neither Convolution
nor MatMul has an accumulator type; the compiler chooses. The lowering
therefore routes the result type of every contraction (Convolution,
GroupConvolution, MatMul, ScaledDotProductAttention) through one
function, `PrecisionPolicy::contraction()`, today the compute type. If
part B's measurement shows the NPU accumulates in f16 where the
tolerance needs f32, the decision is made there (for example f32
contraction results with a Convert after them), without touching the
patterns.

**compute-precision=f32 exists for CPU checks only.** `npu-opt
--convert-npu-to-ovir=compute-precision=f32` keeps f32 throughout; the
pytest suite runs that IR on OpenVINO's CPU plugin to check the lowering's
semantics at f32 tolerance. `npu-compile` and `--npu-o0` always use f16.

## Consequences

- Every rounding this project does is a typed constant or a Convert in the
  `ovir` module, and lit tests check them (`precision.mlir`: 0.1 becomes
  the f16 0x2E66, 1e-8 becomes 0).
- A FakeQuantize's limits are f16, so its grid is `(ih - il) / (levels -
  1)` with `il` and `ih` rounded: a per channel scale that is not a short
  binary fraction moves the grid by up to one f16 rounding of the limits,
  and a value near a tie can land one step from ONNX's QuantizeLinear
  (seen on the CPU for `quantize_per_axis` at f16). Part B, which runs the
  QDQ microbenchmarks on the NPU, decides whether that needs another form.
- The tolerance of an NPU run is computed as for f16 arithmetic
  (`refexec.execute(precision="f16")`): arguments and float constants
  rounded once, every op rounding in f16. It is labelled provisional
  until part B measures the NPU's kernels.

## Part B (2026-12-23)

- The FakeQuantize question is decided: the NPU quantizes on the f16
  limit grid exactly, so the form stands, and the difference from ONNX is
  bounded by the reference interpreter instead (ADR 0038).
- The provisional tolerance is replaced by the FP16 model of ADR 0037,
  which models the NPU's own kernels, its f32 contraction sums (ADR 0036),
  its flush of f16 subnormal arguments at the entry Convert, and the INT8
  quantizers' discrete error.
