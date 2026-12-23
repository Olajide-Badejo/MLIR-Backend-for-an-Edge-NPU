<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# 29. The reference interpreter runs the verified module, and its tolerance is Monte Carlo arithmetic

- **Status:** Accepted
- **Date:** 2026-12-23
- **Phase:** P3, release 3.0.0
- **Diataxis type:** explanation

## Context

Law 1 compares every answer with two references from P4 on: onnxruntime
and this project's numpy interpreter. P3 builds the interpreter and must
show it agrees with onnxruntime on every suite member, within a tolerance
derived from the computation, on seeded inputs.

v2's tolerance was two global bands, ten and six times the worst distance
measured. One band cannot serve both a six op synthetic model and
EfficientNet-B0's 81 convolutions, and a band read off a measurement only
says what happened on the machine it was measured on.

## Decision

**The interpreter executes the verified `npu` module**, read from the
generic form `npu-opt` printed (`mlir_reader.py`), not the ONNX graph.
Interpreting ONNX would be a second onnxruntime; interpreting the module
checks the importer too, and from P4 on every later stage is checked
against the module it was given. Each op is written from its description
in `NPUOps.td`, not from onnxruntime, and every op of the dialect has an
implementation (a test compares the two lists).

**Values are float64, and the error scale is Monte Carlo arithmetic**
(Parker, Pierce and Eggert, "Monte Carlo Arithmetic", Computing in Science
and Engineering 2(4), 2000). Beside the exact evaluation the interpreter
runs 16 perturbed ones in the same pass, stacked on a leading axis. After
every op each perturbed result moves by a uniform random fraction of that
op's own rounding scale:

- one rounding, `u |y| + eta`, the standard model with the unit roundoff
  `u` of the result type (2^-24 for f32, 2^-11 for f16, each plus 2^-53 for
  the reference's own) and the underflow term `eta`;
- a sum of `K` terms, `sqrt(K) u sum |terms|`, the scale of Higham and
  Mary's probabilistic bound (SIAM J. Sci. Comput. 41(5), 2019);
- an approximated function (sigmoid, GELU, the softmax exponential), a
  measured constant times `u`.

The perturbations travel through the graph's real derivatives, so an error
a later layer cancels is cancelled and one it amplifies is amplified. An
output's error scale `sigma` is the RMS spread of the samples, and the
tolerance is **8 sigma** per element. With 16 samples the estimate of sigma
falls below half its true value with probability about 1.1e-3, and even
then the bound is 4 true standard deviations.

**Two constants are measured, not derived, and a test re-measures them on
every run** (`test_reference_interpreter.py`): onnxruntime's elementwise
kernels (Sigmoid, Gelu, HardSigmoid, HardSwish) err by at most 1.85 units
of `u max(|x|, 1)` in f32 and 0.93 in f16 over 600,000 inputs (the test
re-measures on 300,001), so
`ELEMENTARY_ERROR` is 4; its softmax errs by at most 35.9 units of `u p`, so
`SOFTMAX_ERROR` is 64. Each is the maximum doubled and rounded up to a power
of two.

onnxruntime runs with every graph optimisation disabled, so the comparison
is with the literal ONNX semantics: no fusion, and no rewrite of
QuantizeLinear and DequantizeLinear pairs into integer kernels.

## Alternatives, measured

- **The worst case bound**, `|W| |error|` propagated layer by layer: on
  ResNet-18 it passed 10^22 for outputs of magnitude 23. A bound that can
  never fail is not a check.
- **First order propagation of a standard deviation**, with independent
  (root sum of squares) and shared (signed sum) terms through every linear
  map: 309 on ResNet-18, and on ViT-Tiny it overflowed, because each
  LayerNorm amplifies an upstream bound about tenfold.
- **A global band** (v2): see the context.

## Evidence

- All 38 suite members agree, with worst ratios of error to tolerance from
  0 to 0.42 (`experiments/p3/README.md`); the 34 mapping cases agree.
- The tolerance fails when it should: transposed convolution pads, an
  epsilon of 1e-4 for 1e-5 in batch or layer normalisation, and an f32
  answer rounded to f16 are all outside it (`test_reference_interpreter.py`).

## Consequences

- The f16 bound of a contraction assumes f16 accumulation, because the
  dialect does not fix the accumulator type and a runtime that accumulates
  in f16 implements it correctly. onnxruntime accumulates f16 in f32, so
  its f16 contraction ratios are 0.0007 to 0.08. If P4 fixes an f32
  accumulator for f16 ops, the bound tightens with it.
- The tolerance is reproducible: the samples are seeded (20261223).
- The interpreter costs 16 evaluations: 10 s for ViT-Tiny, 31 s for the
  suite.
