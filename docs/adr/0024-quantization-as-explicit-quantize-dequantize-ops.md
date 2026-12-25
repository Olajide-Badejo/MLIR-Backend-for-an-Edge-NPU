<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# 24. Quantization is explicit `npu.quantize` and `npu.dequantize` ops, not `!quant.uniform` types

- **Status:** Accepted
- **Date:** 2026-12-23
- **Phase:** P2, release 3.0.0
- **Diataxis type:** explanation

## Context

Spec Section 6 leaves one representation choice to P2: explicit
`npu.quantize` and `npu.dequantize` ops, or the upstream `quant` dialect's
`!quant.uniform` element types. It says to decide by what the lowering to
FakeQuantize needs. Section 14 fixes the rest: weights per channel,
activations per tensor, symmetric and asymmetric, INT8, encoded as
FakeQuantize in OpenVINO IR. P7 builds the calibration and the quantization
pass on whatever P2 chooses, so the choice has to be implemented and
verified now rather than redesigned then.

### What OpenVINO IR can say

Read from the OpenVINO operation specification for **FakeQuantize-1**
(`docs/articles_en/.../quantization/fake-quantize-1.rst` in the OpenVINO
repository, read 2026-12-23):

- Inputs: `X`, `input_low`, `input_high`, `output_low`, `output_high`, all
  of one floating point type; the four limits broadcast to `X` (numpy rules
  by default), so they are per tensor as scalars and per channel as, for
  example, `1xCx1x1`.
- Attribute `levels`, at least 2 (256 for 8 bit), and `auto_broadcast`.
- Output: same shape and floating point type as `X`. **There is no integer
  tensor anywhere in it.**
- Semantics, with `lo = min(input_low, input_high)` and
  `hi = max(input_low, input_high)`: `x <= lo` gives `output_low`, `x > hi`
  gives `output_high`, and otherwise
  `round((x - input_low) / (input_high - input_low) * (levels - 1)) / (levels - 1) * (output_high - output_low) + output_low`.
  The page does not state the rounding mode for ties.

And from OpenVINO's low precision transformations guide (same repository,
`.../low-precision-transformations.rst`): an input model uses either the
FakeQuantize form, where "FakeQuantize operation is used on activations and
quantized constant on weights", or quantize and dequantize operations, and
"for dequantization operations LPT uses three operations: Convert, Subtract
and Multiply", with constants on the second inputs of Subtract and Multiply.
The intervals it names are signed int8 `[-128, 127]` or `[-127, 127]` and
unsigned int8 `[0, 255]`.

So OpenVINO IR has two quantization shapes, and both are float graphs with
the quantization written on the edges:

1. on an activation, one `FakeQuantize`;
2. on a constant (weights, bias), a low precision `Constant`, then
   `Convert` to float, then optionally `Subtract` of the zero point, then
   `Multiply` by the scale.

### The two candidates

**`!quant.uniform` types.** The scale and zero point live in the element
type: `tensor<1x64x56x56x!quant.uniform<i8:f32, 0.05:-3>>`, or per channel
`!quant.uniform<i8:f32:0, {0.1, 0.2, ...}>`. Every `npu` compute op would
have to accept quantized element types, and every verifier would gain rules
relating its operands' quantization parameters (for a convolution, that the
bias scale is the product of the input and filter scales).

**Explicit ops (QDQ).** The compute ops stay floating point. Quantization is
an op on an edge: `npu.quantize` takes a float tensor to an 8 bit one, and
`npu.dequantize` takes an 8 bit or 32 bit one back to float, each carrying
its own scale, zero point and, per channel, axis.

## Decision

**Explicit ops.** `npu.quantize` and `npu.dequantize`, with the parameters
as attributes, are in the dialect from P2, with hand written verifiers and
lit tests. No `npu` op accepts a `!quant.uniform` type.

The reason is the lowering. OpenVINO IR is exactly the explicit form: a
float graph with FakeQuantize on activation edges and Convert, Subtract and
Multiply on constant edges. With explicit ops each of those is a local, one
to one pattern on the `npu` graph. With quantized types, the lowering would
have to find every edge whose type is quantized, write a FakeQuantize or a
Convert and Multiply there, and then rewrite every compute op to float,
which is a whole graph type conversion that undoes the representation on
its way out. The types would also force quantized forms of every compute
verifier, for an encoding OpenVINO does not have.

Three further reasons point the same way:

- **ONNX and the comparator already use it.** ONNX's quantized model format
  is `QuantizeLinear` and `DequantizeLinear` around float ops, and NNCF,
  the external comparator of Section 14, produces that shape. Importing it
  is one to one.
- **Mixed precision is an edge decision.** Section 13's `-O2` chooses
  precision per layer. With explicit ops that is inserting or removing a
  pair of ops; with types it is retyping values through the graph.
- **Calibration rewrites attributes.** P7's calibration methods change a
  scale and a zero point. On an op that is an attribute update; in a type it
  is a type change on a value and all its uses.

The cost is that the IR is longer, and that "this convolution is INT8" is a
pattern (dequantize feeding a float op) rather than a type. The second is
also how OpenVINO and the NPU compiler see it, so the pattern is what P7
and P8 would have to reason about anyway.

### The representation

```mlir
// Per tensor, an activation.
%q = npu.quantize %x {scales = array<f32: 0.0235>, zero_points = array<i64: -3>}
    : tensor<1x64x56x56xf32> to tensor<1x64x56x56xi8>
%y = npu.dequantize %q {scales = array<f32: 0.0235>, zero_points = array<i64: -3>}
    : tensor<1x64x56x56xi8> to tensor<1x64x56x56xf32>

// Per channel along axis 0, weights.
%w = npu.dequantize %wq {axis = 0 : i64, scales = array<f32: 0.01, 0.02>,
                         zero_points = array<i64: 0, 0>}
    : tensor<2x3x3x3xi8> to tensor<2x3x3x3xf32>
```

- **Semantics** are ONNX's: `q = saturate(round_half_to_even(x / s) + z)`
  and `x' = (q - z) * s`, with `s`, `z` per tensor or indexed by the
  `axis` coordinate.
- **Storage types:** `i8` is signed, `[-128, 127]`, as in v2: MLIR's
  signless `i8` carries no sign, so the dialect defines it here and the zero
  point check enforces it. `ui8` is unsigned, `[0, 255]`; its sign is in the
  type. Both have 256 levels. `i32` is accepted by `npu.dequantize` only,
  for a bias, and then every zero point must be 0, as in ONNX.
- **Float side:** `f32` or `f16`, the dialect's two float types.
- **Per tensor:** no `axis`, exactly one scale and one zero point.
- **Per channel:** `axis` in `[0, rank)`, and as many scales and zero points
  as the extent at `axis`.
- **Scales** are finite and strictly positive. **Zero points** lie in the
  storage type's range. Shapes are unchanged.

Not represented, because nothing in the suite or Section 14 needs it yet
(law 2): the narrow signed range `[-127, 127]` (255 levels), 4 bit and FP8
storage, and per group scales. Each is an attribute or a type added in the
phase that needs it, through its own ADR.

### What maps to what at P4 and P7

With storage range `[qmin, qmax]`, scale `s` and zero point `z`:

| `npu` pattern | OpenVINO IR |
|---|---|
| `npu.dequantize(npu.quantize(x))` on an activation, same parameters | `FakeQuantize(x, il, ih, il, ih)` with `il = s * (qmin - z)`, `ih = s * (qmax - z)`, `levels = qmax - qmin + 1 = 256`; per channel, the four limits have the channel extent at `axis` and 1 elsewhere |
| `npu.dequantize(npu.constant : i8 or ui8)` on weights | `Constant(i8 or u8)`, `Convert(f32 or f16)`, `Subtract(z)` only when some `z` is nonzero, `Multiply(s)`, with `s` and `z` shaped to broadcast along `axis` |
| `npu.dequantize(npu.constant : i32)` on a bias | `Constant(i32)`, `Convert`, `Multiply(s)`; or, equivalently and exactly in f32, one folded float `Constant`, chosen at P4 |

The first row is exact: substituting the limits into the FakeQuantize
formula gives `round(x / s + z - qmin)`, which is
`round(x / s) + z - qmin` because `z - qmin` is an integer, and the output
is then `s * (q - z)`, the same as the pair. The clamping branches agree
with saturation. Two things the substitution cannot settle are left to P7
to measure rather than assume:

- **[VERIFIED P7]** the rounding of ties: ONNX rounds half to even, and
  the FakeQuantize specification does not say. Measured on the NPU 5010
  with both compiler types (`scripts/rounding_probe.py`,
  `experiments/p7/rounding_probe.json`): an f16 FakeQuantize with limits
  -128 and 127 maps the ties -3.5 to 3.5 to -4, -2, -2, 0, 0, 2, 2, 4, half
  to even, the same as ONNX, and the sixteen quarter points between them
  to the nearest integer.
- **[VERIFIED P7, in another form]** that the NPU compiler for 5010 turns
  these patterns into INT8 DPU work. The per layer profile has no
  precision field (`get_profiling_info` and the Level Zero profile give a
  layer's name, type, execution unit, status and times), so this cannot be
  read as Section 14 assumed. What can be shown is shown instead
  (ADR 0050): every quantized op is a DPU contraction layer of the profile,
  and the device differential shows each activation quantizer applied.
  P7 read some failures of that differential as the compiler dropping
  quantizers (D-0093); P9 showed those are in their blobs (D-0100).

A **quantized convolution or matrix product** is the float op with
dequantized operands:

```mlir
%x  = npu.dequantize %xq {scales = array<f32: 0.02>, zero_points = array<i64: 5>} ...
%w  = npu.dequantize %wq {axis = 0 : i64, scales = array<f32: 0.01, 0.03>, ...} ...
%b  = npu.dequantize %bq {axis = 0 : i64, scales = array<f32: 0.0002, 0.0006>,
                          zero_points = array<i64: 0, 0>}
    : tensor<2xi32> to tensor<2xf32>
%y  = npu.conv2d %x, %w, %b {...} : ...
```

The **i32 bias** carries its own scale, which a correct quantizer sets to
`s_x * s_w[c]` per output channel. That relation spans three ops, and an
MLIR verifier sees one, so it is not a verifier rule: P7's quantization
pass establishes it and P7's tests check it. A wrong bias scale still gives
a well formed graph, so this is written down here rather than left to be
discovered.

An `npu.quantize` whose result does not reach an `npu.dequantize` has no
FakeQuantize form. The P4 lowering refuses it by name. It is not a
verifier rule either, because it is a property of the uses, not of the op.

## Consequences

- The compute ops' verifiers stay float only, and the element type
  constraints keep an 8 bit tensor from reaching a compute op without a
  dequantize: the type check is what enforces the QDQ form.
- `npu.quantize` and `npu.dequantize` are imported computation for law 2:
  importable from ONNX `QuantizeLinear` and `DequantizeLinear`, and
  lowered to the patterns above. No FP32 suite model contains them, so the
  `model` layer needs a quantized suite member before P7 quantizes the CNNs:
  an INT8 QDQ convolution microbenchmark, which P4 builds alongside the
  lowering (the microbenchmarks sweep precisions, spec Section 12). That is
  what lets their `docs/EXEMPTIONS.md` entries name P4 and meet the P4
  deadline for an empty block. If P4 does not build it, the entries move to
  P7 and become the one stated exception to that deadline, an owner
  decision.
- P7 adds calibration, the pass that inserts the pairs, and the bias scale
  rule, without changing these two ops.
- The upstream `quant` dialect stays registered (for its own tests and for
  any later use) but no `npu` op takes its types.
