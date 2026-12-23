<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# 32. The `ovir` dialect: one op per OpenVINO operation emitted, each pinned to an opset version

- **Status:** Accepted
- **Date:** 2026-12-23
- **Phase:** P4, release 3.0.0
- **Diataxis type:** explanation

## Context

Spec Section 7 puts a dialect between `npu` and OpenVINO IR, so that the
IR this project hands to Intel's compiler is an MLIR module that can be
verified, printed, diffed and tested before it is a file. The brief asks
for one op per OpenVINO operation the lowering emits, attributes exactly
as the operation specification has them, an opset pinned here, verifiers
that check what OpenVINO's shape inference checks, and the P2 coverage
machinery reused.

OpenVINO IR names an operation by a type and an opset version
(`type="Convolution" version="opset1"`). An operation keeps its version
across later opsets until its semantics change, so "the opset" of a file
is not one number: each layer carries the version that defines it.

## Decision

**One op per OpenVINO operation, named after it** (`ovir.Convolution`),
24 in all, each a TableGen class `OVIR_Op<mnemonic, OpenVINO type,
version>`. The serializer writes the type and version from the class, and
each op's description states them in a machine read line
(`OpenVINO: Convolution-1.`) that `scripts/ovir_coverage.py` checks
against the class. A second line (`Serves: npu.conv2d.`) names the `npu`
ops whose lowering emits the op; the check refuses a name that is not an
`npu` op and an `npu` op that no `ovir` op serves.

**The pin.** The opset version of each op is the one that defines the
semantics the lowering needs, checked against the specification at
`docs.openvino.ai/2026/documentation/openvino-ir-format/operation-sets/operation-specs/`
for OpenVINO 2026.5.1, the version in the lock:

| ovir op | OpenVINO | Serves (npu) |
|---|---|---|
| Constant | Const-1 (Constant-1) | constant, conv2d, batch_norm, layer_norm, reshape, transpose, slice, quantize, dequantize |
| Convert | Convert-1 | dequantize, constant (the f16 boundary, ADR 0033) |
| Add | Add-1 | add, conv2d (bias), layer_norm (bias) |
| Multiply | Multiply-1 | mul, layer_norm (scale), dequantize |
| Subtract | Subtract-1 | dequantize (zero point) |
| Relu | Relu-1 | relu |
| Sigmoid | Sigmoid-1 | sigmoid |
| HSwish | HSwish-4 | hard_swish |
| HSigmoid | HSigmoid-5 | hard_sigmoid |
| Gelu | Gelu-7 | gelu |
| Clamp | Clamp-1 | clamp |
| Convolution | Convolution-1 | conv2d (group 1) |
| GroupConvolution | GroupConvolution-1 | conv2d (group > 1) |
| MaxPool | MaxPool-1 | max_pool2d |
| AvgPool | AvgPool-1 | avg_pool2d |
| MatMul | MatMul-1 | matmul |
| BatchNormInference | BatchNormInference-5 | batch_norm |
| MVN | MVN-6 | layer_norm |
| ScaledDotProductAttention | ScaledDotProductAttention-13 | scaled_dot_product_attention |
| Reshape | Reshape-1 | reshape, conv2d (computed filter or bias) |
| Transpose | Transpose-1 | transpose |
| Concat | Concat-1 | concat |
| Slice | Slice-8 | slice |
| FakeQuantize | FakeQuantize-1 | quantize, dequantize (an activation pair) |

The highest version emitted is 13 (ScaledDotProductAttention, which only
ViT-Tiny uses); every other op is opset 8 or older.

**Attributes are the specification's**, with its names, types and
defaults: `auto_broadcast = "numpy"`, `auto_pad = "explicit"`,
`rounding_type = "floor"`, Gelu's `approximation_mode = "ERF"`. Where a
specification name is not an MLIR identifier (AvgPool's `exclude-pad`),
the op holds `exclude_pad` and the serializer writes the specification's
spelling. An input that OpenVINO takes as a tensor (Reshape's target, MVN's
axes, Transpose's order, Slice's bounds) is an operand produced by an
`ovir.Constant`, as in the IR; the verifiers read it when they need it to
derive the result shape and refuse a non constant one, because every
shape here is static.

**Verifiers check what OpenVINO's shape inference checks**, which was
probed on OpenVINO 2026.5.1 before each rule was written: broadcasting
under each `auto_broadcast`, window arithmetic (floor division, explicit
pads), MatMul's batch broadcasting and transposes, Reshape's `-1` and
`special_zero`, Slice-8's Python slicing (`data[8:-100:-2]` on a 10 row
axis is 5 rows, which OpenVINO agrees with), Concat's negative axis, and
the result shape and element type of every op. 55 rules, each with a lit
case. One rule is stricter than OpenVINO: FakeQuantize's `levels` must be
at least 2, as the specification says; OpenVINO's reader accepts 1.

**Types.** Every value is a builtin static shape tensor with no encoding,
of `f32` or `f16` (compute), `i8` or `ui8` (quantized storage), `i32` (a
quantized bias) or `i64` (shapes and indices), which is exactly what the
`npu` dialect can produce and what the IR's port precisions name.

**Machinery reused from P2** (ADR 0025): the generated reference
(`docs/OVIR_REFERENCE.md`, by `npu-dialect-doc`, with the same staleness
diff in CI) and the coverage check, whose helpers `ovir_coverage.py`
imports from `dialect_coverage.py`.

## Consequences

- An op added to the lowering needs an `ovir` op with both lines, a round
  trip, a generic form, a diagnostic and a serialized layer test, or
  `ovir_coverage.py` fails.
- Moving an op to a newer opset is a one line change of its class, its
  `OpenVINO:` line and its serializer test; the check keeps the three
  together.
- The driver's own compiler reports `max_ov_opset_version` 11 on this
  laptop (`npu-run --info`), below ScaledDotProductAttention-13; both
  compiler types nevertheless compiled the `attention` mapping case's IR
  (measured 2026-12-23), so the pin does not depend on the compiler type
  (ADR 0034).

## Evidence

- `test/Dialect/OVIR` (ops.mlir and five invalid files),
  `test/Target/OpenVINOIR/data.mlir` (every op's layer), and
  `python scripts/ovir_coverage.py`, which passes on the committed tree and
  fails on each of the broken copies in `test/Python/test_ovir_coverage.py`.
- `test/Python/test_npu_compile.py`: `read_model` accepts the IR of every
  mapping case and P1 reference shape, and finds the same layers.
