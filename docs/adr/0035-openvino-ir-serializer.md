<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# 35. The OpenVINO IR serializer: npu-translate --ovir-to-ir, IR version 11, deterministic

- **Status:** Accepted
- **Date:** 2026-12-23
- **Phase:** P4, release 3.0.0
- **Diataxis type:** explanation

## Context

The `ovir` module has to become the file pair OpenVINO reads: an XML
graph and a binary weights file. The brief asks for a translation in
`npu-translate`, deterministic output, and pytest evidence that
`read_model` accepts it, that the model OpenVINO reads has the same
structure, and that two runs give the same bytes. It also says that if the
IR needs something the operation specification does not describe, that
is recorded with evidence.

OpenVINO's own serializer (`ov.save_model`) was the reference for the
format: a model built with the OpenVINO API and saved shows the layout,
spellings and port conventions of IR version 11 on 2026.5.1.

## Decision

**`npu-translate --ovir-to-ir --ir-weights=<model.bin> in.mlir -o
model.xml`**, an MLIR translation (`lib/Target/OpenVINOIR`), registered
in its own tool built on `mlirTranslateMain`. The module must hold
exactly one function with a body and nothing else; its arguments and
results must be static shape tensors of a port element type, and every op
in it an `ovir` op. Each refusal is a diagnostic with a lit case.

**The layout** is OpenVINO's: `<net name="<function>" version="11">`,
then the layers (every Parameter, then the ops in program order, then one
Result per returned value), then the edges in the order their target
ports were written. Each layer has `id`, `name`, `type` and
`version="opset<N>"` (from the op's class, ADR 0032), a `<data>` element
with the specification's attribute names when the op has attributes, and
ports numbered inputs first, then outputs, with `precision` (`FP32`,
`FP16`, `I8`, `U8`, `I32`, `I64`) and one `<dim>` per axis (a rank 0
port has none).

**Names.** A layer is named by its op's name location (the ONNX node
name, carried from the importer, with a `/suffix` for each op a pattern
adds: `conv/add_bias`); an op with none is `<Type>_<id>`, and a repeated
name gets `_<id>` appended, so every layer name is unique. Tensor names
come from the `ovir.name` argument and result attributes, which
npu-compile sets to the ONNX input and output names, else `input<i>` and
`output<i>`; a returned value's names go on its producing port and on
the Result's `output_names`.

**Values.** Integer lists are written `1, 1`; floats with `%.17g`, which
recovers the double exactly (an f32 attribute is held as the double that
equals it); booleans `true` and `false`. A Parameter's shape is
`1,3,8,8`, as OpenVINO writes it.

**Weights.** Each constant's bytes are appended to the weights file in
layer order, little endian, a splat written out in full, and the layer
records `element_type`, `shape`, `offset` and `size`.

**Deterministic.** Nothing depends on pointer values, hash order, time or
paths: the same module gives the same two files, byte for byte, which the
pytest suite checks for every mapping case and reference shape. The XML
and the weights are built in memory and written only when the whole
translation succeeds, so a refused module leaves no half written file.

## What the IR needs that the specification does not say

Recorded with evidence, as the brief asks (OpenVINO 2026.5.1):

1. **A constant's layer type is `Const`, not `Constant`.** The operation
   is specified as Constant-1, and OpenVINO's reader parses a layer of
   type `Constant` without error, but it then holds no data: compiling the
   model fails with `Check 'size == 0 || data != nullptr' failed`. The
   reader loads the weights only for `type="Const"`, the spelling
   `ov.save_model` writes. The serializer writes `Const`, and ADR 0032's
   table and the op's `OpenVINO:` line say so.
2. **Two spellings differ from what OpenVINO's own serializer writes.**
   For ReLU the serializer writes the specification's versioned name,
   `Relu` (Relu-1), where `ov.save_model` writes `ReLU`; for MVN's
   `eps_mode` it writes the specification's `inside_sqrt`, where
   `ov.save_model` writes `INSIDE_SQRT`. The reader accepts both forms of
   each. This is noted so that a later reader that accepts only its own
   spelling is recognised at once.
3. **Slice-8 without `axes`.** The serializer writes Slice with its four
   required inputs; the reader adds a fifth, a Constant `0 .. rank - 1`, to
   the model it builds. The structural comparison in
   `test_npu_compile.py` allows exactly that Constant.
4. **An empty weights file is no buffer** (found in part B by the
   serializer fuzz test, D-0085). A model whose only constants have no
   elements (a Transpose's empty order) has a weights file of 0 bytes, and
   `read_model` then refuses its Const with "ptr is Null", although the
   same layer reads beside any non-empty constant. When constants were
   written and the weights are empty, the serializer writes one zero byte,
   which no Const's offset and size cover.

## Consequences

- A change to the layout or to an op's attributes shows in
  `test/Target/OpenVINOIR/structure.mlir` and `data.mlir`, which check the
  XML line by line, and in the `read_model` tests.
- The serializer writes only what the dialect can hold, so it has no
  validation of its own beyond the port types: the verifiers of ADR 0032
  have already checked every op.
- The fuzz test (`test/Python/test_ovir_fuzz.py`, spec Section 7) holds
  the verifiers and the serializer to that: a random module either
  serializes to IR that `read_model` reads with the declared ports or is
  refused with a diagnostic. Its first runs found D-0081 to D-0085, four
  verifier rules that fell short of OpenVINO's and the empty weights file.
