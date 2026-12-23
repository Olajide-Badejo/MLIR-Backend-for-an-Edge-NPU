//===- OVIRDialect.td - The ovir dialect -------------------*- tablegen -*-===//
//
// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#ifndef OVIR_DIALECT
#define OVIR_DIALECT

include "mlir/IR/OpBase.td"

def OVIR_Dialect : Dialect {
  let name = "ovir";
  let summary = "OpenVINO operations, one op per opset operation this project emits.";
  let description = [{
    The `ovir` dialect is the last level of this compiler before OpenVINO IR
    (spec Section 7, ADR 0032). The `npu` dialect lowers to it
    (`--convert-npu-to-ovir`, ADR 0033) and `npu-translate --ovir-to-ir`
    writes it out as an OpenVINO IR `.xml` and `.bin` pair (ADR 0035), which
    the Intel NPU compiler reads.

    **One op per OpenVINO operation, named after it.** Each op's mnemonic is
    the OpenVINO type name (`ovir.Convolution` is `Convolution`), and its
    attributes are the specification's: the same names, types and defaults.
    Where a specification name is not an MLIR identifier (AvgPool's
    `exclude-pad`), the op's description says how it is spelled here. An
    input that OpenVINO takes as a tensor (Reshape's target shape, MVN's
    axes, Slice's bounds) is an operand here too, produced by an
    `ovir.Constant`, exactly as in the IR.

    Each op's description carries two machine read lines, which
    `scripts/ovir_coverage.py` checks:

        OpenVINO: <Type>-<version>.
        Serves: <npu op>[, <npu op>...].

    The first names the OpenVINO operation and the opset version emitted; it
    must agree with the op's TableGen class arguments, which the serializer
    writes. The second names the `npu` ops whose lowering emits it, so no op
    exists here that no `npu` op needs (law 2).

    **A model is a `func.func`.** Its arguments are OpenVINO `Parameter`s and
    the operands of its `func.return` are `Result`s, in order; the serializer
    writes both. A function argument or result may carry the string
    attribute `ovir.name`, the tensor name to give it; without one the names
    are `input<i>` and `output<i>`.

    Every value is a builtin `tensor` with a static shape and no encoding.
    Element types: `f32` and `f16` for computation, `i8` and `ui8` for
    quantized storage, `i32` for a quantized bias, and `i64` for the shape
    and index operands. The verifiers check what OpenVINO's shape inference
    checks for the attribute values the dialect admits, and compute every
    result shape the way it does; a restriction this dialect adds beyond the
    specification (2D windows and explicit padding only, for example) is a
    rule of its own with a message that says so.
  }];
  let cppNamespace = "::mlir::ovir";
  let hasConstantMaterializer = 1;
}

// `ovType` is the OpenVINO operation type and `version` its opset version:
// what the serializer writes as `type` and `version` on the layer. Both are
// generated into every op class, so the serializer reads them from the op and
// no table in C++ can drift from the ODS source.
class OVIR_Op<string mnemonic, string ovType, int version,
              list<Trait> traits = []>
    : Op<OVIR_Dialect, mnemonic, traits> {
  string openvinoType = ovType;
  int opsetVersion = version;
  code openvinoAccessors = [{
    static ::llvm::StringRef getOpenVINOType() { return "}] # ovType # [{"; }
    static int64_t getOpenVINOOpsetVersion() { return }] # version # [{; }
  }];
  let extraClassDeclaration = openvinoAccessors;
}

#endif // OVIR_DIALECT
