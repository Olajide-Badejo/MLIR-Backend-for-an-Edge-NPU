//===- OVIRTypes.td - ovir dialect type constraints --------*- tablegen -*-===//
//
// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// Constraints on the builtin `tensor`, as in the npu dialect (NPUTypes.td):
// a static shape and no encoding are part of every constraint. OpenVINO IR
// writes every dimension of every port, so a dynamic extent has nowhere to
// go, and it has no place for an encoding either.
//
//===----------------------------------------------------------------------===//

#ifndef OVIR_TYPES
#define OVIR_TYPES

include "mlir/IR/CommonTypeConstraints.td"

def OVIR_HasNoEncodingPred : CPred<
    "!::llvm::cast<::mlir::RankedTensorType>($_self).getEncoding()">;

class OVIR_TensorOf<list<Type> allowedTypes>
    : RankedTensorOf<allowedTypes, [HasStaticShapePred, OVIR_HasNoEncodingPred],
                     "static shape tensor without encoding">;

// The computation types: OpenVINO's f32 and f16.
def OVIR_FloatTensor : OVIR_TensorOf<[F32, F16]>;

// The shape and index operands (Reshape's shape, Transpose's order, MVN's
// axes, Slice's bounds). OpenVINO accepts i32 or i64 there; the lowering
// always writes i64, and nothing else is represented.
def OVIR_IndexTensor : OVIR_TensorOf<[I64]>;

// Every element type of the dialect: the float types, quantized storage
// (`i8` signed, as in the npu dialect, and `ui8`, OpenVINO's u8), the i32 of
// a quantized bias, and the i64 of an index operand.
def OVIR_AnyTensor : OVIR_TensorOf<[F32, F16, I8, UI8, I32, I64]>;

#endif // OVIR_TYPES
