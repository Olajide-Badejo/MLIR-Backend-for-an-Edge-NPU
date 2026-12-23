//===- NPUTypes.td - npu dialect type constraints ----------*- tablegen -*-===//
//
// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// The dialect defines no types of its own, only constraints on the builtin
// `tensor` (as v2 did, for the same reason: every piece of MLIR that knows a
// RankedTensorType keeps working).
//
// Two properties are part of every constraint, so that no verifier has to
// re-check them and none can forget to:
//
// - a static shape, not only a static rank: an op that reads an extent of
//   `tensor<?x4xf32>` asserts inside MLIR instead of diagnosing (v2's D-0015);
// - no encoding: v2's layout encoding served the simulator's layout pass,
//   and OpenVINO IR has no place to put one, so 3.0.0 has none (ADR 0022).
//
//===----------------------------------------------------------------------===//

#ifndef NPU_TYPES
#define NPU_TYPES

include "mlir/IR/CommonTypeConstraints.td"

def NPU_HasNoEncodingPred : CPred<
    "!::llvm::cast<::mlir::RankedTensorType>($_self).getEncoding()">;

class NPU_TensorOf<list<Type> allowedTypes>
    : RankedTensorOf<allowedTypes, [HasStaticShapePred, NPU_HasNoEncodingPred],
                     "static shape tensor without encoding">;

// The computation types. The NPU computes in FP16 (spec Section 13); f32 is
// the imported precision, lowered to FP16 at P4.
def NPU_FloatTensor : NPU_TensorOf<[F32, F16]>;

// Quantized storage (ADR 0024). `i8` is signed, -128 to 127: MLIR's signless
// i8 carries no sign, so this comment and the zero point check of
// npu.quantize and npu.dequantize are its definition. `ui8` is unsigned,
// 0 to 255, and says so in its type.
def NPU_QuantizedTensor : NPU_TensorOf<[I8, UI8]>;

// What npu.dequantize accepts: quantized storage, or an i32 bias.
def NPU_DequantizableTensor : NPU_TensorOf<[I8, UI8, I32]>;

// Every element type of the dialect. The constant and the data movement ops
// (reshape, transpose, concat, slice) take any of them, because they do no
// arithmetic.
def NPU_AnyTensor : NPU_TensorOf<[F32, F16, I8, UI8, I32]>;

#endif // NPU_TYPES
