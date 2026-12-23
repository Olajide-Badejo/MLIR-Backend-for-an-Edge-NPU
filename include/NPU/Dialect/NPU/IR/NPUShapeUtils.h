//===- NPUShapeUtils.h - Shared shape arithmetic ----------------*- C++ -*-===//
//
// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// The shape arithmetic of the npu dialect, in one place.
//
// The idea is v2's NPUShapeUtils (e1a94d3, ADR 0025): a formula written once
// cannot be written two different ways. Three ops share the window formula
// (conv2d and the two pools), three share broadcasting (add, mul and the batch
// dimensions of matmul), and P3's importer and P4's lowering will compute the
// same shapes again. A shape the verifier accepts and a later phase computes
// differently is not a diagnosable error; it is a wrong tensor several passes
// later.
//
// Nothing here emits a diagnostic. The functions return what went wrong as
// data, and the verifiers (NPUOps.cpp) turn it into a message that names the
// op, so the same functions can serve code that must stay silent.
//
// Not ported from v2: the layout accessors (3.0.0 tensors carry no encoding,
// ADR 0022) and ceil_mode (no suite model uses it; the census shows
// ceil_mode = 0 on every pool).
//
//===----------------------------------------------------------------------===//

#ifndef NPU_DIALECT_NPU_IR_NPUSHAPEUTILS_H
#define NPU_DIALECT_NPU_IR_NPUSHAPEUTILS_H

#include "mlir/IR/Types.h"
#include "mlir/Support/LLVM.h"
#include "llvm/ADT/SmallVector.h"

#include <cstdint>
#include <optional>
#include <string>

namespace mlir::npu {

//===----------------------------------------------------------------------===//
// Windows: conv2d, max_pool2d, avg_pool2d.
//===----------------------------------------------------------------------===//

/// One spatial axis of a windowed op.
struct WindowParams {
  int64_t inputExtent = 0;
  int64_t kernelExtent = 0;
  int64_t stride = 1;
  int64_t dilation = 1;
  int64_t padBegin = 0;
  int64_t padEnd = 0;
};

/// Why one axis of a window is not representable.
enum class WindowError {
  None,
  NonPositiveStride,
  NonPositiveDilation,
  NonPositiveKernel,
  NegativePad,
  /// A pad at or beyond the (undilated) kernel extent. It is what makes a
  /// window lying wholly in the padding possible, and such a window has no
  /// input element: an average over it divides by zero. No suite model has
  /// one (the largest pad in the census is 3, under a 7 by 7 kernel).
  PadNotSmallerThanKernel,
  /// The arithmetic finished with an extent of zero or less: the window does
  /// not fit the padded input even once.
  ImpossibleExtent,
};

struct WindowResult {
  /// The output extent. When `error` is ImpossibleExtent this still holds the
  /// non positive number the formula produced, so a message can quote it.
  int64_t extent = 0;
  WindowError error = WindowError::None;

  bool ok() const { return error == WindowError::None; }
};

/// The output extent of one axis, ONNX's floor rule:
///
///   effectiveKernel = dilation * (kernel - 1) + 1
///   extent = floor((input + padBegin + padEnd - effectiveKernel) / stride) + 1
///
/// The division floors towards negative infinity, not towards zero, so an
/// impossible window gives a non positive extent rather than 1.
WindowResult computeWindowedExtent(const WindowParams &params);

struct WindowedShapeResult {
  SmallVector<int64_t> extents;
  WindowError error = WindowError::None;
  /// The first axis that failed, and its parameters, when `error` is set.
  unsigned failedAxis = 0;
  WindowParams failedParams;
  int64_t failedExtent = 0;

  bool ok() const { return error == WindowError::None; }
};

/// Every spatial output extent. `pads` is in ONNX order: every begin, then
/// every end (for two axes: top, left, bottom, right). The caller has checked
/// that `kernel`, `strides` and `dilations` have one entry per spatial axis
/// and `pads` two; this function asserts it.
WindowedShapeResult computeWindowedShape(ArrayRef<int64_t> inputSpatial,
                                         ArrayRef<int64_t> kernel,
                                         ArrayRef<int64_t> strides,
                                         ArrayRef<int64_t> dilations,
                                         ArrayRef<int64_t> pads);

//===----------------------------------------------------------------------===//
// Broadcasting: add, mul, and the batch dimensions of matmul.
//===----------------------------------------------------------------------===//

/// Numpy (ONNX multidirectional) broadcasting: shapes are aligned at their
/// last axis, and on each axis the extents are equal or one of them is 1.
/// Returns the broadcast shape, or nothing when the shapes do not broadcast.
std::optional<SmallVector<int64_t>> broadcastShapes(ArrayRef<int64_t> lhs,
                                                    ArrayRef<int64_t> rhs);

//===----------------------------------------------------------------------===//
// Matrix product: matmul, ONNX MatMul semantics for ranks of 2 and more.
//===----------------------------------------------------------------------===//

enum class MatMulError {
  None,
  /// An operand of rank 0 or 1. ONNX MatMul promotes a rank 1 operand to a
  /// matrix; no suite model has one (the census shows rank 2 and 3 by
  /// rank 2), so the dialect does not represent the promotion.
  RankBelowTwo,
  /// The lhs's last extent is not the rhs's second to last.
  ContractionMismatch,
  /// The batch dimensions (all but the last two) do not broadcast.
  BatchNotBroadcastable,
};

struct MatMulShapeResult {
  SmallVector<int64_t> shape;
  MatMulError error = MatMulError::None;

  bool ok() const { return error == MatMulError::None; }
};

/// `[..., M, K] x [..., K, N] -> [broadcast(...), M, N]`.
MatMulShapeResult computeMatMulShape(ArrayRef<int64_t> lhs,
                                     ArrayRef<int64_t> rhs);

//===----------------------------------------------------------------------===//
// Permutations, slices and element counts.
//===----------------------------------------------------------------------===//

/// True when `permutation` holds every integer in [0, rank) exactly once.
bool isPermutation(ArrayRef<int64_t> permutation, int64_t rank);

/// `result[i] = shape[permutation[i]]`. Requires isPermutation.
SmallVector<int64_t> permuteShape(ArrayRef<int64_t> shape,
                                  ArrayRef<int64_t> permutation);

/// The first axis on which `[offset, offset + size)` does not lie inside
/// `[0, extent)` or `size` is not positive, or nothing when every axis is
/// in bounds. All three arrays have the same length.
std::optional<unsigned> firstSliceOutOfBounds(ArrayRef<int64_t> shape,
                                              ArrayRef<int64_t> offsets,
                                              ArrayRef<int64_t> sizes);

/// The number of elements of a static shape; 1 for rank 0.
int64_t elementCount(ArrayRef<int64_t> shape);

//===----------------------------------------------------------------------===//
// Quantized storage (ADR 0024).
//===----------------------------------------------------------------------===//

/// The value range of a quantized storage element type: `i8` is signed,
/// [-128, 127] (the dialect's definition of signless i8); `ui8` is
/// [0, 255]; `i32` is the signed 32 bit range. Nothing for any other type.
std::optional<std::pair<int64_t, int64_t>> storageRange(Type elementType);

//===----------------------------------------------------------------------===//
// Printing.
//===----------------------------------------------------------------------===//

/// `[1, 3, 224, 224]`, for diagnostics.
std::string formatShape(ArrayRef<int64_t> shape);

} // namespace mlir::npu

#endif // NPU_DIALECT_NPU_IR_NPUSHAPEUTILS_H
