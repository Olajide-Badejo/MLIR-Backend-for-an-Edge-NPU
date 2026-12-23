//===- NPUShapeUtils.cpp - Shared shape arithmetic --------------*- C++ -*-===//
//
// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#include "NPU/Dialect/NPU/IR/NPUShapeUtils.h"

#include "mlir/IR/BuiltinTypes.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/raw_ostream.h"

#include <cassert>
#include <limits>

using namespace mlir;
using namespace mlir::npu;

namespace {

/// Division rounding towards negative infinity. C++ rounds towards zero, which
/// differs for a negative numerator, and a negative numerator is exactly what
/// an impossible window produces (v2 carried the same function for the same
/// reason).
int64_t floorDivide(int64_t numerator, int64_t denominator) {
  int64_t quotient = numerator / denominator;
  if ((numerator % denominator != 0) && ((numerator < 0) != (denominator < 0)))
    --quotient;
  return quotient;
}

} // namespace

WindowResult mlir::npu::computeWindowedExtent(const WindowParams &params) {
  WindowResult result;
  if (params.stride <= 0) {
    result.error = WindowError::NonPositiveStride;
    return result;
  }
  if (params.dilation <= 0) {
    result.error = WindowError::NonPositiveDilation;
    return result;
  }
  if (params.kernelExtent <= 0) {
    result.error = WindowError::NonPositiveKernel;
    return result;
  }
  if (params.padBegin < 0 || params.padEnd < 0) {
    result.error = WindowError::NegativePad;
    return result;
  }
  if (params.padBegin >= params.kernelExtent ||
      params.padEnd >= params.kernelExtent) {
    result.error = WindowError::PadNotSmallerThanKernel;
    return result;
  }

  const int64_t effectiveKernel =
      params.dilation * (params.kernelExtent - 1) + 1;
  const int64_t numerator =
      params.inputExtent + params.padBegin + params.padEnd - effectiveKernel;
  result.extent = floorDivide(numerator, params.stride) + 1;
  if (result.extent <= 0)
    result.error = WindowError::ImpossibleExtent;
  return result;
}

WindowedShapeResult mlir::npu::computeWindowedShape(
    ArrayRef<int64_t> inputSpatial, ArrayRef<int64_t> kernel,
    ArrayRef<int64_t> strides, ArrayRef<int64_t> dilations,
    ArrayRef<int64_t> pads) {
  const size_t rank = inputSpatial.size();
  assert(kernel.size() == rank && strides.size() == rank &&
         dilations.size() == rank && pads.size() == 2 * rank &&
         "window attribute arity is checked by the caller");

  WindowedShapeResult result;
  for (size_t axis = 0; axis < rank; ++axis) {
    WindowParams params;
    params.inputExtent = inputSpatial[axis];
    params.kernelExtent = kernel[axis];
    params.stride = strides[axis];
    params.dilation = dilations[axis];
    params.padBegin = pads[axis];
    params.padEnd = pads[rank + axis];

    WindowResult axisResult = computeWindowedExtent(params);
    if (!axisResult.ok()) {
      result.error = axisResult.error;
      result.failedAxis = static_cast<unsigned>(axis);
      result.failedParams = params;
      result.failedExtent = axisResult.extent;
      return result;
    }
    result.extents.push_back(axisResult.extent);
  }
  return result;
}

std::optional<SmallVector<int64_t>>
mlir::npu::broadcastShapes(ArrayRef<int64_t> lhs, ArrayRef<int64_t> rhs) {
  const size_t rank = std::max(lhs.size(), rhs.size());
  SmallVector<int64_t> result(rank, 1);
  // Walk from the last axis; an axis a shorter shape does not have is 1.
  for (size_t i = 0; i < rank; ++i) {
    const int64_t l = i < lhs.size() ? lhs[lhs.size() - 1 - i] : 1;
    const int64_t r = i < rhs.size() ? rhs[rhs.size() - 1 - i] : 1;
    if (l != r && l != 1 && r != 1)
      return std::nullopt;
    result[rank - 1 - i] = l == 1 ? r : l;
  }
  return result;
}

MatMulShapeResult mlir::npu::computeMatMulShape(ArrayRef<int64_t> lhs,
                                                ArrayRef<int64_t> rhs) {
  MatMulShapeResult result;
  if (lhs.size() < 2 || rhs.size() < 2) {
    result.error = MatMulError::RankBelowTwo;
    return result;
  }
  const int64_t m = lhs[lhs.size() - 2];
  const int64_t k = lhs.back();
  const int64_t rhsK = rhs[rhs.size() - 2];
  const int64_t n = rhs.back();
  if (k != rhsK) {
    result.error = MatMulError::ContractionMismatch;
    return result;
  }
  std::optional<SmallVector<int64_t>> batch =
      broadcastShapes(lhs.drop_back(2), rhs.drop_back(2));
  if (!batch) {
    result.error = MatMulError::BatchNotBroadcastable;
    return result;
  }
  result.shape = std::move(*batch);
  result.shape.push_back(m);
  result.shape.push_back(n);
  return result;
}

bool mlir::npu::isPermutation(ArrayRef<int64_t> permutation, int64_t rank) {
  if (static_cast<int64_t>(permutation.size()) != rank)
    return false;
  SmallVector<bool> seen(rank, false);
  for (int64_t index : permutation) {
    if (index < 0 || index >= rank || seen[index])
      return false;
    seen[index] = true;
  }
  return true;
}

SmallVector<int64_t> mlir::npu::permuteShape(ArrayRef<int64_t> shape,
                                             ArrayRef<int64_t> permutation) {
  assert(isPermutation(permutation, static_cast<int64_t>(shape.size())) &&
         "permuteShape requires a permutation of the shape's rank");
  SmallVector<int64_t> result;
  result.reserve(shape.size());
  for (int64_t index : permutation)
    result.push_back(shape[index]);
  return result;
}

std::optional<unsigned>
mlir::npu::firstSliceOutOfBounds(ArrayRef<int64_t> shape,
                                 ArrayRef<int64_t> offsets,
                                 ArrayRef<int64_t> sizes) {
  assert(offsets.size() == shape.size() && sizes.size() == shape.size() &&
         "slice arity is checked by the caller");
  for (size_t axis = 0; axis < shape.size(); ++axis) {
    // offset <= extent - size, rather than offset + size <= extent, so that a
    // huge size cannot overflow the addition.
    if (offsets[axis] < 0 || sizes[axis] < 1 || sizes[axis] > shape[axis] ||
        offsets[axis] > shape[axis] - sizes[axis])
      return static_cast<unsigned>(axis);
  }
  return std::nullopt;
}

int64_t mlir::npu::elementCount(ArrayRef<int64_t> shape) {
  int64_t count = 1;
  for (int64_t extent : shape)
    count *= extent;
  return count;
}

std::optional<std::pair<int64_t, int64_t>>
mlir::npu::storageRange(Type elementType) {
  auto integer = dyn_cast<IntegerType>(elementType);
  if (!integer)
    return std::nullopt;
  if (integer.getWidth() == 8 && integer.isUnsigned())
    return std::make_pair<int64_t, int64_t>(0, 255);
  // Signless i8 is signed in this dialect (NPUTypes.td, ADR 0024).
  if (integer.getWidth() == 8 && integer.isSignless())
    return std::make_pair<int64_t, int64_t>(-128, 127);
  if (integer.getWidth() == 32 && integer.isSignless())
    return std::make_pair<int64_t, int64_t>(
        std::numeric_limits<int32_t>::min(),
        std::numeric_limits<int32_t>::max());
  return std::nullopt;
}

std::string mlir::npu::formatShape(ArrayRef<int64_t> shape) {
  std::string text;
  llvm::raw_string_ostream os(text);
  os << '[';
  llvm::interleaveComma(shape, os);
  os << ']';
  return text;
}
