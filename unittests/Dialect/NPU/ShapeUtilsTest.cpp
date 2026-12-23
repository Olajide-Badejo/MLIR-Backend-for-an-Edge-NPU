//===- ShapeUtilsTest.cpp - The npu dialect's shape arithmetic ------------===//
//
// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// The shape arithmetic every npu verifier relies on. Where a case comes from
// the suite, the comment says which model and the arithmetic is written out,
// so a failure here can be checked by hand rather than by trusting the code.
//
//===----------------------------------------------------------------------===//

#include "NPU/Dialect/NPU/IR/NPUShapeUtils.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/MLIRContext.h"

#include "gtest/gtest.h"

#include <cstdint>
#include <limits>
#include <utility>

using namespace mlir;
using namespace mlir::npu;

namespace {

WindowParams window(int64_t input, int64_t kernel, int64_t stride = 1,
                    int64_t dilation = 1, int64_t padBegin = 0,
                    int64_t padEnd = 0) {
  WindowParams params;
  params.inputExtent = input;
  params.kernelExtent = kernel;
  params.stride = stride;
  params.dilation = dilation;
  params.padBegin = padBegin;
  params.padEnd = padEnd;
  return params;
}

//===----------------------------------------------------------------------===//
// Windows.
//===----------------------------------------------------------------------===//

TEST(WindowedExtent, ResNetStem) {
  // resnet18's first Conv: 224, kernel 7, stride 2, pads 3 and 3.
  // floor((224 + 3 + 3 - 7) / 2) + 1 = floor(223 / 2) + 1 = 112.
  WindowResult result = computeWindowedExtent(window(224, 7, 2, 1, 3, 3));
  ASSERT_TRUE(result.ok());
  EXPECT_EQ(result.extent, 112);
}

TEST(WindowedExtent, ResNetMaxPool) {
  // resnet18's MaxPool: 112, kernel 3, stride 2, pads 1 and 1.
  // floor((112 + 2 - 3) / 2) + 1 = 55 + 1 = 56.
  WindowResult result = computeWindowedExtent(window(112, 3, 2, 1, 1, 1));
  ASSERT_TRUE(result.ok());
  EXPECT_EQ(result.extent, 56);
}

TEST(WindowedExtent, VitPatchEmbedding) {
  // vit_tiny_patch16_224's Conv: 224, kernel 16, stride 16, no pads: 14.
  WindowResult result = computeWindowedExtent(window(224, 16, 16));
  ASSERT_TRUE(result.ok());
  EXPECT_EQ(result.extent, 14);
}

TEST(WindowedExtent, DilatedAndAsymmetric) {
  // v2's dilated_stack, conv0 along the height: input 12, kernel 3,
  // dilation 2 (effective kernel 5), pads 1 and 2, stride 1:
  // (12 + 1 + 2 - 5) / 1 + 1 = 11. Along the width the pads swap: 14, pads
  // 2 and 1: (14 + 3 - 5) + 1 = 13.
  EXPECT_EQ(computeWindowedExtent(window(12, 3, 1, 2, 1, 2)).extent, 11);
  EXPECT_EQ(computeWindowedExtent(window(14, 3, 1, 2, 2, 1)).extent, 13);
  // conv1 along the height: 11, kernel 3, dilation 3 (effective 7), stride 2,
  // no pads: floor((11 - 7) / 2) + 1 = 3.
  EXPECT_EQ(computeWindowedExtent(window(11, 3, 2, 3)).extent, 3);
}

TEST(WindowedExtent, FloorNotTruncation) {
  // input 3, kernel 5, stride 2: numerator 3 - 5 = -2. Truncating -2 / 2
  // gives -1 and an extent of 0; flooring also gives -1. With stride 4,
  // truncation of -2 / 4 gives 0 and an extent of 1, which would accept an
  // impossible window; flooring gives -1 and an extent of 0.
  WindowResult result = computeWindowedExtent(window(3, 5, 4));
  EXPECT_EQ(result.error, WindowError::ImpossibleExtent);
  EXPECT_EQ(result.extent, 0);
}

TEST(WindowedExtent, RefusesEachInvalidParameter) {
  EXPECT_EQ(computeWindowedExtent(window(8, 3, 0)).error,
            WindowError::NonPositiveStride);
  EXPECT_EQ(computeWindowedExtent(window(8, 3, 1, 0)).error,
            WindowError::NonPositiveDilation);
  EXPECT_EQ(computeWindowedExtent(window(8, 0)).error,
            WindowError::NonPositiveKernel);
  EXPECT_EQ(computeWindowedExtent(window(8, 3, 1, 1, -1, 0)).error,
            WindowError::NegativePad);
  EXPECT_EQ(computeWindowedExtent(window(8, 3, 1, 1, 0, 3)).error,
            WindowError::PadNotSmallerThanKernel);
  EXPECT_EQ(computeWindowedExtent(window(2, 5)).error,
            WindowError::ImpossibleExtent);
}

TEST(WindowedShape, PadsAreBeginsThenEnds) {
  // pads [top, left, bottom, right] = [1, 2, 2, 1], as in dilated_stack.
  WindowedShapeResult result =
      computeWindowedShape({12, 14}, {3, 3}, {1, 1}, {2, 2}, {1, 2, 2, 1});
  ASSERT_TRUE(result.ok());
  EXPECT_EQ(result.extents, (SmallVector<int64_t>{11, 13}));
}

TEST(WindowedShape, ReportsTheFailingAxis) {
  // The width fails (stride 0) and the height does not.
  WindowedShapeResult result =
      computeWindowedShape({8, 8}, {3, 3}, {1, 0}, {1, 1}, {1, 1, 1, 1});
  EXPECT_EQ(result.error, WindowError::NonPositiveStride);
  EXPECT_EQ(result.failedAxis, 1u);
  EXPECT_EQ(result.failedParams.stride, 0);
}

//===----------------------------------------------------------------------===//
// Broadcasting.
//===----------------------------------------------------------------------===//

TEST(Broadcast, SqueezeAndExcitationScale) {
  // mobilenet_v3_small and efficientnet_b0: Mul of [1, C, 1, 1] by
  // [1, C, H, W], the broadcast operand on the left.
  auto result = broadcastShapes({1, 96, 1, 1}, {1, 96, 14, 14});
  ASSERT_TRUE(result);
  EXPECT_EQ(*result, (SmallVector<int64_t>{1, 96, 14, 14}));
}

TEST(Broadcast, RankOneBiasOnATokenSequence) {
  // vit_tiny_patch16_224: Add of [1, 197, 192] and a [192] bias.
  auto result = broadcastShapes({1, 197, 192}, {192});
  ASSERT_TRUE(result);
  EXPECT_EQ(*result, (SmallVector<int64_t>{1, 197, 192}));
}

TEST(Broadcast, BothSidesStretch) {
  auto result = broadcastShapes({4, 1}, {1, 5});
  ASSERT_TRUE(result);
  EXPECT_EQ(*result, (SmallVector<int64_t>{4, 5}));
}

TEST(Broadcast, ScalarAndRankZero) {
  auto result = broadcastShapes({}, {2, 3});
  ASSERT_TRUE(result);
  EXPECT_EQ(*result, (SmallVector<int64_t>{2, 3}));
}

TEST(Broadcast, RefusesUnequalNonUnitExtents) {
  EXPECT_FALSE(broadcastShapes({1, 8, 4, 4}, {8}));
  EXPECT_FALSE(broadcastShapes({3, 4}, {2, 4}));
}

//===----------------------------------------------------------------------===//
// Matrix products.
//===----------------------------------------------------------------------===//

TEST(MatMulShape, FullyConnected) {
  // A Gemm imported as matmul: [1, 512] x [512, 1000].
  MatMulShapeResult result = computeMatMulShape({1, 512}, {512, 1000});
  ASSERT_TRUE(result.ok());
  EXPECT_EQ(result.shape, (SmallVector<int64_t>{1, 1000}));
}

TEST(MatMulShape, TokenSequenceByWeights) {
  // vit_tiny_patch16_224: [1, 197, 192] x [192, 576].
  MatMulShapeResult result = computeMatMulShape({1, 197, 192}, {192, 576});
  ASSERT_TRUE(result.ok());
  EXPECT_EQ(result.shape, (SmallVector<int64_t>{1, 197, 576}));
}

TEST(MatMulShape, BatchDimensionsBroadcast) {
  MatMulShapeResult result = computeMatMulShape({2, 1, 4, 8}, {3, 8, 5});
  ASSERT_TRUE(result.ok());
  EXPECT_EQ(result.shape, (SmallVector<int64_t>{2, 3, 4, 5}));
}

TEST(MatMulShape, RefusesEachInvalidShape) {
  EXPECT_EQ(computeMatMulShape({8}, {8, 4}).error, MatMulError::RankBelowTwo);
  EXPECT_EQ(computeMatMulShape({2, 8}, {7, 4}).error,
            MatMulError::ContractionMismatch);
  EXPECT_EQ(computeMatMulShape({2, 2, 8}, {3, 8, 4}).error,
            MatMulError::BatchNotBroadcastable);
}

//===----------------------------------------------------------------------===//
// Permutations, slices, counts.
//===----------------------------------------------------------------------===//

TEST(Permutation, AcceptsOnlyPermutationsOfTheRank) {
  EXPECT_TRUE(isPermutation({2, 0, 3, 1, 4}, 5));
  EXPECT_FALSE(isPermutation({0, 1}, 3));
  EXPECT_FALSE(isPermutation({0, 0, 1}, 3));
  EXPECT_FALSE(isPermutation({0, 1, 3}, 3));
  EXPECT_FALSE(isPermutation({-1, 0, 1}, 3));
}

TEST(Permutation, PermutesAsTheResultIndexesTheInput) {
  // vit_tiny_patch16_224's qkv Transpose: [1, 197, 3, 3, 64] with
  // perm [2, 0, 3, 1, 4] gives [3, 1, 3, 197, 64].
  EXPECT_EQ(permuteShape({1, 197, 3, 3, 64}, {2, 0, 3, 1, 4}),
            (SmallVector<int64_t>{3, 1, 3, 197, 64}));
}

TEST(Slice, InBoundsAndOutOfBounds) {
  // The qkv Slice: [3, 1, 3, 197, 64], offset 2 and size 1 on axis 0.
  EXPECT_FALSE(firstSliceOutOfBounds({3, 1, 3, 197, 64}, {2, 0, 0, 0, 0},
                                     {1, 1, 3, 197, 64}));
  EXPECT_EQ(firstSliceOutOfBounds({3, 4}, {0, 2}, {3, 3}), 1u);
  EXPECT_EQ(firstSliceOutOfBounds({3, 4}, {-1, 0}, {1, 4}), 0u);
  EXPECT_EQ(firstSliceOutOfBounds({3, 4}, {0, 0}, {0, 4}), 0u);
  // A size that would overflow offset + size is still out of bounds.
  EXPECT_EQ(
      firstSliceOutOfBounds({3}, {1}, {std::numeric_limits<int64_t>::max()}),
      0u);
}

TEST(ElementCount, CountsAndRankZero) {
  EXPECT_EQ(elementCount({1, 3, 224, 224}), 150528);
  EXPECT_EQ(elementCount({}), 1);
}

//===----------------------------------------------------------------------===//
// Storage ranges and printing.
//===----------------------------------------------------------------------===//

TEST(StorageRange, EachStorageType) {
  MLIRContext context;
  Builder builder(&context);
  auto i8 = storageRange(builder.getIntegerType(8));
  auto ui8 = storageRange(builder.getIntegerType(8, /*isSigned=*/false));
  auto i32 = storageRange(builder.getIntegerType(32));
  ASSERT_TRUE(i8 && ui8 && i32);
  using Range = std::pair<int64_t, int64_t>;
  EXPECT_EQ(*i8, Range(-128, 127));
  EXPECT_EQ(*ui8, Range(0, 255));
  EXPECT_EQ(i32->first, std::numeric_limits<int32_t>::min());
  EXPECT_EQ(i32->second, std::numeric_limits<int32_t>::max());
  EXPECT_FALSE(storageRange(builder.getF32Type()));
  EXPECT_FALSE(storageRange(builder.getIntegerType(16)));
}

TEST(FormatShape, Brackets) {
  EXPECT_EQ(formatShape({1, 3, 224, 224}), "[1, 3, 224, 224]");
  EXPECT_EQ(formatShape({}), "[]");
}

} // namespace
