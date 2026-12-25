//===- NPUCanonicalization.cpp - The -O1 hygiene patterns -------*- C++ -*-===//
//
// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// The canonicalization patterns of the npu dialect: the hygiene of the -O1
// level (spec Section 13, ADR 0056). `--canonicalize` applies them with the
// folders of NPUOps.cpp, and removes every op without a use, since every
// npu op is pure; `--cse` then merges equal ops. Intel's compiler does the
// same work on the IR it receives, so the gain expected from them on the
// device is near zero (law 4: stated in advance, measured, not hidden).
//
// Each pattern has a debug name, `npu-<what it does>`, so that a lit test
// can run `--canonicalize="disable-patterns=<name>"` and show that its
// checks fail without the pattern.
//
// Every pattern is exact in real arithmetic. One changes the rounding of
// f32 constants, and says so: the batch normalization fold.
//
//===----------------------------------------------------------------------===//

#include "NPU/Dialect/NPU/IR/NPUOps.h"

#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "llvm/ADT/SmallVector.h"

#include <cmath>

using namespace mlir;
using namespace mlir::npu;

namespace {

RankedTensorType tensorOf(Value value) {
  return cast<RankedTensorType>(value.getType());
}

/// The f32 values of `value` if an `npu.constant` defines it, else nothing.
std::optional<SmallVector<double>> f32Constant(Value value) {
  if (!value)
    return std::nullopt;
  auto constant = value.getDefiningOp<ConstantOp>();
  if (!constant)
    return std::nullopt;
  auto dense = dyn_cast<DenseElementsAttr>(constant.getValue());
  if (!dense || !dense.getElementType().isF32())
    return std::nullopt;
  SmallVector<double> values;
  values.reserve(dense.getNumElements());
  for (float v : dense.getValues<float>())
    values.push_back(static_cast<double>(v));
  return values;
}

/// Whether `value` is an `npu.constant` whose every element is `expected`.
bool isFloatSplat(Value value, double expected) {
  auto constant = value.getDefiningOp<ConstantOp>();
  if (!constant)
    return false;
  auto dense = dyn_cast<DenseFPElementsAttr>(constant.getValue());
  if (!dense)
    return false;
  for (const APFloat &v : dense.getValues<APFloat>())
    if (!v.isFinite() || v.convertToDouble() != expected)
      return false;
  return true;
}

DenseElementsAttr f32Attr(RankedTensorType type, ArrayRef<double> values) {
  SmallVector<float> narrowed(values.begin(), values.end());
  return DenseElementsAttr::get(type, ArrayRef<float>(narrowed));
}

//===----------------------------------------------------------------------===//
// batch_norm(conv2d(x, W, b)) -> conv2d(x, W', b')
//===----------------------------------------------------------------------===//

/// An inference batch normalization of a convolution's output folds into the
/// convolution when the filter, the bias and the four normalization
/// parameters are constants and nothing else reads the convolution:
///
///     k[c]  = gamma[c] / sqrt(variance[c] + epsilon)
///     W'[c] = W[c] * k[c]
///     b'[c] = (b[c] - mean[c]) * k[c] + beta[c]        (b = 0 without bias)
///
/// computed in double and stored as f32: exact in real arithmetic, one f32
/// rounding per constant. The convolution keeps its name, so the profile
/// still finds it.
struct FoldBatchNormIntoConv : OpRewritePattern<BatchNormOp> {
  FoldBatchNormIntoConv(MLIRContext *context)
      : OpRewritePattern<BatchNormOp>(context) {
    setDebugName("npu-fold-batch-norm-into-conv");
  }

  LogicalResult matchAndRewrite(BatchNormOp norm,
                                PatternRewriter &rewriter) const override {
    auto conv = norm.getInput().getDefiningOp<Conv2DOp>();
    if (!conv || !conv->hasOneUse())
      return rewriter.notifyMatchFailure(norm, "not the only use of a conv2d");
    auto filter = f32Constant(conv.getFilter());
    auto gamma = f32Constant(norm.getGamma());
    auto beta = f32Constant(norm.getBeta());
    auto mean = f32Constant(norm.getMean());
    auto variance = f32Constant(norm.getVariance());
    if (!filter || !gamma || !beta || !mean || !variance)
      return rewriter.notifyMatchFailure(norm, "a parameter is not constant");
    std::optional<SmallVector<double>> bias;
    if (conv.getBias()) {
      bias = f32Constant(conv.getBias());
      if (!bias)
        return rewriter.notifyMatchFailure(norm, "the bias is not constant");
    }

    RankedTensorType filterType = tensorOf(conv.getFilter());
    const int64_t channels = filterType.getDimSize(0);
    const int64_t perChannel =
        static_cast<int64_t>(filter->size()) / std::max<int64_t>(channels, 1);
    SmallVector<double> scale(channels);
    const double epsilon = norm.getEpsilon().convertToDouble();
    for (int64_t c = 0; c < channels; ++c) {
      const double denominator = std::sqrt((*variance)[c] + epsilon);
      if (!(denominator > 0.0) || !std::isfinite(denominator))
        return rewriter.notifyMatchFailure(norm,
                                           "a channel's variance and "
                                           "epsilon give no finite scale");
      scale[c] = (*gamma)[c] / denominator;
    }
    SmallVector<double> newFilter(filter->size());
    for (size_t i = 0; i < filter->size(); ++i)
      newFilter[i] = (*filter)[i] * scale[static_cast<int64_t>(i) / perChannel];
    SmallVector<double> newBias(channels);
    for (int64_t c = 0; c < channels; ++c)
      newBias[c] =
          ((bias ? (*bias)[c] : 0.0) - (*mean)[c]) * scale[c] + (*beta)[c];

    auto biasType = RankedTensorType::get({channels}, rewriter.getF32Type());
    Value filterValue =
        ConstantOp::create(rewriter, conv.getFilter().getLoc(), filterType,
                           f32Attr(filterType, newFilter));
    Value biasValue = ConstantOp::create(
        rewriter, conv.getBias() ? conv.getBias().getLoc() : norm.getLoc(),
        biasType, f32Attr(biasType, newBias));
    auto folded = Conv2DOp::create(
        rewriter, conv.getLoc(), norm.getType(), conv.getInput(), filterValue,
        biasValue, conv.getStridesAttr(), conv.getPadsAttr(),
        conv.getDilationsAttr(), conv.getGroupAttr());
    rewriter.replaceOp(norm, folded.getResult());
    rewriter.eraseOp(conv);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Data movement.
//===----------------------------------------------------------------------===//

/// transpose(transpose(x, p), q) -> transpose(x, r) with r[i] = p[q[i]]:
/// result axis i of the outer one is axis q[i] of the inner one, which is
/// axis p[q[i]] of x. The folder then removes an identity.
struct ComposeTransposes : OpRewritePattern<TransposeOp> {
  ComposeTransposes(MLIRContext *context)
      : OpRewritePattern<TransposeOp>(context) {
    setDebugName("npu-compose-transposes");
  }

  LogicalResult matchAndRewrite(TransposeOp outer,
                                PatternRewriter &rewriter) const override {
    auto inner = outer.getInput().getDefiningOp<TransposeOp>();
    if (!inner)
      return rewriter.notifyMatchFailure(outer, "the input is no transpose");
    ArrayRef<int64_t> p = inner.getPermutation();
    ArrayRef<int64_t> q = outer.getPermutation();
    SmallVector<int64_t> composed;
    for (int64_t axis : q)
      composed.push_back(p[axis]);
    rewriter.replaceOpWithNewOp<TransposeOp>(
        outer, outer.getType(), inner.getInput(),
        rewriter.getDenseI64ArrayAttr(composed));
    return success();
  }
};

/// A transpose of a constant is a constant with its elements permuted.
struct FoldConstantTranspose : OpRewritePattern<TransposeOp> {
  FoldConstantTranspose(MLIRContext *context)
      : OpRewritePattern<TransposeOp>(context) {
    setDebugName("npu-fold-constant-transpose");
  }

  LogicalResult matchAndRewrite(TransposeOp op,
                                PatternRewriter &rewriter) const override {
    auto constant = op.getInput().getDefiningOp<ConstantOp>();
    auto dense = constant ? dyn_cast<DenseElementsAttr>(constant.getValue())
                          : DenseElementsAttr();
    if (!dense)
      return rewriter.notifyMatchFailure(op, "the input is no dense constant");
    RankedTensorType resultType = cast<RankedTensorType>(op.getType());
    if (dense.isSplat()) {
      rewriter.replaceOpWithNewOp<ConstantOp>(op, resultType,
                                              dense.reshape(resultType));
      return success();
    }
    ArrayRef<int64_t> inShape = tensorOf(op.getInput()).getShape();
    ArrayRef<int64_t> outShape = resultType.getShape();
    ArrayRef<int64_t> permutation = op.getPermutation();
    const int64_t rank = static_cast<int64_t>(inShape.size());
    SmallVector<int64_t> inStrides(rank, 1);
    for (int64_t d = rank - 2; d >= 0; --d)
      inStrides[d] = inStrides[d + 1] * inShape[d + 1];
    SmallVector<Attribute> values(dense.getValues<Attribute>());
    SmallVector<Attribute> permuted(values.size());
    SmallVector<int64_t> index(rank, 0);
    for (size_t flat = 0; flat < values.size(); ++flat) {
      int64_t source = 0;
      for (int64_t d = 0; d < rank; ++d)
        source += index[d] * inStrides[permutation[d]];
      permuted[flat] = values[source];
      for (int64_t d = rank - 1; d >= 0; --d) {
        if (++index[d] < outShape[d])
          break;
        index[d] = 0;
      }
    }
    rewriter.replaceOpWithNewOp<ConstantOp>(
        op, resultType, DenseElementsAttr::get(resultType, permuted));
    return success();
  }
};

/// A reshape of a constant is the constant with the new type: a reshape
/// keeps the row major order of the elements.
struct FoldConstantReshape : OpRewritePattern<ReshapeOp> {
  FoldConstantReshape(MLIRContext *context)
      : OpRewritePattern<ReshapeOp>(context) {
    setDebugName("npu-fold-constant-reshape");
  }

  LogicalResult matchAndRewrite(ReshapeOp op,
                                PatternRewriter &rewriter) const override {
    auto constant = op.getInput().getDefiningOp<ConstantOp>();
    auto dense = constant ? dyn_cast<DenseElementsAttr>(constant.getValue())
                          : DenseElementsAttr();
    if (!dense)
      return rewriter.notifyMatchFailure(op, "the input is no dense constant");
    auto resultType = cast<RankedTensorType>(op.getType());
    rewriter.replaceOpWithNewOp<ConstantOp>(op, resultType,
                                            dense.reshape(resultType));
    return success();
  }
};

/// A slice that keeps every element is its input.
struct RemoveWholeSlice : OpRewritePattern<SliceOp> {
  RemoveWholeSlice(MLIRContext *context) : OpRewritePattern<SliceOp>(context) {
    setDebugName("npu-remove-whole-slice");
  }

  LogicalResult matchAndRewrite(SliceOp op,
                                PatternRewriter &rewriter) const override {
    if (op.getInput().getType() != op.getType() ||
        llvm::any_of(op.getOffsets(), [](int64_t o) { return o != 0; }))
      return rewriter.notifyMatchFailure(op, "the slice drops elements");
    rewriter.replaceOp(op, op.getInput());
    return success();
  }
};

/// A concatenation of one tensor is that tensor.
struct RemoveSingleConcat : OpRewritePattern<ConcatOp> {
  RemoveSingleConcat(MLIRContext *context)
      : OpRewritePattern<ConcatOp>(context) {
    setDebugName("npu-remove-single-concat");
  }

  LogicalResult matchAndRewrite(ConcatOp op,
                                PatternRewriter &rewriter) const override {
    if (op.getInputs().size() != 1 ||
        op.getInputs().front().getType() != op.getType())
      return rewriter.notifyMatchFailure(op, "more than one input");
    rewriter.replaceOp(op, op.getInputs().front());
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Elementwise identities.
//===----------------------------------------------------------------------===//

/// `x + 0` and `0 + x` are `x` when the result has x's type (the zero does
/// not broadcast x to a larger shape). Exact for every x but -0, which
/// becomes +0; no npu op tells the two apart.
struct RemoveAddOfZero : OpRewritePattern<AddOp> {
  RemoveAddOfZero(MLIRContext *context) : OpRewritePattern<AddOp>(context) {
    setDebugName("npu-remove-add-of-zero");
  }

  LogicalResult matchAndRewrite(AddOp op,
                                PatternRewriter &rewriter) const override {
    for (auto [kept, other] : {std::pair(op.getLhs(), op.getRhs()),
                               std::pair(op.getRhs(), op.getLhs())})
      if (kept.getType() == op.getType() && isFloatSplat(other, 0.0)) {
        rewriter.replaceOp(op, kept);
        return success();
      }
    return rewriter.notifyMatchFailure(op, "no operand is a zero constant");
  }
};

/// `x * 1` and `1 * x` are `x`, exactly, when the result has x's type.
struct RemoveMulByOne : OpRewritePattern<MulOp> {
  RemoveMulByOne(MLIRContext *context) : OpRewritePattern<MulOp>(context) {
    setDebugName("npu-remove-mul-by-one");
  }

  LogicalResult matchAndRewrite(MulOp op,
                                PatternRewriter &rewriter) const override {
    for (auto [kept, other] : {std::pair(op.getLhs(), op.getRhs()),
                               std::pair(op.getRhs(), op.getLhs())})
      if (kept.getType() == op.getType() && isFloatSplat(other, 1.0)) {
        rewriter.replaceOp(op, kept);
        return success();
      }
    return rewriter.notifyMatchFailure(op, "no operand is a one constant");
  }
};

} // namespace

void BatchNormOp::getCanonicalizationPatterns(RewritePatternSet &results,
                                              MLIRContext *context) {
  results.add<FoldBatchNormIntoConv>(context);
}

void TransposeOp::getCanonicalizationPatterns(RewritePatternSet &results,
                                              MLIRContext *context) {
  results.add<ComposeTransposes, FoldConstantTranspose>(context);
}

void ReshapeOp::getCanonicalizationPatterns(RewritePatternSet &results,
                                            MLIRContext *context) {
  results.add<FoldConstantReshape>(context);
}

void SliceOp::getCanonicalizationPatterns(RewritePatternSet &results,
                                          MLIRContext *context) {
  results.add<RemoveWholeSlice>(context);
}

void ConcatOp::getCanonicalizationPatterns(RewritePatternSet &results,
                                           MLIRContext *context) {
  results.add<RemoveSingleConcat>(context);
}

void AddOp::getCanonicalizationPatterns(RewritePatternSet &results,
                                        MLIRContext *context) {
  results.add<RemoveAddOfZero>(context);
}

void MulOp::getCanonicalizationPatterns(RewritePatternSet &results,
                                        MLIRContext *context) {
  results.add<RemoveMulByOne>(context);
}
