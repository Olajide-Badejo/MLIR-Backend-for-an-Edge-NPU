//===- FoldHardSigmoid.cpp - A hard sigmoid into its convolution -*- C++
//-*-===//
//
// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// A SHAVE to DPU rewrite of -O2 (ADR 0058): hard_sigmoid(conv2d(x, W, b))
// becomes clamp(conv2d(x, alpha W, alpha b + beta), 0, 1), which Intel's
// compiler can run as one DPU convolution with a fused clamp instead of a
// DPU convolution and a SHAVE layer. The pass description in Passes.td has
// the conditions and why the rewrite moves no op.
//
//===----------------------------------------------------------------------===//

#include "NPU/Dialect/NPU/IR/NPUOps.h"
#include "NPU/Transforms/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"

namespace mlir::npu {
#define GEN_PASS_DEF_NPUFOLDHARDSIGMOID
#include "NPU/Transforms/Passes.h.inc"
} // namespace mlir::npu

using namespace mlir;

namespace {

/// The f32 dense value of the constant defining `value` if one op alone reads
/// it, else null; `constant` is set to the defining op.
DenseElementsAttr soleF32Constant(Value value, npu::ConstantOp &constant) {
  constant = value ? value.getDefiningOp<npu::ConstantOp>() : npu::ConstantOp();
  if (!constant || !constant->hasOneUse())
    return {};
  auto dense = dyn_cast<DenseElementsAttr>(constant.getValue());
  return dense && dense.getElementType().isF32() ? dense : DenseElementsAttr();
}

/// `dense * scale + shift`, each element computed in double and stored f32.
DenseElementsAttr scaled(DenseElementsAttr dense, double scale, double shift) {
  SmallVector<float> values;
  values.reserve(dense.getNumElements());
  for (float v : dense.getValues<float>())
    values.push_back(
        static_cast<float>(static_cast<double>(v) * scale + shift));
  return DenseElementsAttr::get(cast<ShapedType>(dense.getType()),
                                ArrayRef<float>(values));
}

/// Rewrites one hard sigmoid if its input qualifies; whether it did.
bool fold(npu::HardSigmoidOp op) {
  auto conv = op.getInput().getDefiningOp<npu::Conv2DOp>();
  if (!conv || !conv->hasOneUse() || !conv.getBias())
    return false;
  npu::ConstantOp filterOp, biasOp;
  DenseElementsAttr filter = soleF32Constant(conv.getFilter(), filterOp);
  DenseElementsAttr bias = soleF32Constant(conv.getBias(), biasOp);
  if (!filter || !bias)
    return false;
  const double alpha = op.getAlpha().convertToDouble();
  const double beta = op.getBeta().convertToDouble();
  filterOp.setValueAttr(scaled(filter, alpha, 0.0));
  biasOp.setValueAttr(scaled(bias, alpha, beta));

  OpBuilder builder(op);
  auto clamp = npu::ClampOp::create(
      builder, op.getLoc(), op.getType(), conv.getResult(),
      builder.getF32FloatAttr(0.0f), builder.getF32FloatAttr(1.0f));
  op.getResult().replaceAllUsesWith(clamp.getResult());
  op.erase();
  return true;
}

struct NPUFoldHardSigmoidPass
    : public npu::impl::NPUFoldHardSigmoidBase<NPUFoldHardSigmoidPass> {
  using NPUFoldHardSigmoidBase::NPUFoldHardSigmoidBase;

  void runOnOperation() override {
    SmallVector<npu::HardSigmoidOp> candidates;
    getOperation().walk(
        [&](npu::HardSigmoidOp op) { candidates.push_back(op); });
    for (npu::HardSigmoidOp op : candidates)
      (void)fold(op);
  }
};

} // namespace
