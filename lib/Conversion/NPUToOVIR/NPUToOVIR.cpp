//===- NPUToOVIR.cpp - Lower the npu dialect to ovir ------------*- C++ -*-===//
//
// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// The -O0 lowering (spec Section 13, ADR 0033): every npu op to the ovir ops
// that compute it in OpenVINO's terms, with the precision decided here.
//
// The lowering is a walk, not a dialect conversion. Each function's body is
// rebuilt op by op in program order with a value map; when every op has
// lowered, the function returns the new values and the npu ops are erased.
// An op that cannot lower stops the walk with a diagnostic on that op, and
// the pass fails: there is no partial lowering to inspect, because nothing
// of a failed run is kept. A walk also keeps the order of the new ops the
// order of the old ones, which is what makes the serialized IR's layer order
// follow the model.
//
// Every diagnostic is `op->emitOpError() << "<rule text>"` with a unique first
// literal; scripts/ovir_coverage.py requires each to be in an expected-error
// of a lit test under test/Conversion/NPUToOVIR.
//
// Names. A lowered op keeps the npu op's location, which the importer made a
// NameLoc with the ONNX node name; an op the lowering adds beside it (a bias
// add, a reshaped filter, a limit constant) gets that name with a suffix. The
// serializer writes the names as layer names, so the NPU's per layer profile
// names the ONNX node each layer came from.
//
//===----------------------------------------------------------------------===//

#include "NPU/Conversion/Passes.h"
#include "NPU/Dialect/NPU/IR/NPUOps.h"
#include "NPU/Dialect/NPU/IR/NPUShapeUtils.h"
#include "NPU/Dialect/OVIR/IR/OVIROps.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/TypeSwitch.h"

#include <cmath>
#include <string>

namespace mlir::npu {
#define GEN_PASS_DEF_CONVERTNPUTOOVIR
#include "NPU/Conversion/Passes.h.inc"
} // namespace mlir::npu

using namespace mlir;

namespace {

RankedTensorType tensorType(Value value) {
  return cast<RankedTensorType>(value.getType());
}

/// A location for an op the lowering adds beside the one it lowers: the npu
/// op's name with `/suffix`, so the serialized layer names stay unique and
/// still say which ONNX node they belong to.
Location suffixed(Location loc, StringRef suffix) {
  MLIRContext *context = loc.getContext();
  if (auto name = dyn_cast<NameLoc>(loc))
    return NameLoc::get(
        StringAttr::get(context, name.getName().str() + "/" + suffix.str()),
        name.getChildLoc());
  return NameLoc::get(StringAttr::get(context, suffix), loc);
}

/// The precision decision of -O0, in one place (ADR 0033). `compute` is the
/// float type every imported f32 value becomes; f16 values stay f16, and the
/// integer types of quantized storage are not touched.
struct PrecisionPolicy {
  FloatType compute;

  Type elementType(Type type) const {
    return type.isF32() ? Type(compute) : type;
  }
  RankedTensorType tensor(RankedTensorType type) const {
    return RankedTensorType::get(type.getShape(),
                                 elementType(type.getElementType()));
  }
  /// The type a contraction (Convolution, GroupConvolution, MatMul,
  /// ScaledDotProductAttention) computes in. OpenVINO IR has no way to state
  /// the precision of the sums inside one; this is the single place a later
  /// decision about it would change (P4 part B measures the NPU).
  RankedTensorType contraction(RankedTensorType type) const {
    return tensor(type);
  }
};

class FunctionLowering {
public:
  FunctionLowering(func::FuncOp function, const PrecisionPolicy &policy)
      : function(function), policy(policy), builder(function.getContext()) {}

  LogicalResult run();

private:
  func::FuncOp function;
  const PrecisionPolicy &policy;
  OpBuilder builder;
  IRMapping map;

  Value lowered(Value value) { return map.lookup(value); }

  // Constants.
  Value indexConstant(ArrayRef<int64_t> values, Location loc);
  FailureOr<Value> floatConstant(Operation *anchor, ArrayRef<double> values,
                                 ArrayRef<int64_t> shape, FloatType type,
                                 Location loc);
  Value reshapeTo(Value value, ArrayRef<int64_t> shape, Location loc);

  // One function per npu op, or per group of npu ops that lower alike.
  LogicalResult lowerOp(Operation *op);
  LogicalResult lowerConstant(npu::ConstantOp op);
  LogicalResult lowerConv2D(npu::Conv2DOp op);
  LogicalResult lowerHardSigmoid(npu::HardSigmoidOp op);
  LogicalResult lowerLayerNorm(npu::LayerNormOp op);
  LogicalResult lowerQuantize(npu::QuantizeOp op);
  LogicalResult lowerDequantize(npu::DequantizeOp op);
  LogicalResult lowerActivationQDQ(npu::DequantizeOp op, npu::QuantizeOp q);
  LogicalResult lowerConstantDequantize(npu::DequantizeOp op,
                                        npu::ConstantOp constant);

  template <typename OvirOp, typename NpuOp>
  LogicalResult lowerSameShape(NpuOp op) {
    SmallVector<Value> operands;
    for (Value operand : op->getOperands())
      operands.push_back(lowered(operand));
    auto created =
        OvirOp::create(builder, op.getLoc(),
                       policy.tensor(tensorType(op.getResult())), operands);
    map.map(op.getResult(), created.getResult());
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Constants.
//===----------------------------------------------------------------------===//

Value FunctionLowering::indexConstant(ArrayRef<int64_t> values, Location loc) {
  auto type = RankedTensorType::get({static_cast<int64_t>(values.size())},
                                    builder.getI64Type());
  return ovir::ConstantOp::create(builder, loc, type,
                                  DenseIntElementsAttr::get(type, values));
}

/// A float constant of `type` holding `values` rounded to it once, to nearest
/// with ties to even. A value that overflows the type is refused: an
/// infinity in place of a weight is a silent wrong answer (law 1).
FailureOr<Value> FunctionLowering::floatConstant(Operation *anchor,
                                                 ArrayRef<double> values,
                                                 ArrayRef<int64_t> shape,
                                                 FloatType type, Location loc) {
  SmallVector<APFloat> rounded;
  rounded.reserve(values.size());
  for (double value : values) {
    APFloat element(value);
    bool losesInfo = false;
    element.convert(type.getFloatSemantics(), APFloat::rmNearestTiesToEven,
                    &losesInfo);
    if (element.isInfinity() && std::isfinite(value))
      return anchor->emitOpError()
             << "needs a constant that overflows " << type
             << " when rounded to the compute type (ADR 0033), but a value "
                "is "
             << value;
    rounded.push_back(element);
  }
  auto tensor = RankedTensorType::get(shape, type);
  return Value(ovir::ConstantOp::create(
      builder, loc, tensor, DenseElementsAttr::get(tensor, rounded)));
}

/// `value` with new extents. A constant is reshaped in place (the bytes do not
/// move, so this is a new type on the same data); anything else gets an
/// ovir.Reshape, which OpenVINO's compiler folds when it can.
Value FunctionLowering::reshapeTo(Value value, ArrayRef<int64_t> shape,
                                  Location loc) {
  auto type = RankedTensorType::get(shape, tensorType(value).getElementType());
  if (auto constant = value.getDefiningOp<ovir::ConstantOp>()) {
    auto dense = cast<DenseElementsAttr>(constant.getValue());
    return ovir::ConstantOp::create(builder, loc, type, dense.reshape(type));
  }
  Value target = indexConstant(shape, suffixed(loc, "shape"));
  return ovir::ReshapeOp::create(builder, loc, type, value, target,
                                 builder.getBoolAttr(false));
}

LogicalResult FunctionLowering::lowerConstant(npu::ConstantOp op) {
  auto dense = cast<DenseElementsAttr>(op.getValue());
  RankedTensorType type = policy.tensor(tensorType(op.getResult()));
  if (type == dense.getType()) {
    map.map(op.getResult(),
            ovir::ConstantOp::create(builder, op.getLoc(), type, dense));
    return success();
  }
  // An f32 weight rounded to the compute type: the precision decision of
  // -O0, made here once and visible in the IR as the constant's type.
  auto compute = cast<FloatType>(type.getElementType());
  SmallVector<double> values;
  values.reserve(dense.getNumElements());
  for (const APFloat &value : dense.getValues<APFloat>())
    values.push_back(value.convertToDouble());
  FailureOr<Value> rounded =
      floatConstant(op, values, type.getShape(), compute, op.getLoc());
  if (failed(rounded))
    return failure();
  map.map(op.getResult(), *rounded);
  return success();
}

//===----------------------------------------------------------------------===//
// Ops with attributes.
//===----------------------------------------------------------------------===//

LogicalResult FunctionLowering::lowerConv2D(npu::Conv2DOp op) {
  Location loc = op.getLoc();
  Value input = lowered(op.getInput());
  Value filter = lowered(op.getFilter());
  RankedTensorType filterType = tensorType(filter);
  RankedTensorType result = policy.contraction(tensorType(op.getResult()));
  ArrayRef<int64_t> pads = op.getPads();
  // ONNX pads are top, left, bottom, right; OpenVINO's are the begins of
  // each spatial axis, then the ends.
  SmallVector<int64_t> padsBegin = {pads[0], pads[1]};
  SmallVector<int64_t> padsEnd = {pads[2], pads[3]};
  Value output;
  if (op.getGroup() == 1) {
    output = ovir::ConvolutionOp::create(builder, loc, result, input, filter,
                                         op.getStrides(), padsBegin, padsEnd,
                                         op.getDilations(), "explicit");
  } else {
    // [C_OUT, C_IN / G, kH, kW] to [G, C_OUT / G, C_IN / G, kH, kW]: the
    // same elements in the same order.
    const int64_t groups = op.getGroup();
    ArrayRef<int64_t> f = filterType.getShape();
    Value grouped = reshapeTo(filter, {groups, f[0] / groups, f[1], f[2], f[3]},
                              suffixed(loc, "filter"));
    output = ovir::GroupConvolutionOp::create(
        builder, loc, result, input, grouped, op.getStrides(), padsBegin,
        padsEnd, op.getDilations(), "explicit");
  }
  if (Value bias = op.getBias()) {
    // OpenVINO's convolutions have no bias input: an Add of the bias shaped
    // [1, C, 1, 1], which broadcasts over the batch and the spatial axes.
    const int64_t channels = filterType.getDimSize(0);
    Value shaped =
        reshapeTo(lowered(bias), {1, channels, 1, 1}, suffixed(loc, "bias"));
    output = ovir::AddOp::create(builder, suffixed(loc, "add_bias"), result,
                                 output, shaped, "numpy");
  }
  map.map(op.getResult(), output);
  return success();
}

LogicalResult FunctionLowering::lowerHardSigmoid(npu::HardSigmoidOp op) {
  // HSigmoid is min(max(x + 3, 0), 6) / 6, which is the hard sigmoid with
  // alpha = 1/6 and beta = 1/2 and no other. Those are the census's values;
  // any other pair is refused rather than lowered through an op no suite
  // model needs.
  const float sixth = static_cast<float>(1.0 / 6.0);
  if (op.getAlpha().convertToFloat() != sixth ||
      op.getBeta().convertToFloat() != 0.5f)
    return op.emitOpError()
           << "lowers to OpenVINO's HSigmoid, which is the hard sigmoid with "
              "alpha = 1/6 and beta = 0.5 only, but alpha is "
           << op.getAlphaAttr() << " and beta is " << op.getBetaAttr();
  return lowerSameShape<ovir::HSigmoidOp>(op);
}

LogicalResult FunctionLowering::lowerLayerNorm(npu::LayerNormOp op) {
  // OpenVINO has no LayerNormalization op: MVN over the last axis with the
  // epsilon inside the square root, then the scale and the bias.
  Location loc = op.getLoc();
  RankedTensorType type = policy.tensor(tensorType(op.getResult()));
  Value axes = indexConstant({-1}, suffixed(loc, "axes"));
  Value normalized = ovir::MVNOp::create(
      builder, suffixed(loc, "mvn"), type, lowered(op.getInput()), axes,
      /*normalize_variance=*/true, op.getEpsilon(), "inside_sqrt");
  Value scaled =
      ovir::MultiplyOp::create(builder, suffixed(loc, "scale"), type,
                               normalized, lowered(op.getScale()), "numpy");
  Value biased = ovir::AddOp::create(builder, loc, type, scaled,
                                     lowered(op.getBias()), "numpy");
  map.map(op.getResult(), biased);
  return success();
}

//===----------------------------------------------------------------------===//
// Quantization (ADR 0024).
//===----------------------------------------------------------------------===//

/// The parameters of a quantize or a dequantize, compared as a whole.
bool sameParameters(npu::QuantizeOp q, npu::DequantizeOp d) {
  return q.getScales() == d.getScales() &&
         q.getZeroPoints() == d.getZeroPoints() && q.getAxis() == d.getAxis();
}

/// The shape a per tensor (rank 0) or per channel (the channel extent at
/// `axis`, 1 elsewhere) parameter tensor has against a value of `rank`.
SmallVector<int64_t> parameterShape(std::optional<int64_t> axis, int64_t rank,
                                    int64_t channels) {
  if (!axis)
    return {};
  SmallVector<int64_t> shape(rank, 1);
  shape[*axis] = channels;
  return shape;
}

LogicalResult FunctionLowering::lowerQuantize(npu::QuantizeOp op) {
  // A quantize has no OpenVINO form of its own: it lowers with the
  // dequantize that reads it, as one FakeQuantize. Every use must be such a
  // dequantize, with the same parameters, or the integer tensor would have
  // to exist in the IR, and FakeQuantize has none.
  for (Operation *user : op->getUsers()) {
    auto dequantize = dyn_cast<npu::DequantizeOp>(user);
    if (!dequantize || !sameParameters(op, dequantize))
      return op.emitOpError()
             << "has no FakeQuantize form unless every use is an "
                "npu.dequantize with the same scales, zero points and axis "
                "(ADR 0024), but it is used by "
             << user->getName();
  }
  return success();
}

LogicalResult FunctionLowering::lowerActivationQDQ(npu::DequantizeOp op,
                                                   npu::QuantizeOp q) {
  Location loc = op.getLoc();
  RankedTensorType type = policy.tensor(tensorType(op.getResult()));
  auto compute = cast<FloatType>(type.getElementType());
  Type storage = tensorType(q.getResult()).getElementType();
  auto [qmin, qmax] = *npu::storageRange(storage);
  std::optional<int64_t> axis = op.getAxis();
  const int64_t channels = axis ? type.getDimSize(*axis) : 1;
  SmallVector<double> low, high;
  for (int64_t c = 0; c < channels; ++c) {
    const double scale = op.getScales()[c];
    const double zero = static_cast<double>(op.getZeroPoints()[c]);
    low.push_back(scale * (static_cast<double>(qmin) - zero));
    high.push_back(scale * (static_cast<double>(qmax) - zero));
  }
  SmallVector<int64_t> shape = parameterShape(axis, type.getRank(), channels);
  FailureOr<Value> il =
      floatConstant(op, low, shape, compute, suffixed(loc, "low"));
  FailureOr<Value> ih =
      floatConstant(op, high, shape, compute, suffixed(loc, "high"));
  if (failed(il) || failed(ih))
    return failure();
  // Input and output limits are the same tensors: quantize then dequantize
  // with one set of parameters is the identity on the grid.
  Value fq = ovir::FakeQuantizeOp::create(
      builder, loc, type, lowered(q.getInput()), *il, *ih, *il, *ih,
      static_cast<uint64_t>(qmax - qmin + 1), "numpy");
  map.map(op.getResult(), fq);
  return success();
}

LogicalResult
FunctionLowering::lowerConstantDequantize(npu::DequantizeOp op,
                                          npu::ConstantOp constant) {
  Location loc = op.getLoc();
  RankedTensorType type = policy.tensor(tensorType(op.getResult()));
  auto compute = cast<FloatType>(type.getElementType());
  std::optional<int64_t> axis = op.getAxis();
  const int64_t channels = axis ? type.getDimSize(*axis) : 1;
  ArrayRef<float> scales = op.getScales();
  ArrayRef<int64_t> zeros = op.getZeroPoints();
  SmallVector<int64_t> shape = parameterShape(axis, type.getRank(), channels);

  if (tensorType(constant.getResult()).getElementType().isSignlessInteger(32)) {
    // An i32 bias. Converting it to f16 first could overflow (a bias of
    // 70000 steps is ordinary), so it folds into one float constant,
    // (q - z) * s computed in double and rounded to the compute type once:
    // the folded form ADR 0024 allows.
    auto dense = cast<DenseElementsAttr>(constant.getValue());
    SmallVector<double> values;
    ArrayRef<int64_t> dims = type.getShape();
    int64_t inner = 1;
    if (axis)
      for (int64_t d = *axis + 1; d < type.getRank(); ++d)
        inner *= dims[d];
    int64_t index = 0;
    for (const APInt &q : dense.getValues<APInt>()) {
      const int64_t c = axis ? (index / inner) % channels : 0;
      values.push_back((static_cast<double>(q.getSExtValue()) -
                        static_cast<double>(zeros[c])) *
                       static_cast<double>(scales[c]));
      ++index;
    }
    FailureOr<Value> folded =
        floatConstant(op, values, type.getShape(), compute, loc);
    if (failed(folded))
      return failure();
    map.map(op.getResult(), *folded);
    return success();
  }

  // Weights: the 8 bit constant, Convert to the compute type, Subtract the
  // zero point when one is not 0, Multiply by the scale.
  Value value = ovir::ConvertOp::create(builder, suffixed(loc, "convert"), type,
                                        lowered(constant.getResult()),
                                        TypeAttr::get(compute));
  if (llvm::any_of(zeros, [](int64_t z) { return z != 0; })) {
    SmallVector<double> z(zeros.begin(), zeros.end());
    FailureOr<Value> zc =
        floatConstant(op, z, shape, compute, suffixed(loc, "zero_point"));
    if (failed(zc))
      return failure();
    value = ovir::SubtractOp::create(builder, suffixed(loc, "subtract"), type,
                                     value, *zc, "numpy");
  }
  SmallVector<double> s(scales.begin(), scales.end());
  FailureOr<Value> sc =
      floatConstant(op, s, shape, compute, suffixed(loc, "scale"));
  if (failed(sc))
    return failure();
  value = ovir::MultiplyOp::create(builder, loc, type, value, *sc, "numpy");
  map.map(op.getResult(), value);
  return success();
}

LogicalResult FunctionLowering::lowerDequantize(npu::DequantizeOp op) {
  Operation *producer = op.getInput().getDefiningOp();
  if (auto q = dyn_cast_or_null<npu::QuantizeOp>(producer))
    return lowerActivationQDQ(op, q);
  if (auto constant = dyn_cast_or_null<npu::ConstantOp>(producer))
    return lowerConstantDequantize(op, constant);
  return op.emitOpError()
         << "lowers only when its input is an npu.quantize (an activation, to "
            "FakeQuantize) or an npu.constant (weights or a bias), as ADR "
            "0024 maps them, but its input is "
         << (producer ? producer->getName().getStringRef().str()
                      : std::string("a function argument"));
}

//===----------------------------------------------------------------------===//
// The dispatch.
//===----------------------------------------------------------------------===//

LogicalResult FunctionLowering::lowerOp(Operation *op) {
  Location loc = op->getLoc();
  auto result = [&](Value v) { return policy.tensor(tensorType(v)); };
  return llvm::TypeSwitch<Operation *, LogicalResult>(op)
      .Case([&](npu::ConstantOp o) { return lowerConstant(o); })
      .Case([&](npu::AddOp o) {
        map.map(o.getResult(),
                ovir::AddOp::create(builder, loc, result(o.getResult()),
                                    lowered(o.getLhs()), lowered(o.getRhs()),
                                    "numpy"));
        return success();
      })
      .Case([&](npu::MulOp o) {
        map.map(o.getResult(),
                ovir::MultiplyOp::create(builder, loc, result(o.getResult()),
                                         lowered(o.getLhs()),
                                         lowered(o.getRhs()), "numpy"));
        return success();
      })
      .Case([&](npu::ReluOp o) { return lowerSameShape<ovir::ReluOp>(o); })
      .Case(
          [&](npu::SigmoidOp o) { return lowerSameShape<ovir::SigmoidOp>(o); })
      .Case(
          [&](npu::HardSwishOp o) { return lowerSameShape<ovir::HSwishOp>(o); })
      .Case([&](npu::HardSigmoidOp o) { return lowerHardSigmoid(o); })
      .Case([&](npu::GeluOp o) {
        map.map(o.getResult(),
                ovir::GeluOp::create(builder, loc, result(o.getResult()),
                                     lowered(o.getInput()), "ERF"));
        return success();
      })
      .Case([&](npu::ClampOp o) {
        // f32 to f64 is exact.
        map.map(o.getResult(),
                ovir::ClampOp::create(
                    builder, loc, result(o.getResult()), lowered(o.getInput()),
                    builder.getF64FloatAttr(o.getMin().convertToDouble()),
                    builder.getF64FloatAttr(o.getMax().convertToDouble())));
        return success();
      })
      .Case([&](npu::Conv2DOp o) { return lowerConv2D(o); })
      .Case([&](npu::MaxPool2DOp o) {
        ArrayRef<int64_t> pads = o.getPads();
        map.map(o.getResult(),
                ovir::MaxPoolOp::create(builder, loc, result(o.getResult()),
                                        lowered(o.getInput()), o.getStrides(),
                                        ArrayRef<int64_t>{pads[0], pads[1]},
                                        ArrayRef<int64_t>{pads[2], pads[3]},
                                        o.getKernel(), "floor", "explicit"));
        return success();
      })
      .Case([&](npu::AvgPool2DOp o) {
        ArrayRef<int64_t> pads = o.getPads();
        map.map(o.getResult(),
                ovir::AvgPoolOp::create(
                    builder, loc, result(o.getResult()), lowered(o.getInput()),
                    o.getStrides(), ArrayRef<int64_t>{pads[0], pads[1]},
                    ArrayRef<int64_t>{pads[2], pads[3]}, o.getKernel(),
                    /*exclude_pad=*/true, "floor", "explicit"));
        return success();
      })
      .Case([&](npu::MatMulOp o) {
        map.map(o.getResult(),
                ovir::MatMulOp::create(
                    builder, loc, policy.contraction(tensorType(o.getResult())),
                    lowered(o.getLhs()), lowered(o.getRhs()), false, false));
        return success();
      })
      .Case([&](npu::BatchNormOp o) {
        map.map(o.getResult(),
                ovir::BatchNormInferenceOp::create(
                    builder, loc, result(o.getResult()), lowered(o.getInput()),
                    lowered(o.getGamma()), lowered(o.getBeta()),
                    lowered(o.getMean()), lowered(o.getVariance()),
                    builder.getF64FloatAttr(o.getEpsilon().convertToDouble())));
        return success();
      })
      .Case([&](npu::LayerNormOp o) { return lowerLayerNorm(o); })
      .Case([&](npu::ScaledDotProductAttentionOp o) {
        map.map(o.getResult(),
                ovir::ScaledDotProductAttentionOp::create(
                    builder, loc, policy.contraction(tensorType(o.getResult())),
                    lowered(o.getQuery()), lowered(o.getKey()),
                    lowered(o.getValue()), /*causal=*/false));
        return success();
      })
      .Case([&](npu::ReshapeOp o) {
        RankedTensorType type = result(o.getResult());
        Value shape = indexConstant(type.getShape(), suffixed(loc, "shape"));
        map.map(o.getResult(),
                ovir::ReshapeOp::create(builder, loc, type,
                                        lowered(o.getInput()), shape,
                                        /*special_zero=*/false));
        return success();
      })
      .Case([&](npu::TransposeOp o) {
        Value order = indexConstant(o.getPermutation(), suffixed(loc, "order"));
        map.map(o.getResult(),
                ovir::TransposeOp::create(builder, loc, result(o.getResult()),
                                          lowered(o.getInput()), order));
        return success();
      })
      .Case([&](npu::ConcatOp o) {
        SmallVector<Value> inputs;
        for (Value input : o.getInputs())
          inputs.push_back(lowered(input));
        map.map(o.getResult(), ovir::ConcatOp::create(
                                   builder, loc, result(o.getResult()), inputs,
                                   static_cast<int64_t>(o.getAxis())));
        return success();
      })
      .Case([&](npu::SliceOp o) {
        SmallVector<int64_t> stop, step;
        for (auto [offset, size] :
             llvm::zip_equal(o.getOffsets(), o.getSizes()))
          stop.push_back(offset + size);
        step.assign(stop.size(), 1);
        Value startC = indexConstant(o.getOffsets(), suffixed(loc, "start"));
        Value stopC = indexConstant(stop, suffixed(loc, "stop"));
        Value stepC = indexConstant(step, suffixed(loc, "step"));
        map.map(o.getResult(),
                ovir::SliceOp::create(builder, loc, result(o.getResult()),
                                      lowered(o.getInput()), startC, stopC,
                                      stepC));
        return success();
      })
      .Case([&](npu::QuantizeOp o) { return lowerQuantize(o); })
      .Case([&](npu::DequantizeOp o) { return lowerDequantize(o); })
      .Default([&](Operation *other) {
        return other->emitOpError()
               << "is not an npu operation, and the lowering to ovir lowers "
                  "the npu dialect only";
      });
}

LogicalResult FunctionLowering::run() {
  if (function.isExternal())
    return success();
  Block &entry = function.getBody().front();
  // The ops to lower, taken before the lowering adds any.
  SmallVector<Operation *> original;
  for (Operation &op : entry.without_terminator())
    original.push_back(&op);
  builder.setInsertionPointToStart(&entry);

  // The entry: each argument converted to the compute type where the policy
  // changes its type. The signature stays the imported one.
  for (BlockArgument argument : entry.getArguments()) {
    auto type = dyn_cast<RankedTensorType>(argument.getType());
    if (!type) {
      map.map(argument, argument);
      continue;
    }
    RankedTensorType computed = policy.tensor(type);
    if (computed == type) {
      map.map(argument, argument);
      continue;
    }
    Location loc = NameLoc::get(builder.getStringAttr(
        "input" + std::to_string(argument.getArgNumber()) + "/to_" +
        (computed.getElementType().isF16() ? "f16" : "f32")));
    map.map(argument,
            ovir::ConvertOp::create(builder, loc, computed, argument,
                                    TypeAttr::get(computed.getElementType())));
  }

  for (Operation *op : original) {
    builder.setInsertionPoint(op);
    if (failed(lowerOp(op)))
      return failure();
  }

  // The exit: each result converted back to the type the signature declares.
  // func.func's verifier guarantees the terminator is a func.return.
  auto terminator = cast<func::ReturnOp>(entry.getTerminator());
  builder.setInsertionPoint(terminator);
  SmallVector<Value> results;
  for (auto [index, operand] : llvm::enumerate(terminator.getOperands())) {
    Value value = map.lookupOrDefault(operand);
    Type declared = function.getResultTypes()[index];
    if (value.getType() != declared) {
      auto type = cast<RankedTensorType>(declared);
      Location loc = NameLoc::get(builder.getStringAttr(
          "output" + std::to_string(index) + "/to_" +
          (type.getElementType().isF32() ? "f32" : "f16")));
      value = ovir::ConvertOp::create(builder, loc, type, value,
                                      TypeAttr::get(type.getElementType()));
    }
    results.push_back(value);
  }
  terminator->setOperands(results);

  // Every npu op is now unused or used only by other npu ops: erase them
  // last to first, then any constant the lowering replaced (a reshaped
  // filter leaves the original one behind).
  for (Operation *op : llvm::reverse(original))
    op->erase();
  SmallVector<Operation *> dead;
  for (Operation &op : entry.without_terminator())
    if (isa<ovir::ConstantOp>(op) && op.use_empty())
      dead.push_back(&op);
  for (Operation *op : dead)
    op->erase();
  return success();
}

struct ConvertNPUToOVIRPass
    : public npu::impl::ConvertNPUToOVIRBase<ConvertNPUToOVIRPass> {
  using ConvertNPUToOVIRBase::ConvertNPUToOVIRBase;

  void runOnOperation() override {
    ModuleOp module = getOperation();
    PrecisionPolicy policy;
    if (computePrecision == "f16")
      policy.compute = Float16Type::get(&getContext());
    else if (computePrecision == "f32")
      policy.compute = Float32Type::get(&getContext());
    else {
      module->emitOpError()
          << "cannot be lowered with compute-precision=" << computePrecision
          << "; it must be f16 or f32";
      return signalPassFailure();
    }
    for (auto function : module.getOps<func::FuncOp>()) {
      FunctionLowering lowering(function, policy);
      if (failed(lowering.run()))
        return signalPassFailure();
    }
  }
};

} // namespace
