//===- NPUOps.cpp - npu dialect operations ----------------------*- C++ -*-===//
//
// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// The verifiers, the custom assembly and the folders of the npu dialect.
//
// Every diagnostic here is written `emitOpError() << "<rule text>" << ...`,
// and the rule text, the first string literal, is unique in this file.
// scripts/dialect_coverage.py reads those literals as the list of verifier
// rules and fails unless each one appears in an expected-error of a lit test
// under test/Dialect/NPU. Keep the form when adding a rule: a diagnostic
// written another way is one the coverage check cannot see, and the check
// refuses the other forms for that reason.
//
// The message rule, carried over from v2: name what is wrong and quote the
// numbers. MLIR prefixes the op name, so every message reads as
// "'npu.<op>' op <rule>, but <what was found>".
//
//===----------------------------------------------------------------------===//

#include "NPU/Dialect/NPU/IR/NPUOps.h"
#include "NPU/Dialect/NPU/IR/NPUShapeUtils.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/OpImplementation.h"
#include "llvm/ADT/STLExtras.h"

#include <cassert>
#include <cmath>
#include <string>

using namespace mlir;
using namespace mlir::npu;

#define GET_OP_CLASSES
#include "NPU/Dialect/NPU/IR/NPUOps.cpp.inc"

//===----------------------------------------------------------------------===//
// Shared rules.
//
// A rule that several ops share is written once, here, so it has one message
// and one lit test, whichever op it is exercised through.
//===----------------------------------------------------------------------===//

namespace {

RankedTensorType tensorType(Value value) {
  return cast<RankedTensorType>(value.getType());
}

/// One element type across the named values. The ODS constraints have already
/// checked that each one is an allowed type; this checks that they agree,
/// which no constraint can say.
LogicalResult
verifySameElementType(Operation *op,
                      ArrayRef<std::pair<StringRef, Value>> namedValues) {
  if (namedValues.empty())
    return success();
  auto [firstName, firstValue] = namedValues.front();
  Type expected = tensorType(firstValue).getElementType();
  for (auto [name, value] : namedValues.drop_front()) {
    Type actual = tensorType(value).getElementType();
    if (actual != expected)
      return op->emitOpError()
             << "expects its operands and result to share one element type, "
                "but "
             << firstName << " is " << expected << " and " << name << " is "
             << actual;
  }
  return success();
}

/// The result shape, against the one derived from the operands.
LogicalResult verifyResultShape(Operation *op, ArrayRef<int64_t> expected) {
  RankedTensorType result = tensorType(op->getResult(0));
  if (result.getShape() == expected)
    return success();
  return op->emitOpError() << "expects the result shape derived from the "
                              "operands, "
                           << formatShape(expected) << ", but the result is "
                           << result;
}

/// A unary elementwise op: the result type is the input type, element type
/// and shape both.
LogicalResult verifyUnaryElementwise(Operation *op) {
  Type input = op->getOperand(0).getType();
  Type result = op->getResult(0).getType();
  if (input == result)
    return success();
  return op->emitOpError() << "is elementwise, so expects the result type to "
                              "equal the input type, but the input is "
                           << input << " and the result is " << result;
}

/// A binary op with numpy broadcasting.
LogicalResult verifyBroadcastBinary(Operation *op, Value lhs, Value rhs) {
  if (failed(verifySameElementType(
          op, {{"lhs", lhs}, {"rhs", rhs}, {"result", op->getResult(0)}})))
    return failure();
  std::optional<SmallVector<int64_t>> shape =
      broadcastShapes(tensorType(lhs).getShape(), tensorType(rhs).getShape());
  if (!shape)
    return op->emitOpError()
           << "expects operand shapes that broadcast under numpy rules, but "
              "the lhs is "
           << formatShape(tensorType(lhs).getShape()) << " and the rhs is "
           << formatShape(tensorType(rhs).getShape());
  return verifyResultShape(op, *shape);
}

/// A rank requirement on one named operand.
LogicalResult verifyRank(Operation *op, StringRef name, Value value,
                         int64_t rank) {
  RankedTensorType type = tensorType(value);
  if (type.getRank() == rank)
    return success();
  return op->emitOpError() << "has an operand of the wrong rank: expects the "
                           << name << " to have rank " << rank << ", but it is "
                           << type;
}

/// The attribute arities of a two dimensional window: one kernel extent,
/// stride and dilation per spatial axis, two pads per axis.
LogicalResult verifyWindowArity(Operation *op, ArrayRef<int64_t> kernel,
                                ArrayRef<int64_t> strides,
                                ArrayRef<int64_t> dilations,
                                ArrayRef<int64_t> pads) {
  if (kernel.size() == 2 && strides.size() == 2 && dilations.size() == 2 &&
      pads.size() == 4)
    return success();
  return op->emitOpError()
         << "expects a two dimensional window: 2 kernel extents, 2 strides, "
            "2 dilations and 4 pads (top, left, bottom, right), but got "
         << kernel.size() << ", " << strides.size() << ", " << dilations.size()
         << " and " << pads.size();
}

/// Turns a window arithmetic failure into a diagnostic that names the axis and
/// quotes the numbers. One rule per kind of failure.
LogicalResult emitWindowError(Operation *op, const WindowedShapeResult &shape) {
  const StringRef axis = shape.failedAxis == 0 ? "height" : "width";
  const WindowParams &p = shape.failedParams;
  switch (shape.error) {
  case WindowError::None:
    return success();
  case WindowError::NonPositiveStride:
    return op->emitOpError() << "expects strides of at least 1, but the "
                                "stride on the "
                             << axis << " axis is " << p.stride;
  case WindowError::NonPositiveDilation:
    return op->emitOpError() << "expects dilations of at least 1, but the "
                                "dilation on the "
                             << axis << " axis is " << p.dilation;
  case WindowError::NonPositiveKernel:
    return op->emitOpError() << "expects kernel extents of at least 1, but "
                                "the kernel on the "
                             << axis << " axis is " << p.kernelExtent;
  case WindowError::NegativePad:
    return op->emitOpError()
           << "expects pads of at least 0, but the pads on "
              "the "
           << axis << " axis are " << p.padBegin << " and " << p.padEnd;
  case WindowError::PadNotSmallerThanKernel:
    return op->emitOpError()
           << "expects each pad to be smaller than the kernel extent, so that "
              "no window lies wholly in the padding, but on the "
           << axis << " axis the kernel is " << p.kernelExtent
           << " and the pads are " << p.padBegin << " and " << p.padEnd;
  case WindowError::ImpossibleExtent:
    return op->emitOpError()
           << "expects the window to fit the padded input at least once, but "
              "on the "
           << axis << " axis input " << p.inputExtent << " with pads "
           << p.padBegin << " and " << p.padEnd << ", kernel " << p.kernelExtent
           << ", dilation " << p.dilation << " and stride " << p.stride
           << " gives an output extent of " << shape.failedExtent;
  }
  llvm_unreachable("unhandled WindowError");
}

/// The window part of a windowed op: arities, per axis values, and the
/// spatial output extents, which go into `extents`.
LogicalResult verifyWindow(Operation *op, RankedTensorType input,
                           ArrayRef<int64_t> kernel, ArrayRef<int64_t> strides,
                           ArrayRef<int64_t> dilations, ArrayRef<int64_t> pads,
                           SmallVectorImpl<int64_t> &extents) {
  if (failed(verifyWindowArity(op, kernel, strides, dilations, pads)))
    return failure();
  WindowedShapeResult shape = computeWindowedShape(
      input.getShape().drop_front(2), kernel, strides, dilations, pads);
  if (!shape.ok())
    return emitWindowError(op, shape);
  extents.assign(shape.extents.begin(), shape.extents.end());
  return success();
}

/// The epsilon of a normalization: finite and not negative.
LogicalResult verifyEpsilon(Operation *op, FloatAttr epsilon) {
  const float value = epsilon.getValue().convertToFloat();
  if (std::isfinite(value) && value >= 0.0f)
    return success();
  return op->emitOpError()
         << "expects a finite epsilon of at least 0, but epsilon is "
         << epsilon;
}

} // namespace

//===----------------------------------------------------------------------===//
// npu.constant
//===----------------------------------------------------------------------===//

ParseResult ConstantOp::parse(OpAsmParser &parser, OperationState &result) {
  // `npu.constant {attrs} dense<...> : tensor<...>`: the elements attribute
  // carries its type, which is the result type.
  ElementsAttr value;
  if (parser.parseOptionalAttrDict(result.attributes) ||
      parser.parseAttribute(value))
    return failure();
  result.getOrAddProperties<Properties>().value = value;
  result.addTypes(value.getType());
  return success();
}

void ConstantOp::print(OpAsmPrinter &printer) {
  printer.printOptionalAttrDict((*this)->getAttrs(), {"value"});
  printer << ' ';
  printer.printAttribute(getValue());
}

LogicalResult ConstantOp::verify() {
  if (getValue().getType() != getResult().getType())
    return emitOpError()
           << "expects the value's type to be the result type, but the value "
              "is "
           << getValue().getType() << " and the result is "
           << getResult().getType();
  return success();
}

OpFoldResult ConstantOp::fold(FoldAdaptor) { return getValue(); }

//===----------------------------------------------------------------------===//
// Elementwise ops.
//===----------------------------------------------------------------------===//

LogicalResult AddOp::verify() {
  return verifyBroadcastBinary(getOperation(), getLhs(), getRhs());
}

LogicalResult MulOp::verify() {
  return verifyBroadcastBinary(getOperation(), getLhs(), getRhs());
}

LogicalResult ReluOp::verify() { return verifyUnaryElementwise(*this); }

LogicalResult SigmoidOp::verify() { return verifyUnaryElementwise(*this); }

LogicalResult HardSwishOp::verify() { return verifyUnaryElementwise(*this); }

LogicalResult GeluOp::verify() { return verifyUnaryElementwise(*this); }

LogicalResult ClampOp::verify() {
  // Bounds are quoted as attributes, not as C++ floats: an attribute prints an
  // infinity or a NaN as its bit pattern on every platform, where a float
  // prints differently under MSVC and glibc.
  const float min = getMin().convertToFloat();
  const float max = getMax().convertToFloat();
  if (!std::isfinite(min) || !std::isfinite(max))
    return emitOpError() << "expects finite clamp bounds, but min is "
                         << getMinAttr() << " and max is " << getMaxAttr();
  if (min > max)
    return emitOpError() << "expects min to be no greater than max, but min "
                            "is "
                         << getMinAttr() << " and max is " << getMaxAttr();
  return verifyUnaryElementwise(*this);
}

LogicalResult HardSigmoidOp::verify() {
  const float alpha = getAlpha().convertToFloat();
  const float beta = getBeta().convertToFloat();
  if (!std::isfinite(alpha) || !std::isfinite(beta))
    return emitOpError() << "expects finite alpha and beta, but alpha is "
                         << getAlphaAttr() << " and beta is " << getBetaAttr();
  return verifyUnaryElementwise(*this);
}

//===----------------------------------------------------------------------===//
// Windowed ops.
//===----------------------------------------------------------------------===//

LogicalResult Conv2DOp::verify() {
  SmallVector<std::pair<StringRef, Value>> named = {{"input", getInput()},
                                                    {"filter", getFilter()}};
  if (getBias())
    named.push_back({"bias", getBias()});
  named.push_back({"result", getResult()});
  if (failed(verifySameElementType(*this, named)) ||
      failed(verifyRank(*this, "input", getInput(), 4)) ||
      failed(verifyRank(*this, "filter", getFilter(), 4)))
    return failure();

  RankedTensorType input = tensorType(getInput());
  RankedTensorType filter = tensorType(getFilter());
  const int64_t group = getGroup();
  const int64_t inputChannels = input.getDimSize(1);
  const int64_t outputChannels = filter.getDimSize(0);

  if (group < 1)
    return emitOpError() << "expects a group count of at least 1, but group "
                            "is "
                         << group;
  if (inputChannels % group != 0)
    return emitOpError() << "expects the group count to divide the input "
                            "channels, but group is "
                         << group << " and the input has " << inputChannels
                         << " channels";
  if (outputChannels % group != 0)
    return emitOpError() << "expects the group count to divide the output "
                            "channels, but group is "
                         << group << " and the filter has " << outputChannels
                         << " output channels";
  if (filter.getDimSize(1) != inputChannels / group)
    return emitOpError() << "expects the filter's second dimension to be the "
                            "input channels divided by group, "
                         << inputChannels << " / " << group << " = "
                         << inputChannels / group << ", but it is "
                         << filter.getDimSize(1);

  if (getBias()) {
    RankedTensorType bias = tensorType(getBias());
    if (bias.getRank() != 1 || bias.getDimSize(0) != outputChannels)
      return emitOpError() << "expects the bias to be rank 1 with one element "
                              "per output channel, "
                           << outputChannels << ", but it is " << bias;
  }

  SmallVector<int64_t> extents;
  if (failed(verifyWindow(*this, input, filter.getShape().drop_front(2),
                          getStrides(), getDilations(), getPads(), extents)))
    return failure();
  return verifyResultShape(
      *this, {input.getDimSize(0), outputChannels, extents[0], extents[1]});
}

namespace {

template <typename PoolOp> LogicalResult verifyPool(PoolOp op) {
  if (failed(verifySameElementType(
          op, {{"input", op.getInput()}, {"result", op.getResult()}})) ||
      failed(verifyRank(op, "input", op.getInput(), 4)))
    return failure();
  RankedTensorType input = tensorType(op.getInput());
  SmallVector<int64_t> extents;
  // Pools have no dilation attribute: unit dilation on both axes.
  const int64_t unitDilations[] = {1, 1};
  if (failed(verifyWindow(op, input, op.getKernel(), op.getStrides(),
                          unitDilations, op.getPads(), extents)))
    return failure();
  return verifyResultShape(
      op, {input.getDimSize(0), input.getDimSize(1), extents[0], extents[1]});
}

} // namespace

LogicalResult MaxPool2DOp::verify() { return verifyPool(*this); }

LogicalResult AvgPool2DOp::verify() { return verifyPool(*this); }

//===----------------------------------------------------------------------===//
// Contractions and normalizations.
//===----------------------------------------------------------------------===//

LogicalResult MatMulOp::verify() {
  if (failed(verifySameElementType(
          *this,
          {{"lhs", getLhs()}, {"rhs", getRhs()}, {"result", getResult()}})))
    return failure();
  ArrayRef<int64_t> lhs = tensorType(getLhs()).getShape();
  ArrayRef<int64_t> rhs = tensorType(getRhs()).getShape();
  MatMulShapeResult shape = computeMatMulShape(lhs, rhs);
  switch (shape.error) {
  case MatMulError::None:
    break;
  case MatMulError::RankBelowTwo:
    return emitOpError() << "expects both operands to have rank 2 or more "
                            "(ONNX MatMul without rank 1 promotion), but the "
                            "lhs is "
                         << formatShape(lhs) << " and the rhs is "
                         << formatShape(rhs);
  case MatMulError::ContractionMismatch:
    return emitOpError() << "expects the contracted extents, the lhs's last "
                            "and the rhs's second to last, to agree, but they "
                            "are "
                         << lhs.back() << " and " << rhs[rhs.size() - 2];
  case MatMulError::BatchNotBroadcastable:
    return emitOpError() << "expects the batch dimensions, all but the last "
                            "two, to broadcast under numpy rules, but the lhs "
                            "is "
                         << formatShape(lhs) << " and the rhs is "
                         << formatShape(rhs);
  }
  return verifyResultShape(*this, shape.shape);
}

LogicalResult BatchNormOp::verify() {
  if (failed(verifySameElementType(*this, {{"input", getInput()},
                                           {"gamma", getGamma()},
                                           {"beta", getBeta()},
                                           {"mean", getMean()},
                                           {"variance", getVariance()},
                                           {"result", getResult()}})) ||
      failed(verifyRank(*this, "input", getInput(), 4)))
    return failure();
  RankedTensorType input = tensorType(getInput());
  const int64_t channels = input.getDimSize(1);
  const std::pair<StringRef, Value> parameters[] = {
      {"gamma", getGamma()},
      {"beta", getBeta()},
      {"mean", getMean()},
      {"variance", getVariance()}};
  for (auto [name, value] : parameters) {
    RankedTensorType type = tensorType(value);
    if (type.getRank() != 1 || type.getDimSize(0) != channels)
      return emitOpError() << "expects gamma, beta, mean and variance each to "
                              "be rank 1 with one element per channel, "
                           << channels << ", but " << name << " is " << type;
  }
  if (failed(verifyEpsilon(*this, getEpsilonAttr())))
    return failure();
  return verifyResultShape(*this, input.getShape());
}

LogicalResult LayerNormOp::verify() {
  if (failed(verifySameElementType(*this, {{"input", getInput()},
                                           {"scale", getScale()},
                                           {"bias", getBias()},
                                           {"result", getResult()}})))
    return failure();
  RankedTensorType input = tensorType(getInput());
  if (input.getRank() < 1)
    return emitOpError() << "expects an input of rank 1 or more, to normalize "
                            "over its last axis, but it is "
                         << input;
  const int64_t extent = input.getShape().back();
  const std::pair<StringRef, Value> parameters[] = {{"scale", getScale()},
                                                    {"bias", getBias()}};
  for (auto [name, value] : parameters) {
    RankedTensorType type = tensorType(value);
    if (type.getRank() != 1 || type.getDimSize(0) != extent)
      return emitOpError() << "expects the scale and the bias each to be rank "
                              "1 with one element per position of the last "
                              "axis, "
                           << extent << ", but " << name << " is " << type;
  }
  if (failed(verifyEpsilon(*this, getEpsilonAttr())))
    return failure();
  return verifyResultShape(*this, input.getShape());
}

LogicalResult ScaledDotProductAttentionOp::verify() {
  if (failed(verifySameElementType(*this, {{"query", getQuery()},
                                           {"key", getKey()},
                                           {"value", getValue()},
                                           {"result", getResult()}})) ||
      failed(verifyRank(*this, "query", getQuery(), 4)) ||
      failed(verifyRank(*this, "key", getKey(), 4)) ||
      failed(verifyRank(*this, "value", getValue(), 4)))
    return failure();
  ArrayRef<int64_t> q = tensorType(getQuery()).getShape();
  ArrayRef<int64_t> k = tensorType(getKey()).getShape();
  ArrayRef<int64_t> v = tensorType(getValue()).getShape();
  if (q[0] != k[0] || q[0] != v[0] || q[1] != k[1] || q[1] != v[1])
    return emitOpError() << "expects query, key and value to agree on the "
                            "batch and head extents, the first two, but query "
                            "is "
                         << formatShape(q) << ", key is " << formatShape(k)
                         << " and value is " << formatShape(v);
  if (q[3] != k[3])
    return emitOpError() << "expects the query and the key to have the same "
                            "head size, the last extent, but they are "
                         << q[3] << " and " << k[3];
  if (k[2] != v[2])
    return emitOpError() << "expects the key and the value to have the same "
                            "sequence length, the third extent, but they are "
                         << k[2] << " and " << v[2];
  return verifyResultShape(*this, {q[0], q[1], q[2], v[3]});
}

//===----------------------------------------------------------------------===//
// Data movement.
//===----------------------------------------------------------------------===//

LogicalResult ReshapeOp::verify() {
  if (failed(verifySameElementType(
          *this, {{"input", getInput()}, {"result", getResult()}})))
    return failure();
  RankedTensorType input = tensorType(getInput());
  RankedTensorType result = tensorType(getResult());
  const int64_t inputCount = elementCount(input.getShape());
  const int64_t resultCount = elementCount(result.getShape());
  if (inputCount != resultCount)
    return emitOpError() << "expects the element count to be unchanged, but "
                            "the input "
                         << input << " has " << inputCount
                         << " elements and the result " << result << " has "
                         << resultCount;
  return success();
}

OpFoldResult ReshapeOp::fold(FoldAdaptor) {
  if (getInput().getType() == getType())
    return getInput();
  // A reshape keeps the row major order, so a reshape of a reshape is the
  // outer reshape applied to the inner one's input.
  if (auto inner = getInput().getDefiningOp<ReshapeOp>()) {
    getInputMutable().assign(inner.getInput());
    return getResult();
  }
  return {};
}

LogicalResult TransposeOp::verify() {
  if (failed(verifySameElementType(
          *this, {{"input", getInput()}, {"result", getResult()}})))
    return failure();
  RankedTensorType input = tensorType(getInput());
  ArrayRef<int64_t> permutation = getPermutation();
  if (!isPermutation(permutation, input.getRank()))
    return emitOpError() << "expects the permutation to hold every axis from "
                            "0 to rank - 1 exactly once, for rank "
                         << input.getRank() << ", but it is "
                         << formatShape(permutation);
  return verifyResultShape(*this, permuteShape(input.getShape(), permutation));
}

OpFoldResult TransposeOp::fold(FoldAdaptor) {
  ArrayRef<int64_t> permutation = getPermutation();
  for (auto [position, axis] : llvm::enumerate(permutation))
    if (axis != static_cast<int64_t>(position))
      return {};
  return getInput();
}

LogicalResult ConcatOp::verify() {
  if (getInputs().empty())
    return emitOpError() << "expects at least one input to concatenate, but "
                            "got none";

  // Names for the shared element type rule, built here because the input
  // count is only known now.
  SmallVector<std::string> names;
  for (size_t i = 0; i < getInputs().size(); ++i)
    names.push_back("input " + std::to_string(i));
  SmallVector<std::pair<StringRef, Value>> named;
  for (auto [name, value] : llvm::zip_equal(names, getInputs()))
    named.push_back({name, value});
  named.push_back({"result", getResult()});
  if (failed(verifySameElementType(*this, named)))
    return failure();

  RankedTensorType first = tensorType(getInputs().front());
  const int64_t rank = first.getRank();
  const int64_t axis = getAxis();
  if (axis < 0 || axis >= rank)
    return emitOpError() << "expects a concatenation axis in the range 0 to "
                            "rank - 1 of the inputs, for rank "
                         << rank << ", but the axis is " << axis;

  SmallVector<int64_t> shape(first.getShape());
  for (auto [index, value] : llvm::enumerate(getInputs().drop_front())) {
    RankedTensorType type = tensorType(value);
    if (type.getRank() != rank)
      return emitOpError() << "expects every input to have the rank of input "
                              "0, "
                           << rank << ", but input " << index + 1
                           << " has rank " << type.getRank();
    for (int64_t dim = 0; dim < rank; ++dim) {
      if (dim == axis || type.getDimSize(dim) == first.getDimSize(dim))
        continue;
      return emitOpError()
             << "expects every input to match input 0 on every axis but the "
                "concatenation axis "
             << axis << ", but input " << index + 1 << " is "
             << formatShape(type.getShape()) << " and input 0 is "
             << formatShape(first.getShape());
    }
    shape[axis] += type.getDimSize(axis);
  }
  return verifyResultShape(*this, shape);
}

LogicalResult SliceOp::verify() {
  if (failed(verifySameElementType(
          *this, {{"input", getInput()}, {"result", getResult()}})))
    return failure();
  RankedTensorType input = tensorType(getInput());
  ArrayRef<int64_t> offsets = getOffsets();
  ArrayRef<int64_t> sizes = getSizes();
  const auto rank = static_cast<size_t>(input.getRank());
  if (offsets.size() != rank || sizes.size() != rank)
    return emitOpError() << "expects one offset and one size per input axis, "
                         << rank << ", but got " << offsets.size()
                         << " offsets and " << sizes.size() << " sizes";
  if (std::optional<unsigned> axis =
          firstSliceOutOfBounds(input.getShape(), offsets, sizes))
    return emitOpError() << "expects the slice to lie inside the input with "
                            "sizes of at least 1, but on axis "
                         << *axis << " the offset is " << offsets[*axis]
                         << " and the size " << sizes[*axis]
                         << " against an extent of " << input.getDimSize(*axis);
  return verifyResultShape(*this, sizes);
}

//===----------------------------------------------------------------------===//
// Quantization.
//===----------------------------------------------------------------------===//

namespace {

/// The rules npu.quantize and npu.dequantize share. `storage` is the integer
/// side's element type, whichever operand it is.
LogicalResult verifyQuantization(Operation *op, Value input, Type storage,
                                 ArrayRef<float> scales,
                                 ArrayRef<int64_t> zeroPoints,
                                 std::optional<int64_t> axis) {
  RankedTensorType inputType = tensorType(input);
  if (failed(verifyResultShape(op, inputType.getShape())))
    return failure();

  if (!axis) {
    if (scales.size() != 1 || zeroPoints.size() != 1)
      return op->emitOpError()
             << "per tensor quantization, with no axis, expects exactly one "
                "scale and one zero point, but got "
             << scales.size() << " scales and " << zeroPoints.size()
             << " zero points";
  } else {
    const int64_t rank = inputType.getRank();
    if (*axis < 0 || *axis >= rank)
      return op->emitOpError() << "expects a quantization axis in the range 0 "
                                  "to rank - 1, for rank "
                               << rank << ", but the axis is " << *axis;
    const int64_t channels = inputType.getDimSize(*axis);
    if (static_cast<int64_t>(scales.size()) != channels ||
        static_cast<int64_t>(zeroPoints.size()) != channels)
      return op->emitOpError()
             << "per channel quantization expects one scale and one zero "
                "point per element along the axis, "
             << channels << " on axis " << *axis << ", but got "
             << scales.size() << " scales and " << zeroPoints.size()
             << " zero points";
  }

  for (auto [index, scale] : llvm::enumerate(scales)) {
    if (std::isfinite(scale) && scale > 0.0f)
      continue;
    // Quoted as an attribute, so a NaN or an infinity prints the same on
    // every platform.
    return op->emitOpError()
           << "expects every scale to be finite and greater than 0, but scale "
           << index << " is "
           << FloatAttr::get(Float32Type::get(op->getContext()), scale);
  }

  // An i32 storage type is a bias, and ONNX requires its zero point to be 0;
  // checked before the range, which any small nonzero value would pass.
  if (storage.isSignlessInteger(32)) {
    for (auto [index, zeroPoint] : llvm::enumerate(zeroPoints))
      if (zeroPoint != 0)
        return op->emitOpError()
               << "expects every zero point of an i32 bias to be 0, as ONNX "
                  "requires, but zero point "
               << index << " is " << zeroPoint;
  }

  std::optional<std::pair<int64_t, int64_t>> range = storageRange(storage);
  assert(range && "the ODS constraints admit only storage types with a range");
  for (auto [index, zeroPoint] : llvm::enumerate(zeroPoints)) {
    if (zeroPoint >= range->first && zeroPoint <= range->second)
      continue;
    return op->emitOpError()
           << "expects every zero point to lie in the range of the storage "
              "type "
           << storage << ", [" << range->first << ", " << range->second
           << "], but zero point " << index << " is " << zeroPoint;
  }
  return success();
}

} // namespace

LogicalResult QuantizeOp::verify() {
  return verifyQuantization(*this, getInput(),
                            tensorType(getResult()).getElementType(),
                            getScales(), getZeroPoints(), getAxis());
}

LogicalResult DequantizeOp::verify() {
  return verifyQuantization(*this, getInput(),
                            tensorType(getInput()).getElementType(),
                            getScales(), getZeroPoints(), getAxis());
}
