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

#include <cmath>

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
