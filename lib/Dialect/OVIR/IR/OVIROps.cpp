//===- OVIROps.cpp - ovir dialect operations --------------------*- C++ -*-===//
//
// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// The verifiers and the constant's assembly of the ovir dialect.
//
// Each verifier checks what OpenVINO's shape inference checks for the op,
// with the attribute values the dialect admits, and derives the result shape
// as OpenVINO does. Where the dialect represents less than the specification
// (explicit padding only, floor rounding only, two spatial axes), that is a
// rule of its own and its message says the restriction is this dialect's.
//
// The diagnostic form is the npu dialect's: `emitOpError() << "<rule text>"`,
// with a first string literal that no other diagnostic in this file shares.
// scripts/ovir_coverage.py reads those literals and fails unless each one is
// in an expected-error of a lit test under test/Dialect/OVIR.
//
//===----------------------------------------------------------------------===//

#include "NPU/Dialect/OVIR/IR/OVIROps.h"
#include "NPU/Dialect/NPU/IR/NPUShapeUtils.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/OpImplementation.h"
#include "llvm/ADT/STLExtras.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>

using namespace mlir;
using namespace mlir::ovir;
using mlir::npu::broadcastShapes;
using mlir::npu::computeMatMulShape;
using mlir::npu::elementCount;
using mlir::npu::formatShape;
using mlir::npu::isPermutation;
using mlir::npu::MatMulError;
using mlir::npu::MatMulShapeResult;
using mlir::npu::permuteShape;

#define GET_OP_CLASSES
#include "NPU/Dialect/OVIR/IR/OVIROps.cpp.inc"

//===----------------------------------------------------------------------===//
// Shared rules.
//===----------------------------------------------------------------------===//

namespace {

RankedTensorType tensorType(Value value) {
  return cast<RankedTensorType>(value.getType());
}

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

LogicalResult verifyResultShape(Operation *op, ArrayRef<int64_t> expected) {
  RankedTensorType result = tensorType(op->getResult(0));
  if (result.getShape() == expected)
    return success();
  return op->emitOpError() << "expects the result shape OpenVINO's shape "
                              "inference derives, "
                           << formatShape(expected) << ", but the result is "
                           << result;
}

LogicalResult verifyUnaryElementwise(Operation *op) {
  Type input = op->getOperand(0).getType();
  Type result = op->getResult(0).getType();
  if (input == result)
    return success();
  return op->emitOpError() << "is elementwise, so expects the result type to "
                              "equal the input type, but the input is "
                           << input << " and the result is " << result;
}

LogicalResult verifyRank(Operation *op, StringRef name, Value value,
                         int64_t rank) {
  RankedTensorType type = tensorType(value);
  if (type.getRank() == rank)
    return success();
  return op->emitOpError() << "has an operand of the wrong rank: expects the "
                           << name << " to have rank " << rank << ", but it is "
                           << type;
}

/// The values of a shape or index operand, which OpenVINO's shape inference
/// can only read when the operand is a constant: without one the result shape
/// would be dynamic, and the dialect has static shapes only.
LogicalResult readIndexOperand(Operation *op, StringRef name, Value value,
                               SmallVectorImpl<int64_t> &values) {
  auto constant = value.getDefiningOp<ConstantOp>();
  if (!constant) {
    std::string producer = "a block argument";
    if (Operation *defining = value.getDefiningOp())
      producer = defining->getName().getStringRef().str();
    return op->emitOpError()
           << "expects its shape or index operand " << name
           << " to be produced by an ovir.Constant, so that the result shape "
              "is static, but it is produced by "
           << producer;
  }
  RankedTensorType type = tensorType(value);
  if (type.getRank() != 1)
    return op->emitOpError()
           << "expects a shape or index operand of rank 1, but " << name
           << " is " << type;
  auto dense = cast<DenseIntElementsAttr>(constant.getValue());
  values.clear();
  for (const APInt &v : dense.getValues<APInt>())
    values.push_back(v.getSExtValue());
  return success();
}

LogicalResult verifyBroadcastBinary(Operation *op, Value lhs, Value rhs,
                                    StringRef autoBroadcast) {
  if (failed(verifySameElementType(
          op, {{"lhs", lhs}, {"rhs", rhs}, {"result", op->getResult(0)}})))
    return failure();
  ArrayRef<int64_t> lhsShape = tensorType(lhs).getShape();
  ArrayRef<int64_t> rhsShape = tensorType(rhs).getShape();
  if (autoBroadcast == "none") {
    if (lhsShape != rhsShape)
      return op->emitOpError()
             << "with auto_broadcast \"none\" expects operands of one shape, "
                "but the lhs is "
             << formatShape(lhsShape) << " and the rhs is "
             << formatShape(rhsShape);
    return verifyResultShape(op, lhsShape);
  }
  if (autoBroadcast != "numpy")
    return op->emitOpError()
           << "expects auto_broadcast to be \"numpy\" or \"none\" (\"pdpd\" "
              "is not represented), but it is \""
           << autoBroadcast << "\"";
  std::optional<SmallVector<int64_t>> shape =
      broadcastShapes(lhsShape, rhsShape);
  if (!shape)
    return op->emitOpError()
           << "expects operand shapes that broadcast under numpy rules, but "
              "the lhs is "
           << formatShape(lhsShape) << " and the rhs is "
           << formatShape(rhsShape);
  return verifyResultShape(op, *shape);
}

/// One axis of a window: OpenVINO's floor rule,
/// floor((in + begin + end - (dilation * (kernel - 1) + 1)) / stride) + 1.
int64_t windowExtent(int64_t input, int64_t kernel, int64_t stride,
                     int64_t dilation, int64_t begin, int64_t end) {
  const int64_t effective = dilation * (kernel - 1) + 1;
  const int64_t numerator = input + begin + end - effective;
  // Floor division towards negative infinity, so a window that does not fit
  // gives an extent of 0 or less rather than 1.
  int64_t quotient = numerator / stride;
  if (numerator % stride != 0 && numerator < 0)
    --quotient;
  return quotient + 1;
}

/// The window part of a convolution or a pool on a rank 4 input: the
/// restriction to explicit padding, the arities, the values, and the two
/// spatial output extents, which go into `extents`.
LogicalResult verifyWindow(Operation *op, RankedTensorType input,
                           ArrayRef<int64_t> kernel, ArrayRef<int64_t> strides,
                           ArrayRef<int64_t> dilations,
                           ArrayRef<int64_t> padsBegin,
                           ArrayRef<int64_t> padsEnd, StringRef autoPad,
                           SmallVectorImpl<int64_t> &extents) {
  if (autoPad != "explicit")
    return op->emitOpError()
           << "represents explicit padding only, so expects auto_pad = "
              "\"explicit\", but it is \""
           << autoPad << "\"";
  if (kernel.size() != 2 || strides.size() != 2 || dilations.size() != 2 ||
      padsBegin.size() != 2 || padsEnd.size() != 2)
    return op->emitOpError()
           << "expects two spatial axes, so 2 kernel extents, strides, "
              "dilations, pads_begin and pads_end, but got "
           << kernel.size() << ", " << strides.size() << ", "
           << dilations.size() << ", " << padsBegin.size() << " and "
           << padsEnd.size();
  extents.clear();
  for (unsigned axis = 0; axis < 2; ++axis) {
    if (strides[axis] < 1)
      return op->emitOpError()
             << "expects strides of at least 1, but the stride on spatial "
                "axis "
             << axis << " is " << strides[axis];
    if (dilations[axis] < 1)
      return op->emitOpError()
             << "expects dilations of at least 1, but the dilation on spatial "
                "axis "
             << axis << " is " << dilations[axis];
    if (kernel[axis] < 1)
      return op->emitOpError()
             << "expects kernel extents of at least 1, but the kernel on "
                "spatial axis "
             << axis << " is " << kernel[axis];
    if (padsBegin[axis] < 0 || padsEnd[axis] < 0)
      return op->emitOpError()
             << "expects pads of at least 0, but on spatial axis " << axis
             << " pads_begin is " << padsBegin[axis] << " and pads_end is "
             << padsEnd[axis];
    const int64_t in = input.getDimSize(2 + axis);
    const int64_t extent =
        windowExtent(in, kernel[axis], strides[axis], dilations[axis],
                     padsBegin[axis], padsEnd[axis]);
    if (extent < 1)
      return op->emitOpError()
             << "expects the window to fit the padded input at least once, "
                "but on spatial axis "
             << axis << " input " << in << " with pads " << padsBegin[axis]
             << " and " << padsEnd[axis] << ", kernel " << kernel[axis]
             << ", dilation " << dilations[axis] << " and stride "
             << strides[axis] << " gives an output extent of " << extent;
    extents.push_back(extent);
  }
  return success();
}

LogicalResult verifyRoundingType(Operation *op, StringRef roundingType) {
  if (roundingType == "floor")
    return success();
  return op->emitOpError() << "represents rounding_type = \"floor\" only, "
                              "but it is \""
                           << roundingType << "\"";
}

} // namespace

//===----------------------------------------------------------------------===//
// Infrastructure.
//===----------------------------------------------------------------------===//

ParseResult ConstantOp::parse(OpAsmParser &parser, OperationState &result) {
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
  if (!isa<DenseTypedElementsAttr>(getValue()))
    return emitOpError() << "expects a dense elements attribute of integers or "
                            "floats, whose bytes the serializer writes, but "
                            "the value is "
                         << getValue();
  return success();
}

OpFoldResult ConstantOp::fold(FoldAdaptor) { return getValue(); }

LogicalResult ConvertOp::verify() {
  Type result = tensorType(getResult()).getElementType();
  if (getDestinationType() != result)
    return emitOpError() << "expects destination_type to be the result's "
                            "element type, but destination_type is "
                         << getDestinationType() << " and the result is "
                         << getResult().getType();
  return verifyResultShape(*this, tensorType(getInput()).getShape());
}

//===----------------------------------------------------------------------===//
// Elementwise.
//===----------------------------------------------------------------------===//

LogicalResult AddOp::verify() {
  return verifyBroadcastBinary(*this, getLhs(), getRhs(), getAutoBroadcast());
}

LogicalResult MultiplyOp::verify() {
  return verifyBroadcastBinary(*this, getLhs(), getRhs(), getAutoBroadcast());
}

LogicalResult SubtractOp::verify() {
  return verifyBroadcastBinary(*this, getLhs(), getRhs(), getAutoBroadcast());
}

LogicalResult ReluOp::verify() { return verifyUnaryElementwise(*this); }

LogicalResult SigmoidOp::verify() { return verifyUnaryElementwise(*this); }

LogicalResult HSwishOp::verify() { return verifyUnaryElementwise(*this); }

LogicalResult HSigmoidOp::verify() { return verifyUnaryElementwise(*this); }

LogicalResult GeluOp::verify() {
  StringRef mode = getApproximationMode();
  if (mode != "ERF" && mode != "TANH")
    return emitOpError() << "expects approximation_mode to be \"ERF\" or "
                            "\"TANH\", but it is \""
                         << mode << "\"";
  return verifyUnaryElementwise(*this);
}

LogicalResult ClampOp::verify() {
  // `!(min <= max)` rather than `min > max`, so a NaN bound is refused too.
  if (!(getMin().convertToDouble() <= getMax().convertToDouble()))
    return emitOpError() << "expects min to be no greater than max, as "
                            "OpenVINO checks, but min is "
                         << getMinAttr() << " and max is " << getMaxAttr();
  return verifyUnaryElementwise(*this);
}

//===----------------------------------------------------------------------===//
// Convolutions and pooling.
//===----------------------------------------------------------------------===//

LogicalResult ConvolutionOp::verify() {
  if (failed(verifySameElementType(*this, {{"input", getInput()},
                                           {"filter", getFilter()},
                                           {"result", getResult()}})) ||
      failed(verifyRank(*this, "input", getInput(), 4)) ||
      failed(verifyRank(*this, "filter", getFilter(), 4)))
    return failure();
  RankedTensorType input = tensorType(getInput());
  RankedTensorType filter = tensorType(getFilter());
  if (filter.getDimSize(1) != input.getDimSize(1))
    return emitOpError() << "expects the filter's second axis to be the input "
                            "channels, "
                         << input.getDimSize(1) << ", but the filter is "
                         << filter;
  SmallVector<int64_t> extents;
  if (failed(verifyWindow(*this, input, filter.getShape().drop_front(2),
                          getStrides(), getDilations(), getPadsBegin(),
                          getPadsEnd(), getAutoPad(), extents)))
    return failure();
  return verifyResultShape(*this, {input.getDimSize(0), filter.getDimSize(0),
                                   extents[0], extents[1]});
}

LogicalResult GroupConvolutionOp::verify() {
  if (failed(verifySameElementType(*this, {{"input", getInput()},
                                           {"filter", getFilter()},
                                           {"result", getResult()}})) ||
      failed(verifyRank(*this, "input", getInput(), 4)) ||
      failed(verifyRank(*this, "filter", getFilter(), 5)))
    return failure();
  RankedTensorType input = tensorType(getInput());
  RankedTensorType filter = tensorType(getFilter());
  const int64_t groups = filter.getDimSize(0);
  if (groups * filter.getDimSize(2) != input.getDimSize(1))
    return emitOpError() << "expects the groups times the filter's third axis "
                            "to be the input channels, "
                         << input.getDimSize(1) << ", but the filter is "
                         << filter;
  SmallVector<int64_t> extents;
  if (failed(verifyWindow(*this, input, filter.getShape().drop_front(3),
                          getStrides(), getDilations(), getPadsBegin(),
                          getPadsEnd(), getAutoPad(), extents)))
    return failure();
  return verifyResultShape(*this,
                           {input.getDimSize(0), groups * filter.getDimSize(1),
                            extents[0], extents[1]});
}

namespace {

template <typename PoolOp> LogicalResult verifyPool(PoolOp op) {
  if (failed(verifySameElementType(
          op, {{"input", op.getInput()}, {"result", op.getResult()}})) ||
      failed(verifyRank(op, "input", op.getInput(), 4)) ||
      failed(verifyRoundingType(op, op.getRoundingType())))
    return failure();
  RankedTensorType input = tensorType(op.getInput());
  SmallVector<int64_t> extents;
  const int64_t unitDilations[] = {1, 1};
  if (failed(verifyWindow(op, input, op.getKernel(), op.getStrides(),
                          unitDilations, op.getPadsBegin(), op.getPadsEnd(),
                          op.getAutoPad(), extents)))
    return failure();
  return verifyResultShape(
      op, {input.getDimSize(0), input.getDimSize(1), extents[0], extents[1]});
}

} // namespace

LogicalResult MaxPoolOp::verify() { return verifyPool(*this); }

LogicalResult AvgPoolOp::verify() {
  if (failed(verifyPool(*this)))
    return failure();
  if (!getExcludePad())
    return success();
  // OpenVINO's AvgPool shape inference: with exclude-pad, a window wholly in
  // the padding would average no element, so every pad is below the kernel.
  ArrayRef<int64_t> kernel = getKernel();
  ArrayRef<int64_t> begin = getPadsBegin();
  ArrayRef<int64_t> end = getPadsEnd();
  for (unsigned axis = 0; axis < 2; ++axis)
    if (!(kernel[axis] > begin[axis] && kernel[axis] > end[axis]))
      return emitOpError()
             << "with exclude_pad, expects each pad to be smaller than the "
                "kernel extent, as OpenVINO checks, so that no window lies "
                "wholly in the padding, but on spatial axis "
             << axis << " the kernel is " << kernel[axis]
             << " and the pads are " << begin[axis] << " and " << end[axis];
  return success();
}

//===----------------------------------------------------------------------===//
// Contractions and normalizations.
//===----------------------------------------------------------------------===//

LogicalResult MatMulOp::verify() {
  if (failed(verifySameElementType(
          *this,
          {{"lhs", getLhs()}, {"rhs", getRhs()}, {"result", getResult()}})))
    return failure();
  SmallVector<int64_t> lhs(tensorType(getLhs()).getShape());
  SmallVector<int64_t> rhs(tensorType(getRhs()).getShape());
  if (lhs.size() < 2 || rhs.size() < 2)
    return emitOpError() << "expects both operands to have rank 2 or more (the "
                            "rank 1 promotion is not represented), but the "
                            "lhs is "
                         << formatShape(lhs) << " and the rhs is "
                         << formatShape(rhs);
  if (getTransposeA())
    std::swap(lhs[lhs.size() - 1], lhs[lhs.size() - 2]);
  if (getTransposeB())
    std::swap(rhs[rhs.size() - 1], rhs[rhs.size() - 2]);
  MatMulShapeResult shape = computeMatMulShape(lhs, rhs);
  switch (shape.error) {
  case MatMulError::None:
  case MatMulError::RankBelowTwo:
    break;
  case MatMulError::ContractionMismatch:
    return emitOpError() << "expects the contracted extents to agree after the "
                            "transposes, but they are "
                         << lhs.back() << " and " << rhs[rhs.size() - 2];
  case MatMulError::BatchNotBroadcastable:
    return emitOpError() << "expects the batch axes, all but the last two, to "
                            "broadcast under numpy rules, but the lhs is "
                         << formatShape(lhs) << " and the rhs is "
                         << formatShape(rhs);
  }
  return verifyResultShape(*this, shape.shape);
}

LogicalResult BatchNormInferenceOp::verify() {
  if (failed(verifySameElementType(*this, {{"input", getInput()},
                                           {"gamma", getGamma()},
                                           {"beta", getBeta()},
                                           {"mean", getMean()},
                                           {"variance", getVariance()},
                                           {"result", getResult()}})))
    return failure();
  RankedTensorType input = tensorType(getInput());
  if (input.getRank() < 2)
    return emitOpError() << "expects an input of rank 2 or more, with the "
                            "channels on axis 1, but it is "
                         << input;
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
  if (!(getEpsilon().convertToDouble() >= 0.0))
    return emitOpError() << "expects an epsilon of at least 0, as OpenVINO "
                            "checks, but epsilon is "
                         << getEpsilonAttr();
  return verifyResultShape(*this, input.getShape());
}

LogicalResult MVNOp::verify() {
  if (failed(verifySameElementType(
          *this, {{"input", getInput()}, {"result", getResult()}})))
    return failure();
  SmallVector<int64_t> axes;
  if (failed(readIndexOperand(*this, "axes", getAxes(), axes)))
    return failure();
  RankedTensorType input = tensorType(getInput());
  const int64_t rank = input.getRank();
  SmallVector<bool> seen(rank, false);
  for (int64_t axis : axes) {
    if (axis < -rank || axis >= rank)
      return emitOpError() << "expects every axis in the range -rank to rank "
                              "- 1, for rank "
                           << rank << ", but the axes are "
                           << formatShape(axes);
    const int64_t normalized = axis < 0 ? axis + rank : axis;
    if (seen[normalized])
      return emitOpError() << "expects no axis named twice, counting a "
                              "negative axis as rank plus it, for rank "
                           << rank << ", but the axes are "
                           << formatShape(axes);
    seen[normalized] = true;
  }
  const float eps = getEps().convertToFloat();
  if (!std::isfinite(eps) || !(eps > 0.0f))
    return emitOpError() << "expects a positive, finite eps, as the "
                            "specification states, but eps is "
                         << getEpsAttr();
  StringRef mode = getEpsMode();
  if (mode != "inside_sqrt" && mode != "outside_sqrt")
    return emitOpError() << "expects eps_mode to be \"inside_sqrt\" or "
                            "\"outside_sqrt\", but it is \""
                         << mode << "\"";
  return verifyResultShape(*this, input.getShape());
}

LogicalResult ScaledDotProductAttentionOp::verify() {
  if (failed(verifySameElementType(*this, {{"query", getQuery()},
                                           {"key", getKey()},
                                           {"value", getValue()},
                                           {"result", getResult()}})))
    return failure();
  ArrayRef<int64_t> q = tensorType(getQuery()).getShape();
  ArrayRef<int64_t> k = tensorType(getKey()).getShape();
  ArrayRef<int64_t> v = tensorType(getValue()).getShape();
  if (q.size() < 3 || k.size() < 3 || v.size() < 3)
    return emitOpError() << "expects query, key and value of rank 3 or more, "
                            "but they are "
                         << formatShape(q) << ", " << formatShape(k) << " and "
                         << formatShape(v);
  if (q.size() != k.size() || q.size() != v.size())
    return emitOpError() << "expects query, key and value to have one rank, "
                            "but they are "
                         << formatShape(q) << ", " << formatShape(k) << " and "
                         << formatShape(v);
  const size_t leading = q.size() - 2;
  if (q.take_front(leading) != k.take_front(leading) ||
      q.take_front(leading) != v.take_front(leading))
    return emitOpError() << "expects query, key and value to agree on every "
                            "axis before the last two, but they are "
                         << formatShape(q) << ", " << formatShape(k) << " and "
                         << formatShape(v);
  if (q.back() != k.back())
    return emitOpError() << "expects the query and the key to share the last "
                            "extent, E, but they are "
                         << q.back() << " and " << k.back();
  if (k[leading] != v[leading])
    return emitOpError() << "expects the key and the value to share the second "
                            "to last extent, S, but they are "
                         << k[leading] << " and " << v[leading];
  SmallVector<int64_t> shape(q.take_front(leading + 1));
  shape.push_back(v.back());
  return verifyResultShape(*this, shape);
}

//===----------------------------------------------------------------------===//
// Data movement.
//===----------------------------------------------------------------------===//

LogicalResult ReshapeOp::verify() {
  if (failed(verifySameElementType(
          *this, {{"input", getInput()}, {"result", getResult()}})))
    return failure();
  SmallVector<int64_t> target;
  if (failed(readIndexOperand(*this, "shape", getShape(), target)))
    return failure();
  RankedTensorType input = tensorType(getInput());
  RankedTensorType result = tensorType(getResult());
  if (static_cast<int64_t>(target.size()) != result.getRank())
    return emitOpError() << "expects the target shape to have one entry per "
                            "result axis, "
                         << result.getRank() << ", but it is "
                         << formatShape(target);
  std::optional<size_t> inferred;
  for (auto [index, entry] : llvm::enumerate(target)) {
    if (entry < -1)
      return emitOpError() << "expects target shape entries of -1 or more, but "
                              "the target is "
                           << formatShape(target);
    if (entry == -1) {
      if (inferred)
        return emitOpError() << "expects at most one -1 in the target shape, "
                                "but it is "
                             << formatShape(target);
      inferred = index;
    }
    if (entry == 0 && getSpecialZero()) {
      if (static_cast<int64_t>(index) >= input.getRank())
        return emitOpError()
               << "with special_zero, expects a 0 entry only on an axis the "
                  "input has, but the target is "
               << formatShape(target) << " and the input is " << input;
      target[index] = input.getDimSize(index);
    }
  }
  const int64_t count = elementCount(input.getShape());
  if (inferred) {
    int64_t known = 1;
    for (auto [index, entry] : llvm::enumerate(target))
      if (index != *inferred)
        known *= entry;
    if (known == 0 || count % known != 0)
      return emitOpError() << "expects the other entries of the target shape "
                              "to divide the element count, "
                           << count << ", so that the -1 can be inferred, but "
                           << "the target is " << formatShape(target);
    target[*inferred] = count / known;
  }
  if (elementCount(target) != count)
    return emitOpError() << "expects the element count to be unchanged, but "
                            "the input "
                         << input << " has " << count
                         << " elements and the target shape "
                         << formatShape(target) << " has "
                         << elementCount(target);
  return verifyResultShape(*this, target);
}

LogicalResult TransposeOp::verify() {
  if (failed(verifySameElementType(
          *this, {{"input", getInput()}, {"result", getResult()}})))
    return failure();
  SmallVector<int64_t> order;
  if (failed(readIndexOperand(*this, "input_order", getInputOrder(), order)))
    return failure();
  RankedTensorType input = tensorType(getInput());
  if (order.empty())
    for (int64_t axis = input.getRank() - 1; axis >= 0; --axis)
      order.push_back(axis);
  if (!isPermutation(order, input.getRank()))
    return emitOpError() << "expects input_order to hold every axis from 0 to "
                            "rank - 1 exactly once, for rank "
                         << input.getRank() << ", but it is "
                         << formatShape(order);
  return verifyResultShape(*this, permuteShape(input.getShape(), order));
}

LogicalResult ConcatOp::verify() {
  if (getInputs().empty())
    return emitOpError() << "expects at least one input to concatenate, but "
                            "got none";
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
  // I64Attr is signless and reads back unsigned; the axis is signed.
  const auto given = static_cast<int64_t>(getAxis());
  if (given < -rank || given >= rank)
    return emitOpError() << "expects a concatenation axis in the range -rank "
                            "to rank - 1, for rank "
                         << rank << ", but the axis is " << given;
  const int64_t axis = given < 0 ? given + rank : given;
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

namespace {

/// The length of one axis of OpenVINO's Slice-8, which is ONNX Slice's: a
/// negative bound counts from the end, then the start is clamped to [0, n]
/// (to [0, n - 1] for a negative step) and the stop to [0, n] (to [-1, n - 1]
/// for a negative step). It differs from Python's slice.indices in one case:
/// a negative step with a start before the first element, which Python
/// makes an empty slice and OpenVINO a slice from element 0.
int64_t sliceLength(int64_t n, int64_t start, int64_t stop, int64_t step) {
  const bool forward = step > 0;
  auto clamp = [&](int64_t bound, int64_t low, int64_t high) -> int64_t {
    // `bound + n` cannot overflow: n is a nonnegative extent and the sum is
    // taken only for a negative bound.
    if (bound < 0)
      bound += n;
    return std::min(std::max(bound, low), high);
  };
  const int64_t first = forward ? clamp(start, 0, n) : clamp(start, 0, n - 1);
  const int64_t last = forward ? clamp(stop, 0, n) : clamp(stop, -1, n - 1);
  if (forward)
    return last > first ? (last - first + step - 1) / step : 0;
  return first > last ? (first - last + (-step) - 1) / (-step) : 0;
}

} // namespace

LogicalResult SliceOp::verify() {
  if (failed(verifySameElementType(
          *this, {{"input", getInput()}, {"result", getResult()}})))
    return failure();
  SmallVector<int64_t> start, stop, step;
  if (failed(readIndexOperand(*this, "start", getStart(), start)) ||
      failed(readIndexOperand(*this, "stop", getStop(), stop)) ||
      failed(readIndexOperand(*this, "step", getStep(), step)))
    return failure();
  if (start.size() != stop.size() || start.size() != step.size())
    return emitOpError() << "expects start, stop and step of one length, but "
                            "they have "
                         << start.size() << ", " << stop.size() << " and "
                         << step.size() << " entries";
  RankedTensorType input = tensorType(getInput());
  if (static_cast<int64_t>(start.size()) > input.getRank())
    return emitOpError() << "expects at most one start, stop and step per "
                            "input axis, "
                         << input.getRank() << ", but got " << start.size();
  SmallVector<int64_t> shape(input.getShape());
  for (size_t axis = 0; axis < start.size(); ++axis) {
    if (step[axis] == 0)
      return emitOpError() << "expects every step to be nonzero, but the step "
                              "on axis "
                           << axis << " is 0";
    shape[axis] = sliceLength(shape[axis], start[axis], stop[axis], step[axis]);
  }
  return verifyResultShape(*this, shape);
}

//===----------------------------------------------------------------------===//
// Quantization.
//===----------------------------------------------------------------------===//

LogicalResult FakeQuantizeOp::verify() {
  if (failed(verifySameElementType(*this, {{"input", getInput()},
                                           {"input_low", getInputLow()},
                                           {"input_high", getInputHigh()},
                                           {"output_low", getOutputLow()},
                                           {"output_high", getOutputHigh()},
                                           {"result", getResult()}})))
    return failure();
  // I64Attr is signless and reads back unsigned; levels is signed, so a
  // negative value is refused here rather than written as a huge count.
  const auto levels = static_cast<int64_t>(getLevels());
  if (levels < 2)
    return emitOpError() << "expects at least 2 levels, as the specification "
                            "states, but levels is "
                         << levels;
  if (getAutoBroadcast() != "numpy")
    return emitOpError() << "represents auto_broadcast = \"numpy\" only, but "
                            "it is \""
                         << getAutoBroadcast() << "\"";
  ArrayRef<int64_t> input = tensorType(getInput()).getShape();
  const std::pair<StringRef, Value> limits[] = {
      {"input_low", getInputLow()},
      {"input_high", getInputHigh()},
      {"output_low", getOutputLow()},
      {"output_high", getOutputHigh()}};
  for (auto [name, value] : limits) {
    ArrayRef<int64_t> limit = tensorType(value).getShape();
    std::optional<SmallVector<int64_t>> shape = broadcastShapes(input, limit);
    if (!shape || ArrayRef<int64_t>(*shape) != input)
      return emitOpError() << "expects each limit to broadcast to the input's "
                              "shape without changing it, "
                           << formatShape(input) << ", but " << name << " is "
                           << formatShape(limit);
  }
  return verifyResultShape(*this, input);
}
