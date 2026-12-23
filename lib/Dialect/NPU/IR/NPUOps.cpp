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
