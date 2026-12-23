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

#include "mlir/IR/Builders.h"
#include "mlir/IR/OpImplementation.h"

using namespace mlir;
using namespace mlir::npu;

#define GET_OP_CLASSES
#include "NPU/Dialect/NPU/IR/NPUOps.cpp.inc"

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
