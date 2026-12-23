//===- NPUDialect.cpp - The npu dialect -------------------------*- C++ -*-===//
//
// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#include "NPU/Dialect/NPU/IR/NPUDialect.h"
#include "NPU/Dialect/NPU/IR/NPUOps.h"

#include "mlir/IR/Builders.h"

using namespace mlir;
using namespace mlir::npu;

#include "NPU/Dialect/NPU/IR/NPUOpsDialect.cpp.inc"

void NPUDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "NPU/Dialect/NPU/IR/NPUOps.cpp.inc"
      >();
}

/// The one op of this dialect that holds a value. Ported from v2 (D-0033
/// there): a folder that returns an attribute goes through this hook, and a
/// dialect without it makes -canonicalize compute a constant and then decline
/// to write it down. An attribute that npu.constant cannot hold, because it is
/// not an ElementsAttr or its type is not the one asked for, gets null, which
/// is how a materializer declines rather than building an op that fails to
/// verify.
Operation *NPUDialect::materializeConstant(OpBuilder &builder, Attribute value,
                                           Type type, Location loc) {
  auto elements = dyn_cast<ElementsAttr>(value);
  if (!elements || elements.getType() != type)
    return nullptr;
  return ConstantOp::create(builder, loc, type, elements);
}
