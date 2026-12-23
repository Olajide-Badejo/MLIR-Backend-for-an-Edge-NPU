//===- OVIRDialect.cpp - The ovir dialect -----------------------*- C++ -*-===//
//
// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#include "NPU/Dialect/OVIR/IR/OVIRDialect.h"
#include "NPU/Dialect/OVIR/IR/OVIROps.h"

#include "mlir/IR/Builders.h"

using namespace mlir;
using namespace mlir::ovir;

#include "NPU/Dialect/OVIR/IR/OVIROpsDialect.cpp.inc"

void OVIRDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "NPU/Dialect/OVIR/IR/OVIROps.cpp.inc"
      >();
}

/// As in the npu dialect: a folder that returns an attribute needs this hook
/// to write the constant back, and declines (null) for anything ovir.Constant
/// cannot hold.
Operation *OVIRDialect::materializeConstant(OpBuilder &builder, Attribute value,
                                            Type type, Location loc) {
  auto elements = dyn_cast<DenseTypedElementsAttr>(value);
  if (!elements || elements.getType() != type)
    return nullptr;
  return ConstantOp::create(builder, loc, type, elements);
}
