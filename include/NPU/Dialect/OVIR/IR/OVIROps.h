//===- OVIROps.h - ovir dialect operations ----------------------*- C++ -*-===//
//
// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#ifndef NPU_DIALECT_OVIR_IR_OVIROPS_H
#define NPU_DIALECT_OVIR_IR_OVIROPS_H

#include "NPU/Dialect/OVIR/IR/OVIRDialect.h"

#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/BuiltinAttributeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#define GET_OP_CLASSES
#include "NPU/Dialect/OVIR/IR/OVIROps.h.inc"

#endif // NPU_DIALECT_OVIR_IR_OVIROPS_H
