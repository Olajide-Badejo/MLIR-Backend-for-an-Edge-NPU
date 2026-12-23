//===- OVIRToIR.h - Serialize ovir to OpenVINO IR ---------------*- C++ -*-===//
//
// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// The OpenVINO IR writer (spec Section 7, ADR 0035): an ovir module to the
// IR version 11 XML and its weights file. Mechanical and deterministic: the
// same module gives the same bytes, and every decision about the graph was
// made before this point, in IR that lit tests can see.
//
//===----------------------------------------------------------------------===//

#ifndef NPU_TARGET_OPENVINOIR_OVIRTOIR_H
#define NPU_TARGET_OPENVINOIR_OVIRTOIR_H

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Support/LLVM.h"

namespace mlir::ovir {

/// Writes the one function of `module` as OpenVINO IR: the XML to `xml` and
/// the constants' bytes to `weights`, in the order the XML's offsets name.
/// Fails, with a diagnostic on the module or the op, when the module holds
/// anything the IR cannot say; nothing is written to either stream then.
LogicalResult translateToOpenVINOIR(ModuleOp module, raw_ostream &xml,
                                    raw_ostream &weights);

/// Registers `--ovir-to-ir` with mlir-translate's registry, with its option
/// `--ir-weights=<path>`, the file the weights go to.
void registerOVIRToIRTranslation();

} // namespace mlir::ovir

#endif // NPU_TARGET_OPENVINOIR_OVIRTOIR_H
