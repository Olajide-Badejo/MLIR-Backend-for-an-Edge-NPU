//===- Passes.h - Conversion passes -----------------------------*- C++ -*-===//
//
// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#ifndef NPU_CONVERSION_PASSES_H
#define NPU_CONVERSION_PASSES_H

#include "NPU/Dialect/OVIR/IR/OVIRDialect.h"

#include "mlir/Pass/Pass.h"

#include <memory>
#include <string>

namespace mlir::npu {

#define GEN_PASS_DECL
#include "NPU/Conversion/Passes.h.inc"

#define GEN_PASS_REGISTRATION
#include "NPU/Conversion/Passes.h.inc"

} // namespace mlir::npu

#endif // NPU_CONVERSION_PASSES_H
