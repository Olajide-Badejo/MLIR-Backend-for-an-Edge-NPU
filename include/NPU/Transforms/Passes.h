//===- Passes.h - npu dialect transformation passes -------------*- C++ -*-===//
//
// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#ifndef NPU_TRANSFORMS_PASSES_H
#define NPU_TRANSFORMS_PASSES_H

#include "NPU/Dialect/NPU/IR/NPUDialect.h"

#include "mlir/Pass/Pass.h"

#include <memory>
#include <string>

namespace mlir::npu {

#define GEN_PASS_DECL
#include "NPU/Transforms/Passes.h.inc"

#define GEN_PASS_REGISTRATION
#include "NPU/Transforms/Passes.h.inc"

} // namespace mlir::npu

#endif // NPU_TRANSFORMS_PASSES_H
