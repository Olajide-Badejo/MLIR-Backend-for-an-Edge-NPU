//===- Registration.cpp - What this project's tools register --------------===//
//
// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#include "NPU/Registration.h"

#include "NPU/Dialect/NPU/IR/NPUDialect.h"
#include "NPU/Dialect/OVIR/IR/OVIRDialect.h"

#include "mlir/IR/DialectRegistry.h"
#include "mlir/InitAllDialects.h"
#include "mlir/InitAllExtensions.h"
#include "mlir/InitAllPasses.h"

namespace mlir::npu {

void registerAllDialects(DialectRegistry &registry) {
  registry.insert<NPUDialect, ovir::OVIRDialect>();
  // All upstream dialects rather than a hand picked set. The importer (P3)
  // and the lowering to ovir (P4) will meet func, arith, tensor, linalg and
  // quant at least, and lit tests should be able to use any upstream dialect
  // to build an input without first editing this list. The extensions are
  // registered with them because several upstream interfaces (bufferization,
  // inlining, tiling) are promised by a dialect and provided by an extension,
  // and a tool that forgets them fails at the first use rather than at start.
  mlir::registerAllDialects(registry);
  mlir::registerAllExtensions(registry);
}

void registerAllPasses() {
  // Upstream registerAllPasses has no guard of its own, and registering a pass
  // pipeline twice is a fatal error in PassRegistry.cpp. The function local
  // static makes this entry point idempotent and thread safe, so a tool and a
  // test, or two tests, can both call it.
  [[maybe_unused]] static const bool registered = [] {
    mlir::registerAllPasses();
    return true;
  }();
}

} // namespace mlir::npu
