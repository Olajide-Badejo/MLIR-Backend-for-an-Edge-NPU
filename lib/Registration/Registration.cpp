//===- Registration.cpp - What this project's tools register --------------===//
//
// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#include "NPU/Registration.h"

#include "NPU/Conversion/Passes.h"
#include "NPU/Dialect/NPU/IR/NPUDialect.h"
#include "NPU/Dialect/OVIR/IR/OVIRDialect.h"
#include "NPU/Transforms/Passes.h"

#include "mlir/IR/DialectRegistry.h"
#include "mlir/InitAllDialects.h"
#include "mlir/InitAllExtensions.h"
#include "mlir/InitAllPasses.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassRegistry.h"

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
    registerNPUConversionPasses();
    // The quantization pass (ADR 0049), reachable on its own; P8's -O2
    // composes it into a pipeline.
    registerNPUTransformsPasses();
    // The -O0 pipeline of spec Section 13 (ADR 0033): the lowering to ovir
    // at f16, which is where this project makes its precision decision.
    // -O1 and -O2 add their passes in front of it in later phases.
    PassPipelineRegistration<>(
        "npu-o0", "The -O0 pipeline: lower npu to ovir, computing in f16",
        [](OpPassManager &pm) {
          ConvertNPUToOVIROptions options;
          options.computePrecision = "f16";
          pm.addPass(createConvertNPUToOVIR(options));
        });
    return true;
  }();
}

} // namespace mlir::npu
