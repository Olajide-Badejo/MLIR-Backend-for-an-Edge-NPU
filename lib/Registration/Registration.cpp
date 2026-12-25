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
#include "mlir/Pass/PassOptions.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Transforms/Passes.h"

namespace mlir::npu {

namespace {

/// The lowering every level ends with: npu to ovir at f16 (ADR 0033).
void addLowering(OpPassManager &pm) {
  ConvertNPUToOVIROptions options;
  options.computePrecision = "f16";
  pm.addPass(createConvertNPUToOVIR(options));
}

/// The hygiene of -O1 (ADR 0056): the npu canonicalization patterns and
/// folders, with every op without a use removed, then common subexpressions
/// merged.
void addHygiene(OpPassManager &pm) {
  pm.addPass(createCanonicalizerPass());
  pm.addPass(createCSEPass());
}

/// The options of -O2 (ADR 0059). Each piece can be switched off alone, for
/// the leave one out ablation of spec Section 13.
struct O2Options : public PassPipelineOptions<O2Options> {
  Option<std::string> calibration{
      *this, "calibration",
      llvm::cl::desc("The member's calibration statistics file; without one "
                     "-O2 quantizes nothing (ADR 0059)")};
  Option<std::string> config{
      *this, "config",
      llvm::cl::desc("The headline configuration, <method>-<symmetry>")};
  ListOption<std::string> keepFloat{
      *this, "keep-float",
      llvm::cl::desc("The mixed precision policy: the ops kept float")};
  Option<bool> quantize{*this, "quantize",
                        llvm::cl::desc("Apply INT8 quantization"),
                        llvm::cl::init(true)};
  Option<bool> foldHardSigmoid{
      *this, "fold-hard-sigmoid",
      llvm::cl::desc("Fold hard sigmoids into their convolutions"),
      llvm::cl::init(true)};
};

} // namespace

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
    // The quantization pass (ADR 0049) and the hard sigmoid fold (ADR 0058),
    // each reachable on its own; -O2 composes them below.
    registerNPUTransformsPasses();
    // The -O0 pipeline of spec Section 13 (ADR 0033): the lowering to ovir
    // at f16, which is where this project makes its precision decision.
    // -O1 and -O2 add their passes in front of it.
    PassPipelineRegistration<>(
        "npu-o0", "The -O0 pipeline: lower npu to ovir, computing in f16",
        [](OpPassManager &pm) { addLowering(pm); });
    // -O1 (ADR 0056): hygiene in front of the lowering.
    PassPipelineRegistration<>(
        "npu-o1",
        "The -O1 pipeline: canonicalize, CSE and DCE on npu, then lower",
        [](OpPassManager &pm) {
          addHygiene(pm);
          addLowering(pm);
        });
    // -O2 (ADR 0059): the decisions Intel's compiler does not make. The
    // rewrite that moves no op runs first, so the calibration file written
    // for the imported module still applies; then quantization with the
    // mixed precision policy; then -O1's hygiene and the lowering.
    PassPipelineRegistration<O2Options>(
        "npu-o2",
        "The -O2 pipeline: SHAVE to DPU rewrites, INT8 quantization with a "
        "mixed precision policy, the -O1 hygiene, then lower",
        [](OpPassManager &pm, const O2Options &options) {
          if (options.foldHardSigmoid)
            pm.addPass(createNPUFoldHardSigmoid());
          if (options.quantize && !options.calibration.empty()) {
            NPUQuantizeOptions quantize;
            quantize.calibration = options.calibration;
            quantize.config = options.config;
            quantize.keepFloat.assign(options.keepFloat.begin(),
                                      options.keepFloat.end());
            pm.addPass(createNPUQuantize(quantize));
          }
          addHygiene(pm);
          addLowering(pm);
        });
    return true;
  }();
}

} // namespace mlir::npu
