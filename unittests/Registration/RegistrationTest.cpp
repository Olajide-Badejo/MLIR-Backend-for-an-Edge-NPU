//===- RegistrationTest.cpp - The registry npu-opt runs on ----------------===//
//
// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// npu-opt is a thin MlirOptMain over mlir::npu::registerAllDialects and
// mlir::npu::registerAllPasses, so these tests pin what those two functions
// promise: the npu dialect and the upstream dialects the importer and the
// lowering will need are present, a func module and an npu module parse and
// verify against the registry, a dialect nobody registered is refused with a
// diagnostic, and pass registration can be asked for twice without the fatal
// error a duplicate pipeline registration causes.
//
//===----------------------------------------------------------------------===//

#include "NPU/Registration.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassRegistry.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/raw_ostream.h"

#include "gtest/gtest.h"

#include <string>

namespace {

mlir::DialectRegistry makeRegistry() {
  mlir::DialectRegistry registry;
  mlir::npu::registerAllDialects(registry);
  return registry;
}

TEST(Registration, CarriesTheDialectsLaterPhasesNeed) {
  mlir::DialectRegistry registry = makeRegistry();
  llvm::SmallVector<llvm::StringRef> names =
      registry.getRegisteredDialectNames();
  // npu is this project's own dialect. func, arith and tensor appear around it
  // in an imported graph; linalg and quant stay available to tests and to
  // later phases, although no npu op takes a quant type (ADR 0024).
  for (llvm::StringRef expected :
       {"npu", "func", "arith", "tensor", "linalg", "quant"}) {
    EXPECT_TRUE(llvm::is_contained(names, expected))
        << "dialect '" << expected.str() << "' is not registered";
  }
}

TEST(Registration, ParsesAndVerifiesAFuncModule) {
  mlir::MLIRContext context(makeRegistry());
  constexpr llvm::StringLiteral source = R"mlir(
    func.func @add(%a: tensor<1x4xf32>, %b: tensor<1x4xf32>) -> tensor<1x4xf32> {
      %0 = arith.addf %a, %b : tensor<1x4xf32>
      return %0 : tensor<1x4xf32>
    }
  )mlir";

  mlir::OwningOpRef<mlir::ModuleOp> module =
      mlir::parseSourceString<mlir::ModuleOp>(source, &context);
  ASSERT_TRUE(module) << "the registry could not parse a func module";
  EXPECT_TRUE(mlir::succeeded(mlir::verify(*module)));

  std::string printed;
  llvm::raw_string_ostream os(printed);
  module->print(os);
  EXPECT_NE(printed.find("arith.addf"), std::string::npos) << printed;
}

TEST(Registration, ParsesAndVerifiesAnNpuModule) {
  mlir::MLIRContext context(makeRegistry());
  constexpr llvm::StringLiteral source = R"mlir(
    func.func @weights() -> tensor<2xf32> {
      %0 = npu.constant dense<[1.0, 2.0]> : tensor<2xf32>
      return %0 : tensor<2xf32>
    }
  )mlir";

  mlir::OwningOpRef<mlir::ModuleOp> module =
      mlir::parseSourceString<mlir::ModuleOp>(source, &context);
  ASSERT_TRUE(module) << "the registry could not parse an npu module";
  EXPECT_TRUE(mlir::succeeded(mlir::verify(*module)));
}

TEST(Registration, RefusesAnUnregisteredDialect) {
  mlir::MLIRContext context(makeRegistry());
  ASSERT_FALSE(context.allowsUnregisteredDialects());

  std::string diagnostics;
  mlir::ScopedDiagnosticHandler handler(&context,
                                        [&](mlir::Diagnostic &diagnostic) {
                                          diagnostics += diagnostic.str();
                                          return mlir::success();
                                        });

  // A namespace no dialect claims. Until P2 this test used `npu`, and the
  // npu dialect's arrival is what moved it.
  constexpr llvm::StringLiteral source = R"mlir(
    func.func @f(%a: f32) -> f32 {
      %0 = nosuchdialect.op %a : f32
      return %0 : f32
    }
  )mlir";
  mlir::OwningOpRef<mlir::ModuleOp> module =
      mlir::parseSourceString<mlir::ModuleOp>(source, &context);
  EXPECT_FALSE(module);
  EXPECT_NE(diagnostics.find("Dialect `nosuchdialect' not found"),
            std::string::npos)
      << diagnostics;
}

TEST(Registration, PassRegistrationIsIdempotent) {
  mlir::npu::registerAllPasses();
  mlir::npu::registerAllPasses();
  // canonicalize is the pass the lit smoke test runs; its presence proves the
  // registration took effect, and reaching this line proves the second call
  // did not abort on a duplicate pipeline.
  EXPECT_NE(mlir::PassInfo::lookup("canonicalize"), nullptr);
}

} // namespace
