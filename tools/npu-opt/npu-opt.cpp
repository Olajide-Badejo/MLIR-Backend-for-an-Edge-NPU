//===- npu-opt.cpp ---------------------------------------------*- C++ -*-===//
//
// This file is derived from mlir/examples/standalone/standalone-opt/
// standalone-opt.cpp in the LLVM project and keeps that file's licence.
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
//
// SPDX-FileCopyrightText: Copyright (c) LLVM Project contributors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The optimizer driver for this project: MlirOptMain over the registry that
// NPU/Registration.h defines. At P0 that registry is the upstream MLIR
// dialects, extensions and passes. Keeping the list in the library rather than
// here is what lets the unit tests check the registry the driver really uses.
//
//===----------------------------------------------------------------------===//

#include "NPU/Registration.h"

#include "mlir/IR/DialectRegistry.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"

int main(int argc, char **argv) {
  mlir::npu::registerAllPasses();

  mlir::DialectRegistry registry;
  mlir::npu::registerAllDialects(registry);

  return mlir::asMainReturnCode(
      mlir::MlirOptMain(argc, argv, "NPU optimizer driver\n", registry));
}
