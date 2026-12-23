// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT

// The harness test, written at P0 before the npu dialect existed, and kept
// free of it on purpose: npu-opt was built, lit substitutes it, FileCheck is
// found in the LLVM tree, the internal shell runs the pipe, and a func module
// survives a parse, a pass and a print through the driver. When the dialect
// tests (test/Dialect/NPU) fail and this passes, the fault is in the dialect
// and not in the build.

// RUN: npu-opt %s | FileCheck %s --check-prefix=ROUNDTRIP
// RUN: npu-opt %s --canonicalize | FileCheck %s --check-prefix=CANON

// ROUNDTRIP-LABEL: func.func @add
// ROUNDTRIP: arith.addf %{{.*}}, %{{.*}} : tensor<1x4xf32>
// ROUNDTRIP: return
func.func @add(%arg0: tensor<1x4xf32>, %arg1: tensor<1x4xf32>) -> tensor<1x4xf32> {
  %0 = arith.addf %arg0, %arg1 : tensor<1x4xf32>
  return %0 : tensor<1x4xf32>
}

// Proves a registered upstream pass runs, not only the parser: x + 0 folds to
// x, so the addition and the constant both disappear.
// CANON-LABEL: func.func @add_zero
// CANON-NOT: arith.addi
// CANON: return %arg0 : i32
func.func @add_zero(%arg0: i32) -> i32 {
  %c0 = arith.constant 0 : i32
  %0 = arith.addi %arg0, %c0 : i32
  return %0 : i32
}
