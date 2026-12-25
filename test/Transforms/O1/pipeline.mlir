// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT

// The -O1 pipeline (ADR 0056): canonicalization, CSE and dead code removal
// on npu, then the -O0 lowering. Two equal relus become one (CSE), an
// unused one disappears (DCE, every npu op is pure), and the result is
// lowered to ovir. The second RUN line is -O0, which keeps all three.

// RUN: npu-opt %s --npu-o1 | FileCheck %s
// RUN: npu-opt %s --npu-o0 | FileCheck %s --check-prefix=O0

// CHECK-LABEL: func.func @hygiene
// CHECK-COUNT-1: ovir.Relu
// CHECK-NOT: ovir.Relu
// CHECK: ovir.Add
// O0-LABEL: func.func @hygiene
// O0-COUNT-3: ovir.Relu
func.func @hygiene(%x: tensor<2x3xf32>) -> tensor<2x3xf32> {
  %0 = npu.relu %x : (tensor<2x3xf32>) -> tensor<2x3xf32>
  %1 = npu.relu %x : (tensor<2x3xf32>) -> tensor<2x3xf32>
  %2 = npu.relu %x : (tensor<2x3xf32>) -> tensor<2x3xf32>
  %3 = npu.add %0, %1 : (tensor<2x3xf32>, tensor<2x3xf32>) -> tensor<2x3xf32>
  return %3 : tensor<2x3xf32>
}
