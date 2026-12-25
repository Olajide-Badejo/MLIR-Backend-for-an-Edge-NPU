// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT

// -O1 hygiene (ADR 0056): multiplying by a one constant is the identity, on
// either side, unless the one broadcasts the other operand.

// RUN: npu-opt %s --canonicalize | FileCheck %s
// RUN: npu-opt %s --canonicalize="disable-patterns=npu-remove-mul-by-one" | not FileCheck %s

// CHECK-LABEL: func.func @muls
// CHECK: %[[B:.*]] = npu.mul %arg1, %{{.*}} : (tensor<3xf32>, tensor<2x3xf32>) -> tensor<2x3xf32>
// CHECK-NOT: npu.mul
// CHECK: return %arg0, %arg0, %[[B]]
func.func @muls(%x: tensor<2x3xf32>, %y: tensor<3xf32>) -> (tensor<2x3xf32>, tensor<2x3xf32>, tensor<2x3xf32>) {
  %o = npu.constant dense<1.0> : tensor<3xf32>
  %oo = npu.constant dense<1.0> : tensor<2x3xf32>
  %0 = npu.mul %o, %x : (tensor<3xf32>, tensor<2x3xf32>) -> tensor<2x3xf32>
  %1 = npu.mul %x, %oo : (tensor<2x3xf32>, tensor<2x3xf32>) -> tensor<2x3xf32>
  %2 = npu.mul %y, %oo : (tensor<3xf32>, tensor<2x3xf32>) -> tensor<2x3xf32>
  return %0, %1, %2 : tensor<2x3xf32>, tensor<2x3xf32>, tensor<2x3xf32>
}
