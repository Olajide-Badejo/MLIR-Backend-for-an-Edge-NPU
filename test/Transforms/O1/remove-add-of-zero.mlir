// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT

// -O1 hygiene (ADR 0056): adding a zero constant is the identity, on either
// side, unless the zero broadcasts the other operand to a larger shape.

// RUN: npu-opt %s --canonicalize | FileCheck %s
// RUN: npu-opt %s --canonicalize="disable-patterns=npu-remove-add-of-zero" | not FileCheck %s

// CHECK-LABEL: func.func @adds
// CHECK: %[[B:.*]] = npu.add %arg1, %{{.*}} : (tensor<3xf32>, tensor<2x3xf32>) -> tensor<2x3xf32>
// CHECK: %[[K:.*]] = npu.add %arg0, %{{.*}} : (tensor<2x3xf32>, tensor<3xf32>) -> tensor<2x3xf32>
// CHECK-NOT: npu.add
// CHECK: return %arg0, %arg0, %[[B]], %[[K]]
func.func @adds(%x: tensor<2x3xf32>, %y: tensor<3xf32>) -> (tensor<2x3xf32>, tensor<2x3xf32>, tensor<2x3xf32>, tensor<2x3xf32>) {
  %z = npu.constant dense<0.0> : tensor<3xf32>
  %zz = npu.constant dense<0.0> : tensor<2x3xf32>
  %h = npu.constant dense<[0.0, 0.5, 0.0]> : tensor<3xf32>
  %0 = npu.add %x, %z : (tensor<2x3xf32>, tensor<3xf32>) -> tensor<2x3xf32>
  %1 = npu.add %zz, %x : (tensor<2x3xf32>, tensor<2x3xf32>) -> tensor<2x3xf32>
  %2 = npu.add %y, %zz : (tensor<3xf32>, tensor<2x3xf32>) -> tensor<2x3xf32>
  %3 = npu.add %x, %h : (tensor<2x3xf32>, tensor<3xf32>) -> tensor<2x3xf32>
  return %0, %1, %2, %3 : tensor<2x3xf32>, tensor<2x3xf32>, tensor<2x3xf32>, tensor<2x3xf32>
}
