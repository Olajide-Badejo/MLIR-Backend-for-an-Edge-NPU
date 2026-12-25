// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT

// -O1 hygiene (ADR 0056): a slice that keeps every element is its input; a
// slice that drops any is kept.

// RUN: npu-opt %s --canonicalize | FileCheck %s
// RUN: npu-opt %s --canonicalize="disable-patterns=npu-remove-whole-slice" | not FileCheck %s

// CHECK-LABEL: func.func @slices
// CHECK: %[[S:.*]] = npu.slice %arg0 {offsets = array<i64: 1, 0>, sizes = array<i64: 1, 3>}
// CHECK-NOT: npu.slice
// CHECK: return %arg0, %[[S]]
func.func @slices(%x: tensor<2x3xf32>) -> (tensor<2x3xf32>, tensor<1x3xf32>) {
  %0 = npu.slice %x {offsets = array<i64: 0, 0>, sizes = array<i64: 2, 3>} : (tensor<2x3xf32>) -> tensor<2x3xf32>
  %1 = npu.slice %x {offsets = array<i64: 1, 0>, sizes = array<i64: 1, 3>} : (tensor<2x3xf32>) -> tensor<1x3xf32>
  return %0, %1 : tensor<2x3xf32>, tensor<1x3xf32>
}
