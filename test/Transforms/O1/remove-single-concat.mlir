// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT

// -O1 hygiene (ADR 0056): a concatenation of one tensor is that tensor.

// RUN: npu-opt %s --canonicalize | FileCheck %s
// RUN: npu-opt %s --canonicalize="disable-patterns=npu-remove-single-concat" | not FileCheck %s

// CHECK-LABEL: func.func @single
// CHECK-NOT: npu.concat
// CHECK: return %arg0
func.func @single(%x: tensor<2x3xf32>) -> tensor<2x3xf32> {
  %0 = npu.concat %x {axis = 1 : i64} : (tensor<2x3xf32>) -> tensor<2x3xf32>
  return %0 : tensor<2x3xf32>
}
