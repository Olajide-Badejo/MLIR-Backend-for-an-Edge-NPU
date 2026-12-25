// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT

// -O1 constant folding (ADR 0056): a transpose of a constant is a constant.

// RUN: npu-opt %s --canonicalize | FileCheck %s
// RUN: npu-opt %s --canonicalize="disable-patterns=npu-fold-constant-transpose" | not FileCheck %s

// [[1, 2, 3], [4, 5, 6]] transposed is [[1, 4], [2, 5], [3, 6]]; a splat
// stays a splat.
// CHECK-LABEL: func.func @fold
// CHECK-NOT: npu.transpose
// CHECK-DAG: npu.constant dense<{{\[\[}}1.000000e+00, 4.000000e+00], [2.000000e+00, 5.000000e+00], [3.000000e+00, 6.000000e+00]]> : tensor<3x2xf32>
// CHECK-DAG: npu.constant dense<7> : tensor<3x2xi8>
// CHECK-NOT: npu.transpose
func.func @fold() -> (tensor<3x2xf32>, tensor<3x2xi8>) {
  %c = npu.constant dense<[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]> : tensor<2x3xf32>
  %s = npu.constant dense<7> : tensor<2x3xi8>
  %0 = npu.transpose %c {permutation = array<i64: 1, 0>} : (tensor<2x3xf32>) -> tensor<3x2xf32>
  %1 = npu.transpose %s {permutation = array<i64: 1, 0>} : (tensor<2x3xi8>) -> tensor<3x2xi8>
  return %0, %1 : tensor<3x2xf32>, tensor<3x2xi8>
}
