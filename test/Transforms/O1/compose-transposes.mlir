// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT

// -O1 hygiene (ADR 0056): a transpose of a transpose is one transpose, with
// the permutations composed; when they cancel, the identity folds away.

// RUN: npu-opt %s --canonicalize | FileCheck %s
// RUN: npu-opt %s --canonicalize="disable-patterns=npu-compose-transposes" | not FileCheck %s

// p = (1, 2, 0), q = (2, 0, 1): r[i] = p[q[i]] = (0, 1, 2), the identity.
// p = (1, 2, 0), q = (1, 2, 0): r = (p[1], p[2], p[0]) = (2, 0, 1).
// CHECK-LABEL: func.func @compose
// CHECK: %[[T:.*]] = npu.transpose %arg0 {permutation = array<i64: 2, 0, 1>} : (tensor<2x3x4xf32>) -> tensor<4x2x3xf32>
// CHECK-NOT: npu.transpose
// CHECK: return %arg0, %[[T]]
func.func @compose(%x: tensor<2x3x4xf32>) -> (tensor<2x3x4xf32>, tensor<4x2x3xf32>) {
  %0 = npu.transpose %x {permutation = array<i64: 1, 2, 0>} : (tensor<2x3x4xf32>) -> tensor<3x4x2xf32>
  %1 = npu.transpose %0 {permutation = array<i64: 2, 0, 1>} : (tensor<3x4x2xf32>) -> tensor<2x3x4xf32>
  %2 = npu.transpose %0 {permutation = array<i64: 1, 2, 0>} : (tensor<3x4x2xf32>) -> tensor<4x2x3xf32>
  return %1, %2 : tensor<2x3x4xf32>, tensor<4x2x3xf32>
}
