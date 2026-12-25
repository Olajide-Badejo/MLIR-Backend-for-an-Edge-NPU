// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT

// -O1 constant folding (ADR 0056): a reshape of a constant is a constant.

// RUN: npu-opt %s --canonicalize | FileCheck %s
// RUN: npu-opt %s --canonicalize="disable-patterns=npu-fold-constant-reshape" | not FileCheck %s

// CHECK-LABEL: func.func @fold
// CHECK-NOT: npu.reshape
// CHECK: %[[C:.*]] = npu.constant dense<{{\[\[}}1.000000e+00, 2.000000e+00, 3.000000e+00], [4.000000e+00, 5.000000e+00, 6.000000e+00]]> : tensor<2x3xf32>
// CHECK-NOT: npu.reshape
// CHECK: return %[[C]]
func.func @fold() -> tensor<2x3xf32> {
  %c = npu.constant dense<[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]> : tensor<6xf32>
  %0 = npu.reshape %c : tensor<6xf32> to tensor<2x3xf32>
  return %0 : tensor<2x3xf32>
}
