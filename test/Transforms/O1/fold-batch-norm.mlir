// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT

// -O1 hygiene (ADR 0056): an inference batch normalization of a
// convolution with constant parameters folds into the convolution. The
// second RUN line disables the pattern and requires the checks to fail, so
// the test is shown able to fail.

// RUN: npu-opt %s --canonicalize --mlir-print-debuginfo --mlir-print-local-scope | FileCheck %s
// RUN: npu-opt %s --canonicalize="disable-patterns=npu-fold-batch-norm-into-conv" --mlir-print-debuginfo --mlir-print-local-scope | not FileCheck %s

// Channel 0: k = 2 / sqrt(3 + 1) = 1, so W' = W = 1 and b' = (0.5 - 0.5) * 1
// + 0.25 = 0.25. Channel 1: k = 4 / sqrt(0 + 1) = 4, W' = 4 * 0.5 = 2 and
// b' = (1 - 3) * 4 + (-1) = -9. The convolution keeps its name.
// CHECK-LABEL: func.func @fold
// CHECK-NOT: npu.batch_norm
// CHECK-DAG: %[[W:.*]] = npu.constant dense<{{\[\[\[\[}}1.000000e+00]]], {{\[\[\[}}2.000000e+00]]]]> : tensor<2x1x1x1xf32>
// CHECK-DAG: %[[B:.*]] = npu.constant dense<[2.500000e-01, -9.000000e+00]> : tensor<2xf32>
// CHECK: %[[C:.*]] = npu.conv2d %arg0, %[[W]], %[[B]] {{.*}} loc("conv")
// CHECK-NOT: npu.batch_norm
// CHECK: return %[[C]]
func.func @fold(%x: tensor<1x1x2x2xf32>) -> tensor<1x2x2x2xf32> {
  %w = npu.constant dense<[[[[1.0]]], [[[0.5]]]]> : tensor<2x1x1x1xf32>
  %b = npu.constant dense<[0.5, 1.0]> : tensor<2xf32>
  %g = npu.constant dense<[2.0, 4.0]> : tensor<2xf32>
  %be = npu.constant dense<[0.25, -1.0]> : tensor<2xf32>
  %m = npu.constant dense<[0.5, 3.0]> : tensor<2xf32>
  %v = npu.constant dense<[3.0, 0.0]> : tensor<2xf32>
  %c = npu.conv2d %x, %w, %b {dilations = array<i64: 1, 1>, group = 1 : i64, pads = array<i64: 0, 0, 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x1x2x2xf32>, tensor<2x1x1x1xf32>, tensor<2xf32>) -> tensor<1x2x2x2xf32> loc("conv")
  %y = npu.batch_norm %c, %g, %be, %m, %v {epsilon = 1.0 : f32} : (tensor<1x2x2x2xf32>, tensor<2xf32>, tensor<2xf32>, tensor<2xf32>, tensor<2xf32>) -> tensor<1x2x2x2xf32>
  return %y : tensor<1x2x2x2xf32>
}
