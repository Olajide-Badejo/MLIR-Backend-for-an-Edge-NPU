// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT

// The batch normalization fold of -O1 (ADR 0056) does not apply when the
// convolution has another reader, or when a parameter is not a constant.

// RUN: npu-opt %s --canonicalize --split-input-file | FileCheck %s

// CHECK-LABEL: func.func @two_readers
// CHECK: npu.conv2d
// CHECK: npu.batch_norm
func.func @two_readers(%x: tensor<1x1x2x2xf32>) -> (tensor<1x1x2x2xf32>, tensor<1x1x2x2xf32>) {
  %w = npu.constant dense<1.0> : tensor<1x1x1x1xf32>
  %p = npu.constant dense<1.0> : tensor<1xf32>
  %c = npu.conv2d %x, %w {dilations = array<i64: 1, 1>, group = 1 : i64, pads = array<i64: 0, 0, 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x1x2x2xf32>, tensor<1x1x1x1xf32>) -> tensor<1x1x2x2xf32>
  %y = npu.batch_norm %c, %p, %p, %p, %p {epsilon = 1.0 : f32} : (tensor<1x1x2x2xf32>, tensor<1xf32>, tensor<1xf32>, tensor<1xf32>, tensor<1xf32>) -> tensor<1x1x2x2xf32>
  return %c, %y : tensor<1x1x2x2xf32>, tensor<1x1x2x2xf32>
}

// -----

// CHECK-LABEL: func.func @argument_filter
// CHECK: npu.conv2d
// CHECK: npu.batch_norm
func.func @argument_filter(%x: tensor<1x1x2x2xf32>, %w: tensor<1x1x1x1xf32>) -> tensor<1x1x2x2xf32> {
  %p = npu.constant dense<1.0> : tensor<1xf32>
  %c = npu.conv2d %x, %w {dilations = array<i64: 1, 1>, group = 1 : i64, pads = array<i64: 0, 0, 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x1x2x2xf32>, tensor<1x1x1x1xf32>) -> tensor<1x1x2x2xf32>
  %y = npu.batch_norm %c, %p, %p, %p, %p {epsilon = 1.0 : f32} : (tensor<1x1x2x2xf32>, tensor<1xf32>, tensor<1xf32>, tensor<1xf32>, tensor<1xf32>) -> tensor<1x1x2x2xf32>
  return %y : tensor<1x1x2x2xf32>
}
