// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT

// The hard sigmoid fold of -O2 (ADR 0058): hard_sigmoid(conv2d(x, W, b))
// with alpha = 0.25 and beta = 0.5 becomes clamp(conv2d(x, 0.25 W,
// 0.25 b + 0.5), 0, 1), with the constants changed in place and the clamp
// in the hard sigmoid's place, so no op moves (the COUNT prefix checks the
// order). Cases that do not qualify are left alone. Without the pass the
// checks fail (the second RUN line).

// RUN: npu-opt %s --npu-fold-hard-sigmoid --split-input-file | FileCheck %s
// RUN: npu-opt %s --split-input-file | not FileCheck %s

// W = [2, -4], b = [1, -2]: W' = [0.5, -1], b' = [0.25 + 0.5, -0.5 + 0.5].
// CHECK-LABEL: func.func @fold
// CHECK-NEXT: %[[W:.*]] = npu.constant dense<{{\[\[\[\[}}5.000000e-01]]], {{\[\[\[}}-1.000000e+00]]]]> : tensor<2x1x1x1xf32>
// CHECK-NEXT: %[[B:.*]] = npu.constant dense<[7.500000e-01, 0.000000e+00]> : tensor<2xf32>
// CHECK-NEXT: %[[C:.*]] = npu.conv2d %arg0, %[[W]], %[[B]]
// CHECK-NEXT: %[[H:.*]] = npu.clamp %[[C]] {max = 1.000000e+00 : f32, min = 0.000000e+00 : f32}
// CHECK-NEXT: npu.mul %[[H]], %arg0
// CHECK-NOT: npu.hard_sigmoid
func.func @fold(%x: tensor<1x2x1x1xf32>) -> tensor<1x2x1x1xf32> {
  %w = npu.constant dense<[[[[2.0]]], [[[-4.0]]]]> : tensor<2x1x1x1xf32>
  %b = npu.constant dense<[1.0, -2.0]> : tensor<2xf32>
  %c = npu.conv2d %x, %w, %b {dilations = array<i64: 1, 1>, group = 2 : i64, pads = array<i64: 0, 0, 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x2x1x1xf32>, tensor<2x1x1x1xf32>, tensor<2xf32>) -> tensor<1x2x1x1xf32>
  %h = npu.hard_sigmoid %c {alpha = 0.25 : f32, beta = 0.5 : f32} : (tensor<1x2x1x1xf32>) -> tensor<1x2x1x1xf32>
  %y = npu.mul %h, %x : (tensor<1x2x1x1xf32>, tensor<1x2x1x1xf32>) -> tensor<1x2x1x1xf32>
  return %y : tensor<1x2x1x1xf32>
}

// -----

// No bias: creating one would add an op, so the hard sigmoid stays.
// CHECK-LABEL: func.func @no_bias
// CHECK: npu.hard_sigmoid
func.func @no_bias(%x: tensor<1x2x1x1xf32>) -> tensor<1x2x1x1xf32> {
  %w = npu.constant dense<1.0> : tensor<2x1x1x1xf32>
  %c = npu.conv2d %x, %w {dilations = array<i64: 1, 1>, group = 2 : i64, pads = array<i64: 0, 0, 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x2x1x1xf32>, tensor<2x1x1x1xf32>) -> tensor<1x2x1x1xf32>
  %h = npu.hard_sigmoid %c {alpha = 0.25 : f32, beta = 0.5 : f32} : (tensor<1x2x1x1xf32>) -> tensor<1x2x1x1xf32>
  return %h : tensor<1x2x1x1xf32>
}

// -----

// The convolution has a second reader, which needs the unscaled value.
// CHECK-LABEL: func.func @two_readers
// CHECK: npu.hard_sigmoid
func.func @two_readers(%x: tensor<1x2x1x1xf32>) -> (tensor<1x2x1x1xf32>, tensor<1x2x1x1xf32>) {
  %w = npu.constant dense<1.0> : tensor<2x1x1x1xf32>
  %b = npu.constant dense<1.0> : tensor<2xf32>
  %c = npu.conv2d %x, %w, %b {dilations = array<i64: 1, 1>, group = 2 : i64, pads = array<i64: 0, 0, 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x2x1x1xf32>, tensor<2x1x1x1xf32>, tensor<2xf32>) -> tensor<1x2x1x1xf32>
  %h = npu.hard_sigmoid %c {alpha = 0.25 : f32, beta = 0.5 : f32} : (tensor<1x2x1x1xf32>) -> tensor<1x2x1x1xf32>
  return %h, %c : tensor<1x2x1x1xf32>, tensor<1x2x1x1xf32>
}

// -----

// The filter is shared with another convolution, so it cannot be scaled in
// place; and a hard sigmoid of an argument has no convolution to fold into.
// CHECK-LABEL: func.func @shared_filter
// CHECK-COUNT-2: npu.hard_sigmoid
func.func @shared_filter(%x: tensor<1x2x1x1xf32>) -> (tensor<1x2x1x1xf32>, tensor<1x2x1x1xf32>, tensor<1x2x1x1xf32>) {
  %w = npu.constant dense<1.0> : tensor<2x1x1x1xf32>
  %b = npu.constant dense<1.0> : tensor<2xf32>
  %b2 = npu.constant dense<2.0> : tensor<2xf32>
  %c = npu.conv2d %x, %w, %b {dilations = array<i64: 1, 1>, group = 2 : i64, pads = array<i64: 0, 0, 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x2x1x1xf32>, tensor<2x1x1x1xf32>, tensor<2xf32>) -> tensor<1x2x1x1xf32>
  %d = npu.conv2d %x, %w, %b2 {dilations = array<i64: 1, 1>, group = 2 : i64, pads = array<i64: 0, 0, 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x2x1x1xf32>, tensor<2x1x1x1xf32>, tensor<2xf32>) -> tensor<1x2x1x1xf32>
  %h = npu.hard_sigmoid %c {alpha = 0.25 : f32, beta = 0.5 : f32} : (tensor<1x2x1x1xf32>) -> tensor<1x2x1x1xf32>
  %a = npu.hard_sigmoid %x {alpha = 0.25 : f32, beta = 0.5 : f32} : (tensor<1x2x1x1xf32>) -> tensor<1x2x1x1xf32>
  return %h, %d, %a : tensor<1x2x1x1xf32>, tensor<1x2x1x1xf32>, tensor<1x2x1x1xf32>
}
