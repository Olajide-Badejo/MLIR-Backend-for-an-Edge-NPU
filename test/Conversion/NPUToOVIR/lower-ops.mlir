// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT

// Every npu op lowers, at -O0 (f16), to the ovir ops ADR 0033 names. One
// function per op or pattern; the function boundary converts are checked in
// precision.mlir and the quantization patterns in quantization.mlir.

// RUN: npu-opt %s --npu-o0 | FileCheck %s
// RUN: npu-opt %s --npu-o0 | npu-opt --verify-each | FileCheck %s

// CHECK-LABEL: func.func @constant
// CHECK: %[[C:.*]] = ovir.Constant dense<[1.000000e+00, 2.500000e-01]> : tensor<2xf16>
// CHECK: ovir.Convert %[[C]] {destination_type = f32}
func.func @constant() -> tensor<2xf32> {
  %0 = npu.constant dense<[1.0, 0.25]> : tensor<2xf32>
  return %0 : tensor<2xf32>
}

// CHECK-LABEL: func.func @binary
// CHECK: %[[X:.*]] = ovir.Convert %arg0 {destination_type = f16}
// CHECK: %[[B:.*]] = ovir.Convert %arg1 {destination_type = f16}
// CHECK: %[[S:.*]] = ovir.Add %[[X]], %[[B]] : (tensor<1x197x192xf16>, tensor<192xf16>) -> tensor<1x197x192xf16>
// CHECK: ovir.Multiply %[[S]], %[[B]] : (tensor<1x197x192xf16>, tensor<192xf16>) -> tensor<1x197x192xf16>
func.func @binary(%x: tensor<1x197x192xf32>, %b: tensor<192xf32>) -> tensor<1x197x192xf32> {
  %0 = npu.add %x, %b : (tensor<1x197x192xf32>, tensor<192xf32>) -> tensor<1x197x192xf32>
  %1 = npu.mul %0, %b : (tensor<1x197x192xf32>, tensor<192xf32>) -> tensor<1x197x192xf32>
  return %1 : tensor<1x197x192xf32>
}

// CHECK-LABEL: func.func @unary
// CHECK: %[[R:.*]] = ovir.Relu %{{.*}} : (tensor<1x16x4x4xf16>) -> tensor<1x16x4x4xf16>
// CHECK: %[[C:.*]] = ovir.Clamp %[[R]] {max = 6.000000e+00 : f64, min = 0.000000e+00 : f64}
// CHECK: %[[S:.*]] = ovir.Sigmoid %[[C]]
// CHECK: %[[H:.*]] = ovir.HSigmoid %[[S]]
// CHECK: %[[W:.*]] = ovir.HSwish %[[H]]
// CHECK: ovir.Gelu %[[W]] : (tensor<1x16x4x4xf16>) -> tensor<1x16x4x4xf16>
func.func @unary(%x: tensor<1x16x4x4xf32>) -> tensor<1x16x4x4xf32> {
  %0 = npu.relu %x : (tensor<1x16x4x4xf32>) -> tensor<1x16x4x4xf32>
  %1 = npu.clamp %0 {min = 0.0 : f32, max = 6.0 : f32} : (tensor<1x16x4x4xf32>) -> tensor<1x16x4x4xf32>
  %2 = npu.sigmoid %1 : (tensor<1x16x4x4xf32>) -> tensor<1x16x4x4xf32>
  %3 = npu.hard_sigmoid %2 {alpha = 0.166666672 : f32, beta = 5.000000e-01 : f32} : (tensor<1x16x4x4xf32>) -> tensor<1x16x4x4xf32>
  %4 = npu.hard_swish %3 : (tensor<1x16x4x4xf32>) -> tensor<1x16x4x4xf32>
  %5 = npu.gelu %4 : (tensor<1x16x4x4xf32>) -> tensor<1x16x4x4xf32>
  return %5 : tensor<1x16x4x4xf32>
}

// A convolution with a bias: Convolution, the bias reshaped to [1, C, 1, 1]
// as a constant (no bytes move), and an Add. ONNX pads (top, left, bottom,
// right) become pads_begin and pads_end.
// CHECK-LABEL: func.func @conv2d
// CHECK: %[[W:.*]] = ovir.Constant dense<5.000000e-01> : tensor<4x3x3x3xf16>
// CHECK: %[[Y:.*]] = ovir.Convolution %{{.*}}, %[[W]] {dilations = array<i64: 2, 1>, pads_begin = array<i64: 1, 0>, pads_end = array<i64: 2, 1>, strides = array<i64: 1, 2>} : (tensor<1x3x8x8xf16>, tensor<4x3x3x3xf16>) -> tensor<1x4x7x4xf16>
// CHECK: %[[B:.*]] = ovir.Constant dense<{{\[\[\[\[}}1.000000e+00]], {{\[\[}}2.000000e+00]], {{\[\[}}3.000000e+00]], {{\[\[}}4.000000e+00]]]]> : tensor<1x4x1x1xf16>
// CHECK: ovir.Add %[[Y]], %[[B]] : (tensor<1x4x7x4xf16>, tensor<1x4x1x1xf16>) -> tensor<1x4x7x4xf16>
// CHECK-NOT: tensor<4xf16>
func.func @conv2d(%x: tensor<1x3x8x8xf32>) -> tensor<1x4x7x4xf32> {
  %w = npu.constant dense<0.5> : tensor<4x3x3x3xf32>
  %b = npu.constant dense<[1.0, 2.0, 3.0, 4.0]> : tensor<4xf32>
  %0 = npu.conv2d %x, %w, %b {dilations = array<i64: 2, 1>, group = 1 : i64, pads = array<i64: 1, 0, 2, 1>, strides = array<i64: 1, 2>} : (tensor<1x3x8x8xf32>, tensor<4x3x3x3xf32>, tensor<4xf32>) -> tensor<1x4x7x4xf32>
  return %0 : tensor<1x4x7x4xf32>
}

// A depthwise convolution without a bias: GroupConvolution, with the filter
// [C, 1, kH, kW] as [C, 1, 1, kH, kW].
// CHECK-LABEL: func.func @depthwise
// CHECK: %[[W:.*]] = ovir.Constant dense<2.500000e-01> : tensor<8x1x1x3x3xf16>
// CHECK: ovir.GroupConvolution %{{.*}}, %[[W]] {dilations = array<i64: 1, 1>, pads_begin = array<i64: 1, 1>, pads_end = array<i64: 1, 1>, strides = array<i64: 2, 2>} : (tensor<1x8x8x8xf16>, tensor<8x1x1x3x3xf16>) -> tensor<1x8x4x4xf16>
// CHECK-NOT: ovir.Add
func.func @depthwise(%x: tensor<1x8x8x8xf32>) -> tensor<1x8x4x4xf32> {
  %w = npu.constant dense<0.25> : tensor<8x1x3x3xf32>
  %0 = npu.conv2d %x, %w {dilations = array<i64: 1, 1>, group = 8 : i64, pads = array<i64: 1, 1, 1, 1>, strides = array<i64: 2, 2>} : (tensor<1x8x8x8xf32>, tensor<8x1x3x3xf32>) -> tensor<1x8x4x4xf32>
  return %0 : tensor<1x8x4x4xf32>
}

// A filter and a bias that are not constants are reshaped by ovir.Reshape.
// CHECK-LABEL: func.func @grouped_computed_weights
// CHECK: %[[FS:.*]] = ovir.Constant dense<[2, 2, 2, 3, 3]> : tensor<5xi64>
// CHECK: %[[F:.*]] = ovir.Reshape %{{.*}}, %[[FS]] {special_zero = false} : (tensor<4x2x3x3xf16>, tensor<5xi64>) -> tensor<2x2x2x3x3xf16>
// CHECK: %[[Y:.*]] = ovir.GroupConvolution %{{.*}}, %[[F]]
// CHECK: %[[BS:.*]] = ovir.Constant dense<[1, 4, 1, 1]> : tensor<4xi64>
// CHECK: %[[B:.*]] = ovir.Reshape %{{.*}}, %[[BS]] {special_zero = false} : (tensor<4xf16>, tensor<4xi64>) -> tensor<1x4x1x1xf16>
// CHECK: ovir.Add %[[Y]], %[[B]]
func.func @grouped_computed_weights(%x: tensor<1x4x5x5xf32>, %w: tensor<4x2x3x3xf32>, %b: tensor<4xf32>) -> tensor<1x4x3x3xf32> {
  %0 = npu.conv2d %x, %w, %b {dilations = array<i64: 1, 1>, group = 2 : i64, pads = array<i64: 0, 0, 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x4x5x5xf32>, tensor<4x2x3x3xf32>, tensor<4xf32>) -> tensor<1x4x3x3xf32>
  return %0 : tensor<1x4x3x3xf32>
}

// CHECK-LABEL: func.func @pools
// CHECK: %[[M:.*]] = ovir.MaxPool %{{.*}} {kernel = array<i64: 3, 3>, pads_begin = array<i64: 1, 0>, pads_end = array<i64: 1, 2>, strides = array<i64: 2, 2>} : (tensor<1x4x8x8xf16>) -> tensor<1x4x4x4xf16>
// CHECK: ovir.AvgPool %[[M]] {exclude_pad = true, kernel = array<i64: 4, 4>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x4x4x4xf16>) -> tensor<1x4x1x1xf16>
func.func @pools(%x: tensor<1x4x8x8xf32>) -> tensor<1x4x1x1xf32> {
  %0 = npu.max_pool2d %x {kernel = array<i64: 3, 3>, pads = array<i64: 1, 0, 1, 2>, strides = array<i64: 2, 2>} : (tensor<1x4x8x8xf32>) -> tensor<1x4x4x4xf32>
  %1 = npu.avg_pool2d %0 {kernel = array<i64: 4, 4>, pads = array<i64: 0, 0, 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x4x4x4xf32>) -> tensor<1x4x1x1xf32>
  return %1 : tensor<1x4x1x1xf32>
}

// CHECK-LABEL: func.func @matmul
// CHECK: ovir.MatMul %{{.*}}, %{{.*}} : (tensor<1x197x192xf16>, tensor<192x576xf16>) -> tensor<1x197x576xf16>
func.func @matmul(%x: tensor<1x197x192xf32>, %w: tensor<192x576xf32>) -> tensor<1x197x576xf32> {
  %0 = npu.matmul %x, %w : (tensor<1x197x192xf32>, tensor<192x576xf32>) -> tensor<1x197x576xf32>
  return %0 : tensor<1x197x576xf32>
}

// CHECK-LABEL: func.func @batch_norm
// CHECK: ovir.BatchNormInference %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} {epsilon = 9.9999997473787516E-6 : f64} : (tensor<1x8x4x4xf16>, tensor<8xf16>, tensor<8xf16>, tensor<8xf16>, tensor<8xf16>) -> tensor<1x8x4x4xf16>
func.func @batch_norm(%x: tensor<1x8x4x4xf32>, %c: tensor<8xf32>) -> tensor<1x8x4x4xf32> {
  %0 = npu.batch_norm %x, %c, %c, %c, %c {epsilon = 9.99999974E-6 : f32} : (tensor<1x8x4x4xf32>, tensor<8xf32>, tensor<8xf32>, tensor<8xf32>, tensor<8xf32>) -> tensor<1x8x4x4xf32>
  return %0 : tensor<1x8x4x4xf32>
}

// Layer norm: MVN over the last axis, epsilon inside the root, then the
// scale and the bias.
// CHECK-LABEL: func.func @layer_norm
// CHECK: %[[A:.*]] = ovir.Constant dense<-1> : tensor<1xi64>
// CHECK: %[[N:.*]] = ovir.MVN %{{.*}}, %[[A]] {eps = 9.99999997E-7 : f32, eps_mode = "inside_sqrt", normalize_variance = true} : (tensor<1x197x192xf16>, tensor<1xi64>) -> tensor<1x197x192xf16>
// CHECK: %[[M:.*]] = ovir.Multiply %[[N]], %{{.*}} : (tensor<1x197x192xf16>, tensor<192xf16>) -> tensor<1x197x192xf16>
// CHECK: ovir.Add %[[M]], %{{.*}} : (tensor<1x197x192xf16>, tensor<192xf16>) -> tensor<1x197x192xf16>
func.func @layer_norm(%x: tensor<1x197x192xf32>, %s: tensor<192xf32>, %b: tensor<192xf32>) -> tensor<1x197x192xf32> {
  %0 = npu.layer_norm %x, %s, %b {epsilon = 9.99999997E-7 : f32} : (tensor<1x197x192xf32>, tensor<192xf32>, tensor<192xf32>) -> tensor<1x197x192xf32>
  return %0 : tensor<1x197x192xf32>
}

// CHECK-LABEL: func.func @attention
// CHECK: ovir.ScaledDotProductAttention %{{.*}}, %{{.*}}, %{{.*}} {causal = false} : (tensor<1x3x197x64xf16>, tensor<1x3x197x64xf16>, tensor<1x3x197x64xf16>) -> tensor<1x3x197x64xf16>
func.func @attention(%q: tensor<1x3x197x64xf32>) -> tensor<1x3x197x64xf32> {
  %0 = npu.scaled_dot_product_attention %q, %q, %q : (tensor<1x3x197x64xf32>, tensor<1x3x197x64xf32>, tensor<1x3x197x64xf32>) -> tensor<1x3x197x64xf32>
  return %0 : tensor<1x3x197x64xf32>
}

// CHECK-LABEL: func.func @data_movement
// CHECK: %[[S:.*]] = ovir.Constant dense<[1, 2, 4, 2]> : tensor<4xi64>
// CHECK: %[[R:.*]] = ovir.Reshape %{{.*}}, %[[S]] {special_zero = false} : (tensor<1x8x2xf16>, tensor<4xi64>) -> tensor<1x2x4x2xf16>
// CHECK: %[[O:.*]] = ovir.Constant dense<[0, 3, 1, 2]> : tensor<4xi64>
// CHECK: %[[T:.*]] = ovir.Transpose %[[R]], %[[O]] : (tensor<1x2x4x2xf16>, tensor<4xi64>) -> tensor<1x2x2x4xf16>
// CHECK: %[[C:.*]] = ovir.Concat %[[T]], %[[T]] {axis = 1 : i64} : (tensor<1x2x2x4xf16>, tensor<1x2x2x4xf16>) -> tensor<1x4x2x4xf16>
// CHECK: %[[B:.*]] = ovir.Constant dense<[0, 1, 0, 2]> : tensor<4xi64>
// CHECK: %[[E:.*]] = ovir.Constant dense<[1, 3, 2, 3]> : tensor<4xi64>
// CHECK: %[[P:.*]] = ovir.Constant dense<1> : tensor<4xi64>
// CHECK: ovir.Slice %[[C]], %[[B]], %[[E]], %[[P]] : (tensor<1x4x2x4xf16>, tensor<4xi64>, tensor<4xi64>, tensor<4xi64>) -> tensor<1x2x2x1xf16>
func.func @data_movement(%x: tensor<1x8x2xf32>) -> tensor<1x2x2x1xf32> {
  %0 = npu.reshape %x : tensor<1x8x2xf32> to tensor<1x2x4x2xf32>
  %1 = npu.transpose %0 {permutation = array<i64: 0, 3, 1, 2>} : (tensor<1x2x4x2xf32>) -> tensor<1x2x2x4xf32>
  %2 = npu.concat %1, %1 {axis = 1 : i64} : (tensor<1x2x2x4xf32>, tensor<1x2x2x4xf32>) -> tensor<1x4x2x4xf32>
  %3 = npu.slice %2 {offsets = array<i64: 0, 1, 0, 2>, sizes = array<i64: 1, 2, 2, 1>} : (tensor<1x4x2x4xf32>) -> tensor<1x2x2x1xf32>
  return %3 : tensor<1x2x2x1xf32>
}
