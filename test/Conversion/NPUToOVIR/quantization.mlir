// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT

// The quantization patterns of ADR 0024, lowered at -O0 (ADR 0033): an
// activation quantize and dequantize pair becomes one FakeQuantize; 8 bit
// weights become a Convert, a Subtract of the zero point (when it is not 0)
// and a Multiply by the scale; an i32 bias folds into one float constant.

// RUN: npu-opt %s --split-input-file --npu-o0 | FileCheck %s
// RUN: npu-opt %s --split-input-file --npu-o0 | npu-opt --split-input-file --verify-each | FileCheck %s

// Per tensor: the limits are s * (qmin - z) and s * (qmax - z), here
// 0.5 * (-128 - 2) = -65 and 0.5 * (127 - 2) = 62.5, as rank 0 tensors;
// levels is 256 for i8.
// CHECK-LABEL: func.func @activation_per_tensor
// CHECK-DAG: %[[LO:.*]] = ovir.Constant dense<-6.500000e+01> : tensor<f16>
// CHECK-DAG: %[[HI:.*]] = ovir.Constant dense<6.250000e+01> : tensor<f16>
// CHECK: ovir.FakeQuantize %{{.*}}, %[[LO]], %[[HI]], %[[LO]], %[[HI]] {levels = 256 : i64} : (tensor<1x8xf16>, tensor<f16>, tensor<f16>, tensor<f16>, tensor<f16>) -> tensor<1x8xf16>
// CHECK-NOT: npu.
func.func @activation_per_tensor(%x: tensor<1x8xf32>) -> tensor<1x8xf32> {
  %q = npu.quantize %x {scales = array<f32: 0.5>, zero_points = array<i64: 2>} : tensor<1x8xf32> to tensor<1x8xi8>
  %0 = npu.dequantize %q {scales = array<f32: 0.5>, zero_points = array<i64: 2>} : tensor<1x8xi8> to tensor<1x8xf32>
  return %0 : tensor<1x8xf32>
}

// -----

// Per channel on axis 1 with u8 storage: limits shaped [1, C, 1, 1], levels
// 256 from 0 to 255.
// CHECK-LABEL: func.func @activation_per_channel
// CHECK-DAG: %[[LO:.*]] = ovir.Constant dense<{{\[\[\[\[}}-1.000000e+00]], {{\[\[}}0.000000e+00]]]]> : tensor<1x2x1x1xf16>
// CHECK-DAG: %[[HI:.*]] = ovir.Constant dense<{{\[\[\[\[}}2.540000e+02]], {{\[\[}}2.550000e+02]]]]> : tensor<1x2x1x1xf16>
// CHECK: ovir.FakeQuantize %{{.*}}, %[[LO]], %[[HI]], %[[LO]], %[[HI]] {levels = 256 : i64} : (tensor<1x2x3x3xf16>, tensor<1x2x1x1xf16>, tensor<1x2x1x1xf16>, tensor<1x2x1x1xf16>, tensor<1x2x1x1xf16>) -> tensor<1x2x3x3xf16>
func.func @activation_per_channel(%x: tensor<1x2x3x3xf32>) -> tensor<1x2x3x3xf32> {
  %q = npu.quantize %x {axis = 1 : i64, scales = array<f32: 1.0, 1.0>, zero_points = array<i64: 1, 0>} : tensor<1x2x3x3xf32> to tensor<1x2x3x3xui8>
  %0 = npu.dequantize %q {axis = 1 : i64, scales = array<f32: 1.0, 1.0>, zero_points = array<i64: 1, 0>} : tensor<1x2x3x3xui8> to tensor<1x2x3x3xf32>
  return %0 : tensor<1x2x3x3xf32>
}

// -----

// One quantize read by two dequantizes with its parameters: one
// FakeQuantize each.
// CHECK-LABEL: func.func @two_readers
// CHECK-COUNT-2: ovir.FakeQuantize
func.func @two_readers(%x: tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>) {
  %q = npu.quantize %x {scales = array<f32: 0.25>, zero_points = array<i64: 0>} : tensor<4xf32> to tensor<4xi8>
  %0 = npu.dequantize %q {scales = array<f32: 0.25>, zero_points = array<i64: 0>} : tensor<4xi8> to tensor<4xf32>
  %1 = npu.dequantize %q {scales = array<f32: 0.25>, zero_points = array<i64: 0>} : tensor<4xi8> to tensor<4xf32>
  return %0, %1 : tensor<4xf32>, tensor<4xf32>
}

// -----

// Weights with a zero point: the i8 constant stays i8 in the IR, then
// Convert, Subtract and Multiply, per channel on axis 0.
// CHECK-LABEL: func.func @weights_with_zero_point
// CHECK: %[[Q:.*]] = ovir.Constant dense<{{\[\[}}1, 2], [3, 4]]> : tensor<2x2xi8>
// CHECK: %[[F:.*]] = ovir.Convert %[[Q]] {destination_type = f16} : (tensor<2x2xi8>) -> tensor<2x2xf16>
// CHECK: %[[Z:.*]] = ovir.Constant dense<{{\[\[}}1.000000e+00], [-1.000000e+00]]> : tensor<2x1xf16>
// CHECK: %[[D:.*]] = ovir.Subtract %[[F]], %[[Z]] : (tensor<2x2xf16>, tensor<2x1xf16>) -> tensor<2x2xf16>
// CHECK: %[[S:.*]] = ovir.Constant dense<{{\[\[}}5.000000e-01], [2.500000e-01]]> : tensor<2x1xf16>
// CHECK: ovir.Multiply %[[D]], %[[S]] : (tensor<2x2xf16>, tensor<2x1xf16>) -> tensor<2x2xf16>
func.func @weights_with_zero_point(%x: tensor<2x2xf32>) -> tensor<2x2xf32> {
  %q = npu.constant dense<[[1, 2], [3, 4]]> : tensor<2x2xi8>
  %w = npu.dequantize %q {axis = 0 : i64, scales = array<f32: 0.5, 0.25>, zero_points = array<i64: 1, -1>} : tensor<2x2xi8> to tensor<2x2xf32>
  %0 = npu.matmul %x, %w : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
  return %0 : tensor<2x2xf32>
}

// -----

// A zero point of 0 needs no Subtract.
// CHECK-LABEL: func.func @weights_symmetric
// CHECK: %[[F:.*]] = ovir.Convert %{{.*}} {destination_type = f16} : (tensor<4xi8>) -> tensor<4xf16>
// CHECK-NOT: ovir.Subtract
// CHECK: %[[S:.*]] = ovir.Constant dense<1.250000e-01> : tensor<f16>
// CHECK: ovir.Multiply %[[F]], %[[S]] : (tensor<4xf16>, tensor<f16>) -> tensor<4xf16>
func.func @weights_symmetric(%x: tensor<4xf32>) -> tensor<4xf32> {
  %q = npu.constant dense<[-128, -1, 0, 127]> : tensor<4xi8>
  %w = npu.dequantize %q {scales = array<f32: 0.125>, zero_points = array<i64: 0>} : tensor<4xi8> to tensor<4xf32>
  %0 = npu.add %x, %w : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
  return %0 : tensor<4xf32>
}

// -----

// An i32 bias folds into one float constant, (q - z) * s in double rounded
// once: 70000 steps would overflow f16 if converted first, but
// 70000 * 0.001 = 70 does not. Per channel: (q - z) * s for each channel.
// CHECK-LABEL: func.func @bias
// CHECK: %[[B:.*]] = ovir.Constant dense<[7.000000e+01, -2.000000e+00]> : tensor<2xf16>
// CHECK-NOT: ovir.Convert %{{.*}} {destination_type = f16} : (tensor<2xi32>)
// CHECK: ovir.Add %{{.*}}, %[[B]]
func.func @bias(%x: tensor<1x2xf32>) -> tensor<1x2xf32> {
  %q = npu.constant dense<[70000, -1]> : tensor<2xi32>
  %b = npu.dequantize %q {axis = 0 : i64, scales = array<f32: 0.001, 2.0>, zero_points = array<i64: 0, 0>} : tensor<2xi32> to tensor<2xf32>
  %0 = npu.add %x, %b : (tensor<1x2xf32>, tensor<2xf32>) -> tensor<1x2xf32>
  return %0 : tensor<1x2xf32>
}
