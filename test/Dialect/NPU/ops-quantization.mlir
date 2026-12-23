// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT

// npu.quantize and npu.dequantize (ADR 0024): per tensor and per channel,
// i8, ui8 and an i32 bias, and the quantized convolution pattern they make
// with a float op. Each custom form round trips and the generic form parses
// back.

// RUN: npu-opt %s | npu-opt | FileCheck %s
// RUN: npu-opt %s --mlir-print-op-generic | npu-opt | FileCheck %s
// RUN: npu-opt %s --mlir-print-op-generic | FileCheck %s --check-prefix=GENERIC

// An activation, per tensor, through a quantize and dequantize pair: the
// pattern that lowers to one FakeQuantize.
// CHECK-LABEL: func.func @activation
// CHECK: npu.quantize %{{.*}} {scales = array<f32: 2.350000e-02>, zero_points = array<i64: -3>} : tensor<1x64x56x56xf32> to tensor<1x64x56x56xi8>
// CHECK: npu.dequantize %{{.*}} {scales = array<f32: 2.350000e-02>, zero_points = array<i64: -3>} : tensor<1x64x56x56xi8> to tensor<1x64x56x56xf32>
// CHECK: npu.quantize %{{.*}} {scales = array<f32: 5.000000e-02>, zero_points = array<i64: 128>} : tensor<1x8xf16> to tensor<1x8xui8>
// GENERIC: "npu.quantize"(%{{.*}}) <{scales = array<f32: 2.350000e-02>, zero_points = array<i64: -3>}> : (tensor<1x64x56x56xf32>) -> tensor<1x64x56x56xi8>
func.func @activation(%x: tensor<1x64x56x56xf32>, %h: tensor<1x8xf16>) -> tensor<1x64x56x56xf32> {
  %q = npu.quantize %x {scales = array<f32: 0.0235>, zero_points = array<i64: -3>} : tensor<1x64x56x56xf32> to tensor<1x64x56x56xi8>
  %d = npu.dequantize %q {scales = array<f32: 0.0235>, zero_points = array<i64: -3>} : tensor<1x64x56x56xi8> to tensor<1x64x56x56xf32>
  %u = npu.quantize %h {scales = array<f32: 0.05>, zero_points = array<i64: 128>} : tensor<1x8xf16> to tensor<1x8xui8>
  return %d : tensor<1x64x56x56xf32>
}

// A quantized convolution: per channel i8 weights, a per tensor activation
// and an i32 bias whose scale is the product of the two.
// CHECK-LABEL: func.func @quantized_conv
// CHECK: npu.dequantize %{{.*}} {scales = array<f32: 2.000000e-02>, zero_points = array<i64: 5>} : tensor<1x3x8x8xi8> to tensor<1x3x8x8xf32>
// CHECK: npu.dequantize %{{.*}} {axis = 0 : i64, scales = array<f32: 0.00999999977, 3.000000e-02>, zero_points = array<i64: 0, 0>} : tensor<2x3x3x3xi8> to tensor<2x3x3x3xf32>
// CHECK: npu.dequantize %{{.*}} {axis = 0 : i64, scales = array<f32: 2.000000e-04, 6.000000e-04>, zero_points = array<i64: 0, 0>} : tensor<2xi32> to tensor<2xf32>
// CHECK: npu.conv2d
// GENERIC: "npu.dequantize"(%{{.*}}) <{axis = 0 : i64, scales = array<f32: 0.00999999977, 3.000000e-02>, zero_points = array<i64: 0, 0>}> : (tensor<2x3x3x3xi8>) -> tensor<2x3x3x3xf32>
func.func @quantized_conv(%xq: tensor<1x3x8x8xi8>) -> tensor<1x2x8x8xf32> {
  %wq = npu.constant dense<1> : tensor<2x3x3x3xi8>
  %bq = npu.constant dense<[100, -40]> : tensor<2xi32>
  %x = npu.dequantize %xq {scales = array<f32: 0.02>, zero_points = array<i64: 5>} : tensor<1x3x8x8xi8> to tensor<1x3x8x8xf32>
  %w = npu.dequantize %wq {axis = 0 : i64, scales = array<f32: 0.01, 0.03>, zero_points = array<i64: 0, 0>} : tensor<2x3x3x3xi8> to tensor<2x3x3x3xf32>
  %b = npu.dequantize %bq {axis = 0 : i64, scales = array<f32: 0.0002, 0.0006>, zero_points = array<i64: 0, 0>} : tensor<2xi32> to tensor<2xf32>
  %y = npu.conv2d %x, %w, %b {strides = array<i64: 1, 1>, pads = array<i64: 1, 1, 1, 1>, dilations = array<i64: 1, 1>} : (tensor<1x3x8x8xf32>, tensor<2x3x3x3xf32>, tensor<2xf32>) -> tensor<1x2x8x8xf32>
  return %y : tensor<1x2x8x8xf32>
}
