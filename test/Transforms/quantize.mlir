// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT

// The quantization pass (ADR 0049) on a module that has each case of the
// INT8 policy: two convolutions sharing their input (one quantizer pair),
// a bias, a weight channel of zeros, one below the scale floor and one
// whose scale is a power of two, a matmul with constant weights (per
// channel along the last axis) and a matmul of two activations, which
// stays float. The expected numbers are worked out in the comments.

// RUN: npu-opt %s --npu-quantize="calibration=%S/Inputs/quantize.json config=minmax-symmetric" | FileCheck %s
// RUN: npu-opt %s --npu-quantize="calibration=%S/Inputs/quantize.json config=minmax-symmetric" | FileCheck %s --check-prefix=COUNT
// RUN: npu-opt %s --npu-quantize="calibration=%S/Inputs/quantize.json config=mse-asymmetric" | FileCheck %s --check-prefix=ASYM
// RUN: npu-opt %s --npu-quantize="calibration=%S/Inputs/quantize.json config=minmax-symmetric activations=false" | FileCheck %s --check-prefix=WEIGHTS
// RUN: npu-opt %s --npu-quantize="calibration=%S/Inputs/quantize.json config=minmax-symmetric" --npu-o0 | FileCheck %s --check-prefix=LOWER

// The input (arg0) gets one pair, scale 0.25, i8, read by both convolutions.
// CHECK-LABEL: func.func @main
// CHECK: %[[Q:.*]] = npu.quantize %arg0 {scales = array<f32: 2.500000e-01>, zero_points = array<i64: 0>} : tensor<1x2x2x2xf32> to tensor<1x2x2x2xi8>
// CHECK: %[[X:.*]] = npu.dequantize %[[Q]] {scales = array<f32: 2.500000e-01>, zero_points = array<i64: 0>} : tensor<1x2x2x2xi8> to tensor<1x2x2x2xf32>
//
// conv1's filter: channel 0 has max |w| = 1, so s = 1/127 = 0.00787402
// rounded up to f16, 1033 * 2^-17 = 0.00788116455; q = round(1 / s) = 127
// and round(-0.5 / s) = round(-63.44) = -63. Channel 1 is all zeros: the
// floor 2^-14 = 6.10351563e-05, q = 0.
// CHECK: %[[W1:.*]] = npu.constant dense<{{\[\[\[\[}}127]], {{\[\[}}-63]]], {{\[\[\[}}0]], {{\[\[}}0]]]]> : tensor<2x2x1x1xi8>
// CHECK: %[[DW1:.*]] = npu.dequantize %[[W1]] {axis = 0 : i64, scales = array<f32: 0.00788116455, 6.10351563E-5>, zero_points = array<i64: 0, 0>} : tensor<2x2x1x1xi8> to tensor<2x2x1x1xf32>
//
// conv1's bias at s_x * s_w: 0.25 * 0.00788116455 = 0.00197029114, q =
// round(0.5 / that) = round(253.77) = 254; 0.25 * 2^-14 = 2^-16, q =
// -0.25 * 2^16 = -16384.
// CHECK: %[[B1:.*]] = npu.constant dense<[254, -16384]> : tensor<2xi32>
// CHECK: %[[DB1:.*]] = npu.dequantize %[[B1]] {axis = 0 : i64, scales = array<f32: 0.00197029114, 1.52587891E-5>, zero_points = array<i64: 0, 0>} : tensor<2xi32> to tensor<2xf32>
// CHECK: %[[C1:.*]] = npu.conv2d %[[X]], %[[DW1]], %[[DB1]]
//
// conv2's filter: channel 0 has max |w| = 0.001, s = 0.001 / 127 is below
// the floor, so s = 2^-14 and q = round(16.38) = 16, round(-8.19) = -8;
// channel 1 has max 0.9921875 = 127 * 2^-7, s = 2^-7 exactly, q = 127, 64.
// CHECK: npu.constant dense<{{\[\[\[\[}}16]], {{\[\[}}-8]]], {{\[\[\[}}127]], {{\[\[}}64]]]]> : tensor<2x2x1x1xi8>
// CHECK: scales = array<f32: 6.10351563E-5, 7.812500e-03>
// CHECK: npu.conv2d %[[X]], %{{.*}} {
//
// The reshaped ReLU output (op:6) feeds the matmul with constant weights:
// ui8, scale 0.0625.
// CHECK: %[[F:.*]] = npu.reshape
// CHECK: %[[FQ:.*]] = npu.quantize %[[F]] {scales = array<f32: 6.250000e-02>, zero_points = array<i64: 0>} : tensor<2x4xf32> to tensor<2x4xui8>
// CHECK: %[[FD:.*]] = npu.dequantize %[[FQ]]
//
// The fc weights per output column (axis 1): column maxima 1, 2 and 0.5,
// scales 1033 * 2^-17, twice it, and half it (the f16 grid scales by
// powers of two exactly); q = 127, 127, 127 on the maxima and -127 for -1.
// CHECK: npu.constant dense<{{\[\[}}127, 0, 127], [0, 127, 0], [0, 0, 0], [-127, 0, 0]]> : tensor<4x3xi8>
// CHECK: {axis = 1 : i64, scales = array<f32: 0.00788116455, 0.0157623291, 0.00394058228>
// CHECK: npu.matmul %[[FD]], %{{.*}} : (tensor<2x4xf32>, tensor<4x3xf32>) -> tensor<2x3xf32>
//
// The matmul of two activations stays float: its operands are the plain
// reshapes, no dequantize.
// CHECK: %[[R2:.*]] = npu.reshape
// CHECK: npu.matmul %[[F]], %[[R2]] : (tensor<2x4xf32>, tensor<4x2xf32>) -> tensor<2x2xf32>

// Two pairs in all: the shared input and op:6.
// COUNT-COUNT-2: npu.quantize
// COUNT-NOT: npu.quantize

// mse-asymmetric reads the file's other parameters for op:6.
// ASYM: npu.quantize %{{.*}} {scales = array<f32: 1.250000e-01>, zero_points = array<i64: 3>} : tensor<2x4xf32> to tensor<2x4xui8>

// Weights only: no activation pair, the same weights and bias.
// WEIGHTS-NOT: npu.quantize
// WEIGHTS: npu.constant dense<[254, -16384]> : tensor<2xi32>
// WEIGHTS: npu.conv2d %arg0,
// WEIGHTS-NOT: npu.quantize

// The quantized module is IR the -O0 lowering lowers (ADR 0038): two
// FakeQuantize, int8 weights through Convert and Multiply.
// LOWER-COUNT-2: ovir.FakeQuantize
// LOWER-NOT: npu.
func.func @main(%x: tensor<1x2x2x2xf32>) -> (tensor<2x3xf32>, tensor<1x2x2x2xf32>, tensor<2x2xf32>) {
  %w1 = npu.constant dense<[[[[1.0]], [[-0.5]]], [[[0.0]], [[0.0]]]]> : tensor<2x2x1x1xf32>
  %b1 = npu.constant dense<[0.5, -0.25]> : tensor<2xf32>
  %c1 = npu.conv2d %x, %w1, %b1 {dilations = array<i64: 1, 1>, pads = array<i64: 0, 0, 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x2x2x2xf32>, tensor<2x2x1x1xf32>, tensor<2xf32>) -> tensor<1x2x2x2xf32>
  %r = npu.relu %c1 : (tensor<1x2x2x2xf32>) -> tensor<1x2x2x2xf32>
  %w2 = npu.constant dense<[[[[0.001]], [[-0.0005]]], [[[0.9921875]], [[0.5]]]]> : tensor<2x2x1x1xf32>
  %c2 = npu.conv2d %x, %w2 {dilations = array<i64: 1, 1>, pads = array<i64: 0, 0, 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x2x2x2xf32>, tensor<2x2x1x1xf32>) -> tensor<1x2x2x2xf32>
  %f = npu.reshape %r : tensor<1x2x2x2xf32> to tensor<2x4xf32>
  %fc = npu.constant dense<[[1.0, 0.0, 0.5], [0.0, 2.0, 0.0], [0.0, 0.0, 0.0], [-1.0, 0.0, 0.0]]> : tensor<4x3xf32>
  %m = npu.matmul %f, %fc : (tensor<2x4xf32>, tensor<4x3xf32>) -> tensor<2x3xf32>
  %r2 = npu.reshape %c2 : tensor<1x2x2x2xf32> to tensor<4x2xf32>
  %m2 = npu.matmul %f, %r2 : (tensor<2x4xf32>, tensor<4x2xf32>) -> tensor<2x2xf32>
  return %m, %c2, %m2 : tensor<2x3xf32>, tensor<1x2x2x2xf32>, tensor<2x2xf32>
}
