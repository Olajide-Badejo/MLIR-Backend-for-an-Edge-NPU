// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT

// conv2d and the two pools on the suite's own shapes: each custom form round
// trips and the generic form parses back.

// RUN: npu-opt %s | npu-opt | FileCheck %s
// RUN: npu-opt %s --mlir-print-op-generic | npu-opt | FileCheck %s
// RUN: npu-opt %s --mlir-print-op-generic | FileCheck %s --check-prefix=GENERIC

// resnet18's stem: 224, kernel 7, stride 2, pads 3 gives 112.
// CHECK-LABEL: func.func @conv
// CHECK: npu.conv2d %{{.*}}, %{{.*}}, %{{.*}} {dilations = array<i64: 1, 1>, pads = array<i64: 3, 3, 3, 3>, strides = array<i64: 2, 2>} : (tensor<1x3x224x224xf32>, tensor<64x3x7x7xf32>, tensor<64xf32>) -> tensor<1x64x112x112xf32>
// GENERIC: "npu.conv2d"(%{{.*}}, %{{.*}}, %{{.*}}) <{dilations = array<i64: 1, 1>, group = 1 : i64, pads = array<i64: 3, 3, 3, 3>, strides = array<i64: 2, 2>}> : (tensor<1x3x224x224xf32>, tensor<64x3x7x7xf32>, tensor<64xf32>) -> tensor<1x64x112x112xf32>
func.func @conv(%x: tensor<1x3x224x224xf32>, %w: tensor<64x3x7x7xf32>, %b: tensor<64xf32>) -> tensor<1x64x112x112xf32> {
  %0 = npu.conv2d %x, %w, %b {strides = array<i64: 2, 2>, pads = array<i64: 3, 3, 3, 3>, dilations = array<i64: 1, 1>} : (tensor<1x3x224x224xf32>, tensor<64x3x7x7xf32>, tensor<64xf32>) -> tensor<1x64x112x112xf32>
  return %0 : tensor<1x64x112x112xf32>
}

// A depthwise convolution (group = channels) with no bias, in f16.
// CHECK-LABEL: func.func @depthwise
// CHECK: npu.conv2d %{{.*}}, %{{.*}} {dilations = array<i64: 1, 1>, group = 96 : i64, pads = array<i64: 2, 2, 2, 2>, strides = array<i64: 2, 2>} : (tensor<1x96x28x28xf16>, tensor<96x1x5x5xf16>) -> tensor<1x96x14x14xf16>
func.func @depthwise(%x: tensor<1x96x28x28xf16>, %w: tensor<96x1x5x5xf16>) -> tensor<1x96x14x14xf16> {
  %0 = npu.conv2d %x, %w {strides = array<i64: 2, 2>, pads = array<i64: 2, 2, 2, 2>, dilations = array<i64: 1, 1>, group = 96 : i64} : (tensor<1x96x28x28xf16>, tensor<96x1x5x5xf16>) -> tensor<1x96x14x14xf16>
  return %0 : tensor<1x96x14x14xf16>
}

// dilated_stack's conv0: dilation 2, pads [1, 2, 2, 1]: 12 x 14 gives 11 x 13.
// CHECK-LABEL: func.func @dilated
// CHECK: npu.conv2d {{.*}} -> tensor<1x7x11x13xf32>
func.func @dilated(%x: tensor<1x4x12x14xf32>, %w: tensor<7x4x3x3xf32>, %b: tensor<7xf32>) -> tensor<1x7x11x13xf32> {
  %0 = npu.conv2d %x, %w, %b {strides = array<i64: 1, 1>, pads = array<i64: 1, 2, 2, 1>, dilations = array<i64: 2, 2>} : (tensor<1x4x12x14xf32>, tensor<7x4x3x3xf32>, tensor<7xf32>) -> tensor<1x7x11x13xf32>
  return %0 : tensor<1x7x11x13xf32>
}

// CHECK-LABEL: func.func @pools
// CHECK: npu.max_pool2d %{{.*}} {kernel = array<i64: 3, 3>, pads = array<i64: 1, 1, 1, 1>, strides = array<i64: 2, 2>} : (tensor<1x64x112x112xf32>) -> tensor<1x64x56x56xf32>
// CHECK: npu.avg_pool2d %{{.*}} {kernel = array<i64: 7, 7>, pads = array<i64: 0, 0, 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x512x7x7xf32>) -> tensor<1x512x1x1xf32>
// GENERIC: "npu.max_pool2d"(%{{.*}}) <{kernel = array<i64: 3, 3>, pads = array<i64: 1, 1, 1, 1>, strides = array<i64: 2, 2>}> : (tensor<1x64x112x112xf32>) -> tensor<1x64x56x56xf32>
// GENERIC: "npu.avg_pool2d"(%{{.*}}) <{kernel = array<i64: 7, 7>, pads = array<i64: 0, 0, 0, 0>, strides = array<i64: 1, 1>}> : (tensor<1x512x7x7xf32>) -> tensor<1x512x1x1xf32>
func.func @pools(%x: tensor<1x64x112x112xf32>, %y: tensor<1x512x7x7xf32>) {
  %0 = npu.max_pool2d %x {kernel = array<i64: 3, 3>, strides = array<i64: 2, 2>, pads = array<i64: 1, 1, 1, 1>} : (tensor<1x64x112x112xf32>) -> tensor<1x64x56x56xf32>
  %1 = npu.avg_pool2d %y {kernel = array<i64: 7, 7>, strides = array<i64: 1, 1>, pads = array<i64: 0, 0, 0, 0>} : (tensor<1x512x7x7xf32>) -> tensor<1x512x1x1xf32>
  return
}
