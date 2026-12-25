// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT

// The mixed precision option of the quantization pass (ADR 0057): the ops
// named by `keep-float` stay float, weights and input alike, and everything
// else is quantized as before from the same calibration file. The module is
// quantize.mlir's with ONNX names on the ops; the names do not move a key.

// RUN: npu-opt %s --npu-quantize="calibration=%S/Inputs/quantize.json config=minmax-symmetric keep-float=fc" | FileCheck %s --check-prefix=FC
// RUN: npu-opt %s --npu-quantize="calibration=%S/Inputs/quantize.json config=minmax-symmetric" | not FileCheck %s --check-prefix=FC
// RUN: npu-opt %s --npu-quantize="calibration=%S/Inputs/quantize.json config=minmax-symmetric keep-float=conv1" | FileCheck %s --check-prefix=CONV1
// RUN: npu-opt %s --npu-quantize="calibration=%S/Inputs/quantize.json config=minmax-symmetric keep-float=conv1,conv2,fc" | FileCheck %s --check-prefix=ALL
// RUN: npu-opt %s --npu-quantize="calibration=%S/Inputs/quantize.json config=minmax-symmetric keep-float=conv1,conv2,fc" --npu-o0 | FileCheck %s --check-prefix=LOWER
// RUN: not npu-opt %s --npu-quantize="calibration=%S/Inputs/quantize.json config=minmax-symmetric keep-float=absent" 2>&1 | FileCheck %s --check-prefix=ABSENT
// RUN: not npu-opt %s --npu-quantize="calibration=%S/Inputs/quantize.json config=minmax-symmetric keep-float=m2" 2>&1 | FileCheck %s --check-prefix=NOTPOLICY

// The classifier kept float: one pair (the shared input), and fc's weights
// are the f32 constant, read directly.
// FC-COUNT-1: npu.quantize
// FC-NOT: npu.quantize
// FC: %[[FC:.*]] = npu.constant dense<{{.*}}> : tensor<4x3xf32>
// FC: npu.matmul %{{.*}}, %[[FC]] : (tensor<2x4xf32>, tensor<4x3xf32>)

// conv1 kept float: conv2 still reads the shared pair, so both pairs stay;
// conv1 reads the argument and its f32 filter and bias.
// CONV1: npu.quantize %arg0
// CONV1: npu.conv2d %arg0, %{{.*}}, %{{.*}} {{.*}} : (tensor<1x2x2x2xf32>, tensor<2x2x1x1xf32>, tensor<2xf32>)
// CONV1: npu.quantize
// CONV1-NOT: npu.quantize

// Everything kept float: no quantizer, no integer constant.
// ALL-NOT: npu.quantize
// ALL-NOT: npu.dequantize
// ALL-NOT: xi8>

// LOWER-NOT: ovir.FakeQuantize

// ABSENT: error: keep-float names absent, which is not an op the INT8 policy quantizes
// NOTPOLICY: error: keep-float names m2, which is not an op the INT8 policy quantizes
func.func @main(%x: tensor<1x2x2x2xf32>) -> (tensor<2x3xf32>, tensor<1x2x2x2xf32>, tensor<2x2xf32>) {
  %w1 = npu.constant dense<[[[[1.0]], [[-0.5]]], [[[0.0]], [[0.0]]]]> : tensor<2x2x1x1xf32>
  %b1 = npu.constant dense<[0.5, -0.25]> : tensor<2xf32>
  %c1 = npu.conv2d %x, %w1, %b1 {dilations = array<i64: 1, 1>, pads = array<i64: 0, 0, 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x2x2x2xf32>, tensor<2x2x1x1xf32>, tensor<2xf32>) -> tensor<1x2x2x2xf32> loc("conv1")
  %r = npu.relu %c1 : (tensor<1x2x2x2xf32>) -> tensor<1x2x2x2xf32>
  %w2 = npu.constant dense<[[[[0.001]], [[-0.0005]]], [[[0.9921875]], [[0.5]]]]> : tensor<2x2x1x1xf32>
  %c2 = npu.conv2d %x, %w2 {dilations = array<i64: 1, 1>, pads = array<i64: 0, 0, 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x2x2x2xf32>, tensor<2x2x1x1xf32>) -> tensor<1x2x2x2xf32> loc("conv2")
  %f = npu.reshape %r : tensor<1x2x2x2xf32> to tensor<2x4xf32>
  %fc = npu.constant dense<[[1.0, 0.0, 0.5], [0.0, 2.0, 0.0], [0.0, 0.0, 0.0], [-1.0, 0.0, 0.0]]> : tensor<4x3xf32>
  %m = npu.matmul %f, %fc : (tensor<2x4xf32>, tensor<4x3xf32>) -> tensor<2x3xf32> loc("fc")
  %r2 = npu.reshape %c2 : tensor<1x2x2x2xf32> to tensor<4x2xf32>
  %m2 = npu.matmul %f, %r2 : (tensor<2x4xf32>, tensor<4x2xf32>) -> tensor<2x2xf32> loc("m2")
  return %m, %c2, %m2 : tensor<2x3xf32>, tensor<1x2x2x2xf32>, tensor<2x2xf32>
}
