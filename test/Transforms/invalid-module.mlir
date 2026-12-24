// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT

// Modules the quantization pass refuses whatever the calibration file
// says (ADR 0049): more than one function, a module already quantized, a
// convolution whose filter or bias is not a constant.

// RUN: not npu-opt %s --split-input-file --npu-quantize="calibration=%S/Inputs/base.json config=minmax-symmetric" 2>&1 | FileCheck %s
// RUN: not npu-opt %S/Inputs/filter-argument.mlir --npu-quantize="calibration=%S/Inputs/filter-argument.json config=minmax-symmetric" 2>&1 | FileCheck %s --check-prefix=FILTER
// RUN: not npu-opt %S/Inputs/bias-argument.mlir --npu-quantize="calibration=%S/Inputs/bias-argument.json config=minmax-symmetric" 2>&1 | FileCheck %s --check-prefix=BIAS

// CHECK: error: npu-quantize expects one function, the model, and the module has 2
func.func @a(%x: tensor<4xf32>) -> tensor<4xf32> {
  return %x : tensor<4xf32>
}
func.func @b(%x: tensor<4xf32>) -> tensor<4xf32> {
  return %x : tensor<4xf32>
}

// -----

// CHECK: error: 'npu.quantize' op is already a quantizer: npu-quantize takes a float module
func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {
  %q = npu.quantize %x {scales = array<f32: 0.5>, zero_points = array<i64: 0>} : tensor<4xf32> to tensor<4xi8>
  %d = npu.dequantize %q {scales = array<f32: 0.5>, zero_points = array<i64: 0>} : tensor<4xi8> to tensor<4xf32>
  return %d : tensor<4xf32>
}

// FILTER: error: 'npu.conv2d' op has weights that are not an f32 npu.constant; the INT8 policy quantizes constant weights only
// BIAS: error: 'npu.conv2d' op has a bias that is not an f32 npu.constant with one value per output channel
