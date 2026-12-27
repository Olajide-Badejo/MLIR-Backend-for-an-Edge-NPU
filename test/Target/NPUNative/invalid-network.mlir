// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT

// One case per refusal of N4's program writer (ADR 0067) that an ovir
// module can reach: what it does not write, and why. Nothing is written for
// a refused module. Three tiles are asked for, so every case goes to the
// program writer; the refusals an ovir module cannot reach (its verifier
// holds them first) are in unittests/Target/NetworkTest.cpp.

// RUN: npu-translate %s --split-input-file --allow-unregistered-dialect --ovir-to-native --native-tiles=3 --verify-diagnostics -o %t.blob

// expected-error @+1 {{'func.func' op expects one input and one output for the program writer, but it has 2 and 1}}
func.func @main(%x: tensor<1x16x8x8xf16>, %y: tensor<1x16x8x8xf16>) -> tensor<1x16x8x8xf16> {
  %0 = "other.op"(%x, %y) : (tensor<1x16x8x8xf16>, tensor<1x16x8x8xf16>) -> tensor<1x16x8x8xf16>
  return %0 : tensor<1x16x8x8xf16>
}

// -----

// expected-error @+1 {{'func.func' op has a boundary tensor the program writer does not cover: 'tensor<1x16x8x8xbf16>', and it covers a static 1xCxHxW tensor of f16 or f32}}
func.func @main(%x: tensor<1x16x8x8xbf16>) -> tensor<1x16x8x8xbf16> {
  %0 = "other.op"(%x) : (tensor<1x16x8x8xbf16>) -> tensor<1x16x8x8xbf16>
  return %0 : tensor<1x16x8x8xbf16>
}

// -----

func.func @main(%x: tensor<1x16x8x8xf16>) -> tensor<1x16x8x8xf32> {
  %w = ovir.Constant dense<1.0> : tensor<16x16x1x1xf16>
  %0 = ovir.Convolution %x, %w {dilations = array<i64: 1, 1>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x16x8x8xf16>, tensor<16x16x1x1xf16>) -> tensor<1x16x8x8xf16>
  // expected-error @+1 {{'ovir.Convert' op is a conversion the program writer does not cover: it converts the network's f32 input to f16, or the chain's f16 result to the network's f32 output}}
  %1 = ovir.Convert %0 {destination_type = f32} : (tensor<1x16x8x8xf16>) -> tensor<1x16x8x8xf32>
  %2 = ovir.Relu %1 : (tensor<1x16x8x8xf32>) -> tensor<1x16x8x8xf32>
  return %2 : tensor<1x16x8x8xf32>
}

// -----

// expected-error @+1 {{'func.func' op is not covered by the program writer on 3 tile(s): the network has no convolution, and the program writer covers a chain of convolutions from the input}}
func.func @main(%x: tensor<1x16x8x8xf16>) -> tensor<1x16x8x8xf32> {
  %0 = ovir.Convert %x {destination_type = f32} : (tensor<1x16x8x8xf16>) -> tensor<1x16x8x8xf32>
  return %0 : tensor<1x16x8x8xf32>
}

// -----

func.func @main(%x: tensor<1x16x8x8xf16>) -> tensor<1x16x8x8xf16> {
  %w = ovir.Constant dense<1.0> : tensor<16x16x1x1xf16>
  %0 = ovir.Convolution %x, %w {dilations = array<i64: 1, 1>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x16x8x8xf16>, tensor<16x16x1x1xf16>) -> tensor<1x16x8x8xf16>
  // expected-error @+1 {{'ovir.Convolution' op reads a value other than the chain's, and the program writer covers a chain of convolutions from the network's input before its residual add}}
  %1 = ovir.Convolution %x, %w {dilations = array<i64: 1, 1>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x16x8x8xf16>, tensor<16x16x1x1xf16>) -> tensor<1x16x8x8xf16>
  %2 = ovir.Add %0, %1 : (tensor<1x16x8x8xf16>, tensor<1x16x8x8xf16>) -> tensor<1x16x8x8xf16>
  return %2 : tensor<1x16x8x8xf16>
}

// -----

func.func @main(%x: tensor<1x16x8x8xf16>) -> tensor<1x1x1x1xf16> {
  // expected-error @+1 {{'ovir.Convolution' op has a filter that is not an f16 ovir.Constant, which the program writer needs}}
  %0 = ovir.Convolution %x, %x {dilations = array<i64: 1, 1>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x16x8x8xf16>, tensor<1x16x8x8xf16>) -> tensor<1x1x1x1xf16>
  return %0 : tensor<1x1x1x1xf16>
}

// -----

func.func @main(%x: tensor<1x16x8x8xf16>) -> tensor<1x16x8x8xf16> {
  %w = ovir.Constant dense<1.0> : tensor<16x16x3x3xf16>
  // expected-error @+1 {{'ovir.Convolution' op has a dilation other than 1, which the program writer does not cover}}
  %0 = ovir.Convolution %x, %w {dilations = array<i64: 2, 2>, pads_begin = array<i64: 2, 2>, pads_end = array<i64: 2, 2>, strides = array<i64: 1, 1>} : (tensor<1x16x8x8xf16>, tensor<16x16x3x3xf16>) -> tensor<1x16x8x8xf16>
  return %0 : tensor<1x16x8x8xf16>
}

// -----

func.func @main(%x: tensor<1x16x8x8xf16>) -> tensor<1x16x8x8xf16> {
  %w = ovir.Constant dense<1.0> : tensor<16x16x1x1xf16>
  %b = ovir.Constant dense<1.0> : tensor<1x16x8x8xf16>
  %0 = ovir.Convolution %x, %w {dilations = array<i64: 1, 1>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x16x8x8xf16>, tensor<16x16x1x1xf16>) -> tensor<1x16x8x8xf16>
  // expected-error @+1 {{'ovir.Add' op is not a bias add the program writer covers: an f16 ovir.Constant of shape 1xKx1x1 added once to a convolution's result, before its scale and ReLU, numpy broadcast}}
  %1 = ovir.Add %0, %b : (tensor<1x16x8x8xf16>, tensor<1x16x8x8xf16>) -> tensor<1x16x8x8xf16>
  return %1 : tensor<1x16x8x8xf16>
}

// -----

func.func @main(%x: tensor<1x16x8x8xf16>) -> tensor<1x16x8x8xf16> {
  %w = ovir.Constant dense<1.0> : tensor<16x16x1x1xf16>
  %0 = ovir.Convolution %x, %w {dilations = array<i64: 1, 1>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x16x8x8xf16>, tensor<16x16x1x1xf16>) -> tensor<1x16x8x8xf16>
  // expected-error @+1 {{'ovir.Add' op is not a residual add the program writer covers: the chain's result plus the network's input, of the same type, once}}
  %1 = ovir.Add %0, %0 : (tensor<1x16x8x8xf16>, tensor<1x16x8x8xf16>) -> tensor<1x16x8x8xf16>
  return %1 : tensor<1x16x8x8xf16>
}

// -----

func.func @main(%x: tensor<1x16x8x8xf16>) -> tensor<1x16x8x8xf16> {
  %w = ovir.Constant dense<1.0> : tensor<16x16x1x1xf16>
  %s = ovir.Constant dense<2.0> : tensor<1x16x1x1xf16>
  %0 = ovir.Convolution %x, %w {dilations = array<i64: 1, 1>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x16x8x8xf16>, tensor<16x16x1x1xf16>) -> tensor<1x16x8x8xf16>
  %1 = ovir.Multiply %0, %s : (tensor<1x16x8x8xf16>, tensor<1x16x1x1xf16>) -> tensor<1x16x8x8xf16>
  // expected-error @+1 {{'ovir.Multiply' op is not a channel scale the program writer covers: a convolution's result times an f16 ovir.Constant of shape 1xKx1x1, once, before its ReLU, numpy broadcast}}
  %2 = ovir.Multiply %1, %s : (tensor<1x16x8x8xf16>, tensor<1x16x1x1xf16>) -> tensor<1x16x8x8xf16>
  return %2 : tensor<1x16x8x8xf16>
}

// -----

func.func @main(%x: tensor<1x16x8x8xf16>) -> tensor<1x16x8x8xf16> {
  %w = ovir.Constant dense<1.0> : tensor<16x16x1x1xf16>
  %0 = ovir.Convolution %x, %w {dilations = array<i64: 1, 1>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x16x8x8xf16>, tensor<16x16x1x1xf16>) -> tensor<1x16x8x8xf16>
  %1 = ovir.Relu %0 : (tensor<1x16x8x8xf16>) -> tensor<1x16x8x8xf16>
  // expected-error @+1 {{'ovir.Relu' op is a ReLU the program writer does not cover: one after a convolution's bias and scale, or one after the residual add}}
  %2 = ovir.Relu %1 : (tensor<1x16x8x8xf16>) -> tensor<1x16x8x8xf16>
  return %2 : tensor<1x16x8x8xf16>
}

// -----

func.func @main(%x: tensor<1x16x8x8xf16>) -> tensor<1x16x8x8xf16> {
  %w = ovir.Constant dense<1.0> : tensor<16x16x1x1xf16>
  %0 = ovir.Convolution %x, %w {dilations = array<i64: 1, 1>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x16x8x8xf16>, tensor<16x16x1x1xf16>) -> tensor<1x16x8x8xf16>
  // expected-error @+1 {{'other.op' op is not covered by the program writer, which covers ovir.Convert, ovir.Convolution, ovir.Add, ovir.Multiply, ovir.Relu and ovir.Constant}}
  %1 = "other.op"(%0) : (tensor<1x16x8x8xf16>) -> tensor<1x16x8x8xf16>
  return %1 : tensor<1x16x8x8xf16>
}

// -----

// expected-error @+1 {{'func.func' op returns a value that is not the end of the chain the program writer covers}}
func.func @main(%x: tensor<1x16x8x8xf16>) -> tensor<1x16x8x8xf16> {
  %w = ovir.Constant dense<1.0> : tensor<16x16x1x1xf16>
  %0 = ovir.Convolution %x, %w {dilations = array<i64: 1, 1>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x16x8x8xf16>, tensor<16x16x1x1xf16>) -> tensor<1x16x8x8xf16>
  %1 = ovir.Relu %0 : (tensor<1x16x8x8xf16>) -> tensor<1x16x8x8xf16>
  return %0 : tensor<1x16x8x8xf16>
}

// -----

func.func @main(%x: tensor<1x16x8x8xf16>) -> tensor<1x16x8x8xf16> {
  %w = ovir.Constant dense<1.0> : tensor<16x16x1x1xf16>
  %0 = ovir.Convolution %x, %w {dilations = array<i64: 1, 1>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x16x8x8xf16>, tensor<16x16x1x1xf16>) -> tensor<1x16x8x8xf16>
  %1 = ovir.Add %0, %x : (tensor<1x16x8x8xf16>, tensor<1x16x8x8xf16>) -> tensor<1x16x8x8xf16>
  // expected-error @+1 {{'ovir.Convolution' op reads a value other than the chain's, and the program writer covers a chain of convolutions from the network's input before its residual add}}
  %2 = ovir.Convolution %1, %w {dilations = array<i64: 1, 1>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x16x8x8xf16>, tensor<16x16x1x1xf16>) -> tensor<1x16x8x8xf16>
  return %2 : tensor<1x16x8x8xf16>
}

// -----

// expected-error @+1 {{'func.func' op is not covered by the program writer on 3 tile(s): convolution 0 has kernel 17x17, larger than 15, the DPU's limit on the 5010}}
func.func @main(%x: tensor<1x16x24x24xf16>) -> tensor<1x16x24x24xf16> {
  %w = ovir.Constant dense<1.0> : tensor<16x16x17x17xf16>
  %0 = ovir.Convolution %x, %w {dilations = array<i64: 1, 1>, pads_begin = array<i64: 8, 8>, pads_end = array<i64: 8, 8>, strides = array<i64: 1, 1>} : (tensor<1x16x24x24xf16>, tensor<16x16x17x17xf16>) -> tensor<1x16x24x24xf16>
  return %0 : tensor<1x16x24x24xf16>
}

// -----

// expected-error @+1 {{'func.func' op is not covered by the program writer on 3 tile(s): convolution 0 has stride 2x2, and the program writer covers stride 1, whose split over height it knows (PLAN-20)}}
func.func @main(%x: tensor<1x16x8x8xf16>) -> tensor<1x16x4x4xf16> {
  %w = ovir.Constant dense<1.0> : tensor<16x16x1x1xf16>
  %0 = ovir.Convolution %x, %w {dilations = array<i64: 1, 1>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 2, 2>} : (tensor<1x16x8x8xf16>, tensor<16x16x1x1xf16>) -> tensor<1x16x4x4xf16>
  return %0 : tensor<1x16x4x4xf16>
}

// -----

// expected-error @+1 {{'func.func' op is not covered by the program writer on 3 tile(s): convolution 0 has a pad outside [0, kernel / 2], the DPU's range}}
func.func @main(%x: tensor<1x16x8x8xf16>) -> tensor<1x16x10x10xf16> {
  %w = ovir.Constant dense<1.0> : tensor<16x16x3x3xf16>
  %0 = ovir.Convolution %x, %w {dilations = array<i64: 1, 1>, pads_begin = array<i64: 2, 2>, pads_end = array<i64: 2, 2>, strides = array<i64: 1, 1>} : (tensor<1x16x8x8xf16>, tensor<16x16x3x3xf16>) -> tensor<1x16x10x10xf16>
  return %0 : tensor<1x16x10x10xf16>
}

// -----

// expected-error @+1 {{'func.func' op is not covered by the program writer on 3 tile(s): an FP32 output needs a task that writes FP32, which only the residual add is here, and a DMA converts only FP32 to FP16 (VC src/dialect/VPUASM/dma_transaction.cpp:35-38)}}
func.func @main(%x: tensor<1x16x8x8xf16>) -> tensor<1x16x8x8xf32> {
  %w = ovir.Constant dense<1.0> : tensor<16x16x1x1xf16>
  %0 = ovir.Convolution %x, %w {dilations = array<i64: 1, 1>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x16x8x8xf16>, tensor<16x16x1x1xf16>) -> tensor<1x16x8x8xf16>
  %1 = ovir.Convert %0 {destination_type = f32} : (tensor<1x16x8x8xf16>) -> tensor<1x16x8x8xf32>
  return %1 : tensor<1x16x8x8xf32>
}

// -----

// expected-error @+1 {{'func.func' op is not covered by the program writer on 3 tile(s): 2 rows cannot be split over 3 tiles, as every tile computes one row at least}}
func.func @main(%x: tensor<1x16x2x8xf16>) -> tensor<1x16x2x8xf16> {
  %w = ovir.Constant dense<1.0> : tensor<16x16x1x1xf16>
  %0 = ovir.Convolution %x, %w {dilations = array<i64: 1, 1>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x16x2x8xf16>, tensor<16x16x1x1xf16>) -> tensor<1x16x2x8xf16>
  return %0 : tensor<1x16x2x8xf16>
}

// -----

// expected-error @+1 {{'func.func' op is not covered by the program writer on 3 tile(s): no split of 3 rows over 3 tile(s) gives every tile bands that the NCE permute's view and the elementwise add's view hold (rows times 4 a multiple of 16; the last tried has}}
func.func @main(%x: tensor<1x16x3x4xf16>) -> tensor<1x16x3x4xf16> {
  %w = ovir.Constant dense<1.0> : tensor<16x16x1x1xf16>
  %0 = ovir.Convolution %x, %w {dilations = array<i64: 1, 1>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x16x3x4xf16>, tensor<16x16x1x1xf16>) -> tensor<1x16x3x4xf16>
  return %0 : tensor<1x16x3x4xf16>
}

// -----

// expected-error @+1 {{'func.func' op is not covered by the program writer on 3 tile(s): a tile has 33 DPU tasks, more than the 32 of a task group the writer fetches at once}}
func.func @main(%x: tensor<1x16x8x8xf16>) -> tensor<1x16x8x8xf16> {
  %w = ovir.Constant dense<1.0> : tensor<16x16x1x1xf16>
  %c0 = ovir.Convolution %x, %w {dilations = array<i64: 1, 1>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x16x8x8xf16>, tensor<16x16x1x1xf16>) -> tensor<1x16x8x8xf16>
  %c1 = ovir.Convolution %c0, %w {dilations = array<i64: 1, 1>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x16x8x8xf16>, tensor<16x16x1x1xf16>) -> tensor<1x16x8x8xf16>
  %c2 = ovir.Convolution %c1, %w {dilations = array<i64: 1, 1>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x16x8x8xf16>, tensor<16x16x1x1xf16>) -> tensor<1x16x8x8xf16>
  %c3 = ovir.Convolution %c2, %w {dilations = array<i64: 1, 1>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x16x8x8xf16>, tensor<16x16x1x1xf16>) -> tensor<1x16x8x8xf16>
  %c4 = ovir.Convolution %c3, %w {dilations = array<i64: 1, 1>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x16x8x8xf16>, tensor<16x16x1x1xf16>) -> tensor<1x16x8x8xf16>
  %c5 = ovir.Convolution %c4, %w {dilations = array<i64: 1, 1>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x16x8x8xf16>, tensor<16x16x1x1xf16>) -> tensor<1x16x8x8xf16>
  %c6 = ovir.Convolution %c5, %w {dilations = array<i64: 1, 1>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x16x8x8xf16>, tensor<16x16x1x1xf16>) -> tensor<1x16x8x8xf16>
  %c7 = ovir.Convolution %c6, %w {dilations = array<i64: 1, 1>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x16x8x8xf16>, tensor<16x16x1x1xf16>) -> tensor<1x16x8x8xf16>
  %c8 = ovir.Convolution %c7, %w {dilations = array<i64: 1, 1>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x16x8x8xf16>, tensor<16x16x1x1xf16>) -> tensor<1x16x8x8xf16>
  %c9 = ovir.Convolution %c8, %w {dilations = array<i64: 1, 1>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x16x8x8xf16>, tensor<16x16x1x1xf16>) -> tensor<1x16x8x8xf16>
  %c10 = ovir.Convolution %c9, %w {dilations = array<i64: 1, 1>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x16x8x8xf16>, tensor<16x16x1x1xf16>) -> tensor<1x16x8x8xf16>
  %c11 = ovir.Convolution %c10, %w {dilations = array<i64: 1, 1>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x16x8x8xf16>, tensor<16x16x1x1xf16>) -> tensor<1x16x8x8xf16>
  %c12 = ovir.Convolution %c11, %w {dilations = array<i64: 1, 1>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x16x8x8xf16>, tensor<16x16x1x1xf16>) -> tensor<1x16x8x8xf16>
  %c13 = ovir.Convolution %c12, %w {dilations = array<i64: 1, 1>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x16x8x8xf16>, tensor<16x16x1x1xf16>) -> tensor<1x16x8x8xf16>
  %c14 = ovir.Convolution %c13, %w {dilations = array<i64: 1, 1>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x16x8x8xf16>, tensor<16x16x1x1xf16>) -> tensor<1x16x8x8xf16>
  %c15 = ovir.Convolution %c14, %w {dilations = array<i64: 1, 1>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x16x8x8xf16>, tensor<16x16x1x1xf16>) -> tensor<1x16x8x8xf16>
  %c16 = ovir.Convolution %c15, %w {dilations = array<i64: 1, 1>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x16x8x8xf16>, tensor<16x16x1x1xf16>) -> tensor<1x16x8x8xf16>
  %c17 = ovir.Convolution %c16, %w {dilations = array<i64: 1, 1>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x16x8x8xf16>, tensor<16x16x1x1xf16>) -> tensor<1x16x8x8xf16>
  %c18 = ovir.Convolution %c17, %w {dilations = array<i64: 1, 1>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x16x8x8xf16>, tensor<16x16x1x1xf16>) -> tensor<1x16x8x8xf16>
  %c19 = ovir.Convolution %c18, %w {dilations = array<i64: 1, 1>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x16x8x8xf16>, tensor<16x16x1x1xf16>) -> tensor<1x16x8x8xf16>
  %c20 = ovir.Convolution %c19, %w {dilations = array<i64: 1, 1>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x16x8x8xf16>, tensor<16x16x1x1xf16>) -> tensor<1x16x8x8xf16>
  %c21 = ovir.Convolution %c20, %w {dilations = array<i64: 1, 1>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x16x8x8xf16>, tensor<16x16x1x1xf16>) -> tensor<1x16x8x8xf16>
  %c22 = ovir.Convolution %c21, %w {dilations = array<i64: 1, 1>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x16x8x8xf16>, tensor<16x16x1x1xf16>) -> tensor<1x16x8x8xf16>
  %c23 = ovir.Convolution %c22, %w {dilations = array<i64: 1, 1>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x16x8x8xf16>, tensor<16x16x1x1xf16>) -> tensor<1x16x8x8xf16>
  %c24 = ovir.Convolution %c23, %w {dilations = array<i64: 1, 1>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x16x8x8xf16>, tensor<16x16x1x1xf16>) -> tensor<1x16x8x8xf16>
  %c25 = ovir.Convolution %c24, %w {dilations = array<i64: 1, 1>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x16x8x8xf16>, tensor<16x16x1x1xf16>) -> tensor<1x16x8x8xf16>
  %c26 = ovir.Convolution %c25, %w {dilations = array<i64: 1, 1>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x16x8x8xf16>, tensor<16x16x1x1xf16>) -> tensor<1x16x8x8xf16>
  %c27 = ovir.Convolution %c26, %w {dilations = array<i64: 1, 1>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x16x8x8xf16>, tensor<16x16x1x1xf16>) -> tensor<1x16x8x8xf16>
  %c28 = ovir.Convolution %c27, %w {dilations = array<i64: 1, 1>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x16x8x8xf16>, tensor<16x16x1x1xf16>) -> tensor<1x16x8x8xf16>
  %c29 = ovir.Convolution %c28, %w {dilations = array<i64: 1, 1>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x16x8x8xf16>, tensor<16x16x1x1xf16>) -> tensor<1x16x8x8xf16>
  %c30 = ovir.Convolution %c29, %w {dilations = array<i64: 1, 1>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x16x8x8xf16>, tensor<16x16x1x1xf16>) -> tensor<1x16x8x8xf16>
  %c31 = ovir.Convolution %c30, %w {dilations = array<i64: 1, 1>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x16x8x8xf16>, tensor<16x16x1x1xf16>) -> tensor<1x16x8x8xf16>
  return %c31 : tensor<1x16x8x8xf16>
}

// -----

// expected-error @+1 {{'func.func' op is not covered by the program writer on 3 tile(s): the plan needs 53 barriers, more than the 48 physical barriers of 3 tile(s) (PLAN-18), and the writer does not reuse a barrier}}
func.func @main(%x: tensor<1x16x8x8xf16>) -> tensor<1x16x8x8xf16> {
  %w = ovir.Constant dense<1.0> : tensor<16x16x1x1xf16>
  %c0 = ovir.Convolution %x, %w {dilations = array<i64: 1, 1>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x16x8x8xf16>, tensor<16x16x1x1xf16>) -> tensor<1x16x8x8xf16>
  %c1 = ovir.Convolution %c0, %w {dilations = array<i64: 1, 1>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x16x8x8xf16>, tensor<16x16x1x1xf16>) -> tensor<1x16x8x8xf16>
  %c2 = ovir.Convolution %c1, %w {dilations = array<i64: 1, 1>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x16x8x8xf16>, tensor<16x16x1x1xf16>) -> tensor<1x16x8x8xf16>
  %c3 = ovir.Convolution %c2, %w {dilations = array<i64: 1, 1>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x16x8x8xf16>, tensor<16x16x1x1xf16>) -> tensor<1x16x8x8xf16>
  %c4 = ovir.Convolution %c3, %w {dilations = array<i64: 1, 1>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x16x8x8xf16>, tensor<16x16x1x1xf16>) -> tensor<1x16x8x8xf16>
  %c5 = ovir.Convolution %c4, %w {dilations = array<i64: 1, 1>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x16x8x8xf16>, tensor<16x16x1x1xf16>) -> tensor<1x16x8x8xf16>
  %c6 = ovir.Convolution %c5, %w {dilations = array<i64: 1, 1>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x16x8x8xf16>, tensor<16x16x1x1xf16>) -> tensor<1x16x8x8xf16>
  %c7 = ovir.Convolution %c6, %w {dilations = array<i64: 1, 1>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x16x8x8xf16>, tensor<16x16x1x1xf16>) -> tensor<1x16x8x8xf16>
  %c8 = ovir.Convolution %c7, %w {dilations = array<i64: 1, 1>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x16x8x8xf16>, tensor<16x16x1x1xf16>) -> tensor<1x16x8x8xf16>
  %c9 = ovir.Convolution %c8, %w {dilations = array<i64: 1, 1>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x16x8x8xf16>, tensor<16x16x1x1xf16>) -> tensor<1x16x8x8xf16>
  %c10 = ovir.Convolution %c9, %w {dilations = array<i64: 1, 1>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x16x8x8xf16>, tensor<16x16x1x1xf16>) -> tensor<1x16x8x8xf16>
  %c11 = ovir.Convolution %c10, %w {dilations = array<i64: 1, 1>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x16x8x8xf16>, tensor<16x16x1x1xf16>) -> tensor<1x16x8x8xf16>
  %c12 = ovir.Convolution %c11, %w {dilations = array<i64: 1, 1>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x16x8x8xf16>, tensor<16x16x1x1xf16>) -> tensor<1x16x8x8xf16>
  %c13 = ovir.Convolution %c12, %w {dilations = array<i64: 1, 1>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x16x8x8xf16>, tensor<16x16x1x1xf16>) -> tensor<1x16x8x8xf16>
  %c14 = ovir.Convolution %c13, %w {dilations = array<i64: 1, 1>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x16x8x8xf16>, tensor<16x16x1x1xf16>) -> tensor<1x16x8x8xf16>
  return %c14 : tensor<1x16x8x8xf16>
}

// -----

// expected-error @+1 {{'func.func' op is not covered by the program writer on 3 tile(s): tile 0 needs CMX up to}}
func.func @main(%x: tensor<1x16x384x384xf16>) -> tensor<1x16x384x384xf16> {
  %w = ovir.Constant dense<1.0> : tensor<16x16x1x1xf16>
  %0 = ovir.Convolution %x, %w {dilations = array<i64: 1, 1>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x16x384x384xf16>, tensor<16x16x1x1xf16>) -> tensor<1x16x384x384xf16>
  return %0 : tensor<1x16x384x384xf16>
}

// -----

func.func @main(%x: tensor<1x16x8x8xf32>) -> tensor<1x16x8x8xf32> {
  // An f32 input reaches the chain through its conversion to f16 only.
  // expected-error @+1 {{'ovir.Relu' op does not continue the chain from the network's input, which is what the program writer covers}}
  %0 = ovir.Relu %x : (tensor<1x16x8x8xf32>) -> tensor<1x16x8x8xf32>
  return %0 : tensor<1x16x8x8xf32>
}
