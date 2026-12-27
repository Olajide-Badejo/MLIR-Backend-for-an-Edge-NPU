// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT

// One case per refusal of the native emitter (N3, ADR 0066): what it does
// not write, and why. Nothing is written for a refused module. The tile
// count refusal is in invalid-tiles.mlir, as its flag applies to a whole run.

// RUN: npu-translate %s --split-input-file --allow-unregistered-dialect --ovir-to-native --verify-diagnostics -o %t.blob

// expected-error @+1 {{'builtin.module' op expects one function with a body, as the native emitter writes one network from exactly one, but it holds 2}}
module {
  func.func @a(%x: tensor<1x16x4x4xf16>) -> tensor<1x16x4x4xf16> {
    return %x : tensor<1x16x4x4xf16>
  }
  func.func @b(%x: tensor<1x16x4x4xf16>) -> tensor<1x16x4x4xf16> {
    return %x : tensor<1x16x4x4xf16>
  }
}

// -----

module {
  // expected-error @+1 {{'other.op' op sits beside the network's function, and the native emitter reads one function and nothing else}}
  "other.op"() : () -> ()
  func.func @main(%x: tensor<1x16x4x4xf16>) -> tensor<1x16x4x4xf16> {
    return %x : tensor<1x16x4x4xf16>
  }
}

// -----

// expected-error @+1 {{'func.func' op expects one input, as the native emitter covers a network of one input, but it has 2}}
func.func @main(%x: tensor<1x16x4x4xf16>, %y: tensor<1x16x4x4xf16>) -> tensor<1x16x4x4xf16> {
  return %x : tensor<1x16x4x4xf16>
}

// -----

// expected-error @+1 {{'func.func' op expects one output, as the native emitter covers a network of one output, but it has 2}}
func.func @main(%x: tensor<1x16x4x4xf16>) -> (tensor<1x16x4x4xf16>, tensor<1x16x4x4xf16>) {
  return %x, %x : tensor<1x16x4x4xf16>, tensor<1x16x4x4xf16>
}

// -----

// expected-error @+1 {{'func.func' op has an input the native emitter does not cover: 'tensor<1x16x4x4xf32>', and the emitter covers a static 1xCxHxW tensor of f16}}
func.func @main(%x: tensor<1x16x4x4xf32>) -> tensor<1x16x4x4xf16> {
  %0 = "other.op"(%x) : (tensor<1x16x4x4xf32>) -> tensor<1x16x4x4xf16>
  return %0 : tensor<1x16x4x4xf16>
}

// -----

// expected-error @+1 {{'func.func' op has an output the native emitter does not cover: 'tensor<2x16x4x4xf16>', and the emitter covers a static 1xCxHxW tensor of f16}}
func.func @main(%x: tensor<1x16x4x4xf16>) -> tensor<2x16x4x4xf16> {
  %0 = "other.op"(%x) : (tensor<1x16x4x4xf16>) -> tensor<2x16x4x4xf16>
  return %0 : tensor<2x16x4x4xf16>
}

// -----

func.func @main(%x: tensor<1x16x4x4xf16>) -> tensor<1x16x4x4xf16> {
  %b = ovir.Constant dense<1.0> : tensor<1x16x1x1xf16>
  %0 = ovir.Add %x, %b : (tensor<1x16x4x4xf16>, tensor<1x16x1x1xf16>) -> tensor<1x16x4x4xf16>
  // expected-error @+1 {{'ovir.Add' op is a second ovir.Add, and the native emitter covers one bias add}}
  %1 = ovir.Add %0, %b : (tensor<1x16x4x4xf16>, tensor<1x16x1x1xf16>) -> tensor<1x16x4x4xf16>
  return %1 : tensor<1x16x4x4xf16>
}

// -----

func.func @main(%x: tensor<1x16x4x4xf16>) -> tensor<1x16x4x4xf16> {
  // A ReLU sends the module to N4's program writer, which takes one only
  // after a convolution or the residual add.
  // expected-error @+1 {{'ovir.Relu' op is a ReLU the program writer does not cover: one after a convolution's bias and scale, or one after the residual add}}
  %0 = ovir.Relu %x : (tensor<1x16x4x4xf16>) -> tensor<1x16x4x4xf16>
  return %0 : tensor<1x16x4x4xf16>
}

// -----

func.func @main(%x: tensor<1x16x4x4xf16>) -> tensor<1x16x4x4xf16> {
  %w = ovir.Constant dense<1.0> : tensor<16x16x1x1xf16>
  %0 = ovir.Convolution %x, %w {dilations = array<i64: 1, 1>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x16x4x4xf16>, tensor<16x16x1x1xf16>) -> tensor<1x16x4x4xf16>
  // expected-error @+1 {{'other.op' op is not covered by the native emitter, which covers one ovir.Convolution with an ovir.Constant filter and an optional ovir.Add of an ovir.Constant bias}}
  %1 = "other.op"(%0) : (tensor<1x16x4x4xf16>) -> tensor<1x16x4x4xf16>
  return %1 : tensor<1x16x4x4xf16>
}

// -----

// expected-error @+1 {{'func.func' op holds no ovir.Convolution, and the native emitter writes one convolution}}
func.func @main(%x: tensor<1x16x4x4xf16>) -> tensor<1x16x4x4xf16> {
  %b = ovir.Constant dense<1.0> : tensor<1x16x1x1xf16>
  %0 = ovir.Add %x, %b : (tensor<1x16x4x4xf16>, tensor<1x16x1x1xf16>) -> tensor<1x16x4x4xf16>
  return %0 : tensor<1x16x4x4xf16>
}

// -----

func.func @main(%x: tensor<1x16x4x4xf16>) -> tensor<1x16x4x4xf16> {
  %b = ovir.Constant dense<1.0> : tensor<1x16x1x1xf16>
  %w = ovir.Constant dense<1.0> : tensor<16x16x1x1xf16>
  %0 = ovir.Add %x, %b : (tensor<1x16x4x4xf16>, tensor<1x16x1x1xf16>) -> tensor<1x16x4x4xf16>
  // expected-error @+1 {{'ovir.Convolution' op does not read the network's input, and the native emitter covers a single layer}}
  %1 = ovir.Convolution %0, %w {dilations = array<i64: 1, 1>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x16x4x4xf16>, tensor<16x16x1x1xf16>) -> tensor<1x16x4x4xf16>
  return %1 : tensor<1x16x4x4xf16>
}

// -----

func.func @main(%x: tensor<1x16x4x4xf16>) -> tensor<1x16x4x4xf16> {
  %a = ovir.Constant dense<1.0> : tensor<16x16x1x1xf16>
  %c = ovir.Constant dense<1.0> : tensor<16x16x1x1xf16>
  %w = ovir.Add %a, %c : (tensor<16x16x1x1xf16>, tensor<16x16x1x1xf16>) -> tensor<16x16x1x1xf16>
  // expected-error @+1 {{'ovir.Convolution' op has a filter that is not an ovir.Constant, which the native emitter needs}}
  %0 = ovir.Convolution %x, %w {dilations = array<i64: 1, 1>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x16x4x4xf16>, tensor<16x16x1x1xf16>) -> tensor<1x16x4x4xf16>
  return %0 : tensor<1x16x4x4xf16>
}

// -----

func.func @main(%x: tensor<1x16x8x8xf16>) -> tensor<1x16x4x4xf16> {
  %w = ovir.Constant dense<1.0> : tensor<16x16x3x3xf16>
  // expected-error @+1 {{'ovir.Convolution' op has a dilation other than 1, which the native emitter does not cover}}
  %0 = ovir.Convolution %x, %w {dilations = array<i64: 2, 2>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x16x8x8xf16>, tensor<16x16x3x3xf16>) -> tensor<1x16x4x4xf16>
  return %0 : tensor<1x16x4x4xf16>
}

// -----

func.func @main(%x: tensor<1x16x4x4xf16>) -> tensor<1x16x4x4xf16> {
  %w = ovir.Constant dense<1.0> : tensor<16x16x1x1xf16>
  %0 = ovir.Convolution %x, %w {dilations = array<i64: 1, 1>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x16x4x4xf16>, tensor<16x16x1x1xf16>) -> tensor<1x16x4x4xf16>
  %b = ovir.Constant dense<1.0> : tensor<1x1x1x1xf16>
  // expected-error @+1 {{'ovir.Add' op is not a bias add the native emitter covers: the convolution's result plus an f16 ovir.Constant of shape 1xKx1x1, numpy broadcast}}
  %1 = ovir.Add %0, %b : (tensor<1x16x4x4xf16>, tensor<1x1x1x1xf16>) -> tensor<1x16x4x4xf16>
  return %1 : tensor<1x16x4x4xf16>
}

// -----

func.func @main(%x: tensor<1x16x4x4xf16>) -> tensor<1x16x4x4xf16> {
  %w = ovir.Constant dense<1.0> : tensor<16x16x1x1xf16>
  %0 = ovir.Convolution %x, %w {dilations = array<i64: 1, 1>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x16x4x4xf16>, tensor<16x16x1x1xf16>) -> tensor<1x16x4x4xf16>
  %b = ovir.Constant dense<1.0> : tensor<1x16x1x1xf16>
  // expected-error @+1 {{'ovir.Add' op is a bias add whose result is not the network's output}}
  %1 = ovir.Add %0, %b : (tensor<1x16x4x4xf16>, tensor<1x16x1x1xf16>) -> tensor<1x16x4x4xf16>
  return %0 : tensor<1x16x4x4xf16>
}

// -----

func.func @main(%x: tensor<1x16x4x4xf16>) -> tensor<1x16x4x4xf16> {
  %w = ovir.Constant dense<1.0> : tensor<16x16x1x1xf16>
  // expected-error @+1 {{'ovir.Convolution' op has a result that is not the network's output, and no bias add follows it}}
  %0 = ovir.Convolution %x, %w {dilations = array<i64: 1, 1>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x16x4x4xf16>, tensor<16x16x1x1xf16>) -> tensor<1x16x4x4xf16>
  return %x : tensor<1x16x4x4xf16>
}

// -----

// The emitter's own rules, from refusal(), each with the source it cites.

func.func @main(%x: tensor<1x8x4x4xf16>) -> tensor<1x16x4x4xf16> {
  %w = ovir.Constant dense<1.0> : tensor<16x8x1x1xf16>
  // expected-error @+1 {{'ovir.Convolution' op is not covered by the native emitter: input channels 8 are not a multiple of 16, the FP16 channel alignment of the DPU}}
  %0 = ovir.Convolution %x, %w {dilations = array<i64: 1, 1>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x8x4x4xf16>, tensor<16x8x1x1xf16>) -> tensor<1x16x4x4xf16>
  return %0 : tensor<1x16x4x4xf16>
}

// -----

func.func @main(%x: tensor<1x16x4x4xf16>) -> tensor<1x24x4x4xf16> {
  %w = ovir.Constant dense<1.0> : tensor<24x16x1x1xf16>
  // expected-error @+1 {{'ovir.Convolution' op is not covered by the native emitter: output channels 24 are not a multiple of 16, the FP16 channel alignment of the DPU}}
  %0 = ovir.Convolution %x, %w {dilations = array<i64: 1, 1>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x16x4x4xf16>, tensor<24x16x1x1xf16>) -> tensor<1x24x4x4xf16>
  return %0 : tensor<1x24x4x4xf16>
}

// -----

func.func @main(%x: tensor<1x16x3x5xf16>) -> tensor<1x16x3x5xf16> {
  %w = ovir.Constant dense<1.0> : tensor<16x16x1x1xf16>
  // expected-error @+1 {{'ovir.Convolution' op is not covered by the native emitter: the input's H*W = 15 is not a multiple of 16, which the NCE permute of the NCHW input needs}}
  %0 = ovir.Convolution %x, %w {dilations = array<i64: 1, 1>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x16x3x5xf16>, tensor<16x16x1x1xf16>) -> tensor<1x16x3x5xf16>
  return %0 : tensor<1x16x3x5xf16>
}

// -----

func.func @main(%x: tensor<1x16x16x16xf16>) -> tensor<1x16x16x16xf16> {
  %w = ovir.Constant dense<1.0> : tensor<16x16x17x17xf16>
  // expected-error @+1 {{'ovir.Convolution' op is not covered by the native emitter: kernel 17x17 is larger than 15, the DPU's limit on the 5010}}
  %0 = ovir.Convolution %x, %w {dilations = array<i64: 1, 1>, pads_begin = array<i64: 8, 8>, pads_end = array<i64: 8, 8>, strides = array<i64: 1, 1>} : (tensor<1x16x16x16xf16>, tensor<16x16x17x17xf16>) -> tensor<1x16x16x16xf16>
  return %0 : tensor<1x16x16x16xf16>
}

// -----

func.func @main(%x: tensor<1x16x16x16xf16>) -> tensor<1x16x2x2xf16> {
  %w = ovir.Constant dense<1.0> : tensor<16x16x1x1xf16>
  // expected-error @+1 {{'ovir.Convolution' op is not covered by the native emitter: stride 9x9 is outside [1, 8], the DPU's range}}
  %0 = ovir.Convolution %x, %w {dilations = array<i64: 1, 1>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 9, 9>} : (tensor<1x16x16x16xf16>, tensor<16x16x1x1xf16>) -> tensor<1x16x2x2xf16>
  return %0 : tensor<1x16x2x2xf16>
}

// -----

func.func @main(%x: tensor<1x16x4x4xf16>) -> tensor<1x16x6x6xf16> {
  %w = ovir.Constant dense<1.0> : tensor<16x16x1x1xf16>
  // expected-error @+1 {{'ovir.Convolution' op is not covered by the native emitter: a pad is outside [0, kernel / 2], the DPU's range}}
  %0 = ovir.Convolution %x, %w {dilations = array<i64: 1, 1>, pads_begin = array<i64: 1, 1>, pads_end = array<i64: 1, 1>, strides = array<i64: 1, 1>} : (tensor<1x16x4x4xf16>, tensor<16x16x1x1xf16>) -> tensor<1x16x6x6xf16>
  return %0 : tensor<1x16x6x6xf16>
}

// -----

func.func @main(%x: tensor<1x16x256x256xf16>) -> tensor<1x16x256x256xf16> {
  %w = ovir.Constant dense<1.0> : tensor<16x16x1x1xf16>
  // expected-error @+1 {{'ovir.Convolution' op is not covered by the native emitter: the plan needs CMX up to}}
  %0 = ovir.Convolution %x, %w {dilations = array<i64: 1, 1>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x16x256x256xf16>, tensor<16x16x1x1xf16>) -> tensor<1x16x256x256xf16>
  return %0 : tensor<1x16x256x256xf16>
}
