// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT

// One case per refusal of the Intel IE emitter (N2, ADR 0065): what it does
// not cover, by name. Nothing is written for a refused module.

// RUN: npu-translate %s --split-input-file --allow-unregistered-dialect --ovir-to-intel-ie --verify-diagnostics

// expected-error @+1 {{'builtin.module' op holds 2 functions with a body, and the Intel IE emitter writes one network from exactly one}}
module {
  func.func @a(%x: tensor<4xf16>) -> tensor<4xf16> {
    return %x : tensor<4xf16>
  }
  func.func @b(%x: tensor<4xf16>) -> tensor<4xf16> {
    return %x : tensor<4xf16>
  }
}

// -----

// expected-error @+1 {{'builtin.module' op holds 0 functions with a body}}
module {
  func.func private @declaration(tensor<4xf16>) -> tensor<4xf16>
}

// -----

func.func @model(%x: tensor<4xf16>) -> tensor<4xf16> {
  return %x : tensor<4xf16>
}
// expected-error @+1 {{'other.thing' op sits beside the network's function, and the Intel IE emitter reads one function and nothing else}}
"other.thing"() : () -> ()

// -----

// expected-error @+1 {{'func.func' op has an argument the Intel IE emitter does not cover: argument 1 is 'tensor<4xi8>', and the emitter covers static shape tensors of f32 and f16}}
func.func @int8_argument(%x: tensor<4xf16>, %y: tensor<4xi8>) -> tensor<4xf16> {
  return %x : tensor<4xf16>
}

// -----

// expected-error @+1 {{'func.func' op has an argument the Intel IE emitter does not cover: argument 0 is 'tensor<?x4xf32>'}}
func.func @dynamic_argument(%x: tensor<?x4xf32>) -> tensor<4xf16> {
  %0 = "other.op"() : () -> tensor<4xf16>
  return %0 : tensor<4xf16>
}

// -----

// expected-error @+1 {{'func.func' op has a result the Intel IE emitter does not cover: result 0 is 'tensor<4xi32>', and the emitter covers static shape tensors of f32 and f16}}
func.func @int_result(%x: tensor<4xf16>) -> tensor<4xi32> {
  %0 = "other.op"(%x) : (tensor<4xf16>) -> tensor<4xi32>
  return %0 : tensor<4xi32>
}

// -----

func.func @not_ovir(%x: tensor<4xf16>) -> tensor<4xf16> {
  // expected-error @+1 {{'other.op' op is not an ovir operation, and the Intel IE emitter writes ovir operations only}}
  %0 = "other.op"(%x) : (tensor<4xf16>) -> tensor<4xf16>
  return %0 : tensor<4xf16>
}

// -----

func.func @uncovered(%x: tensor<4xf16>) -> tensor<4xf16> {
  // expected-error @+1 {{'ovir.Sigmoid' op is not covered by the Intel IE emitter, which covers ovir.Constant, ovir.Convert, ovir.Convolution, ovir.Add, ovir.Relu, ovir.MaxPool, ovir.Reshape and ovir.MatMul}}
  %0 = ovir.Sigmoid %x : (tensor<4xf16>) -> tensor<4xf16>
  return %0 : tensor<4xf16>
}

// -----

func.func @uncovered_after_covered(%x: tensor<1x4xf16>) -> tensor<1x4xf16> {
  %0 = ovir.Relu %x : (tensor<1x4xf16>) -> tensor<1x4xf16>
  // expected-error @+1 {{'ovir.Multiply' op is not covered by the Intel IE emitter}}
  %1 = ovir.Multiply %0, %0 : (tensor<1x4xf16>, tensor<1x4xf16>) -> tensor<1x4xf16>
  return %1 : tensor<1x4xf16>
}
