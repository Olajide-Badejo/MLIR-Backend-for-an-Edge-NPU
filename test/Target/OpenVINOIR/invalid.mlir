// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT

// One case per rule of the OpenVINO IR serializer (ADR 0035): what it
// refuses to write, and why. Nothing is written for a refused module.

// RUN: npu-translate %s --split-input-file --allow-unregistered-dialect --ovir-to-ir --ir-weights=%t.bin --verify-diagnostics

// expected-error @+1 {{'func.func' op has an argument OpenVINO IR cannot hold as a Parameter: argument 1 is 'tensor<?x4xf32>', and a port is a static shape tensor of f32, f16, i8, ui8, i32 or i64}}
func.func @dynamic_argument(%x: tensor<4xf32>, %y: tensor<?x4xf32>) -> tensor<4xf32> {
  return %x : tensor<4xf32>
}

// -----

// expected-error @+1 {{'func.func' op has an argument OpenVINO IR cannot hold as a Parameter: argument 0 is 'tensor<4xbf16>'}}
func.func @bf16_argument(%x: tensor<4xbf16>) -> tensor<4xbf16> {
  return %x : tensor<4xbf16>
}

// -----

// expected-error @+1 {{'func.func' op has a result OpenVINO IR cannot hold as a Result: result 0 is 'tensor<?xf32>', and a port is a static shape tensor of f32, f16, i8, ui8, i32 or i64}}
func.func @dynamic_result() -> tensor<?xf32> {
  %0 = "other.op"() : () -> tensor<?xf32>
  return %0 : tensor<?xf32>
}

// -----

func.func @not_ovir(%x: tensor<4xf32>) -> tensor<4xf32> {
  // expected-error @+1 {{'other.op' op is not an ovir operation, and the OpenVINO IR serializer writes ovir operations only}}
  %0 = "other.op"(%x) : (tensor<4xf32>) -> tensor<4xf32>
  return %0 : tensor<4xf32>
}

// -----

// expected-error @+1 {{'builtin.module' op expects exactly one function with a body, as an OpenVINO IR file is one model, but it holds 2}}
module {
  func.func @a(%x: tensor<4xf32>) -> tensor<4xf32> {
    return %x : tensor<4xf32>
  }
  func.func @b(%x: tensor<4xf32>) -> tensor<4xf32> {
    return %x : tensor<4xf32>
  }
}

// -----

// expected-error @+1 {{'builtin.module' op expects exactly one function with a body, as an OpenVINO IR file is one model, but it holds 0}}
module {
  func.func private @declaration(tensor<4xf32>) -> tensor<4xf32>
}

// -----

func.func @model(%x: tensor<4xf32>) -> tensor<4xf32> {
  return %x : tensor<4xf32>
}
// expected-error @+1 {{'other.global' op sits beside the model's function, and the OpenVINO IR serializer reads one function and nothing else}}
"other.global"() : () -> ()
