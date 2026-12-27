// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT

// The native emitter writes one tile (N3, ADR 0066): asked for a second, it
// refuses and writes nothing.

// RUN: npu-translate %s --ovir-to-native --native-tiles=2 --verify-diagnostics -o %t.blob

// expected-error @+1 {{'builtin.module' op is asked for more tiles than the native emitter writes, which is one: --native-tiles=2}}
module {
  func.func @main(%x: tensor<1x16x4x4xf16>) -> tensor<1x16x4x4xf16> {
    %w = ovir.Constant dense<1.0> : tensor<16x16x1x1xf16>
    %0 = ovir.Convolution %x, %w {dilations = array<i64: 1, 1>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x16x4x4xf16>, tensor<16x16x1x1xf16>) -> tensor<1x16x4x4xf16>
    return %0 : tensor<1x16x4x4xf16>
  }
}
