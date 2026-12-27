// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT

// The native backend writes one to three tiles (N4, ADR 0067), as the NPU
// 5010 has three (DPU_GROUPS_3): asked for a fourth it refuses and writes
// nothing (invalid-tiles-zero.mlir asks for none).

// RUN: npu-translate %s --ovir-to-native --native-tiles=4 --verify-diagnostics -o %t.blob

// expected-error @+1 {{'builtin.module' op is asked for 4 tiles, and the NPU 5010 has 3 (DPU_GROUPS_3): --native-tiles=4}}
module {
  func.func @main(%x: tensor<1x16x4x4xf16>) -> tensor<1x16x4x4xf16> {
    %w = ovir.Constant dense<1.0> : tensor<16x16x1x1xf16>
    %0 = ovir.Convolution %x, %w {dilations = array<i64: 1, 1>, pads_begin = array<i64: 0, 0>, pads_end = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x16x4x4xf16>, tensor<16x16x1x1xf16>) -> tensor<1x16x4x4xf16>
    return %0 : tensor<1x16x4x4xf16>
  }
}
