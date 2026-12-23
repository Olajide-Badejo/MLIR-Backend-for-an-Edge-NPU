// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT

// The compute precision is f16 (the -O0 policy) or f32 (CPU semantic checks
// only, ADR 0033); anything else is refused before any op is touched.

// RUN: npu-opt %s --convert-npu-to-ovir="compute-precision=bf16" --verify-diagnostics

// expected-error @+1 {{'builtin.module' op cannot be lowered with compute-precision=bf16; it must be f16 or f32}}
module {
  func.func @f(%x: tensor<4xf32>) -> tensor<4xf32> {
    %0 = npu.relu %x : (tensor<4xf32>) -> tensor<4xf32>
    return %0 : tensor<4xf32>
  }
}
