// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT

// --ovir-to-ir needs --ir-weights: OpenVINO IR is an XML file and a weights
// file beside it, and the serializer does not guess where the weights go.

// RUN: npu-translate %s --ovir-to-ir --verify-diagnostics

// expected-error @+1 {{'builtin.module' op needs --ir-weights=<path> with --ovir-to-ir, the file the weights go to beside the XML}}
module {
  func.func @model(%x: tensor<4xf32>) -> tensor<4xf32> {
    return %x : tensor<4xf32>
  }
}
