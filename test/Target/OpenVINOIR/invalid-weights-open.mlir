// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT

// A weights file that cannot be opened (here, in a directory that does not
// exist) is reported, and no XML is written.

// RUN: npu-translate %s --ovir-to-ir --ir-weights=%t.absent/model.bin --verify-diagnostics

// expected-error @+1 {{'builtin.module' op could not open the weights file }}
module {
  func.func @model(%x: tensor<4xf32>) -> tensor<4xf32> {
    return %x : tensor<4xf32>
  }
}
