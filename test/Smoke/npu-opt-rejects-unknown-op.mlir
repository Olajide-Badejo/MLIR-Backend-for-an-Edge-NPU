// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT

// The other half of the round trip test: the driver must refuse what it does
// not know, with a diagnostic and a nonzero exit. This also exercises `not`
// and the 2>&1 redirection in lit's internal shell, which is what Windows
// runs RUN lines with.

// RUN: not npu-opt %s 2>&1 | FileCheck %s

// CHECK: error: Dialect `npu' not found for custom op 'npu.conv2d'
func.func @unknown(%arg0: tensor<1x4xf32>) -> tensor<1x4xf32> {
  %0 = npu.conv2d %arg0 : tensor<1x4xf32>
  return %0 : tensor<1x4xf32>
}
