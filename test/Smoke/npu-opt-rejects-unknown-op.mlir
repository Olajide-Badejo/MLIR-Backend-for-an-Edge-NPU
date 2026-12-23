// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT

// The other half of the round trip test: the driver must refuse what it does
// not know, with a diagnostic and a nonzero exit. This also exercises `not`
// and the 2>&1 redirection in lit's internal shell, which is what Windows
// runs RUN lines with. Two cases, split so each gets its own exit status: a
// dialect nobody registers, and an op the registered npu dialect does not
// have. Until P2 the first case was spelled with `npu`.

// RUN: not npu-opt %s --split-input-file 2>&1 | FileCheck %s

// CHECK: error: Dialect `nosuchdialect' not found for custom op 'nosuchdialect.conv2d'
func.func @unknown_dialect(%arg0: tensor<1x4xf32>) -> tensor<1x4xf32> {
  %0 = nosuchdialect.conv2d %arg0 : tensor<1x4xf32>
  return %0 : tensor<1x4xf32>
}

// -----

// CHECK: error: custom op 'npu.frobnicate' is unknown
func.func @unknown_npu_op(%arg0: tensor<1x4xf32>) -> tensor<1x4xf32> {
  %0 = npu.frobnicate %arg0 : tensor<1x4xf32>
  return %0 : tensor<1x4xf32>
}
