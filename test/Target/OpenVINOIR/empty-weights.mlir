// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT

// A model whose only constant has no elements (a Transpose's empty order).
// Its Const has offset 0 and size 0, and the weights file holds one zero
// byte rather than none: OpenVINO reads an empty weights file as no buffer
// and then refuses the Const ("ptr is Null"). Found by the serializer fuzz
// test (test/Python/test_ovir_fuzz.py).

// RUN: npu-translate %s --ovir-to-ir --ir-weights=%t.bin | FileCheck %s
// RUN: %python -c "import sys; print(open(sys.argv[1], 'rb').read().hex())" %t.bin | FileCheck %s --check-prefix=BIN

// CHECK: type="Const"
// CHECK-NEXT: <data element_type="i64" shape="0" offset="0" size="0" />
// BIN: {{^00$}}

func.func @m(%x: tensor<2x3xf32>) -> tensor<3x2xf32> {
  %e = ovir.Constant dense<> : tensor<0xi64>
  %t = ovir.Transpose %x, %e : (tensor<2x3xf32>, tensor<0xi64>) -> tensor<3x2xf32>
  return %t : tensor<3x2xf32>
}
