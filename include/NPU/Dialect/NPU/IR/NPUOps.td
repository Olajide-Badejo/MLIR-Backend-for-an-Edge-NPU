//===- NPUOps.td - npu dialect operations ------------------*- tablegen -*-===//
//
// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// The op set of the npu dialect, which is the suite op census and nothing
// more (law 2, ADR 0022).
//
// Every op's description carries two machine read lines:
//
//     Census: <ONNX op type>[, <ONNX op type>...].
//     Reachability: imported computation.   (or: structural.)
//
// scripts/dialect_coverage.py checks the first against
// experiments/p2/op_census.json; scripts/check-reachability.py reads the
// second. Both live in the description, as in v2 (e1a94d3), so that changing
// either changes this file and the generated docs/DIALECT_REFERENCE.md, and
// both are reviewed.
//
// Every op has value semantics and a hand written verifier (NPUOps.cpp).
// Results are written out in full rather than inferred, and the verifier
// checks each one against the type derived from the operands.
//
//===----------------------------------------------------------------------===//

#ifndef NPU_OPS
#define NPU_OPS

include "NPU/Dialect/NPU/IR/NPUDialect.td"
include "NPU/Dialect/NPU/IR/NPUTypes.td"
include "mlir/IR/BuiltinAttributeInterfaces.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

//===----------------------------------------------------------------------===//
// npu.constant
//===----------------------------------------------------------------------===//

def NPU_ConstantOp : NPU_Op<"constant", [Pure, ConstantLike]> {
  let summary = "A constant tensor: a weight, a bias or another initializer.";
  let description = [{
    Census: initializer.
    Reachability: imported computation.

    ```mlir
    %w = npu.constant dense<1.000000e+00> : tensor<8x3x3x3xf32>
    ```

    Holds an ONNX initializer (every suite model has them, from 10 in
    `lenet` to 229 in `efficientnet_b0`). The value's type is the result
    type, so the custom form prints it once; the generic form, which carries
    both, is refused when they differ.

    Any element type of the dialect is allowed, because quantized weights
    are `i8` or `ui8` constants and a quantized bias is an `i32` one
    (ADR 0024).
  }];

  let arguments = (ins ElementsAttr:$value);
  let results = (outs NPU_AnyTensor:$result);

  let hasCustomAssemblyFormat = 1;
  let hasVerifier = 1;
  let hasFolder = 1;
}

#endif // NPU_OPS
