//===- NPUDialect.td - The npu dialect ---------------------*- tablegen -*-===//
//
// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// Ported in shape from v2's NPUDialect.td at e1a94d3 (ADR 0025). What came
// across is the structure: the description, the constant materializer and the
// op base class. What did not: the layout and memory space attributes, which
// belonged to the simulated machine.
//
//===----------------------------------------------------------------------===//

#ifndef NPU_DIALECT
#define NPU_DIALECT

include "mlir/IR/OpBase.td"

def NPU_Dialect : Dialect {
  let name = "npu";
  let summary = "Tensor level operations of the suite, for the Intel NPU.";
  let description = [{
    The `npu` dialect is the entry level of this compiler. An ONNX model
    imports to it (P3) and it lowers to the `ovir` dialect (P4), which
    serializes to OpenVINO IR for the Intel NPU compiler.

    Every value is a builtin `tensor` with a static shape and no encoding.
    Element types are `f32` and `f16` for computation, `i8` and `ui8` for
    quantized storage, and `i32` for a quantized bias (ADR 0024). Ops have
    value semantics: there are no destination operands, because the target,
    OpenVINO IR, is a value graph and no phase before P8 tiles anything
    (ADR 0022).

    **The op set is the census.** Every op below exists because the suite op
    census (`experiments/p2/op_census.json`, ADR 0022) shows a suite model,
    a microbenchmark kind or spec Section 14 needs it. Each op's description
    carries a line `Census:` naming the ONNX op types it imports from, and
    `scripts/dialect_coverage.py` checks those lines against the census in
    both directions. ONNX op types in the census that need no op of their
    own:

    Census, no op: Identity.

    `Identity` moves nothing and is removed at import. Several other ONNX op
    types import to an op named for its computation rather than for the
    node: `Flatten` and `Squeeze` are `npu.reshape`; `Gemm` is `npu.matmul`
    then `npu.add`; `ReduceMean` over the spatial axes and
    `GlobalAveragePool` are `npu.avg_pool2d`; `Gather` with a constant
    scalar index is `npu.slice` then `npu.reshape`; `Clip` is `npu.relu` or
    `npu.clamp`. Those ops list them in their own `Census:` lines.

    Each op's description also carries a line `Reachability:` that
    `scripts/check-reachability.py` reads (law 2, `docs/EXEMPTIONS.md`).

    Verifiers are hand written and share their shape arithmetic
    (`NPUShapeUtils.h`). A wrong module is refused with a message that names
    the op and the rule, and quotes the numbers.
  }];
  let cppNamespace = "::mlir::npu";

  // A folder that returns an attribute needs a way to put a constant back
  // into this dialect; without the hook, -canonicalize computes a constant
  // and then cannot write it down (v2's D-0033).
  let hasConstantMaterializer = 1;
}

class NPU_Op<string mnemonic, list<Trait> traits = []>
    : Op<NPU_Dialect, mnemonic, traits>;

#endif // NPU_DIALECT
