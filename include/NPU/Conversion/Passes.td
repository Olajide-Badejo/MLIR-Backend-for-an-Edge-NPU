//===- Passes.td - Conversion passes -----------------------*- tablegen -*-===//
//
// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#ifndef NPU_CONVERSION_PASSES
#define NPU_CONVERSION_PASSES

include "mlir/Pass/PassBase.td"

def ConvertNPUToOVIR : Pass<"convert-npu-to-ovir", "ModuleOp"> {
  let summary = "Lower the npu dialect to the ovir dialect, deciding precision.";
  let description = [{
    The `-O0` lowering of spec Section 13 (ADR 0033). Every `npu` op in every
    function lowers to the `ovir` ops that compute it in OpenVINO's terms, or
    the pass fails on the first op it cannot lower, naming the op and the
    reason. There are no partial lowerings: a failed run changes nothing
    that is kept.

    **Precision is decided here, in the IR.** With `compute-precision=f16`,
    the default and what `-O0` runs, every `f32` value of the `npu` module
    becomes `f16`: weights are rounded to f16 once, to nearest with ties to
    even, and stored as f16 constants; each f32 function argument is
    converted to f16 by an `ovir.Convert` at the entry, and each result back
    to f32 at the exit, so the model's interface is the imported one. A
    weight that overflows f16 is refused by name rather than stored as an
    infinity. `compute-precision=f32` keeps the imported precision; it
    exists to check the lowering's semantics on OpenVINO's CPU plugin
    without the f16 rounding in the way, and is not what `-O0` compiles.

    Accumulation is not decided here, because OpenVINO IR cannot express it:
    an f16 Convolution or MatMul says nothing about the precision of its
    sums. Every contraction lowers through one function, so a later decision
    about it (P4 part B measures the NPU) changes one place.
  }];
  let dependentDialects = ["::mlir::ovir::OVIRDialect"];
  let options = [
    Option<"computePrecision", "compute-precision", "std::string",
           /*default=*/"\"f16\"",
           "The float type the lowered graph computes in: f16 (-O0) or f32">
  ];
}

#endif // NPU_CONVERSION_PASSES
