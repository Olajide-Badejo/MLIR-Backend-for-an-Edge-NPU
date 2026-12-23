<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# 28. The importer writes generic MLIR text with hexadecimal weights, verified by `npu-opt`

- **Status:** Accepted
- **Date:** 2026-12-23
- **Phase:** P3, release 3.0.0
- **Diataxis type:** explanation

## Context

The importer is Python; the `npu` dialect is C++. v2 (its ADR 0004)
built the module through the MLIR Python bindings with unregistered
operations, because a textual module needed a hand written float
formatter, and made `npu-opt` the verification gate because an
unregistered op has no verifier. The bindings are built in 3.0.0's LLVM
(ADR 0015), but the `npu` dialect has no Python extension, so the same
argument applies: in process, nothing verifies an `npu` op.

The brief adds a requirement: the weight representation must keep a
22 MB ViT module practical, with the cost measured.

## Decision

**The importer writes the module as text in MLIR's generic operation
form** (`emitter.py`), with every attribute in the plain attribute
dictionary, and returns only what `npu-opt` printed after parsing it
(`verify.py`):

1. `npu-opt --mlir-print-op-generic --mlir-print-debuginfo
   --mlir-print-elementsattrs-with-hex-if-larger=0`: the generic print,
   where an op's properties `<{...}>` and its discardable attributes
   `{...}` are distinguishable. The parser moves every inherent attribute
   written in the plain dictionary into the properties, so anything left as
   a discardable attribute is a name the op does not define, a misspelling
   that would otherwise be dropped, and the importer refuses it. The
   reference interpreter reads this print (`mlir_reader.py`).
2. `npu-opt --mlir-print-debuginfo`: the custom form with every `NameLoc`,
   the returned module.

**Weights are hexadecimal dense attributes**, `dense<"0x...">`, the raw
little endian bytes of the array. No float passes through decimal text, so
there is no formatter to get wrong: the bytes go in and come out exactly.

**Measured** (2026-12-23, this laptop, `npu-opt` release build with
assertions):

| Module | Text | Cost |
|---|---|---|
| Synthetic, 5.7 million f32 weights | 45 MB | 0.55 s per `npu-opt` parse and print, the same for `dense<"0x...">` inline and for `dense_resource` with a hex blob |
| ResNet-18, real weights | 93 MB | 3.3 s for the whole import (two `npu-opt` runs and the attribute scan) |
| ViT-Tiny, real weights (22 MB of weights) | 46 MB | 2.0 s for the whole import |
| A one op microbenchmark | under 1 MB | 0.75 s, almost all `npu-opt` process start up |

`dense_resource` was measured because it is MLIR's form for large blobs; it
was no faster at these sizes and needs a second section in the file, so the
inline form stays. The first version of the discardable attribute scan
sliced the remaining text per match, quadratic in the module size, and took
12 to 23 s on ResNet-18; the line based scan in `verify.py` is linear.

## Alternatives

- **Unregistered ops through the bindings (v2).** The same verification
  gate, plus a dependency on the one LLVM build whose bindings match the
  interpreter, for no check the text route lacks.
- **A Python extension for the `npu` dialect.** In process verification, at
  the cost of a nanobind module and its build wiring, a second LLVM linked
  build target, and Python 3.12 only. Deferred: nothing in P3 needs the
  module in process, and the round trip is a second of a 70 s suite run.
- **Decimal weights.** A float formatter whose correctness every result
  would depend on.
- **The custom assembly form.** One hand written printer per op, each a
  second implementation of the op's syntax.

## Consequences

- A module that `npu-opt` cannot parse or verify is a `VerificationError`,
  which is the importer's fault, separate from an `ONNXImportError`, which
  is the model's.
- Every import runs `npu-opt` twice. The suite's 38 members take 35 s of
  import in all; 0.75 s of each is process start up.
- The text of ResNet-18 is 93 MB in memory during import. Larger models
  would want `dense_resource` with external blobs; none is in the suite.
