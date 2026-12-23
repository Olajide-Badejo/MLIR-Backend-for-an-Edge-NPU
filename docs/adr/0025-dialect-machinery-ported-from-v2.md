<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# 25. Dialect machinery ported from v2 at e1a94d3: the reference, reachability and shape arithmetic

- **Status:** Accepted
- **Date:** 2026-12-23
- **Phase:** P2, release 3.0.0
- **Diataxis type:** reference

## Context

Spec Section 5 reuses proven tooling on purpose, each port recorded with
its source commit. ADR 0017 did that for P0's tooling and deferred the
rest to the phases that use it. P2 uses three pieces of v2's dialect
machinery: the generated dialect reference with its staleness gate, the
law 2 reachability checker with its exemptions file, and the shared shape
arithmetic behind the verifiers. The source of every port here is the v2
tree at commit **e1a94d3** (tag `v2.0.0`, branch `v2`), read with
`git show e1a94d3:<path>`; nothing was checked out over the 3.0.0 tree.

The `npu` dialect itself is new. Its op set comes from the census
(ADR 0022), not from v2's dialect, whose ops described the simulated
machine.

## Decision

| 3.0.0 file | v2 source at e1a94d3 | How it was ported |
|---|---|---|
| `cmake/WriteDialectReference.cmake` | `cmake/WriteDialectReference.cmake` | Same job: SPDX header and generated-file notice in front of the mlir-tblgen output. The regeneration command is now `cmake --build build --target npu-dialect-doc`. **Changed:** the file is written with `file(CONFIGURE ... NEWLINE_STYLE UNIX)`, every `@` escaped, because CMake's `file(WRITE)` writes text mode on Windows and turned every line ending into CRLF. |
| `CMakeLists.txt`, target `npu-dialect-doc` | the target of the same name in `CMakeLists.txt` | Unchanged in shape; depends on `NPUDialectReferenceDocGen` from `add_mlir_doc` in `include/NPU/Dialect/NPU/IR/CMakeLists.txt`. v2's `npu-isa-doc` is not ported: there is no ISA. |
| `docs/DIALECT_REFERENCE.md` | (generated) | Regenerated from the 3.0.0 ODS source and committed; CI's build-and-test regenerates and diffs. |
| `scripts/check-reachability.py` | `scripts/check-reachability.py` | Kept: the classification read from the ODS description (`Reachability: imported computation.` or `structural.`), structural ops excused from import only, the per op table of missing layers, errors for exemptions of unknown ops or layers. **Changed:** the six 3.0.0 layers (import, lowering, serialization, compiler, execution, model) replace v2's five; a layer is met only by an evidence file `experiments/reachability/<layer>.json` the producing phase writes, where v2 searched source files for a mnemonic; a layer with no evidence is a gap that needs an exemption, where v2 called it "not decidable" and passed; an exemption for a closed gap, a duplicate or a malformed line is an error; an entry may list several layers; `--due PN` fails a phase's own entries at its gate; the paths are arguments, so the tests run it on fixtures. |
| `docs/EXEMPTIONS.md` | `docs/EXEMPTIONS.md` | The fenced `EXEMPT` block and entry form are kept, with comma separated layers. Rewritten for the six layers, the evidence files and the P4 deadline. |
| `include/NPU/Dialect/NPU/IR/NPUShapeUtils.h`, `lib/Dialect/NPU/IR/NPUShapeUtils.cpp` | the files of the same names | The idea, not the text: one place for the window, broadcast and matrix product formulas, returning errors as data so the verifiers word the message. **Not ported:** the layout accessors (no encodings, ADR 0022) and `ceil_mode` (unused by the suite). Added for 3.0.0 (v2's header has only the window formula and the layout accessors): broadcasting, the matrix product with batch broadcasting, permutations, slice bounds and the storage range of a quantized type. |
| `include/NPU/Dialect/NPU/IR/NPUDialect.td` and `CMakeLists.txt` | the files of the same names | The structure (description, constant materializer, op base class, `add_mlir_dialect` and `add_mlir_doc`), not the content: v2's layout and memory space attributes are not ported. |

New in P2, with no v2 counterpart: `scripts/dialect_coverage.py`, which
lists every op and verifier rule with the lit file that exercises it and
checks the census lines in both directions, and `scripts/op_census.py`.

## Consequences

- The licence of every ported file stays MIT, as in v2; no file in this
  record derives from MLIR upstream text.
- P3 and P4 write the reachability evidence files as they build the
  layers. Their format is in the checker's `load_evidence`, and a phase
  that needs a different one changes the checker and this record.
- v2's coverage scripts and the rest of the machinery ADR 0017 deferred
  are still ported by the phases that use them.
