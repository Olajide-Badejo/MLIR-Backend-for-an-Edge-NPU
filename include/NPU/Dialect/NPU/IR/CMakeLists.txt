# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
#
# The TableGen wiring of the npu dialect, in the shape of
# mlir/examples/standalone/include/Standalone/CMakeLists.txt and of v2's
# file at e1a94d3 (ADR 0025).

# Op, dialect and type declarations and definitions from NPUOps.td, and the
# MLIRNPUOpsIncGen target the dialect library depends on. The dialect defines
# no attributes or enums of its own, so no attribute generation is added.
add_mlir_dialect(NPUOps npu)

# The dialect reference. add_mlir_doc writes
# ${CMAKE_BINARY_DIR}/docs/NPU/NPUDialectReference.md; the npu-dialect-doc
# target at the top level adds the header and copies it over
# docs/DIALECT_REFERENCE.md, and CI regenerates and diffs. The generated name
# differs from the committed one, so a stale committed file is a diff rather
# than a file that quietly overwrote itself.
add_mlir_doc(NPUOps NPUDialectReference NPU/ -gen-dialect-doc -dialect=npu)
