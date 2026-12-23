# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
#
# The TableGen wiring of the ovir dialect, the same shape as the npu
# dialect's (include/NPU/Dialect/NPU/IR/CMakeLists.txt, ADR 0025).

add_mlir_dialect(OVIROps ovir)

# The dialect reference. add_mlir_doc writes
# ${CMAKE_BINARY_DIR}/docs/OVIR/OVIRDialectReference.md; the npu-dialect-doc
# target at the top level copies it over docs/OVIR_REFERENCE.md with the
# generated-file header, and CI regenerates and diffs, as for the npu
# dialect.
add_mlir_doc(OVIROps OVIRDialectReference OVIR/ -gen-dialect-doc -dialect=ovir)
